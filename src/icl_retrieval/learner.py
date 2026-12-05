"""The in-context learner.

Utility labels only need `batch_loss`, so a VLM or VLA policy (e.g. pi0.5 with its
flow-matching loss) can replace the language model by implementing the same interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from peft import PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


class Learner(ABC):
    @abstractmethod
    def batch_loss(self, prompts: list[str], targets: list[str]) -> torch.Tensor:
        """Per-example loss of each target given its prompt, shape (N,), no grad."""


def default_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.bfloat16  # Apple GPU: bf16 forward passes are ~2x faster than fp32
    return torch.float32  # fp16 can overflow in Qwen2.5, so T4/CPU use fp32


class HFLearner(Learner):
    """A Hugging Face causal LM, optionally with a LoRA adapter."""

    def __init__(self, model, tokenizer, batch_size: int = 16):
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    @classmethod
    def load(cls, name: str = "Qwen/Qwen2.5-0.5B", adapter: str | None = None,
             lora_config=None, dtype=None, batch_size: int = 16,
             trainable: bool = False) -> "HFLearner":
        """adapter: path of a trained LoRA adapter (trainable=True to keep training it).
        lora_config: a fresh adapter to train."""
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype or default_dtype()).to(device)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
        elif lora_config is not None:
            model = get_peft_model(model, lora_config)
        model.eval()
        return cls(model, tok, batch_size)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _forward(self, ids, mask, **kw):
        # Left padding: positions must start at 0 at each example's first real token.
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        return self.model(input_ids=ids, attention_mask=mask, position_ids=pos, **kw)

    def _encode(self, prompts, targets):
        p = self.tok(prompts, add_special_tokens=False)["input_ids"]
        t = self.tok(targets, add_special_tokens=False)["input_ids"]
        seqs = [a + b for a, b in zip(p, t)]
        n, T, Tt = len(seqs), max(map(len, seqs)), max(map(len, t))
        ids = torch.full((n, T), self.tok.pad_token_id)
        mask = torch.zeros((n, T), dtype=torch.long)
        labels = torch.full((n, Tt), -100)
        for i, (s, tt) in enumerate(zip(seqs, t)):
            ids[i, T - len(s):] = torch.tensor(s)
            mask[i, T - len(s):] = 1
            labels[i, Tt - len(tt):] = torch.tensor(tt)
        return ids.to(self.device), mask.to(self.device), labels.to(self.device)

    def losses(self, prompts: list[str], targets: list[str]) -> torch.Tensor:
        """Per-example mean token NLL of each target, with grad. One forward pass."""
        ids, mask, labels = self._encode(prompts, targets)
        Tt = labels.shape[1]
        # Targets sit at the right end, so only the last Tt + 1 positions need logits.
        logits = self._forward(ids, mask, logits_to_keep=Tt + 1).logits[:, :-1].float()
        nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return nll.sum(1) / (labels != -100).sum(1)

    @torch.no_grad()
    def token_nll(self, prompts: list[str], targets: list[str]) -> list[torch.Tensor]:
        """Per-token NLL of each target given its prompt, no grad. Entry i has one value per
        token of targets[i], in order; its mean equals losses()[i]."""
        out = []
        for i in range(0, len(prompts), self.batch_size):
            ids, mask, labels = self._encode(prompts[i:i + self.batch_size], targets[i:i + self.batch_size])
            Tt = labels.shape[1]
            logits = self._forward(ids, mask, logits_to_keep=Tt + 1).logits[:, :-1].float()
            nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
            out += [row[lab != -100].cpu() for row, lab in zip(nll, labels)]
        return out

    def answer_span(self, target: str) -> slice:
        """Token positions of the final answer in `target` (tokenized alone, as in _encode):
        the tokens after the last "->", without the closing newline. Without "->" the whole
        answer counts."""
        enc = self.tok(target, add_special_tokens=False, return_offsets_mapping=True)
        arrow = target.rfind("->")
        a0 = arrow + 2 if arrow >= 0 else 0
        a1 = len(target.rstrip())
        idx = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if s < a1 and e > a0]
        return slice(idx[0], idx[-1] + 1)

    @torch.no_grad()
    def batch_loss(self, prompts, targets):
        bs = self.batch_size
        return torch.cat([self.losses(prompts[i:i + bs], targets[i:i + bs]).cpu()
                          for i in range(0, len(prompts), bs)])

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = 16) -> list[str]:
        """Greedy completion of each prompt, cut at the first newline."""
        out = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self.tok(prompts[i:i + self.batch_size], add_special_tokens=False,
                           padding=True, return_tensors="pt").to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [t.split("\n")[0].strip() for t in texts]
        return out

    @torch.no_grad()
    def embed(self, texts: list[str], layer: int = -1, use_adapter: bool = False,
              pool: str = "mean") -> torch.Tensor:
        """Hidden states at `layer`, mean-pooled over tokens or taken at the last token.
        With use_adapter=False the LoRA adapter is switched off (base-model features).
        Shape (N, H)."""
        off = (self.model.disable_adapter() if isinstance(self.model, PeftModel) and not use_adapter
               else nullcontext())
        out = []
        with off:
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], add_special_tokens=False,
                               padding=True, return_tensors="pt").to(self.device)
                h = self._forward(enc["input_ids"], enc["attention_mask"],
                                  output_hidden_states=True, logits_to_keep=1).hidden_states[layer].float()
                if pool == "last":  # left padding: the last position is always a real token
                    out.append(h[:, -1].cpu())
                else:
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    out.append(((h * m).sum(1) / m.sum(1)).cpu())
        return torch.cat(out)
