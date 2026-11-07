"""The frozen in-context learner, behind one narrow interface.

Everything else in the repo talks to the model only through `FrozenModel.batch_loss`,
so moving from an LLM to a VLM (and later a VLA) means writing a new subclass,
not rewriting the retriever or the usefulness labels.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class Example:
    """One memory item that can be placed in context."""
    input: str
    output: str
    meta: dict = field(default_factory=dict)


class FrozenModel(ABC):
    @abstractmethod
    def batch_loss(self, contexts: Sequence[Sequence[Example]], query: str, target: str) -> list[float]:
        """Mean per-token NLL of `target`, once for each context. Lower = context helped more."""

    def loss(self, context: Sequence[Example], query: str, target: str) -> float:
        return self.batch_loss([context], query, target)[0]


def format_prompt(context: Sequence[Example], query: str) -> str:
    parts = [f"Input: {ex.input}\nOutput: {ex.output}\n" for ex in context]
    parts.append(f"Input: {query}\nOutput:")
    return "\n".join(parts)


class HFCausalLM(FrozenModel):
    """Any Hugging Face causal LM (default: a ~0.5B Qwen that fits on a T4)."""

    def __init__(self, name: str = "Qwen/Qwen2.5-0.5B", device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()

    def batch_loss(self, contexts, query, target):
        torch = self.torch
        tgt = self.tok(" " + target, add_special_tokens=False).input_ids
        seqs, starts = [], []
        for ctx in contexts:
            p = self.tok(format_prompt(ctx, query)).input_ids
            seqs.append(p + tgt)
            starts.append(len(p))

        n, L = len(seqs), max(map(len, seqs))
        ids = torch.full((n, L), self.tok.pad_token_id)
        attn = torch.zeros((n, L), dtype=torch.long)
        labels = torch.full((n, L), -100)
        for i, (s, st) in enumerate(zip(seqs, starts)):  # right-padded
            ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
            labels[i, st : len(s)] = torch.tensor(s[st:])
        ids, attn, labels = (t.to(self.device) for t in (ids, attn, labels))

        with torch.no_grad():
            logits = self.model(input_ids=ids, attention_mask=attn).logits
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        lab = labels[:, 1:]
        mask = lab != -100
        tok_lp = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (-(tok_lp * mask).sum(1) / mask.sum(1)).tolist()
