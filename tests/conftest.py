"""A tiny random Qwen2 with a character-level tokenizer, so tests run on CPU offline."""
import string

import pytest

try:
    import torch
except ImportError:  # torch-free machines can still run the tests that need no learner (tools, TableWorld)
    torch = None

if torch is not None:  # with torch present, a broken tokenizers / transformers / peft install still fails loudly
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    from icl_retrieval.learner import HFLearner


def tiny_tokenizer():
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]"] + sorted(set(string.printable)))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")


def tiny_learner(lora_config=None):
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    model = Qwen2ForCausalLM(cfg)
    if lora_config is not None:
        from peft import get_peft_model
        model = get_peft_model(model, lora_config)
    return HFLearner(model.eval(), tok, batch_size=4)


@pytest.fixture
def learner():
    if torch is None:
        pytest.skip("needs torch")
    return tiny_learner()
