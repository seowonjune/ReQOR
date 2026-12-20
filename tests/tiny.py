"""Build a random local checkpoint for integration tests. No model download."""

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen2Config,
)


def tiny_checkpoint(folder, family="qwen2"):
    torch.manual_seed(7)
    words = [
        "<pad>",
        "<unk>",
        "<eos>",
        "<bos>",
        "What",
        "is",
        "blue",
        "Why",
        "the",
        "sky",
        "grass",
        "green",
        "?",
        "water",
        "cold",
        "hot",
    ]
    raw = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    tok.chat_template = "{% for m in messages %}{{ bos_token + m['content'] }}{% endfor %}"
    config = {"qwen2": Qwen2Config, "gemma2": Gemma2Config, "llama": LlamaConfig}[family](
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=3,
        tie_word_embeddings=False,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(folder)
    tok.save_pretrained(folder)


if __name__ == "__main__":
    import sys

    tiny_checkpoint(*sys.argv[1:])
