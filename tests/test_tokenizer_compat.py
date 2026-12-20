import json

import pytest
from tokenizers import Tokenizer, models
from transformers import Qwen2TokenizerFast

from reqor.modeling import load_tokenizer


@pytest.mark.parametrize("mode", ["empty", "strings", "objects", "mapping"])
def test_qwen_tokenizer_export(tmp_path, mode):
    backend = Tokenizer(models.BPE(vocab={"a": 0, "b": 1, "<|endoftext|>": 2}, merges=[]))
    ref = Qwen2TokenizerFast(tokenizer_object=backend)
    ref.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    ref.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    ref.save_pretrained(tmp_path)
    path = tmp_path / "tokenizer_config.json"
    cfg = json.loads(path.read_text())
    if mode == "strings":
        cfg["additional_special_tokens"] = ["<|im_start|>"]
        cfg["extra_special_tokens"] = ["<|im_end|>"]
    elif mode == "objects":
        cfg.pop("additional_special_tokens", None)
        cfg["extra_special_tokens"] = [
            {"content": s, "special": True} for s in ref.additional_special_tokens
        ]
    elif mode == "empty":
        cfg["extra_special_tokens"] = []
    else:
        cfg["extra_special_tokens"] = {"custom_token": "<|im_start|>"}
    path.write_text(json.dumps(cfg))
    original = path.read_bytes()
    got = load_tokenizer(tmp_path)
    assert got.get_vocab() == ref.get_vocab()
    assert got.chat_template == ref.chat_template
    assert got.eos_token_id == ref.eos_token_id
    assert got.pad_token_id == ref.pad_token_id
    assert set(got.additional_special_tokens) == set(ref.additional_special_tokens)
    assert got.encode("<|im_start|>ab<|im_end|>") == ref.encode("<|im_start|>ab<|im_end|>")
    assert original == path.read_bytes()
    if mode == "mapping":
        assert got.custom_token == "<|im_start|>"
