"""Exercise the real Transformers and bitsandbytes paths without network access."""

import json
import os

import pytest
import torch
from tiny import tiny_checkpoint

from reqor import ReQOR
from reqor.adapter import ReQORLinear


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("family", ["qwen2", "llama", "gemma2"])
@pytest.mark.parametrize("quant", ["int8", "nf4", "fp4"])
@pytest.mark.parametrize("rank", [32, "full"])
def test_roundtrip(tmp_path, family, quant, rank):
    base = tmp_path / "base"
    out = tmp_path / "adapter"
    tiny_checkpoint(base, family)
    device = os.environ.get("REQOR_TEST_DEVICE", "cpu")
    runner = ReQOR(base, quant, rank=rank, device=device)
    model = runner.repair(num_samples=5, batch_size=2, max_new_tokens=4)
    runner.save_pretrained(out)
    with pytest.raises(FileExistsError):
        runner.save_pretrained(out)
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert len(cfg["modules"]) == 14
    for name, info in cfg["modules"].items():
        assert 5 <= info["rows"] <= 20
        nr = info["numerical_rank"]
        assert info["rank"] == (nr if rank == "full" else min(rank, nr))
        if info["rank"]:
            layer = model.get_submodule(name)
            assert isinstance(layer, ReQORLinear)
            assert layer.B.dtype == torch.float16
            assert not layer.base._forward_hooks
    reloaded = ReQOR.from_pretrained(base, out, device=device)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    with torch.inference_mode():
        before = model(ids).logits
        after = reloaded(ids).logits
        assert torch.isfinite(after).all()
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-5)
        assert torch.equal(
            model.generate(ids, max_new_tokens=3, do_sample=False),
            reloaded.generate(ids, max_new_tokens=3, do_sample=False),
        )


def test_wrong_weights(tmp_path):
    from transformers import AutoModelForCausalLM

    base = tmp_path / "base"
    out = tmp_path / "adapter"
    tiny_checkpoint(base)
    device = os.environ.get("REQOR_TEST_DEVICE", "cpu")
    runner = ReQOR(base, "nf4", rank=1, device=device)
    runner.repair(num_samples=1, batch_size=1, max_new_tokens=1)
    runner.save_pretrained(out)
    altered = AutoModelForCausalLM.from_pretrained(base)
    with torch.no_grad():
        altered.model.layers[0].self_attn.q_proj.weight.zero_()
    altered.save_pretrained(base)
    with pytest.raises(ValueError, match="quantized weights differ"):
        ReQOR.from_pretrained(base, out, device=device)


def test_cli_default_budget(tmp_path, monkeypatch, capsys):
    import sys

    from reqor.cli import inference_main, repair_main

    base, out = tmp_path / "model", tmp_path / "out"
    tiny_checkpoint(base)
    device = os.environ.get("REQOR_TEST_DEVICE", "cpu")
    opts = ["--model", str(base), "--device", device]
    monkeypatch.setattr(
        sys, "argv", ["repair.py", *opts, "--quant", "nf4", "--output-dir", str(out)]
    )
    repair_main()
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["calibration"]["num_samples"] == 50
    assert config["calibration"]["max_new_tokens"] == 16
    assert config["rank"] == 32
    for info in config["modules"].values():
        assert info["rank"] == min(info["numerical_rank"], 32)
        assert info["rows"] <= 800
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            *opts,
            "--adapter",
            str(out),
            "--prompt",
            "What is blue?",
            "--max-new-tokens",
            "3",
        ],
    )
    inference_main()
    assert "Saved" in capsys.readouterr().out


def test_checkpoint_sampling_defaults_cannot_override_greedy(tmp_path, monkeypatch):
    """Exercise the effective generation settings, including the checkpoint merge."""
    import sys

    from transformers.generation.utils import GenerationMixin

    from reqor.cli import inference_main

    base = tmp_path / "model"
    tiny_checkpoint(base)
    path = base / "generation_config.json"
    config = json.loads(path.read_text())
    config.update(do_sample=True, temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.05)
    path.write_text(json.dumps(config))
    actual = []
    original = GenerationMixin._prepare_generation_config

    def observe(self, *args, **kwargs):
        cfg, extra = original(self, *args, **kwargs)
        actual.append(
            (
                cfg.do_sample,
                cfg.num_beams,
                cfg.repetition_penalty,
                cfg.temperature,
                cfg.top_k,
                cfg.top_p,
            )
        )
        return cfg, extra

    monkeypatch.setattr(GenerationMixin, "_prepare_generation_config", observe)
    device = os.environ.get("REQOR_TEST_DEVICE", "cpu")
    engine = ReQOR(base, "nf4", rank=2, device=device)
    model = engine.repair(num_samples=3, batch_size=3, max_new_tokens=3)
    assert model.generation_config.do_sample is True
    engine.save_pretrained(tmp_path / "adapter")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            "--model",
            str(base),
            "--device",
            device,
            "--adapter",
            str(tmp_path / "adapter"),
            "--prompt",
            "Why is the sky blue?",
            "--max-new-tokens",
            "3",
        ],
    )
    inference_main()
    assert actual == [(False, 1, 1.0, 1.0, 50, 1.0)] * 2
