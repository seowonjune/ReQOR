"""Public ReQOR API."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
from importlib.metadata import version

import torch

from . import adapter
from .calibration import DEFAULT_DATA, collect, load_prompts
from .modeling import (
    DTYPES,
    dense_weight,
    load_backbone,
    load_reference,
    load_tokenizer,
    payload_digest,
    projections,
    resolve_device,
)
from .subspace import basis, factors, parse_rank

logger = logging.getLogger(__name__)


@torch.inference_mode()
def compile_layers(model, reference, modules, batches, quant, rank, save_dtype):
    stats = {}
    for idx, (name, layer) in enumerate(modules.items(), 1):
        fp = reference.get_submodule(name)
        c = torch.cat(batches.pop(name), dim=0).to(layer.weight.device)
        B, numerical_rank = basis(c, rank)
        selected = B.size(1)
        stats[name] = {
            "rows": len(c),
            "numerical_rank": numerical_rank,
            "rank": selected,
            "payload_sha256": payload_digest(layer, quant),
        }
        del c
        if not selected:
            continue
        fac = factors(fp.weight, dense_weight(layer, quant), fp.bias, layer.bias, B)
        fac = {key: t.to(dtype=DTYPES[save_dtype]).contiguous() for key, t in fac.items()}
        if not all(torch.isfinite(t).all() for t in fac.values()):
            raise FloatingPointError(f"Nonfinite adapter for {name}. Try --save-dtype fp32.")
        adapter.replace(model, name, layer, fac)
        if idx % 28 == 0 or idx == len(modules):
            logger.info("Processed %d/%d projections", idx, len(modules))
    if not any(item["rank"] for item in stats.values()):
        raise ValueError("All calibration discrepancies have numerical rank zero")
    return stats


class ReQOR:
    """Compile and save a residual adapter from one floating-point checkpoint."""

    def __init__(
        self,
        model_name_or_path,
        quantization,
        rank=32,
        *,
        device="auto",
        save_dtype="fp16",
        compute_dtype="auto",
        reference_dtype="fp32",
        tokenizer=None,
    ):
        self.device = resolve_device(device)
        self.path = str(model_name_or_path)
        self.tokenizer_path = str(tokenizer or self.path)
        self.rank = parse_rank(rank)
        if quantization not in {"int8", "nf4", "fp4"}:
            raise ValueError("quantization must be int8, nf4 or fp4")
        if compute_dtype == "auto":
            compute_dtype = "fp16" if self.device.type == "cuda" else "fp32"
        for dtype in (save_dtype, compute_dtype, reference_dtype):
            if dtype not in DTYPES:
                raise ValueError(f"Unknown dtype {dtype}")
        self.quantization = quantization
        self.compute_dtype = compute_dtype
        self.save_dtype = save_dtype
        self.reference_dtype = reference_dtype
        self.model = self.tokenizer = self.config = None

    def repair(
        self,
        calibration_data=None,
        num_samples=50,
        max_new_tokens=16,
        *,
        batch_size=4,
        max_input_tokens=2048,
        offset=0,
        seed=42,
        prompt_format="auto",
    ):
        if self.model is not None:
            raise RuntimeError("Use a new ReQOR instance to build another adapter")
        if min(max_new_tokens, batch_size, max_input_tokens) < 1:
            raise ValueError("Token limits and batch size must be positive")
        if prompt_format not in {"auto", "chat", "raw"}:
            raise ValueError("Expected auto, chat or raw")
        prompts = load_prompts(
            DEFAULT_DATA if calibration_data is None else calibration_data, num_samples, offset
        )
        torch.manual_seed(seed)
        tok = load_tokenizer(self.tokenizer_path)
        if prompt_format == "auto":
            prompt_format = "chat" if tok.chat_template else "raw"
        logger.info(
            "Loading %s backbone and %s reference on %s",
            self.quantization,
            self.reference_dtype,
            self.device,
        )
        model = load_backbone(self.path, self.quantization, self.device, self.compute_dtype)
        modules = projections(model, self.quantization)
        reference = load_reference(self.path, self.device, self.reference_dtype)
        logger.info(
            "Collecting up to %d prediction states per projection", len(prompts) * max_new_tokens
        )
        batches = collect(
            model,
            reference,
            modules,
            tok,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
            prompt_format=prompt_format,
        )
        stats = compile_layers(
            model, reference, modules, batches, self.quantization, self.rank, self.save_dtype
        )
        del reference, batches
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.config = {
            "format": adapter.FORMAT,
            "model_type": model.config.model_type,
            "quantization": self.quantization,
            "rank": self.rank,
            "compute_dtype": self.compute_dtype,
            "reference_dtype": self.reference_dtype,
            "save_dtype": self.save_dtype,
            "gram_rtol": 1e-6,
            "gram_atol": 1e-10,
            "calibration": {
                "num_samples": len(prompts),
                "offset": offset,
                "max_new_tokens": max_new_tokens,
                "max_input_tokens": max_input_tokens,
                "batch_size": batch_size,
                "seed": seed,
                "prompt_format": prompt_format,
                "do_sample": False,
                "num_beams": 1,
                "repetition_penalty": 1.0,
                "use_model_defaults": False,
                "data": "bundled" if calibration_data is None else "custom",
                "prompts_sha256": hashlib.sha256(
                    json.dumps(prompts, ensure_ascii=False).encode()
                ).hexdigest(),
            },
            "versions": {
                p: version(p)
                for p in ("torch", "transformers", "bitsandbytes", "accelerate", "safetensors")
            },
            "modules": stats,
        }
        self.model, self.tokenizer = model.eval().requires_grad_(False), tok
        return self.model

    def save_pretrained(self, output_dir):
        """Write the adapter and its configuration. Never delete an existing run."""
        if self.model is None:
            raise RuntimeError("Call repair() first")
        adapter.save(self.model, self.config, output_dir)

    @classmethod
    def from_pretrained(cls, model_name_or_path, adapter_path, *, device="auto"):
        """Load just the quantized backbone and the saved adapter for generation."""
        config = adapter.read_config(adapter_path)
        model = load_backbone(
            model_name_or_path,
            config["quantization"],
            resolve_device(device),
            config["compute_dtype"],
        )
        if model.config.model_type != config["model_type"]:
            raise ValueError("Wrong base model architecture")
        return adapter.attach(model, config, adapter_path)
