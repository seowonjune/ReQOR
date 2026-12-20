"""Single-device Hugging Face loaders and bitsandbytes weight access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import bitsandbytes as bnb
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)


def resolve_device(device):
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type not in ("cuda", "cpu"):
        raise ValueError("Select a CUDA device or cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check your PyTorch installation or use --device cpu."
        )
    return dev


def load_tokenizer(path):
    # Transformers 4 expects a name -> token mapping in extra_special_tokens.
    # Some local exports instead store the list of additional special tokens there.
    options = {}
    config_file = Path(path) / "tokenizer_config.json"
    if config_file.is_file():
        config = json.loads(config_file.read_text(encoding="utf-8"))
        extra = config.get("extra_special_tokens")
        if isinstance(extra, list):
            options["extra_special_tokens"] = config.get("model_specific_special_tokens") or {}
            if extra:
                tokens = list(config.get("additional_special_tokens") or [])
                for item in extra:
                    if isinstance(item, dict) and "content" in item:
                        item = {**item, "__type": "AddedToken"}
                    if item not in tokens:
                        tokens.append(item)
                options["additional_special_tokens"] = tokens
    tok = AutoTokenizer.from_pretrained(
        str(path), padding_side="left", truncation_side="left", **options
    )
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise ValueError("Tokenizer needs a padding or EOS token")
        tok.pad_token = tok.eos_token
    return tok


def load_backbone(path, quant, device, dtype):
    config = AutoConfig.from_pretrained(str(path))
    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("Provide the original floating-point checkpoint, before quantization")
    if config.model_type not in {"llama", "gemma2", "qwen2"}:
        raise ValueError(
            f"Unsupported architecture {config.model_type}. Expected llama, gemma2 or qwen2."
        )
    if quant == "int8":
        qc = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    elif quant in ("nf4", "fp4"):
        qc = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant,
            bnb_4bit_compute_dtype=DTYPES[dtype],
            bnb_4bit_use_double_quant=False,
        )
    else:
        raise ValueError("quant must be int8, nf4 or fp4")
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        config=config,
        dtype=DTYPES[dtype],
        device_map={"": str(device)},
        quantization_config=qc,
    ).eval()
    # Materialize runtime quantization state (in particular INT8 CB/SCB).
    with torch.no_grad():
        model(input_ids=torch.zeros(1, 1, dtype=torch.long, device=device), use_cache=False)
    return model


def load_reference(path, device, dtype):
    return AutoModelForCausalLM.from_pretrained(
        str(path), dtype=DTYPES[dtype], device_map={"": str(device)}
    ).eval()


def projections(model, quant):
    expected = bnb.nn.Linear8bitLt if quant == "int8" else bnb.nn.Linear4bit
    result = {}
    for index in range(model.config.num_hidden_layers):
        for target in TARGETS:
            name = f"model.layers.{index}.{target}"
            mod = model.get_submodule(name)
            if not isinstance(mod, expected):
                raise TypeError(f"{name} is not a {quant} linear module")
            result[name] = mod
    if not result:
        raise ValueError("No projection layers found")
    return result


def int8_payload(layer):
    for obj in (layer.weight, layer.state):
        if getattr(obj, "CB", None) is not None and getattr(obj, "SCB", None) is not None:
            return obj.CB, obj.SCB
    raise RuntimeError("Missing bitsandbytes INT8 CB/SCB weights after warmup")


def dense_weight(layer, quant):
    if quant == "int8":
        w = bnb.functional.int8_vectorwise_dequant(*int8_payload(layer))
    else:
        state = layer.weight.quant_state
        if state.quant_type != quant:
            raise ValueError("Unexpected quantization format")
        w = bnb.functional.dequantize_4bit(layer.weight.data, quant_state=state)
    if tuple(w.shape) != (layer.out_features, layer.in_features):
        raise ValueError(f"Unexpected dense weight shape {w.shape}")
    return w


def payload_digest(layer, quant):
    """Identify actual quantized projection values even if the checkpoint was moved."""
    digest = hashlib.sha256()
    if quant == "int8":
        tensors = int8_payload(layer)
    else:
        state = layer.weight.quant_state
        tensors = (layer.weight.data, state.absmax, state.code)
    for tensor in (*tensors, layer.bias):
        if tensor is not None:
            digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()
