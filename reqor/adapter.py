"""Inference-only residual branches and portable safetensors serialization."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .modeling import DTYPES, payload_digest, projections

FORMAT = "reqor-v1"
FIELDS = ("B", "K", "beta")


class ReQORLinear(nn.Module):
    def __init__(self, base, tensors):
        super().__init__()
        self.base = base
        for key in FIELDS:
            self.register_buffer(key, tensors[key].to(base.weight.device).contiguous())

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x, *args, **kwargs):
        y = self.base(x, *args, **kwargs)
        correction = (x.to(self.K.dtype) @ self.K + self.beta) @ self.B.T
        return y + correction.to(y.dtype)


def replace(model, name, layer, tensors):
    path, field = name.rsplit(".", 1)
    setattr(model.get_submodule(path), field, ReQORLinear(layer, tensors).eval())


def check_output(path):
    path = Path(path).expanduser()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output must be new or empty: {path}")
    return path


def save(model, metadata, directory):
    target = check_output(directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, info in metadata["modules"].items():
        if info["rank"]:
            module = model.get_submodule(name)
            for field in FIELDS:
                tensors[f"{name}.{field}"] = getattr(module, field).detach().cpu().contiguous()
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        save_file(tensors, str(folder / "adapter_model.safetensors"))
        (folder / "adapter_config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        folder.replace(target)


def read_config(directory):
    path = Path(directory).expanduser() / "adapter_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("format") != FORMAT:
        raise ValueError("Expected an adapter saved by this ReQOR implementation")
    return config


def attach(model, config, directory):
    quant = config["quantization"]
    modules = projections(model, quant)
    infos = config["modules"]
    if set(infos) != set(modules) or not any(m["rank"] for m in infos.values()):
        raise ValueError("Adapter does not match the projection layout")
    path = Path(directory).expanduser() / "adapter_model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        expected = {
            f"{name}.{field}" for name in modules if infos[name]["rank"] for field in FIELDS
        }
        if set(f.keys()) != expected:
            raise ValueError("Unexpected or missing adapter tensors")
        for name, layer in modules.items():
            info = infos[name]
            if info["payload_sha256"] != payload_digest(layer, quant):
                raise ValueError(
                    f"{name}: quantized weights differ. Check the base model, dtype and backend."
                )
            rank = info["rank"]
            if not rank:
                continue
            shapes = {
                "B": (layer.out_features, rank),
                "K": (layer.in_features, rank),
                "beta": (rank,),
            }
            tensors = {k: f.get_tensor(f"{name}.{k}") for k in FIELDS}
            for key, tensor in tensors.items():
                if (
                    tuple(tensor.shape) != shapes[key]
                    or tensor.dtype != DTYPES[config["save_dtype"]]
                ):
                    raise ValueError(f"Invalid shape or dtype for {name}.{key}")
            replace(model, name, layer, tensors)
    return model.eval().requires_grad_(False)
