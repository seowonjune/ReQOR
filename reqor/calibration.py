"""Prompt parsing and same-state calibration on quantized generation paths."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import GenerationConfig

DEFAULT_DATA = Path(__file__).with_name("prompts.jsonl")


def load_prompts(path, count, offset=0):
    """Take an ordered slice of nonempty records. JSONL errors must be visible."""
    path = Path(path).expanduser()
    if count < 1 or offset < 0:
        raise ValueError("count must be positive and offset must be nonnegative")
    if path.suffix.lower() not in {".txt", ".jsonl"}:
        raise ValueError("Use a .jsonl or .txt calibration file")
    result = []
    with path.open(encoding="utf-8-sig") as fp:
        for line_no, line in enumerate(fp, 1):
            if not line.strip():
                continue
            if offset:
                offset -= 1
                continue
            try:
                row = json.loads(line) if path.suffix.lower() == ".jsonl" else line
                if isinstance(row, dict):
                    prompt = next(
                        (
                            row[k]
                            for k in ("instruction", "prompt", "query", "text", "goal")
                            if isinstance(row.get(k), str) and row[k].strip()
                        ),
                        "",
                    )
                    context = row.get("context", row.get("input")) or ""
                    if not isinstance(context, str):
                        raise TypeError("context must be text")
                else:
                    prompt, context = row, ""
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("missing non-empty prompt or instruction")
                result.append(
                    prompt.strip()
                    + ("\n\nContext:\n" + context.strip() if context.strip() else "")
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}, line {line_no}: {exc}") from exc
            if len(result) == count:
                return result
    raise ValueError(f"Requested {count} prompts but found {len(result)} after offset in {path}")


def encode(tok, prompts, device, max_length, prompt_format):
    if prompt_format not in {"raw", "auto", "chat"}:
        raise ValueError("prompt_format must be raw, auto or chat")
    chat = prompt_format == "chat" or (prompt_format == "auto" and bool(tok.chat_template))
    if chat:
        if not tok.chat_template:
            raise ValueError("No tokenizer chat template. Use --prompt-format raw.")
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
    tokens = tok(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=not chat,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    if (tokens.attention_mask.sum(dim=1) == 0).any():
        raise ValueError("At least one prompt produced no input tokens")
    return tokens.to(device)


def generation_config(model, tok, length):
    eos = model.generation_config.eos_token_id
    return GenerationConfig(
        max_new_tokens=length,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id if eos is None else eos,
        bos_token_id=tok.bos_token_id,
    )


def active_steps(ids, eos):
    """Include the state that produced EOS, exclude all later padding steps."""
    if eos is None:
        return torch.ones_like(ids, dtype=torch.bool)
    ended = torch.isin(ids, torch.as_tensor(eos, device=ids.device).reshape(-1))
    return (ended.cumsum(1) - ended.long()) == 0


@torch.inference_mode()
def collect(
    model,
    reference,
    modules,
    tok,
    prompts,
    *,
    batch_size,
    max_new_tokens,
    max_input_tokens,
    prompt_format,
):
    """Capture one row per active sequence per prediction, including the prefill prediction."""
    device = model.get_input_embeddings().weight.device
    config = generation_config(model, tok, max_new_tokens)
    batches = {name: [] for name in modules}
    steps = {name: [] for name in modules}
    handles = []

    def make_hook(name, fp):
        def capture(_layer, inputs, output):
            x = inputs[0]
            if x.ndim != 3 or output.ndim != 3:
                raise RuntimeError(f"{name} expects [batch, sequence, features]")
            # Both operators see the quantized trajectory's input (Eq. 2).
            yf = fp(x[:, -1, :].to(fp.weight.dtype))
            steps[name].append(yf.float() - output[:, -1, :].float())

        return capture

    try:
        for name, mod in modules.items():
            handles.append(
                mod.register_forward_hook(make_hook(name, reference.get_submodule(name)))
            )
        for start in range(0, len(prompts), batch_size):
            inputs = encode(
                tok, prompts[start : start + batch_size], device, max_input_tokens, prompt_format
            )
            generated = model.generate(
                **inputs, use_model_defaults=False, generation_config=config
            )
            ids = generated[:, inputs.input_ids.shape[1] :]
            mask = active_steps(ids, config.eos_token_id)
            # Step-major order is the order seen by the original forward hooks.
            keep = mask.T.reshape(-1).nonzero(as_tuple=True)[0]
            for name, rows in steps.items():
                if len(rows) != ids.shape[1]:
                    raise RuntimeError(f"{name}: expected one hook call per generated token")
                values = torch.cat(rows, dim=0).index_select(0, keep)
                batches[name].append(values.to(device="cpu", dtype=torch.float16))
                rows.clear()
    finally:
        for handle in handles:
            handle.remove()
    return batches
