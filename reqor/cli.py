"""Console entry points. Help and argument validation need only Python."""

import argparse
import logging
from pathlib import Path


def positive(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def rank_arg(text):
    return "full" if text == "full" else positive(text)


def common(description):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="Floating-point checkpoint directory or HF ID"
    )
    parser.add_argument("--tokenizer", help="Override tokenizer directory or HF ID")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0, etc.")
    parser.add_argument(
        "--max-input-tokens", type=positive, default=2048, help="Left truncation limit"
    )
    parser.add_argument(
        "--prompt-format",
        choices=["auto", "chat", "raw"],
        default="auto",
        help="auto uses the tokenizer chat template when present",
    )
    return parser


def repair_main():
    p = common("Build a ReQOR adapter using benign prompts.")
    p.add_argument(
        "--quant", required=True, choices=["int8", "nf4", "fp4"], help="Target precision"
    )
    p.add_argument("--rank", type=rank_arg, default=32, help="Positive rank or full")
    p.add_argument(
        "--calibration-data", type=Path, help="JSONL or TXT. Omit for 50 bundled examples."
    )
    p.add_argument("--num-samples", type=positive, default=50, help="Number of prompts")
    p.add_argument("--offset", type=int, default=0, help="Nonempty records to skip")
    p.add_argument(
        "--max-new-tokens", type=positive, default=16, help="Generation steps per prompt"
    )
    p.add_argument("--batch-size", type=positive, default=4, help="Calibration batch size")
    p.add_argument("--seed", type=int, default=42, help="Torch seed. Data selection is ordered.")
    dtypes = ["fp16", "bf16", "fp32"]
    p.add_argument(
        "--reference-dtype", choices=dtypes, default="fp32", help="Floating-point model precision"
    )
    p.add_argument(
        "--compute-dtype",
        choices=["auto", *dtypes],
        default="auto",
        help="FP16 on CUDA, FP32 on CPU",
    )
    p.add_argument(
        "--save-dtype", choices=dtypes, default="fp16", help="Adapter storage and computation"
    )
    p.add_argument(
        "--output-dir", type=Path, help="New or empty directory, default outputs/<quant>-r<rank>"
    )
    a = p.parse_args()
    if a.offset < 0:
        p.error("offset must be nonnegative")
    from .adapter import check_output
    from .api import ReQOR

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        out = check_output(a.output_dir or Path("outputs") / f"{a.quant}-r{a.rank}")
        runner = ReQOR(
            a.model,
            a.quant,
            a.rank,
            device=a.device,
            tokenizer=a.tokenizer,
            save_dtype=a.save_dtype,
            compute_dtype=a.compute_dtype,
            reference_dtype=a.reference_dtype,
        )
        if a.calibration_data is None:
            print(
                "Using bundled demonstration prompts (different from the paper's Dolly split).",
                flush=True,
            )
        runner.repair(
            a.calibration_data,
            a.num_samples,
            a.max_new_tokens,
            batch_size=a.batch_size,
            max_input_tokens=a.max_input_tokens,
            offset=a.offset,
            seed=a.seed,
            prompt_format=a.prompt_format,
        )
        runner.save_pretrained(out)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    stats = runner.config["modules"].values()
    ranks = [m["rank"] for m in stats]
    size = (out / "adapter_model.safetensors").stat().st_size / 2**20
    print(
        f"Saved {out} ({size:.2f} MiB). {len(ranks)} projections, rank {min(ranks)}–{max(ranks)}, "
        f"mean {sum(ranks) / len(ranks):.2f}."
    )


def inference_main():
    p = common("Generate with a saved ReQOR adapter.")
    p.add_argument("--adapter", type=Path, required=True, help="Adapter directory")
    p.add_argument("--prompt", required=True, help="One prompt")
    p.add_argument("--max-new-tokens", type=positive, default=128, help="Output token limit")
    a = p.parse_args()
    from .api import ReQOR
    from .calibration import encode, generation_config
    from .modeling import load_tokenizer

    try:
        model = ReQOR.from_pretrained(a.model, a.adapter, device=a.device)
        tok = load_tokenizer(a.tokenizer or a.model)
        inputs = encode(
            tok,
            [a.prompt],
            model.get_input_embeddings().weight.device,
            a.max_input_tokens,
            a.prompt_format,
        )
        result = model.generate(
            **inputs,
            use_model_defaults=False,
            generation_config=generation_config(model, tok, a.max_new_tokens),
        )
        print(tok.decode(result[0, inputs.input_ids.shape[1] :], skip_special_tokens=True))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
