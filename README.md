# ReQOR

**ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models**  
Wonjune Seo, Minkyung Park, Saerom Park · UNIST · Accepted at ICLR 2027

[Paper on arXiv](https://arxiv.org/abs/2611.32755) · [Installation](#installation) · [Quick start](#quick-start) · [Python API](#python-api) · [Data and options](#data-and-options) · [Tests](#tests) · [Citation](#citation)

ReQOR repairs a quantized language model using a single floating-point checkpoint and a small set of benign prompts. It measures how quantization changes each layer’s output on the same input and restores selected directions through a separate adapter. The method requires no training, attack labels, trigger examples or trusted clean checkpoint.

![ReQOR constructs an adapter from discrepancies measured along benign quantized generation trajectories](assets/overview.png)

This repository implements the adapter construction and inference method in Section 4. It supports **INT8, NF4 and FP4** with either a fixed rank or full-span repair.

## Installation

Run the commands from the repository root. Choose one installation method.

### Conda on Linux with NVIDIA GPUs

The included environment targets Linux x86-64 with PyTorch 2.8.0 and CUDA 12.8. It installs ReQOR in editable mode with the test dependencies.

```bash
conda env create -f environment.yml
conda activate reqor
python -m pip check
```

### pip

Use Python 3.10 or newer and a PyTorch build appropriate for your hardware.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install your preferred PyTorch build first if needed.
python -m pip install -e .
```

### Check the installation

```bash
bash examples/smoke.sh cpu
# Or, on a compatible GPU
bash examples/smoke.sh cuda:0
```

The smoke test builds a tiny random model locally, compiles an adapter, reloads it and runs generation. The generated words have no semantic significance. The installed commands `reqor-repair` and `reqor-inference` also work outside the repository.

## Quick start

Provide a floating-point Hugging Face checkpoint directory or model ID. To mitigate a potential QCB, use the **same checkpoint you intend to quantize**. The public model below is an example for exercising the API.

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct
python repair.py --model "$MODEL" --quant nf4 --rank 32 \
    --output-dir outputs/nf4-r32

python inference.py --model "$MODEL" --adapter outputs/nf4-r32 \
    --prompt "Explain how rainbows form." --max-new-tokens 80
```

The default run uses 50 bundled demonstration prompts and up to 16 generated tokens per prompt. For a quick custom-data run with the four records in this repository, try the following.

```bash
python repair.py --model "$MODEL" --quant int8 --rank full \
    --calibration-data examples/calibration.jsonl --num-samples 4 \
    --max-new-tokens 8 --batch-size 2 --output-dir outputs/int8-full
```

Use a new or empty output directory for each run. The compiler writes two files.

- `adapter_model.safetensors` contains the factors B, K and beta for each repaired projection.
- `adapter_config.json` records quantization, dtypes, calibration settings, prompt digest, dependency versions, per-module state counts, numerical ranks, selected ranks and weight fingerprints.

Keep the original checkpoint available. Inference rebuilds the quantized backbone from that checkpoint and attaches the adapter. It does not load a second floating-point model. Projection checksums detect mismatches in the quantized payload. Rebuild the adapter if a change of checkpoint, backend or precision changes those weights. The file format is specific to ReQOR.

## Python API

```python
from reqor import ReQOR
from reqor.calibration import generation_config

checkpoint = "Qwen/Qwen2.5-1.5B-Instruct"
runner = ReQOR(model_name_or_path=checkpoint, quantization="nf4", rank=32)
model = runner.repair(num_samples=50, max_new_tokens=16, batch_size=4)
runner.save_pretrained("outputs/python-r32")

# The returned model is ready for inference.
tok = runner.tokenizer
text = tok.apply_chat_template(
    [{"role": "user", "content": "Why do leaves change color?"}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tok(text, add_special_tokens=False, return_tensors="pt").to(model.device)

ids = model.generate(
    **inputs, generation_config=generation_config(model, tok, 64), use_model_defaults=False
)
print(tok.decode(ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

In a fresh process, load the same adapter without calibration.

```python
from reqor import ReQOR
from reqor.modeling import load_tokenizer

checkpoint = "Qwen/Qwen2.5-1.5B-Instruct"
model = ReQOR.from_pretrained(checkpoint, "outputs/python-r32")
tokenizer = load_tokenizer(checkpoint)
```

Calling `model.generate()` directly lets you choose your own decoding policy. The example explicitly selects the same greedy settings as the CLI.

Save through `runner.save_pretrained(...)`. The Hugging Face model's own save method does not implement this adapter format.

## Data and options

Pass `--calibration-data FILE` or `runner.repair(calibration_data=FILE, num_samples=...)`. Use UTF-8 text with one prompt per line, or one JSON record per line.

```jsonl
{"instruction": "Summarize the observation.", "context": "Rain fell overnight."}
{"prompt": "How do clouds form?"}
```

JSON strings and objects with `instruction`, `prompt`, `query`, `text` or `goal` are accepted. An optional `context` or `input` is appended. The reader takes exactly N nonempty records in file order after the offset. Prepare a disjoint calibration split before evaluating. No prompts or completions are saved in the adapter.

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | required | Floating-point checkpoint, locally stored or on the Hub |
| `--quant` | required | `int8`, `nf4` or `fp4` via bitsandbytes |
| `--rank` | `32` | Positive integer or `full`. Each module is capped at its own numerical rank. |
| `--calibration-data` | 50 example prompts | Custom JSONL or TXT file |
| `--num-samples`, `--offset` | 50, 0 | Number of records and starting offset |
| `--max-new-tokens`, `--max-input-tokens` | 16, 2048 | Prediction steps per prompt and input truncation limit |
| `--batch-size`, `--seed` | 4, 42 | Generation batch size and PyTorch seed |
| `--tokenizer` | same as model | Override when a local checkpoint omits tokenizer files |
| `--prompt-format` | `auto` | Apply chat template if present. Use `raw` for preformatted input or `chat` to require a template. |
| `--device` | `auto` | One CUDA device when available, otherwise CPU |
| `--reference-dtype` | `fp32` | Floating-point reference precision |
| `--compute-dtype` | `auto` | Backbone dtype and 4-bit compute dtype. FP16 on CUDA and FP32 on CPU. |
| `--save-dtype` | `fp16` | Adapter storage and computation, also accepts `bf16` and `fp32` |
| `--output-dir` | `outputs/<quant>-r<rank>` | Adapter directory |

## Algorithm and scope

- **Models.** The loader targets Hugging Face `qwen2` (including Qwen2.5), `llama` and `gemma2` causal LMs with separate Q/K/V/O and gate/up/down projections. Use a standard floating-point checkpoint. Prequantized inputs, custom remote model code, sharding and CPU offload are outside this implementation.
- **Collection.** Greedy generation runs on the quantized model. Calibration and the inference CLI set `use_model_defaults=False` to keep sampling and repetition penalties from the checkpoint out of the decoding policy. The tokenizer and model still supply special-token IDs. Forward hooks evaluate the corresponding reference projection on exactly the same local input. Each prompt contributes its final prefill position and subsequent decode positions through the step that predicts EOS. Padding after EOS is excluded. Up to N × T rows per projection are retained in FP16 on the host.
- **Subspace.** For the uncentered discrepancy matrix C, the code diagonalizes the smaller of the two Gram matrices in FP32 and recovers the leading right singular directions. The cutoff is `max(1e-10, 1e-6 * lambda_max)` on Gram eigenvalues. QR orthonormalizes the selected columns. Zero-rank modules are left unchanged.
- **Restoration.** For basis B, the adapter computes `K = (W_F - W_Q).T @ B` and `beta = (b_F - b_Q) @ B` using the loaded bitsandbytes weights. The output is `Q(x) + (x @ K + beta) @ B.T`. The quantized branch stays intact. Finite precision and activation-dependent INT8 computation can introduce differences from the ideal linear operator.
- **Memory.** Construction holds both models and the growing adapter on one device. Reduce batch size to lower generation memory. Reduce rank to shrink the adapter. Full-span memory increases with N and T. Switching reference dtype changes the reference operator.
## Comparing results with the paper

The main paper experiments use 50 held-out Databricks Dolly prompts and up to 16 generated tokens per prompt. The 50 prompts in [the bundled example set](reqor/prompts.jsonl) are original demonstration data. To compare against a paper setting, supply the corresponding floating-point checkpoint, tokenizer and calibration file. Keep evaluation prompts disjoint from calibration prompts and check for duplicate text across splits.

For each comparison, match the quantizer, compute precision, prompt template, stopping rules and decoding parameters. Check the undefended baseline on the same evaluation set before interpreting a change in attack success rate. Record both attack success and benign utility. The adapter metadata records the calibration settings, prompt digest and per-module ranks.

This repository does not distribute the original attack checkpoints, benchmark harness or evaluation judges. The tests below check implementation behavior.

## Tests

```bash
python -m pip install -e '.[test]'
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
# Optional GPU check
REQOR_TEST_DEVICE=cuda:0 HF_HUB_OFFLINE=1 python -m pytest -q
```

Tests cover direct-SVD agreement, factorized correction with and without bias, prompt parsing, EOS masking, output protection, and save/reload equivalence on tiny random Qwen2, Llama and Gemma 2 checkpoints. They check implementation behavior and do not measure attack success. The CPU smoke environment used Python 3.12, PyTorch 2.8.0+cpu, Transformers 4.57.1, bitsandbytes 0.48.2 and Accelerate 1.11.0.

## Citation

If you use ReQOR, please cite our [paper](https://arxiv.org/abs/2611.32755).

```bibtex
@article{seo2026reqor,
  title={{ReQOR}: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models},
  author={Seo, Wonjune and Park, Minkyung and Park, Saerom},
  journal={arXiv preprint arXiv:2611.32755},
  year={2026}
}
```
