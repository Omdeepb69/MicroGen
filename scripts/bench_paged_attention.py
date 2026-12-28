"""Decode-step latency: gathered paged KV vs. in-place paged-attention kernels.

For every (batch size, context length) the script prefills `batch` sequences of
`context` random tokens into a shared `PagedKVPool`, then times `--steps` batched
decode steps for each attention mode:

- gather: no kernel; each layer gathers every row's blocks and pads the batch
  (`BatchedCacheView`), then runs the model's SDPA.
- torch:  `torch_paged_decode_attention` (one batched gather + matmul per layer).
- triton: the Triton kernel, reading blocks in place (CUDA only).

All modes run the same model and caches, so differences are attention + KV access.
Results are printed and written as JSON, with the commit of the code that ran.

    python scripts/bench_paged_attention.py --model gpt2 --device cuda --dtype float16 \
        --batch-sizes 1 8 32 --context-lengths 128 512 1000 --output paged_attention.json
"""

import argparse
import json
import statistics
import time
from typing import Dict, List

import torch

from _provenance import code_provenance, use_repo_checkout

use_repo_checkout()

from microgen.backends.pytorch import PyTorchBackend  # noqa: E402
from microgen.devices import get_device  # noqa: E402
from microgen.runtime.batched_cache import batched_forward  # noqa: E402
from microgen.runtime.paged_attention import available_paged_attention_kernels  # noqa: E402
from microgen.runtime.paged_kv import PagedKVCache, PagedKVPool  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _load(model: str, device: str, dtype: torch.dtype) -> PyTorchBackend:
    from transformers import AutoModelForCausalLM

    backend = PyTorchBackend(device=get_device(device))
    backend.load_model(model, model_instance=AutoModelForCausalLM.from_pretrained(model, dtype=dtype))
    return backend


def _time_mode(
    backend: PyTorchBackend, mode: str, batch: int, context: int, steps: int, warmup: int, block_size: int, vocab: int
) -> List[float]:
    if mode == "gather":
        backend.disable_paged_attention()
    else:
        backend.enable_paged_attention(mode)

    total = context + warmup + steps + 1
    pool = PagedKVPool(num_blocks=batch * (-(-total // block_size)), block_size=block_size)
    gen = torch.Generator().manual_seed(0)
    caches = []
    next_tokens = []
    for row in range(batch):
        cache = PagedKVCache(pool, f"s{row}")
        cache.reserve(total)
        prompt = torch.randint(0, vocab, (context,), generator=gen).tolist()
        logits = batched_forward(backend, [cache], [prompt])  # prefill one row at a time to bound memory
        caches.append(cache)
        next_tokens.append(int(logits.argmax(-1)))

    timings: List[float] = []
    for step in range(warmup + steps):
        backend.device.synchronize()
        start = time.perf_counter()
        logits = batched_forward(backend, caches, [[t] for t in next_tokens])
        next_tokens = logits.argmax(-1).tolist()  # host read-back also synchronizes
        backend.device.synchronize()
        if step >= warmup:
            timings.append((time.perf_counter() - start) * 1000.0)
    for cache in caches:
        cache.release()
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16" if torch.cuda.is_available() else "float32", choices=DTYPES)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[128, 512, 1000])
    parser.add_argument("--modes", nargs="+", default=["gather", "torch", "triton"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    backend = _load(args.model, args.device, DTYPES[args.dtype])
    limit = backend.max_sequence_length
    vocab = backend.model.config.vocab_size
    modes = [m for m in args.modes if m == "gather" or m in available_paged_attention_kernels()]
    if args.device != "cuda" and "triton" in modes:
        modes.remove("triton")  # the compiled kernel needs a GPU
    skipped = sorted(set(args.modes) - set(modes))
    if skipped:
        print(f"Skipping unavailable modes: {skipped}")

    results: List[Dict[str, object]] = []
    for batch in args.batch_sizes:
        for context in args.context_lengths:
            if limit is not None and context + args.warmup + args.steps + 1 > limit:
                print(f"Skipping context {context}: exceeds the model's {limit} positions")
                continue
            for mode in modes:
                timings = _time_mode(
                    backend, mode, batch, context, args.steps, args.warmup, args.block_size, vocab
                )
                row = {
                    "mode": mode, "batch": batch, "context": context,
                    "median_ms": statistics.median(timings),
                    "p90_ms": sorted(timings)[int(0.9 * (len(timings) - 1))],
                    "mean_ms": statistics.fmean(timings),
                    "steps": len(timings),
                }
                results.append(row)
                print(f"batch={batch:>3} context={context:>5} {mode:>6}: median {row['median_ms']:.3f} ms/step")

    report = {
        "model": args.model, "device": args.device, "dtype": args.dtype, "block_size": args.block_size,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "code": code_provenance(), "results": results,
    }
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
