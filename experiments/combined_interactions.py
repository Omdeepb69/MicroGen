"""
Combinatorial Optimization Interaction Matrix Experiment (RQ3).

Evaluates individual vs combined inference optimizations (+Paged KV, +Prefix Caching,
+INT8 Quantization, +Paged+Prefix+INT8) across an 8-combination permutation matrix
to measure non-linear performance interactions, latency overhead, and throughput synergies.
"""

import time
from typing import Any, Dict, List, Optional
import torch

from benchmarks.harness import ExperimentConfig, ExperimentHarness, ExperimentResult
from benchmarks.workloads import WorkloadGenerator, WorkloadSuite
from microgen.backends.pytorch import PyTorchBackend
from microgen.backends.quantized import QuantizedPyTorchBackend
from microgen.caching.prefix_cache import PrefixKVCache
from microgen.devices.cpu import CPUDevice
from microgen.devices.cuda import CUDADevice
from microgen.runtime.kv_cache import KVCacheState
from microgen.runtime.paged_kv import PagedKVCache, PagedKVPool
from experiments.request_runner import run_greedy_request, shared_prefix_length


def evaluate_interaction_configuration(
    model_name: str,
    workload: WorkloadSuite,
    use_int8: bool = False,
    use_paged: bool = False,
    use_prefix: bool = False,
    device_str: str = "cpu",
) -> Dict[str, Any]:
    """Evaluates a specific combination of optimizations from the 8-state interaction matrix."""
    device_obj = CUDADevice(0) if ("cuda" in device_str and torch.cuda.is_available()) else CPUDevice()

    if use_int8:
        backend = QuantizedPyTorchBackend(device=device_obj, quant_type="int8")
    else:
        backend = PyTorchBackend(device=device_obj)

    backend.load_model(model_name)

    prefix_cache = PrefixKVCache(max_capacity=100) if use_prefix else None
    cache_prefix_len = shared_prefix_length([req.prompt_ids for req in workload.requests]) if use_prefix else 0
    block_size = 16
    max_tokens = max(req.prompt_len + req.max_new_tokens for req in workload.requests)
    paged_pool = PagedKVPool(num_blocks=max_tokens // block_size + 1, block_size=block_size) if use_paged else None

    total_ttft_ms = 0.0
    total_tpot_ms = 0.0
    total_generated_tokens = 0
    prefix_hits = 0
    t0_start = time.perf_counter()

    for req in workload.requests:
        cache = PagedKVCache(paged_pool, req.request_id) if paged_pool is not None else KVCacheState()
        try:
            timing = run_greedy_request(
                backend,
                device_obj,
                req.prompt_ids,
                req.max_new_tokens,
                cache,
                prefix_cache=prefix_cache,
                cache_prefix_len=cache_prefix_len,
            )
        finally:
            if isinstance(cache, PagedKVCache):
                cache.release()
        total_ttft_ms += timing.ttft_ms
        total_tpot_ms += timing.mean_tpot_ms
        total_generated_tokens += req.max_new_tokens
        prefix_hits += int(timing.prefix_hit)

    t1_end = time.perf_counter()
    num_reqs = len(workload.requests)
    tot_latency_ms = (t1_end - t0_start) * 1000.0

    return {
        "ttft_ms": total_ttft_ms / max(1, num_reqs),
        "prefix_hit_rate": prefix_hits / max(1, num_reqs),
        "tpot_ms": total_tpot_ms / max(1, num_reqs),
        "generated_tokens": total_generated_tokens,
        "total_latency_ms": tot_latency_ms,
        "use_int8": use_int8,
        "use_paged": use_paged,
        "use_prefix": use_prefix,
    }


def run_combined_interactions_matrix(
    model_name: str = "sshleifer/tiny-gpt2",
    num_requests: int = 4,
    n_trials: int = 30,
    warmup_trials: int = 5,
    device: Optional[str] = None,
    output_dir: str = "results/raw",
    jsonl_filename: str = "experiments.jsonl",
) -> List[ExperimentResult]:
    """Executes the full 8-configuration combinatorial optimization interaction matrix."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    generator = WorkloadGenerator(tokenizer_name_or_path=model_name)
    workload = generator.generate_shared_prefix_workload(
        num_requests=num_requests,
        total_prompt_len=128,
        prefix_ratio=0.5,
        max_new_tokens=16,
        seed=42,
    )

    # 8 Combinatorial Permutations: (use_int8, use_paged, use_prefix)
    permutations = [
        ("baseline_fp32", False, False, False, "microgen_unoptimized"),
        ("opt_int8", True, False, False, "microgen_optimized"),
        ("opt_paged", False, True, False, "microgen_optimized"),
        ("opt_prefix", False, False, True, "microgen_optimized"),
        ("opt_int8_paged", True, True, False, "microgen_optimized"),
        ("opt_int8_prefix", True, False, True, "microgen_optimized"),
        ("opt_paged_prefix", False, True, True, "microgen_optimized"),
        ("opt_all_combined", True, True, True, "microgen_optimized"),
    ]

    results: List[ExperimentResult] = []

    for name, use_int8, use_paged, use_prefix, baseline_type in permutations:
        config = ExperimentConfig(
            model_name=model_name,
            optimization_name=name,
            baseline_type=baseline_type,
            n_trials=n_trials,
            warmup_trials=warmup_trials,
            device=device,
            output_dir=output_dir,
            jsonl_filename=jsonl_filename,
        )
        harness = ExperimentHarness(config)
        fn = lambda i8=use_int8, pg=use_paged, px=use_prefix: evaluate_interaction_configuration(
            model_name=model_name,
            workload=workload,
            use_int8=i8,
            use_paged=pg,
            use_prefix=px,
            device_str=device,
        )
        res = harness.run_experiment(name, len(workload.requests), fn)
        results.append(res)

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    trials = args.n_trials if args.n_trials is not None else (3 if args.quick else 30)
    warmups = 1 if args.quick else 5
    target_device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Executing Combinatorial Optimization Interaction Matrix Experiment (N={trials} trials, device={target_device})...")
    results = run_combined_interactions_matrix(n_trials=trials, warmup_trials=warmups, device=target_device)
    print(f"Interaction matrix complete! Total experiments recorded: {len(results)}")
