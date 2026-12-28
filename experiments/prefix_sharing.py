"""
Shared-Prefix Ratio Sweep Experiment (RQ1 & RQ2).

Evaluates the impact of shared prompt prefix ratios (alpha in [0.0, 0.25, 0.50, 0.75, 0.90, 1.00])
on Time To First Token (TTFT) reduction, prefix KV cache hit rate, and throughput using
the PrefixKVCache manager and PyTorchBackend.
"""

import time
from typing import Any, Dict, List, Optional
import torch

from benchmarks.harness import ExperimentConfig, ExperimentHarness, ExperimentResult
from benchmarks.workloads import WorkloadGenerator, WorkloadSuite
from microgen.backends.pytorch import PyTorchBackend
from microgen.caching.prefix_cache import PrefixKVCache
from microgen.devices.cpu import CPUDevice
from microgen.devices.cuda import CUDADevice
from microgen.runtime.kv_cache import KVCacheState
from experiments.request_runner import run_greedy_request


def create_uncached_prefix_execution_fn(
    model_name: str,
    workload: WorkloadSuite,
    device_str: str = "cpu",
) -> Any:
    """Execution function measuring uncached baseline (full prefill for every request)."""
    device_obj = CUDADevice(0) if ("cuda" in device_str and torch.cuda.is_available()) else CPUDevice()
    backend = PyTorchBackend(device=device_obj)
    backend.load_model(model_name)

    def execution_fn() -> Dict[str, Any]:
        total_ttft_ms = 0.0
        total_tpot_ms = 0.0
        total_generated_tokens = 0
        t0_start = time.perf_counter()

        for req in workload.requests:
            timing = run_greedy_request(backend, device_obj, req.prompt_ids, req.max_new_tokens, KVCacheState())
            total_ttft_ms += timing.ttft_ms
            total_tpot_ms += timing.mean_tpot_ms
            total_generated_tokens += req.max_new_tokens

        t1_end = time.perf_counter()
        num_reqs = len(workload.requests)
        tot_latency_ms = (t1_end - t0_start) * 1000.0

        return {
            "ttft_ms": total_ttft_ms / num_reqs,
            "tpot_ms": total_tpot_ms / num_reqs if num_reqs > 0 else 0.0,
            "generated_tokens": total_generated_tokens,
            "total_latency_ms": tot_latency_ms,
            "cache_hit_rate": 0.0,
        }

    return execution_fn


def create_cached_prefix_execution_fn(
    model_name: str,
    workload: WorkloadSuite,
    prefix_ratio: float,
    device_str: str = "cpu",
) -> Any:
    """Execution function measuring prefix KV cache reuse across shared-prefix requests."""
    device_obj = CUDADevice(0) if ("cuda" in device_str and torch.cuda.is_available()) else CPUDevice()
    backend = PyTorchBackend(device=device_obj)
    backend.load_model(model_name)

    def execution_fn() -> Dict[str, Any]:
        prefix_cache = PrefixKVCache(max_capacity=50)
        total_ttft_ms = 0.0
        total_tpot_ms = 0.0
        total_generated_tokens = 0
        cache_hits = 0
        t0_start = time.perf_counter()

        for req in workload.requests:
            timing = run_greedy_request(
                backend,
                device_obj,
                req.prompt_ids,
                req.max_new_tokens,
                KVCacheState(),
                prefix_cache=prefix_cache,
                cache_prefix_len=int(req.prompt_len * prefix_ratio),
            )
            cache_hits += int(timing.prefix_hit)
            total_ttft_ms += timing.ttft_ms
            total_tpot_ms += timing.mean_tpot_ms
            total_generated_tokens += req.max_new_tokens

        t1_end = time.perf_counter()
        num_reqs = len(workload.requests)
        tot_latency_ms = (t1_end - t0_start) * 1000.0
        hit_rate = cache_hits / num_reqs if num_reqs > 0 else 0.0

        return {
            "ttft_ms": total_ttft_ms / num_reqs,
            "tpot_ms": total_tpot_ms / num_reqs if num_reqs > 0 else 0.0,
            "generated_tokens": total_generated_tokens,
            "total_latency_ms": tot_latency_ms,
            "cache_hit_rate": hit_rate,
        }

    return execution_fn


def run_prefix_sharing_sweep(
    model_name: str = "sshleifer/tiny-gpt2",
    prefix_ratios: Optional[List[float]] = None,
    total_prompt_len: int = 256,
    num_requests: int = 5,
    n_trials: int = 30,
    warmup_trials: int = 5,
    device: Optional[str] = None,
    output_dir: str = "results/raw",
    jsonl_filename: str = "experiments.jsonl",
) -> List[ExperimentResult]:
    """Executes shared-prefix ratio sweep comparing uncached vs prefix-cached runs."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if prefix_ratios is None:
        prefix_ratios = [0.0, 0.25, 0.50, 0.75, 0.90, 1.00]

    generator = WorkloadGenerator(tokenizer_name_or_path=model_name)
    results: List[ExperimentResult] = []

    for ratio in prefix_ratios:
        ratio_pct = int(ratio * 100)
        workload = generator.generate_shared_prefix_workload(
            num_requests=num_requests,
            total_prompt_len=total_prompt_len,
            prefix_ratio=ratio,
            seed=42,
            max_new_tokens=16,
        )

        # 1. Uncached baseline
        config_uncached = ExperimentConfig(
            model_name=model_name,
            optimization_name=f"prefix_uncached_r{ratio_pct}",
            baseline_type="microgen_unoptimized",
            n_trials=n_trials,
            warmup_trials=warmup_trials,
            device=device,
            output_dir=output_dir,
            jsonl_filename=jsonl_filename,
        )
        harness_uncached = ExperimentHarness(config_uncached)
        fn_uncached = create_uncached_prefix_execution_fn(model_name, workload, device_str=device)
        res_uncached = harness_uncached.run_experiment(
            workload_name=f"shared_prefix_{ratio_pct}pct",
            num_requests=len(workload.requests),
            execution_fn=fn_uncached,
        )
        results.append(res_uncached)

        # 2. Prefix-cached optimization
        config_cached = ExperimentConfig(
            model_name=model_name,
            optimization_name=f"prefix_cached_r{ratio_pct}",
            baseline_type="microgen_optimized",
            n_trials=n_trials,
            warmup_trials=warmup_trials,
            device=device,
            output_dir=output_dir,
            jsonl_filename=jsonl_filename,
        )
        harness_cached = ExperimentHarness(config_cached)
        fn_cached = create_cached_prefix_execution_fn(model_name, workload, prefix_ratio=ratio, device_str=device)
        res_cached = harness_cached.run_experiment(
            workload_name=f"shared_prefix_{ratio_pct}pct",
            num_requests=len(workload.requests),
            execution_fn=fn_cached,
        )
        results.append(res_cached)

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

    print(f"Executing Shared-Prefix Ratio Sweep (N={trials} trials, device={target_device})...")
    results = run_prefix_sharing_sweep(n_trials=trials, warmup_trials=warmups, device=target_device)
    print(f"Sweep complete! Total experiments recorded: {len(results)}")
