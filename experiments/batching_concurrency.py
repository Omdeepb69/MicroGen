"""
Static vs Continuous Batching Concurrency Sweep Experiment (RQ3).

Evaluates static batching vs continuous batching scheduler across batch size range
B in [1, 2, 4, 8, 16, 32, 64] under heterogeneous request workloads.
"""

import time
from typing import Any, Dict, List, Optional
import torch

from benchmarks.harness import ExperimentConfig, ExperimentHarness, ExperimentResult
from benchmarks.workloads import WorkloadGenerator, WorkloadSuite
from microgen.backends.pytorch import PyTorchBackend
from microgen.devices.cpu import CPUDevice
from microgen.devices.cuda import CUDADevice
from microgen.runtime.batched_cache import batched_forward
from microgen.runtime.kv_cache import KVCacheManager, KVCacheState
from microgen.scheduler.queue import Request
from microgen.scheduler.scheduler import ContinuousBatchingScheduler


def create_static_batching_execution_fn(
    model_name: str,
    workload: WorkloadSuite,
    batch_size: int = 4,
    device_str: str = "cpu",
) -> Any:
    """Execution function measuring static batching.

    Requests are taken in chunks of `batch_size`. Each chunk is prefilled in one batched
    forward pass and then decoded in lockstep until its longest request finishes. Rows
    that finish early keep occupying their slot; that waste is what continuous batching
    removes. All requests arrive at t0, so TTFT includes waiting for earlier chunks,
    matching how the continuous scheduler's TTFT is measured.
    """
    device_obj = CUDADevice(0) if ("cuda" in device_str and torch.cuda.is_available()) else CPUDevice()
    backend = PyTorchBackend(device=device_obj)
    backend.load_model(model_name)

    def execution_fn() -> Dict[str, Any]:
        ttfts: List[float] = []
        tpots: List[float] = []
        total_generated_tokens = 0
        device_obj.synchronize()
        t0_start = time.perf_counter()

        requests = workload.requests
        for i in range(0, len(requests), batch_size):
            chunk = requests[i : i + batch_size]
            caches = [KVCacheState() for _ in chunk]
            logits = batched_forward(backend, caches, [req.prompt_ids for req in chunk])
            tokens = torch.argmax(logits, dim=-1).tolist()
            device_obj.synchronize()
            t_first = time.perf_counter()

            produced = [1] * len(chunk)
            finish = [t_first if req.max_new_tokens == 1 else None for req in chunk]
            for _ in range(max(req.max_new_tokens for req in chunk) - 1):
                logits = batched_forward(backend, caches, [[t] for t in tokens])
                tokens = torch.argmax(logits, dim=-1).tolist()
                device_obj.synchronize()
                now = time.perf_counter()
                for row, req in enumerate(chunk):
                    if produced[row] < req.max_new_tokens:
                        produced[row] += 1
                        if produced[row] == req.max_new_tokens:
                            finish[row] = now

            for row, req in enumerate(chunk):
                ttfts.append((t_first - t0_start) * 1000.0)
                done = finish[row] if finish[row] is not None else t_first
                tpots.append((done - t_first) * 1000.0 / max(1, req.max_new_tokens - 1))
                total_generated_tokens += req.max_new_tokens

        tot_latency_ms = (time.perf_counter() - t0_start) * 1000.0
        return {
            "ttft_ms": sum(ttfts) / len(ttfts),
            "tpot_ms": sum(tpots) / len(tpots),
            "generated_tokens": total_generated_tokens,
            "total_latency_ms": tot_latency_ms,
        }

    return execution_fn


def create_continuous_batching_execution_fn(
    model_name: str,
    workload: WorkloadSuite,
    max_batch_size: int = 4,
    device_str: str = "cpu",
) -> Any:
    """Execution function evaluating ContinuousBatchingScheduler under batch capacity B."""
    device_obj = CUDADevice(0) if ("cuda" in device_str and torch.cuda.is_available()) else CPUDevice()
    backend = PyTorchBackend(device=device_obj)
    backend.load_model(model_name)

    def execution_fn() -> Dict[str, Any]:
        kv_manager = KVCacheManager()
        scheduler = ContinuousBatchingScheduler(
            backend=backend,
            kv_cache_manager=kv_manager,
            max_batch_size=max_batch_size,
        )

        device_obj.synchronize()
        t0_start = time.perf_counter()
        for idx, req in enumerate(workload.requests):
            sched_req = Request(
                request_id=f"req-{idx}",
                prompt=req.prompt_text,
                prompt_ids=req.prompt_ids,
                max_new_tokens=req.max_new_tokens,
                temperature=0.0,
                arrival_time=t0_start,
            )
            scheduler.add_request(sched_req)

        completed_requests = scheduler.run_until_complete()
        device_obj.synchronize()
        t1_end = time.perf_counter()

        tot_latency_ms = (t1_end - t0_start) * 1000.0
        total_gen_tokens = sum(len(r.generated_token_ids) for r in completed_requests)
        
        # Extract scheduler profiling breakdown
        profile_breakdown = scheduler.get_profile_breakdown()

        # Calculate mean TTFT and TPOT across requests
        ttfts = [
            r.ttft_ms
            for r in completed_requests
            if r.first_token_time is not None or r.start_time is not None
        ]
        tpots = [
            r.tpot_ms
            for r in completed_requests
            if r.finish_time is not None
        ]

        mean_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
        mean_tpot = sum(tpots) / len(tpots) if tpots else 0.0

        return {
            "ttft_ms": mean_ttft,
            "tpot_ms": mean_tpot,
            "generated_tokens": total_gen_tokens,
            "total_latency_ms": tot_latency_ms,
            "scheduler_queue_pop_ms": profile_breakdown["queue_pop_ms"],
            "scheduler_kv_manage_ms": profile_breakdown["kv_manage_ms"],
            "scheduler_backend_cuda_ms": profile_breakdown["backend_cuda_ms"],
            "scheduler_python_loop_ms": profile_breakdown["python_loop_ms"],
            "scheduler_overhead_ratio": profile_breakdown["scheduler_overhead_ratio"],
        }

    return execution_fn


def run_batching_concurrency_sweep(
    model_name: str = "sshleifer/tiny-gpt2",
    batch_sizes: Optional[List[int]] = None,
    num_requests: int = 8,
    n_trials: int = 30,
    warmup_trials: int = 5,
    device: Optional[str] = None,
    output_dir: str = "results/raw",
    jsonl_filename: str = "experiments.jsonl",
) -> List[ExperimentResult]:
    """Executes static vs continuous batching concurrency sweep across batch sizes B."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16]

    generator = WorkloadGenerator(tokenizer_name_or_path=model_name)
    workload = generator.generate_suite("concurrency_eval", num_requests=num_requests, target_len_range=(32, 256), max_new_tokens=16, seed=42)

    results: List[ExperimentResult] = []

    for b in batch_sizes:
        # 1. Static Batching Baseline
        config_static = ExperimentConfig(
            model_name=model_name,
            optimization_name=f"static_batching_b{b}",
            baseline_type="microgen_unoptimized",
            n_trials=n_trials,
            warmup_trials=warmup_trials,
            device=device,
            output_dir=output_dir,
            jsonl_filename=jsonl_filename,
        )
        harness_static = ExperimentHarness(config_static)
        fn_static = create_static_batching_execution_fn(model_name, workload, batch_size=b, device_str=device)
        res_static = harness_static.run_experiment(f"batching_static_b{b}", len(workload.requests), fn_static)
        results.append(res_static)

        # 2. Continuous Batching Scheduler
        config_cb = ExperimentConfig(
            model_name=model_name,
            optimization_name=f"continuous_batching_b{b}",
            baseline_type="microgen_optimized",
            n_trials=n_trials,
            warmup_trials=warmup_trials,
            device=device,
            output_dir=output_dir,
            jsonl_filename=jsonl_filename,
        )
        harness_cb = ExperimentHarness(config_cb)
        fn_cb = create_continuous_batching_execution_fn(model_name, workload, max_batch_size=b, device_str=device)
        res_cb = harness_cb.run_experiment(f"batching_continuous_b{b}", len(workload.requests), fn_cb)
        results.append(res_cb)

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

    print(f"Executing Static vs Continuous Batching Concurrency Sweep (N={trials} trials, device={target_device})...")
    results = run_batching_concurrency_sweep(n_trials=trials, warmup_trials=warmups, device=target_device)
    print(f"Batching concurrency sweep complete! Total experiments recorded: {len(results)}")
