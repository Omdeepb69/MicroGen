"""Kaggle automated research benchmark runner and HTML performance report generator.

Enforces strict empirical measurement methodology:
- Isolated memory teardown & CUDA cache clearing (gc.collect + torch.cuda.empty_cache)
- CUDA-synchronized timing (torch.cuda.synchronize)
- Warmup iterations to eliminate CUDA context / JIT / cold-start overhead
- Multi-trial statistical aggregation (Median & p95 for TTFT, ITL, Decode TPS)
- Distinction between Peak Allocated VRAM and Peak Reserved VRAM
- Explicit Tensor Parallelism topology classification
- Concurrency sweep (Batch Sizes 1 to 16) for Paged KV Cache evaluation
- Transparent Speculative Decoding draft acceptance rate metrics
"""

import os
import sys
import time
import gc
import json
import numpy as np
import argparse
import torch

os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    hf_token = user_secrets.get_secret("HF_TOKEN_READ")
    os.environ["HF_TOKEN"] = hf_token
except Exception:
        pass
from typing import Dict, Any, List, Tuple, Optional

from _provenance import code_provenance, use_repo_checkout

use_repo_checkout()

from microgen.devices import get_device, Device
from microgen.backends import PyTorchBackend, QuantizedPyTorchBackend, TensorParallelPyTorchBackend
from microgen.runtime import KVCacheState, PagedKVCache, PagedKVPool, batched_forward
from microgen.caching import restore_prefix, snapshot_prefix
from microgen.scheduler.speculative import SpeculativeEngine


def cleanup_memory() -> None:
    """Force garbage collection and reset PyTorch CUDA memory allocator peak stats."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def sync_device(device: Device) -> None:
    """Synchronize host execution with CUDA device kernels."""
    device.synchronize()


def get_vram_metrics(device_index: int = 0) -> Tuple[float, float]:
    """Return (peak_allocated_mb, peak_reserved_mb) for the given CUDA device index."""
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.max_memory_allocated(device_index) / (1024.0 * 1024.0)
        res_mb = torch.cuda.max_memory_reserved(device_index) / (1024.0 * 1024.0)
        return round(alloc_mb, 2), round(res_mb, 2)
    return 0.0, 0.0


def _fmt_ms(value: Optional[float]) -> str:
    """Format a latency in ms, or 'n/a' when it was not measured."""
    return "n/a" if value is None else f"{value:.2f} ms"


def generate_html_report(results: Dict[str, Any], output_path: str = "microgen_benchmark_report.html") -> None:
    """Generate a clean, high-density, production-grade research HTML benchmark report."""
    metadata = results.get("benchmark_metadata", {})
    models_data = results.get("models", {})
    concurrency_data = results.get("concurrency_sweep", {})

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MicroGen Empirical Research Benchmark Report</title>
    <style>
        :root {{
            --bg-color: #09090b;
            --surface-bg: #18181b;
            --surface-border: #27272a;
            --text-primary: #f4f4f5;
            --text-muted: #a1a1aa;
            --accent: #38bdf8;
            --accent-green: #34d399;
            --accent-purple: #c084fc;
            --accent-amber: #fbbf24;
            --accent-red: #f87171;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 40px 20px;
            line-height: 1.5;
        }}
        .container {{
            max-width: 1280px;
            margin: 0 auto;
        }}
        .header {{
            border-bottom: 1px solid var(--surface-border);
            padding-bottom: 24px;
            margin-bottom: 32px;
        }}
        .header h1 {{
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 8px 0;
            color: var(--text-primary);
        }}
        .header p {{
            margin: 0;
            color: var(--text-muted);
            font-size: 0.95rem;
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 32px;
        }}
        .meta-card {{
            background: var(--surface-bg);
            border: 1px solid var(--surface-border);
            border-radius: 8px;
            padding: 16px 20px;
        }}
        .meta-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 6px;
        }}
        .meta-value {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--accent);
        }}
        .section-title {{
            font-size: 1.3rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            margin: 36px 0 16px 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .model-header {{
            background: #121215;
            padding: 14px 20px;
            border-radius: 8px 8px 0 0;
            border: 1px solid var(--surface-border);
            border-bottom: none;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--accent-amber);
        }}
        .table-container {{
            background: var(--surface-bg);
            border-radius: 0 0 8px 8px;
            border: 1px solid var(--surface-border);
            overflow-x: auto;
            margin-bottom: 36px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            min-width: 900px;
        }}
        th, td {{
            padding: 14px 18px;
            border-bottom: 1px solid var(--surface-border);
            font-size: 0.88rem;
        }}
        th {{
            background: #121215;
            color: var(--text-muted);
            font-weight: 600;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        tr:last-child td {{ border-bottom: none; }}
        .mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-weight: 600;
        }}
        .tag {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-weight: 600;
        }}
        .tag-fp32 {{ background: rgba(56, 189, 248, 0.15); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.3); }}
        .tag-int8 {{ background: rgba(52, 211, 153, 0.15); color: var(--accent-green); border: 1px solid rgba(52, 211, 153, 0.3); }}
        .tag-tp {{ background: rgba(192, 132, 252, 0.15); color: var(--accent-purple); border: 1px solid rgba(192, 132, 252, 0.3); }}
        .speedup-badge {{
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 700;
            background: rgba(52, 211, 153, 0.2);
            color: #34d399;
        }}
        .speedup-badge-down {{
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 700;
            background: rgba(248, 113, 113, 0.2);
            color: #f87171;
        }}
        .bar-container {{
            width: 100%;
            background: #27272a;
            height: 6px;
            border-radius: 3px;
            margin-top: 6px;
            overflow: hidden;
        }}
        .bar-fill {{
            height: 100%;
            background: var(--accent);
            border-radius: 3px;
        }}
        .paper-section {{
            background: var(--surface-bg);
            border: 1px solid var(--surface-border);
            border-radius: 8px;
            padding: 24px;
            margin-top: 36px;
        }}
        .paper-section h3 {{
            margin-top: 0;
            font-size: 1.15rem;
            color: var(--accent);
        }}
        .paper-section p {{
            color: var(--text-muted);
            font-size: 0.9rem;
            line-height: 1.6;
        }}
        .footer {{
            margin-top: 48px;
            padding-top: 24px;
            border-top: 1px solid var(--surface-border);
            text-align: center;
            font-size: 0.8rem;
            color: var(--text-muted);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>MicroGen Empirical Inference Research Benchmark</h1>
            <p>Rigorous Multi-Model Hardware Evaluation & System Scaling Report</p>
        </div>

        <div class="meta-grid">
            <div class="meta-card">
                <div class="meta-label">Evaluated Models</div>
                <div class="meta-value">{len(models_data)} Models</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Hardware Target</div>
                <div class="meta-value">{metadata.get('device_name', 'CUDA')}</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Trial Protocol</div>
                <div class="meta-value">{metadata.get('n_trials', 5)} Trials (Warmup=1)</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Execution Time</div>
                <div class="meta-value">{metadata.get('timestamp', time.strftime('%Y-%m-%d %H:%M:%S'))}</div>
            </div>
        </div>
"""

    for model_name, model_results in models_data.items():
        html_content += f"""
        <div class="model-header">📦 Target Model: {model_name}</div>
        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Engine Feature / Backend</th>
                        <th>TTFT Median (p95)</th>
                        <th>ITL Median (p95)</th>
                        <th>Decode Throughput</th>
                        <th>Speedup vs Baseline</th>
                        <th>Peak Allocated VRAM</th>
                        <th>Peak Reserved VRAM</th>
                    </tr>
                </thead>
                <tbody>
"""
        backends = model_results.get("backends", {})
        max_tps = max([m.get("decode_tps_median", 1.0) for m in backends.values()] or [1.0])

        for backend_name, metrics in backends.items():
            tag_cls = "tag-fp32"
            if "int8" in backend_name.lower() or "quant" in backend_name.lower():
                tag_cls = "tag-int8"
            elif "tensor" in backend_name.lower() or "tp=" in backend_name.lower():
                tag_cls = "tag-tp"

            speedup = metrics.get("speedup_vs_baseline", 1.0)
            if speedup >= 1.0:
                speedup_str = f'<span class="speedup-badge">{speedup:.2f}x</span>'
            else:
                speedup_str = f'<span class="speedup-badge-down">{speedup:.2f}x</span>'

            pct = min(100, int((metrics.get("decode_tps_median", 0) / max_tps) * 100))

            html_content += f"""
                    <tr>
                        <td>
                            <span class="tag {tag_cls}">{backend_name}</span>
                            {"<br><small style='color:#a1a1aa;'>Acceptance Rate: " + str(metrics.get('acceptance_rate_pct')) + "%</small>" if "acceptance_rate_pct" in metrics else ""}
                        </td>
                        <td class="mono">{_fmt_ms(metrics.get('ttft_ms_median'))} ({_fmt_ms(metrics.get('ttft_ms_p95'))})</td>
                        <td class="mono">{_fmt_ms(metrics.get('itl_ms_median'))} ({_fmt_ms(metrics.get('itl_ms_p95'))})</td>
                        <td>
                            <span class="mono">{metrics.get('decode_tps_median', 0):.1f} tok/s</span>
                            <div class="bar-container"><div class="bar-fill" style="width: {pct}%;"></div></div>
                        </td>
                        <td>{speedup_str}</td>
                        <td class="mono">{metrics.get('peak_allocated_mb', 0):.2f} MB</td>
                        <td class="mono">{metrics.get('peak_reserved_mb', 0):.2f} MB</td>
                    </tr>
"""
        html_content += """
                </tbody>
            </table>
        </div>
"""

    if concurrency_data:
        html_content += """
        <div class="section-title">📊 Paged KV Cache vs Baseline Concurrency Sweep</div>
        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Batch Size (Concurrent Streams)</th>
                        <th>Standard Cache Peak Allocated</th>
                        <th>Paged KV Cache Peak Allocated</th>
                        <th>Standard Decode Throughput</th>
                        <th>Paged KV Decode Throughput</th>
                    </tr>
                </thead>
                <tbody>
"""
        for row in concurrency_data.get("rows", []):
            html_content += f"""
                    <tr>
                        <td class="mono">Batch Size {row.get('batch_size')}</td>
                        <td class="mono">{row.get('standard_allocated_mb', 0):.2f} MB</td>
                        <td class="mono">{row.get('paged_allocated_mb', 0):.2f} MB</td>
                        <td class="mono">{row.get('standard_tps', 0):.1f} tok/s</td>
                        <td class="mono">{row.get('paged_tps', 0):.1f} tok/s</td>
                    </tr>
"""
        html_content += """
                </tbody>
            </table>
        </div>
"""

    html_content += """
        <div class="paper-section">
            <h3>🔬 Empirical Measurement Methodology & Metric Definitions</h3>
            <p><strong>1. Isolated Execution & Memory Sanitization:</strong> Prior to measuring each backend/feature pass, explicit garbage collection (`gc.collect()`) and PyTorch CUDA cache clearing (`torch.cuda.empty_cache()` / `torch.cuda.reset_peak_memory_stats()`) are executed to eliminate memory pollution from previous test runs.</p>
            <p><strong>2. CUDA Host-Device Synchronization & Warmup:</strong> Timing measurements execute after 1 warmup pass to eliminate cold-start CUDA context and JIT kernel initialization. Explicit `torch.cuda.synchronize()` calls envelope every prefill and decode step to ensure host-recorded timestamps accurately reflect GPU kernel completion.</p>
            <p><strong>3. VRAM Metric Distinction:</strong> <code>Peak Allocated VRAM</code> reflects active PyTorch tensor memory, whereas <code>Peak Reserved VRAM</code> reflects total PyTorch CUDA allocator pool reservation.</p>
            <p><strong>4. Terminology:</strong> <code>TTFT</code> (Time-To-First-Token prefill latency), <code>ITL</code> (Inter-Token Latency per decode step), and <code>Decode Throughput</code> (Autoregressive generation tokens per second = 1000 / ITL).</p>
        </div>

        <div class="footer">
            MicroGen High-Performance LLM Inference Engine — Research Benchmark Suite
        </div>
    </div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[+] Clean research HTML report written to: {output_path}")


def _no_release(cache: Any) -> None:
    """Default release hook: contiguous caches are freed by garbage collection."""


def _greedy(backend: PyTorchBackend):  # type: ignore[no-untyped-def]
    """Greedy sampler, so every backend generates the same token sequence for timing."""
    return lambda logits: backend.sample(logits, temperature=0.0)


def benchmark_single_backend_trials(
    backend_fn,
    input_ids: torch.Tensor,
    device: Device,
    gen_tokens: int = 16,
    n_trials: int = 5,
    warmup_passes: int = 1,
) -> Dict[str, Any]:
    """Execute warmup passes, followed by N trial runs with CUDA synchronization to compute Median & p95 metrics."""
    cleanup_memory()

    # 1. Warmup Pass
    for _ in range(warmup_passes):
        logits, cache = backend_fn["prefill"](input_ids)
        current_token = backend_fn["sample"](logits)
        for _ in range(gen_tokens - 1):
            dec_logits, cache = backend_fn["decode"](current_token, cache=cache)
            current_token = backend_fn["sample"](dec_logits)
        sync_device(device)
        backend_fn.get("release", _no_release)(cache)

    cleanup_memory()

    # 2. Benchmark Trials
    ttft_list: List[float] = []
    itl_list: List[float] = []
    tps_list: List[float] = []

    for _ in range(n_trials):
        sync_device(device)
        t0 = time.perf_counter()
        logits, cache = backend_fn["prefill"](input_ids)
        sync_device(device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        decode_step_times: List[float] = []
        current_token = backend_fn["sample"](logits)

        for _ in range(gen_tokens - 1):
            sync_device(device)
            t_dec0 = time.perf_counter()
            dec_logits, cache = backend_fn["decode"](current_token, cache=cache)
            sync_device(device)
            decode_step_times.append((time.perf_counter() - t_dec0) * 1000.0)
            current_token = backend_fn["sample"](dec_logits)

        backend_fn.get("release", _no_release)(cache)
        avg_itl = float(np.mean(decode_step_times)) if decode_step_times else 0.0
        decode_tps = 1000.0 / avg_itl if avg_itl > 0 else 0.0

        ttft_list.append(ttft_ms)
        itl_list.append(avg_itl)
        tps_list.append(decode_tps)

    peak_alloc_mb, peak_res_mb = get_vram_metrics(0)

    return {
        "ttft_ms_median": round(float(np.median(ttft_list)), 2),
        "ttft_ms_p95": round(float(np.percentile(ttft_list, 95)), 2),
        "itl_ms_median": round(float(np.median(itl_list)), 2),
        "itl_ms_p95": round(float(np.percentile(itl_list, 95)), 2),
        "decode_tps_median": round(float(np.median(tps_list)), 2),
        "decode_tps_p95": round(float(np.percentile(tps_list, 95)), 2),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }


def benchmark_model(
    model_name: str,
    prompt: str = "MicroGen LLM inference engine delivers high performance",
    gen_tokens: int = 16,
    n_trials: int = 5,
) -> Dict[str, Any]:
    """Execute end-to-end multi-trial empirical benchmarks for a single target model."""
    device = get_device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if num_gpus >= 2:
        tp_devices = [get_device(f"cuda:{i}") for i in range(num_gpus)]
        tp_world_size = num_gpus
        tp_topology = f"Multi-GPU Physical ({num_gpus} Discrete GPUs)"
    else:
        tp_devices = [device, device]
        tp_world_size = 2
        tp_topology = "Single-GPU Logical Model Sharding (Simulation)"

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    backends_results: Dict[str, Any] = {}

    # 1. PyTorch Standard (FP32 Baseline)
    print(f"--> [{model_name}] Benchmarking: PyTorch FP32 Baseline (Trials={n_trials})...")
    fp32_backend = PyTorchBackend(device=device)
    fp32_backend.load_model(model_name)
    fp32_fns = {
        "prefill": lambda ids: fp32_backend.prefill(ids),
        "decode": lambda tok, cache: fp32_backend.decode(tok, cache=cache),
        "sample": _greedy(fp32_backend),
    }
    m_base = benchmark_single_backend_trials(fp32_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_base["speedup_vs_baseline"] = 1.0
    backends_results["PyTorch (FP32 Baseline)"] = m_base
    base_tps = m_base["decode_tps_median"]

    # 2. Quantized Weight Backend (INT8 Weight)
    print(f"--> [{model_name}] Benchmarking: Quantized Weight Backend (INT8)...")
    quant_backend = QuantizedPyTorchBackend(device=device)
    quant_backend.load_model(model_name)
    quant_fns = {
        "prefill": lambda ids: quant_backend.prefill(ids),
        "decode": lambda tok, cache: quant_backend.decode(tok, cache=cache),
        "sample": _greedy(quant_backend),
    }
    m_quant = benchmark_single_backend_trials(quant_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_quant["speedup_vs_baseline"] = round(m_quant["decode_tps_median"] / base_tps, 2) if base_tps > 0 else 1.0
    backends_results["Quantized Weight (INT8)"] = m_quant

    # 3. Dynamic INT8 KV Cache Compression
    print(f"--> [{model_name}] Benchmarking: Dynamic INT8 KV Cache Compression...")
    dyn_kv_fns = {
        "prefill": lambda ids: quant_backend.prefill(ids, cache=KVCacheState(quantize_kv=True)),
        "decode": lambda tok, cache: quant_backend.decode(tok, cache=cache),
        "sample": _greedy(quant_backend),
    }
    m_dyn_kv = benchmark_single_backend_trials(dyn_kv_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_dyn_kv["speedup_vs_baseline"] = round(m_dyn_kv["decode_tps_median"] / base_tps, 2) if base_tps > 0 else 1.0
    backends_results["Dynamic INT8 KV Cache"] = m_dyn_kv

    # 4. Multi-GPU Tensor Parallel Backend (TP=2)
    print(f"--> [{model_name}] Benchmarking: Tensor Parallel Backend ({tp_topology})...")
    tp_backend = TensorParallelPyTorchBackend(world_size=tp_world_size, devices=tp_devices)
    tp_backend.load_model(model_name)
    tp_fns = {
        "prefill": lambda ids: tp_backend.prefill(ids),
        "decode": lambda tok, cache: tp_backend.decode(tok, cache=cache),
        "sample": _greedy(tp_backend),
    }
    m_tp = benchmark_single_backend_trials(tp_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_tp["speedup_vs_baseline"] = round(m_tp["decode_tps_median"] / base_tps, 2) if base_tps > 0 else 1.0
    m_tp["tp_topology"] = tp_topology
    backends_results[f"Tensor Parallel (TP={tp_world_size})"] = m_tp

    # 5. Paged KV cache: K/V stored in a shared block pool, gathered for attention each step.
    print(f"--> [{model_name}] Benchmarking: Paged KV Cache (block pool)...")
    paged_pool = PagedKVPool(num_blocks=(input_ids.shape[1] + gen_tokens) // 16 + 2, block_size=16)
    paged_fns = {
        "prefill": lambda ids: fp32_backend.prefill(ids, cache=PagedKVCache(paged_pool, "bench")),
        "decode": lambda tok, cache: fp32_backend.decode(tok, cache=cache),
        "sample": _greedy(fp32_backend),
        "release": lambda cache: cache.release(),
    }
    m_paged = benchmark_single_backend_trials(paged_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_paged["speedup_vs_baseline"] = round(m_paged["decode_tps_median"] / base_tps, 2) if base_tps > 0 else 1.0
    backends_results["Paged KV Cache"] = m_paged

    # 6. Prefix reuse: all but the last prompt token come from a cached snapshot, so TTFT is
    # the snapshot copy plus a one-token forward. Measures the 100%-overlap best case.
    print(f"--> [{model_name}] Benchmarking: Prefix KV Cache Reuse (100% overlap)...")
    if input_ids.shape[1] < 2:
        raise ValueError("Prefix reuse benchmark needs a prompt of at least 2 tokens.")
    reuse_len = input_ids.shape[1] - 1
    warm_cache = KVCacheState()
    fp32_backend.prefill(input_ids[:, :reuse_len], cache=warm_cache)
    prefix_snapshot = snapshot_prefix(warm_cache, reuse_len)

    def _prefill_from_prefix(ids: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        cache = KVCacheState()
        restore_prefix(prefix_snapshot, cache, reuse_len)
        return fp32_backend.prefill(ids[:, reuse_len:], cache=cache)

    prefix_fns = {
        "prefill": _prefill_from_prefix,
        "decode": lambda tok, cache: fp32_backend.decode(tok, cache=cache),
        "sample": _greedy(fp32_backend),
    }
    m_prefix = benchmark_single_backend_trials(prefix_fns, input_ids, device, gen_tokens=gen_tokens, n_trials=n_trials)
    m_prefix["speedup_vs_baseline"] = round(m_prefix["decode_tps_median"] / base_tps, 2) if base_tps > 0 else 1.0
    m_prefix["ttft_speedup_vs_baseline"] = (
        round(m_base["ttft_ms_median"] / m_prefix["ttft_ms_median"], 2) if m_prefix["ttft_ms_median"] > 0 else None
    )
    backends_results["Prefix KV Cache Reuse"] = m_prefix

    # 7. Speculative Decoding Engine
    print(f"--> [{model_name}] Benchmarking: Speculative Decoding Engine...")
    spec_engine = SpeculativeEngine(draft_backend=quant_backend, target_backend=fp32_backend, num_draft_tokens=3)
    cleanup_memory()

    spec_times: List[float] = []
    acceptance_rates: List[float] = []
    for _ in range(n_trials):
        sync_device(device)
        t0 = time.perf_counter()
        spec_result = spec_engine.generate(input_ids, max_new_tokens=gen_tokens, temperature=0.0)
        sync_device(device)
        tot_sec = time.perf_counter() - t0
        spec_times.append(tot_sec)
        acceptance_rates.append(spec_result.acceptance_rate * 100.0)

    med_sec = float(np.median(spec_times))
    spec_tps = gen_tokens / med_sec if med_sec > 0 else 0.0
    avg_itl = (med_sec * 1000.0) / gen_tokens
    peak_alloc_mb, peak_res_mb = get_vram_metrics(0)

    # The speculative engine reports end-to-end time only: TTFT is not measured, and the
    # "ITL" is total time / tokens. Its percentile columns are not separate measurements.
    backends_results["Speculative Decoding Engine"] = {
        "ttft_ms_median": None,
        "ttft_ms_p95": None,
        "itl_ms_median": round(avg_itl, 2),
        "itl_ms_p95": None,
        "decode_tps_median": round(spec_tps, 2),
        "decode_tps_p95": None,
        "speedup_vs_baseline": round(spec_tps / base_tps, 2) if base_tps > 0 else 1.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "acceptance_rate_pct": round(float(np.mean(acceptance_rates)), 1),
    }

    # Clean up model references
    del fp32_backend, quant_backend, tp_backend
    cleanup_memory()

    return {"backends": backends_results}


def run_concurrency_sweep(model_name: str = "sshleifer/tiny-gpt2") -> Dict[str, Any]:
    """Execute concurrency batch size sweep (1, 2, 4, 8, 16) comparing Standard vs Paged KV Cache."""
    print("\n" + "=" * 80)
    print(f"🔄 Executing Concurrency & Memory Scaling Sweep (Model: {model_name})...")
    print("=" * 80)

    device = get_device("cuda:0" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    batch_sizes = [1, 2, 4, 8, 16]
    rows = []

    backend = PyTorchBackend(device=device)
    backend.load_model(model_name)

    for b in batch_sizes:
        cleanup_memory()
        prompt = "MicroGen engine performance evaluation " * 2
        input_ids = tokenizer([prompt], return_tensors="pt").input_ids

        prompt_ids = input_ids[0].tolist()
        steps = 8

        def _run_batch(caches: List[Any]) -> float:
            sync_device(device)
            t0 = time.perf_counter()
            logits = batched_forward(backend, caches, [prompt_ids] * b)
            tokens = backend.sample(logits, temperature=0.0)[:, 0].tolist()
            for _ in range(steps):
                logits = batched_forward(backend, caches, [[t] for t in tokens])
                tokens = backend.sample(logits, temperature=0.0)[:, 0].tolist()
            sync_device(device)
            return time.perf_counter() - t0

        # Contiguous per-request caches, batched through one forward per step.
        sec_std = _run_batch([KVCacheState() for _ in range(b)])
        std_tps = (b * steps) / sec_std if sec_std > 0 else 0.0
        std_alloc_mb, _ = get_vram_metrics(0)

        # Paged per-request caches drawing blocks from one shared pool.
        cleanup_memory()
        blocks_per_seq = (len(prompt_ids) + steps + 1) // 16 + 1
        pool = PagedKVPool(num_blocks=b * blocks_per_seq, block_size=16)
        paged_caches = [PagedKVCache(pool, f"seq_{i}") for i in range(b)]
        sec_paged = _run_batch(paged_caches)
        paged_tps = (b * steps) / sec_paged if sec_paged > 0 else 0.0
        paged_alloc_mb, _ = get_vram_metrics(0)
        for cache in paged_caches:
            cache.release()

        rows.append({
            "batch_size": b,
            "standard_allocated_mb": std_alloc_mb,
            "paged_allocated_mb": paged_alloc_mb,
            "standard_tps": round(std_tps, 1),
            "paged_tps": round(paged_tps, 1),
        })

    del backend
    cleanup_memory()
    return {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="MicroGen Research Benchmark Suite")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sshleifer/tiny-gpt2", "gpt2"],
        help="List of HuggingFace model names to benchmark.",
    )
    parser.add_argument("--gen-tokens", type=int, default=16, help="Number of tokens to generate per benchmark pass.")
    parser.add_argument("--trials", type=int, default=5, help="Number of measurement trials per backend.")
    parser.add_argument("--prompt", type=str, default="MicroGen LLM inference engine delivers high performance", help="Prompt text.")
    parser.add_argument("--output-json", type=str, default="kaggle_benchmark_results.json", help="Path for JSON metrics output.")
    parser.add_argument("--output-html", type=str, default="microgen_benchmark_report.html", help="Path for HTML report output.")
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 85)
    print("⚡ MicroGen Multi-Model Empirical Research Benchmark Suite")
    print(f"Device: {device_name} (GPU Count: {num_gpus})")
    print(f"Target Models: {args.models}")
    print(f"Trial Protocol: {args.trials} Trials (Warmup=1, Sync=True)")
    print("=" * 85)

    overall_results: Dict[str, Any] = {
        "benchmark_metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "code": code_provenance(),
            "cuda_available": torch.cuda.is_available(),
            "device_count": num_gpus,
            "device_name": device_name,
            "models_evaluated": args.models,
            "gen_tokens_per_pass": args.gen_tokens,
            "n_trials": args.trials,
        },
        "models": {},
    }

    for model_name in args.models:
        try:
            model_metrics = benchmark_model(model_name, prompt=args.prompt, gen_tokens=args.gen_tokens, n_trials=args.trials)
            overall_results["models"][model_name] = model_metrics
        except Exception as e:
            print(f"[!] Error benchmarking model '{model_name}': {e}", file=sys.stderr)

    # Concurrency Sweep
    try:
        concurrency_results = run_concurrency_sweep(args.models[0])
        overall_results["concurrency_sweep"] = concurrency_results
    except Exception as e:
        print(f"[!] Warning: Concurrency sweep failed: {e}", file=sys.stderr)

    # Save JSON metrics
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(overall_results, f, indent=2)
    print(f"\n[+] Comprehensive research metrics saved to: {args.output_json}")

    # Render HTML Report
    generate_html_report(overall_results, output_path=args.output_html)

    # Print Summary Tables
    print("\n" + "=" * 105)
    print("📊 MULTI-MODEL EMPIRICAL BENCHMARK SUMMARY TABLE (Median / p95 Metrics)")
    print("=" * 105)
    for m_name, m_data in overall_results["models"].items():
        print(f"\n📦 Target Model: {m_name}")
        print(f"{'Engine Feature / Backend':<32} | {'TTFT Med (p95)':<16} | {'ITL Med (p95)':<16} | {'Decode TPS':<10} | {'Speedup':<8} | {'Alloc VRAM':<10} | {'Res VRAM':<10}")
        print("-" * 115)
        for b_name, m in m_data["backends"].items():
            ttft_str = f"{_fmt_ms(m['ttft_ms_median'])} ({_fmt_ms(m['ttft_ms_p95'])})"
            itl_str = f"{_fmt_ms(m['itl_ms_median'])} ({_fmt_ms(m['itl_ms_p95'])})"
            speedup_str = f"{m['speedup_vs_baseline']:.2f}x"
            alloc_str = f"{m['peak_allocated_mb']:.1f} MB"
            res_str = f"{m['peak_reserved_mb']:.1f} MB"
            print(f"{b_name:<32} | {ttft_str:<16} | {itl_str:<16} | {m['decode_tps_median']:<10} | {speedup_str:<8} | {alloc_str:<10} | {res_str:<10}")
    print("=" * 105)


if __name__ == "__main__":
    main()
