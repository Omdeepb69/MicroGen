"""Serving benchmark: the continuous batching scheduler under Poisson arrivals.

Drives `ContinuousBatchingScheduler` in-process (no HTTP), so the numbers cover
scheduling, KV management and model execution, not networking. Each request records
the time of every token it receives, which gives:

- TTFT: first token time minus arrival time (queueing included),
- ITL: time between consecutive tokens of one request,
- end-to-end latency, output-token throughput over the whole run,
- scheduler counters: prefix tokens reused, preemptions.

Workloads (`--workload`) are built to exercise one feature each:

- uniform:       independent random prompts.
- shared-prefix: one system prompt shared by all requests + a distinct user turn
                 (block-level prefix sharing).
- multi-turn:    conversations whose next turn re-sends the history, issued when the
                 previous turn completes (prefix sharing of generated tokens).
- long-prompts:  mostly short requests, with occasional very long prompts
                 (chunked prefill: watch the short requests' ITL p99).

`--suite ablation` runs the feature matrix (baseline vs. each switch on its
matching workload, plus the HuggingFace `generate()` reference) and writes one JSON.
Prompts are random token ids from a seeded generator, decoding is greedy, and EOS is
ignored, so every configuration does identical work. Each configuration first runs
once untimed (CUDA/cuBLAS init, Triton compilation), then `--trials` times with
different arrival seeds; the report gives every trial and the median across trials.
The script imports the checkout it lives in and records its commit in the output:

    python scripts/bench_serving.py --suite ablation --model gpt2 --device cuda \
        --dtype float16 --output serving_ablation.json
"""

import argparse
import dataclasses
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from _provenance import code_provenance, use_repo_checkout

use_repo_checkout()

from microgen.backends.pytorch import PyTorchBackend  # noqa: E402
from microgen.devices import get_device  # noqa: E402
from microgen.runtime.kv_cache import KVCacheManager, KVCacheStore  # noqa: E402
from microgen.runtime.paged_kv import PagedKVCacheManager, PagedKVPool  # noqa: E402
from microgen.scheduler import ContinuousBatchingScheduler, Request  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class ServingConfig:
    name: str
    workload: str = "uniform"
    engine: str = "microgen"  # or "hf-generate" (sequential HuggingFace generate, the reference)
    kv: str = "paged"  # "paged" or "contiguous"
    kv_blocks: int = 2048
    block_size: int = 16
    paged_attention: str = "off"
    prefix_caching: bool = False
    max_prefill_tokens: Optional[int] = None
    kv_reservation: str = "worst_case"
    max_batch_size: int = 16
    rate: float = 4.0  # mean requests per second (Poisson)
    num_requests: int = 64
    prompt_len: int = 128
    output_len: int = 64
    system_len: int = 256
    long_prompt_len: int = 768
    long_fraction: float = 0.1
    turns: int = 4
    seed: int = 0


@dataclass
class Planned:
    request_id: str
    arrival_offset_s: float
    prompt_ids: List[int]
    max_new_tokens: int
    conversation: Optional[int] = None
    turn: int = 0
    is_long: bool = False


@dataclass
class Trace:
    arrival: float
    is_long: bool
    token_times: List[float] = field(default_factory=list)
    num_tokens: int = 0


def _random_tokens(gen: torch.Generator, n: int, vocab: int) -> List[int]:
    return torch.randint(0, vocab, (n,), generator=gen).tolist()


def plan_workload(cfg: ServingConfig, vocab: int) -> List[Planned]:
    gen = torch.Generator().manual_seed(cfg.seed)
    gaps = torch.distributions.Exponential(torch.tensor(cfg.rate)).sample((cfg.num_requests,))
    offsets = torch.cumsum(gaps, 0).tolist()
    planned: List[Planned] = []
    if cfg.workload == "uniform":
        for i, t in enumerate(offsets):
            planned.append(Planned(f"r{i}", t, _random_tokens(gen, cfg.prompt_len, vocab), cfg.output_len))
    elif cfg.workload == "shared-prefix":
        system = _random_tokens(gen, cfg.system_len, vocab)
        for i, t in enumerate(offsets):
            planned.append(
                Planned(f"r{i}", t, system + _random_tokens(gen, cfg.prompt_len, vocab), cfg.output_len)
            )
    elif cfg.workload == "long-prompts":
        for i, t in enumerate(offsets):
            is_long = bool(torch.rand((), generator=gen) < cfg.long_fraction)
            n = cfg.long_prompt_len if is_long else cfg.prompt_len
            planned.append(Planned(f"r{i}", t, _random_tokens(gen, n, vocab), cfg.output_len, is_long=is_long))
    elif cfg.workload == "multi-turn":
        # Only first turns have arrival times; later turns are issued on completion.
        conversations = max(1, cfg.num_requests // cfg.turns)
        for c, t in enumerate(offsets[:conversations]):
            planned.append(
                Planned(f"c{c}t0", t, _random_tokens(gen, cfg.prompt_len, vocab), cfg.output_len, conversation=c)
            )
    else:
        raise ValueError(f"Unknown workload {cfg.workload!r}")
    return planned


def _load_backend(model: str, device: str, dtype: torch.dtype) -> PyTorchBackend:
    from transformers import AutoModelForCausalLM

    backend = PyTorchBackend(device=get_device(device))
    backend.load_model(model, model_instance=AutoModelForCausalLM.from_pretrained(model, dtype=dtype))
    return backend


def _kv_store(cfg: ServingConfig) -> KVCacheStore:
    if cfg.kv == "contiguous":
        return KVCacheManager()
    return PagedKVCacheManager(
        PagedKVPool(num_blocks=cfg.kv_blocks, block_size=cfg.block_size), enable_prefix_caching=cfg.prefix_caching
    )


def _percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def _summarize(cfg: ServingConfig, traces: Dict[str, Trace], makespan_s: float, extra: Dict[str, Any]) -> Dict[str, Any]:
    def stats(selected: List[Trace]) -> Dict[str, Optional[float]]:
        ttft = [(t.token_times[0] - t.arrival) * 1000 for t in selected if t.token_times]
        itl = [(b - a) * 1000 for t in selected for a, b in zip(t.token_times, t.token_times[1:])]
        e2e = [(t.token_times[-1] - t.arrival) * 1000 for t in selected if t.token_times]
        return {
            "ttft_p50_ms": _percentile(ttft, 0.5), "ttft_p99_ms": _percentile(ttft, 0.99),
            "itl_p50_ms": _percentile(itl, 0.5), "itl_p99_ms": _percentile(itl, 0.99),
            "e2e_p50_ms": _percentile(e2e, 0.5), "e2e_p99_ms": _percentile(e2e, 0.99),
        }

    all_traces = list(traces.values())
    tokens = sum(t.num_tokens for t in all_traces)
    summary: Dict[str, Any] = {
        "config": dataclasses.asdict(cfg),
        "requests": len(all_traces),
        "output_tokens": tokens,
        "makespan_s": makespan_s,
        "output_tokens_per_s": tokens / makespan_s if makespan_s > 0 else None,
        **stats(all_traces),
        **extra,
    }
    short = [t for t in all_traces if not t.is_long]
    if cfg.workload == "long-prompts" and short:
        summary["short_requests"] = stats(short)
    if torch.cuda.is_available():
        summary["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return summary


def run_microgen(cfg: ServingConfig, backend: PyTorchBackend) -> Dict[str, Any]:
    vocab = backend.model.config.vocab_size
    if cfg.paged_attention != "off":
        backend.enable_paged_attention(cfg.paged_attention)
    else:
        backend.disable_paged_attention()
    scheduler = ContinuousBatchingScheduler(
        backend,
        _kv_store(cfg),
        max_batch_size=cfg.max_batch_size,
        eos_token_id=None,
        max_prefill_tokens=cfg.max_prefill_tokens,
        kv_reservation=cfg.kv_reservation,
    )
    planned = sorted(plan_workload(cfg, vocab), key=lambda p: p.arrival_offset_s)
    traces: Dict[str, Trace] = {}
    followups: List[Planned] = []
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    def submit(p: Planned, arrival: float) -> None:
        trace = Trace(arrival=arrival, is_long=p.is_long)
        traces[p.request_id] = trace
        req = Request(p.request_id, "", p.prompt_ids, max_new_tokens=p.max_new_tokens, temperature=0.0)
        req.arrival_time = arrival
        followed_up = False

        def on_update() -> None:
            nonlocal followed_up
            now = time.perf_counter()
            while trace.num_tokens < len(req.generated_token_ids):
                trace.num_tokens += 1
                trace.token_times.append(now)
            plan = p
            if req.is_finished and not followed_up and plan.conversation is not None and plan.turn + 1 < cfg.turns:
                followed_up = True
                history = plan.prompt_ids + req.generated_token_ids
                followups.append(
                    Planned(
                        f"c{plan.conversation}t{plan.turn + 1}", 0.0,
                        history + _random_tokens(gen, cfg.prompt_len // 4, vocab), cfg.output_len,
                        conversation=plan.conversation, turn=plan.turn + 1,
                    )
                )

        req.on_update = on_update
        scheduler.add_request(req)

    index = 0
    while index < len(planned) or followups or scheduler.has_work():
        now = time.perf_counter()
        while index < len(planned) and start + planned[index].arrival_offset_s <= now:
            submit(planned[index], start + planned[index].arrival_offset_s)
            index += 1
        while followups:
            submit(followups.pop(0), time.perf_counter())
        if scheduler.has_work():
            scheduler.step()
        elif index < len(planned):
            time.sleep(max(0.0, start + planned[index].arrival_offset_s - time.perf_counter()))
    makespan = time.perf_counter() - start
    return _summarize(
        cfg, traces, makespan,
        {
            "prefix_hits": scheduler.prefix_hits,
            "prefix_tokens_reused": scheduler.prefix_tokens_reused,
            "preemptions": scheduler.num_preemptions,
            "scheduler_profile": scheduler.get_profile_breakdown(),
        },
    )


def run_hf_generate(cfg: ServingConfig, backend: PyTorchBackend) -> Dict[str, Any]:
    """Reference: requests served one at a time, in arrival order, by `model.generate()`."""
    from transformers import LogitsProcessor, LogitsProcessorList

    if cfg.workload == "multi-turn":
        raise ValueError("The hf-generate reference supports open-loop workloads only.")
    model = backend.model
    device = backend.device.torch_device
    planned = sorted(plan_workload(cfg, model.config.vocab_size), key=lambda p: p.arrival_offset_s)

    class Stamp(LogitsProcessor):
        def __init__(self, trace: Trace) -> None:
            self.trace = trace

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            # Called once per generated token, before that token is chosen.
            backend.device.synchronize()
            self.trace.token_times.append(time.perf_counter())
            self.trace.num_tokens += 1
            return scores

    traces: Dict[str, Trace] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for p in planned:
        arrival = start + p.arrival_offset_s
        time.sleep(max(0.0, arrival - time.perf_counter()))
        trace = Trace(arrival=arrival, is_long=p.is_long)
        traces[p.request_id] = trace
        with torch.no_grad():
            model.generate(
                torch.tensor([p.prompt_ids], device=device),
                attention_mask=torch.ones((1, len(p.prompt_ids)), dtype=torch.long, device=device),
                max_new_tokens=p.max_new_tokens, min_new_tokens=p.max_new_tokens, do_sample=False,
                logits_processor=LogitsProcessorList([Stamp(trace)]), pad_token_id=0,
            )
    return _summarize(cfg, traces, time.perf_counter() - start, {})


def _median_of(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Median across trials of every numeric metric (nested one level, e.g. short_requests)."""
    def numeric(values: List[Any]) -> Optional[float]:
        nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return statistics.median(nums) if nums else None

    merged: Dict[str, Any] = {}
    for key, value in trials[0].items():
        if key in ("config", "scheduler_profile"):
            continue
        if isinstance(value, dict):
            merged[key] = {k: numeric([t.get(key, {}).get(k) for t in trials]) for k in value}
        else:
            merged[key] = numeric([t.get(key) for t in trials])
    return merged


def _fmt(value: Optional[float], unit: str = "") -> str:
    return "n/a" if value is None else f"{value:.1f}{unit}"


def _console_line(cfg: ServingConfig, m: Dict[str, Any]) -> str:
    # Each ablation's headline metric (see the README table).
    itl_p99 = m["short_requests"]["itl_p99_ms"] if "short_requests" in m else m["itl_p99_ms"]
    itl_label = "short_itl_p99" if "short_requests" in m else "itl_p99"
    return (
        f"{cfg.name:<32} tok/s={_fmt(m['output_tokens_per_s'])} ttft_p50={_fmt(m['ttft_p50_ms'], 'ms')} "
        f"{itl_label}={_fmt(itl_p99, 'ms')} reused={_fmt(m.get('prefix_tokens_reused'))} "
        f"preempt={_fmt(m.get('preemptions'))}"
    )


def ablation_suite(base: ServingConfig) -> List[ServingConfig]:
    """Baseline vs. one switch at a time, each on the workload that exercises it."""
    r = dataclasses.replace
    per_request_blocks = -(-(base.prompt_len + base.output_len) // base.block_size)
    small_pool = max(per_request_blocks, (2 * base.max_batch_size * per_request_blocks) // 3)
    return [
        r(base, name="hf-generate/uniform", engine="hf-generate", workload="uniform"),
        r(base, name="contiguous/uniform", kv="contiguous", workload="uniform"),
        r(base, name="paged-gather/uniform", workload="uniform"),
        r(base, name="paged-attention/uniform", workload="uniform", paged_attention="auto"),
        r(base, name="baseline/shared-prefix", workload="shared-prefix"),
        r(base, name="prefix-caching/shared-prefix", workload="shared-prefix", prefix_caching=True),
        r(base, name="baseline/multi-turn", workload="multi-turn"),
        r(base, name="prefix-caching/multi-turn", workload="multi-turn", prefix_caching=True),
        r(base, name="baseline/long-prompts", workload="long-prompts"),
        r(base, name="chunked-prefill/long-prompts", workload="long-prompts", max_prefill_tokens=256),
        # A pool of about 2/3 of the worst-case demand of a full batch: worst-case reservation
        # caps concurrency, on-demand admits the full batch and preempts when it runs out.
        r(base, name="worst-case/small-pool", workload="uniform", kv_blocks=small_pool),
        r(base, name="on-demand/small-pool", workload="uniform", kv_blocks=small_pool, kv_reservation="on_demand"),
        r(base, name="all-features/shared-prefix", workload="shared-prefix", paged_attention="auto",
          prefix_caching=True, max_prefill_tokens=256, kv_reservation="on_demand"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16" if torch.cuda.is_available() else "float32", choices=DTYPES)
    parser.add_argument("--suite", choices=["single", "ablation"], default="single")
    parser.add_argument("--trials", type=int, default=3, help="Timed runs per configuration (different arrival seeds).")
    parser.add_argument("--warmup-requests", type=int, default=8, help="Requests in the untimed warmup run (0 = none).")
    parser.add_argument("--output", default=None)
    defaults = ServingConfig(name="single")
    for f in dataclasses.fields(ServingConfig):
        if f.name == "name":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=getattr(defaults, f.name))
        elif f.name == "max_prefill_tokens":
            parser.add_argument(flag, type=int, default=None)
        else:
            parser.add_argument(flag, type=type(getattr(defaults, f.name)), default=getattr(defaults, f.name))
    args = parser.parse_args()

    base = ServingConfig(name="single", **{f.name: getattr(args, f.name) for f in dataclasses.fields(ServingConfig) if f.name != "name"})
    configs = ablation_suite(base) if args.suite == "ablation" else [base]
    backend = _load_backend(args.model, args.device, DTYPES[args.dtype])
    limit = backend.max_sequence_length

    results = []
    for cfg in configs:
        longest = max(cfg.system_len + cfg.prompt_len, cfg.long_prompt_len) + cfg.output_len
        if cfg.workload == "multi-turn":
            longest = cfg.turns * (cfg.prompt_len + cfg.output_len)
        if limit is not None and longest > limit:
            print(f"[skip] {cfg.name}: requests up to {longest} tokens exceed the model's {limit} positions")
            continue
        run = run_hf_generate if cfg.engine == "hf-generate" else run_microgen
        if args.warmup_requests > 0:
            run(dataclasses.replace(cfg, num_requests=args.warmup_requests, seed=cfg.seed + 10_000), backend)
        trials = [run(dataclasses.replace(cfg, seed=cfg.seed + t), backend) for t in range(args.trials)]
        result = {"name": cfg.name, "config": dataclasses.asdict(cfg), "median": _median_of(trials), "trials": trials}
        results.append(result)
        print(_console_line(cfg, result["median"]))

    report = {
        "model": args.model, "device": args.device, "dtype": args.dtype, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "trials": args.trials, "code": code_provenance(), "results": results,
    }
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
