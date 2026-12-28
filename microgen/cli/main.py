"""Unified Click & Rich CLI entry point for MicroGen serving, interactive terminal chat, and benchmarking."""

import sys
import time
import json
import threading
from typing import Optional
import click
import uvicorn

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.prompt import Prompt
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

import torch
from transformers import AutoTokenizer

from microgen.sdk.engine import LLMEngine
from microgen.api.app import create_app
from microgen.profiling import DiagnosticEngine, Profiler
from microgen.scheduler import ContinuousBatchingScheduler
from microgen.caching import PrefixKVCache
from microgen.runtime import KVCacheManager, KVCacheStore, PagedKVCacheManager, PagedKVPool
from microgen.benchmarks import WorkloadGenerator
from microgen.devices import get_device
from microgen.backends.pytorch import PyTorchBackend


def trust_remote_code_option(func):  # type: ignore[no-untyped-def]
    """Opt-in flag for executing Python code shipped inside a model repository."""
    return click.option(
        "--trust-remote-code/--no-trust-remote-code",
        default=False,
        help="Execute custom code from the model repository. Only enable for repositories you trust.",
    )(func)


@click.group()
def cli() -> None:
    """MicroGen LLM Inference Server, SDK & Performance Suite CLI."""
    pass


def main() -> None:
    """CLI binary entry point."""
    cli()


@cli.command()
@click.option("--model", default="sshleifer/tiny-gpt2", help="HuggingFace model ID or local directory path.")
@click.option("--quantize", default=None, type=str, help="Weight quantization mode ('int8', 'fp8').")
@click.option("--tp-size", default=1, type=int, help="Tensor Parallelism world size (number of GPU ranks).")
@click.option("--device", default="cpu", help="Target hardware device ('cpu', 'cuda', 'cuda:0').")
@click.option("--max-tokens", default=128, type=int, help="Maximum new tokens per response.")
@click.option("--temperature", default=0.7, type=float, help="Sampling temperature.")
@trust_remote_code_option
def chat(
    model: str,
    quantize: Optional[str],
    tp_size: int,
    device: str,
    max_tokens: int,
    temperature: float,
    trust_remote_code: bool,
) -> None:
    """Launch an interactive, real-time streaming terminal chat session."""
    console = Console() if RICH_AVAILABLE else None

    if console:
        console.print(
            Panel(
                f"[bold cyan]MicroGen Interactive Terminal Chat[/bold cyan]\n"
                f"[dim]Model:[/dim] [green]{model}[/green] | "
                f"[dim]Device:[/dim] [yellow]{device}[/yellow] | "
                f"[dim]Quantization:[/dim] [magenta]{quantize or 'None'}[/magenta] | "
                f"[dim]TP Ranks:[/dim] [blue]{tp_size}[/blue]\n\n"
                f"[dim]Special Commands: /clear (clear screen), /stats (memory info), /exit (quit)[/dim]",
                title="⚡ MicroGen v1.0.0",
                expand=False,
            )
        )
        console.print("[dim]Loading model weights...[/dim]")
    else:
        click.echo(f"Starting MicroGen Chat session with model={model} on device={device}...")

    try:
        engine = LLMEngine.from_pretrained(
            model_name_or_path=model,
            quantize=quantize,
            tensor_parallel_size=tp_size,
            device=device,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        if console:
            console.print(f"[bold red]Failed to load engine:[/bold red] {e}")
        else:
            click.echo(f"Failed to load engine: {e}", err=True)
        sys.exit(1)

    if console:
        console.print("[bold green]Model loaded successfully! Type your message below.[/bold green]\n")
    else:
        click.echo("Model loaded. Type your message below.\n")

    while True:
        try:
            if console:
                prompt_text = Prompt.ask("[bold blue]User[/bold blue]").strip()
            else:
                prompt_text = input("User > ").strip()
        except (KeyboardInterrupt, EOFError):
            if console:
                console.print("\n[dim]Exiting chat session.[/dim]")
            else:
                click.echo("\nExiting chat session.")
            break

        if not prompt_text:
            continue

        cmd = prompt_text.lower()
        if cmd in ("/exit", "/quit"):
            if console:
                console.print("[dim]Exiting MicroGen chat. Goodbye![/dim]")
            else:
                click.echo("Exiting MicroGen chat. Goodbye!")
            break
        elif cmd == "/clear":
            click.clear()
            continue
        elif cmd == "/stats":
            mem = engine.get_memory_usage()
            if console:
                console.print(f"[bold cyan]Engine Stats:[/bold cyan] {mem}")
            else:
                click.echo(f"Engine Stats: {mem}")
            continue
        elif cmd == "/help":
            help_msg = "Commands: /exit (quit session), /clear (reset screen), /stats (show engine memory stats)"
            if console:
                console.print(f"[dim]{help_msg}[/dim]")
            else:
                click.echo(help_msg)
            continue

        if console:
            console.print("[bold green]MicroGen[/bold green] > ", end="")
            for token in engine.generate(prompt_text, max_new_tokens=max_tokens, stream=True, temperature=temperature):
                console.print(token, end="", highlight=False)
            console.print("\n")
        else:
            sys.stdout.write("MicroGen > ")
            for token in engine.generate(prompt_text, max_new_tokens=max_tokens, stream=True, temperature=temperature):
                sys.stdout.write(token)
                sys.stdout.flush()
            sys.stdout.write("\n\n")


@cli.command()
@click.option("--model", default="sshleifer/tiny-gpt2", help="HuggingFace model ID or local directory path.")
@click.option("--quantize", default=None, type=str, help="Weight quantization mode ('int8', 'fp8').")
@click.option("--tp-size", default=1, type=int, help="Tensor Parallelism world size.")
@click.option("--device", default="cpu", help="Target hardware device.")
@click.option("--host", default="127.0.0.1", help="HTTP server listen host. The API has no authentication: expose it beyond localhost only behind an authenticating proxy.")
@click.option("--port", default=8000, type=int, help="HTTP server listen port.")
@click.option("--max-batch-size", default=8, type=int, help="Maximum continuous batching size.")
@click.option("--kv-blocks", default=0, type=int, help="Paged KV pool size in blocks (0 = contiguous per-request caches).")
@click.option("--kv-block-size", default=16, type=int, help="Tokens per paged KV block.")
@click.option(
    "--paged-attention",
    default="off",
    type=click.Choice(["off", "auto", "triton", "torch"]),
    help="Decode attention over paged KV blocks in place (needs --kv-blocks). 'auto' = Triton on CUDA, else PyTorch.",
)
@click.option(
    "--prefix-caching/--no-prefix-caching",
    default=False,
    help="Share full KV blocks between requests with a common token prefix (needs --kv-blocks).",
)
@click.option(
    "--max-prefill-tokens",
    default=0,
    type=int,
    help="Prompt tokens computed per scheduler step (chunked prefill; 0 = whole prompts).",
)
@click.option(
    "--kv-reservation",
    default="worst_case",
    type=click.Choice(["worst_case", "on_demand"]),
    help="Reserve prompt+max_tokens KV at admission, or grow on demand and preempt when the pool is full.",
)
@click.option("--prefix-cache-size", default=0, type=int, help="Number of prompt KV snapshots to keep for prefix reuse (0 = off).")
@click.option("--request-timeout", default=300.0, type=float, help="Seconds a request may go without progress before it is cancelled.")
@trust_remote_code_option
def serve(
    model: str,
    quantize: Optional[str],
    tp_size: int,
    device: str,
    host: str,
    port: int,
    max_batch_size: int,
    kv_blocks: int,
    kv_block_size: int,
    paged_attention: str,
    prefix_caching: bool,
    max_prefill_tokens: int,
    kv_reservation: str,
    prefix_cache_size: int,
    request_timeout: float,
    trust_remote_code: bool,
) -> None:
    """Start OpenAI-compatible HTTP inference API server."""
    console = Console() if RICH_AVAILABLE else None

    if console:
        console.print(
            Panel(
                f"[bold cyan]MicroGen Inference Server[/bold cyan]\n"
                f"[dim]Model:[/dim] [green]{model}[/green] | "
                f"[dim]Listen Address:[/dim] [yellow]http://{host}:{port}[/yellow]\n"
                f"[dim]Quantization:[/dim] [magenta]{quantize or 'None'}[/magenta] | "
                f"[dim]TP Ranks:[/dim] [blue]{tp_size}[/blue]",
                title="⚡ MicroGen Server",
                expand=False,
            )
        )
    else:
        click.echo(f"Initializing MicroGen server with model={model} on http://{host}:{port}")

    try:
        engine = LLMEngine.from_pretrained(
            model_name_or_path=model,
            quantize=quantize,
            tensor_parallel_size=tp_size,
            device=device,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        click.echo(f"Failed to initialize engine: {e}", err=True)
        sys.exit(1)

    if prefix_caching and kv_blocks <= 0:
        click.echo("--prefix-caching requires a paged KV pool (--kv-blocks > 0).", err=True)
        sys.exit(2)
    if paged_attention != "off":
        if kv_blocks <= 0:
            click.echo("--paged-attention requires a paged KV pool (--kv-blocks > 0).", err=True)
            sys.exit(2)
        kernel_name = engine.backend.enable_paged_attention(paged_attention)
        click.echo(f"Paged attention kernel: {kernel_name}")

    kv_manager: KVCacheStore
    if kv_blocks > 0:
        kv_manager = PagedKVCacheManager(
            PagedKVPool(num_blocks=kv_blocks, block_size=kv_block_size), enable_prefix_caching=prefix_caching
        )
    else:
        kv_manager = KVCacheManager()

    scheduler = ContinuousBatchingScheduler(
        backend=engine.backend,
        kv_cache_manager=kv_manager,
        max_batch_size=max_batch_size,
        eos_token_id=engine.tokenizer.eos_token_id,
        pad_token_id=engine.tokenizer.pad_token_id,
        prefix_cache=PrefixKVCache(max_capacity=prefix_cache_size) if prefix_cache_size > 0 else None,
        max_prefill_tokens=max_prefill_tokens if max_prefill_tokens > 0 else None,
        kv_reservation=kv_reservation,
    )

    scheduler_thread = threading.Thread(target=scheduler.run_forever, name="microgen-scheduler", daemon=True)
    scheduler_thread.start()

    app = create_app(scheduler=scheduler, tokenizer=engine.tokenizer, request_timeout_s=request_timeout)
    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        scheduler.shutdown()
        scheduler_thread.join()


@cli.command()
@click.option("--model", default="sshleifer/tiny-gpt2", help="HuggingFace model ID or path.")
@click.option("--num-requests", default=5, type=int, help="Number of benchmark requests to generate.")
@click.option("--max-tokens", default=32, type=int, help="Maximum generated tokens per request.")
@click.option("--quantize", default=None, type=str, help="Weight quantization mode ('int8', 'fp8').")
@click.option("--tp-size", default=1, type=int, help="Tensor Parallelism world size.")
@click.option("--device", default="cpu", help="Target hardware device.")
@trust_remote_code_option
def benchmark(
    model: str,
    num_requests: int,
    max_tokens: int,
    quantize: Optional[str],
    tp_size: int,
    device: str,
    trust_remote_code: bool,
) -> None:
    """Run automated inference performance benchmark suite."""
    console = Console() if RICH_AVAILABLE else None

    if console:
        console.print(f"[bold cyan]Running MicroGen Benchmark Suite...[/bold cyan]")
        console.print(f"[dim]Model:[/dim] {model} | [dim]Requests:[/dim] {num_requests} | [dim]Device:[/dim] {device}")
    else:
        click.echo(f"Running benchmark on model={model} (num_requests={num_requests}, device={device})...")

    generator = WorkloadGenerator(tokenizer_name_or_path=model)
    suite = generator.generate_suite(
        name="cli_benchmark",
        num_requests=num_requests,
        target_len_range=(32, 64),
        max_new_tokens=max_tokens,
        seed=42,
    )

    engine = LLMEngine.from_pretrained(
        model_name_or_path=model,
        quantize=quantize,
        tensor_parallel_size=tp_size,
        device=device,
        trust_remote_code=trust_remote_code,
    )

    start_time = time.perf_counter()
    total_tokens_generated = 0
    latencies = []

    for req in suite.requests:
        t0 = time.perf_counter()
        generated_ids = engine.generate_ids(req.prompt_text, max_new_tokens=max_tokens)
        t1 = time.perf_counter()

        total_tokens_generated += len(generated_ids)
        latencies.append(t1 - t0)

    total_time = time.perf_counter() - start_time
    avg_latency_ms = (sum(latencies) / len(latencies)) * 1000.0 if latencies else 0.0
    throughput = total_tokens_generated / max(total_time, 1e-5)

    if console:
        table = Table(title="⚡ MicroGen Benchmark Results")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")

        table.add_row("Model", model)
        table.add_row("Total Requests", str(num_requests))
        table.add_row("Total Generated Tokens", str(total_tokens_generated))
        table.add_row("Total Benchmark Duration", f"{total_time:.3f} s")
        table.add_row("Avg Request Latency", f"{avg_latency_ms:.2f} ms")
        table.add_row("System Throughput", f"{throughput:.2f} tokens/sec")

        console.print(table)
    else:
        click.echo("\n--- Benchmark Results ---")
        click.echo(f"Model:                   {model}")
        click.echo(f"Total Requests:          {num_requests}")
        click.echo(f"Total Generated Tokens:  {total_tokens_generated}")
        click.echo(f"Total Time:              {total_time:.3f} s")
        click.echo(f"Avg Latency:             {avg_latency_ms:.2f} ms")
        click.echo(f"System Throughput:       {throughput:.2f} tokens/sec")


@cli.command()
@click.option("--model", default="sshleifer/tiny-gpt2", help="HuggingFace model ID or path.")
@click.option("--prompt", required=True, help="Input prompt text for generation.")
@click.option("--max-tokens", default=32, type=int, help="Maximum new tokens to generate.")
@click.option("--quantize", default=None, type=str, help="Weight quantization mode ('int8', 'fp8').")
@click.option("--tp-size", default=1, type=int, help="Tensor Parallelism world size.")
@click.option("--device", default="cpu", help="Target hardware device.")
@click.option("--stream/--no-stream", default=False, help="Enable streaming token generation.")
@trust_remote_code_option
def generate(
    model: str,
    prompt: str,
    max_tokens: int,
    quantize: Optional[str],
    tp_size: int,
    device: str,
    stream: bool,
    trust_remote_code: bool,
) -> None:
    """Run standalone text generation for a single prompt."""
    click.echo(f"Loading model {model} on {device}...")
    engine = LLMEngine.from_pretrained(
        model_name_or_path=model,
        quantize=quantize,
        tensor_parallel_size=tp_size,
        device=device,
        trust_remote_code=trust_remote_code,
    )

    if stream:
        click.echo("\n--- Generated Output (Streaming) ---")
        for token in engine.generate(prompt, max_new_tokens=max_tokens, stream=True):
            sys.stdout.write(token)
            sys.stdout.flush()
        sys.stdout.write("\n")
    else:
        output = engine.generate(prompt, max_new_tokens=max_tokens, stream=False)
        click.echo("\n--- Generated Output ---")
        click.echo(output)


@cli.command()
@click.option("--model", default="sshleifer/tiny-gpt2", help="HuggingFace model ID or path.")
@click.option("--prompt", default="Hello microgen benchmark", help="Sample prompt for profiling.")
@click.option("--device", default="cpu", help="Target hardware device (cpu, cuda).")
@trust_remote_code_option
def profile(model: str, prompt: str, device: str, trust_remote_code: bool) -> None:
    """Profile inference execution and output performance diagnostic report."""
    click.echo(f"Profiling model {model} on {device}...")
    dev = get_device(device)
    backend = PyTorchBackend(device=dev)
    backend.load_model(model, trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise click.UsageError("--prompt must encode to at least one token.")

    profiler = Profiler()
    with profiler.profile("prefill"):
        input_tensor = dev.to_device(torch.tensor([prompt_ids], dtype=torch.long))
        logits, cache = backend.prefill(input_ids=input_tensor)
        dev.synchronize()

    for _ in range(5):
        with profiler.profile("decode"):
            next_token = backend.sample(logits, temperature=0.0)
            logits, cache = backend.decode(token_ids=dev.to_device(next_token), cache=cache)
            dev.synchronize()

    diagnostics = DiagnosticEngine()
    report = diagnostics.analyze(profiler)

    click.echo("\n=== MicroGen Diagnostic Report ===")
    click.echo(f"Primary Bottleneck: {report.primary_bottleneck}")
    click.echo(f"Prefill/Decode Ratio: {report.prefill_decode_ratio}")
    click.echo("Recommendations:")
    for rec in report.recommendations:
        click.echo(f" - {rec}")
    click.echo("\nMetrics Breakdown:")
    click.echo(json.dumps(report.metrics, indent=2))


if __name__ == "__main__":
    cli()
