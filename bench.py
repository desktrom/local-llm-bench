#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible local language-model server."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import psutil
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from rich.console import Console
from rich.table import Table

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "local-model"
DEFAULT_API_KEY = "lm-studio"
GPU_SAMPLE_INTERVAL_SECONDS = 0.5

PROMPTS = {
    "coding": (
        "Write a Python function that merges overlapping intervals. Include a "
        "short explanation and a small example."
    ),
    "reasoning": (
        "A notebook and a pen cost $11 together. The notebook costs $10 more "
        "than the pen. How much does the pen cost? Explain your reasoning."
    ),
    "summary": (
        "Summarize this in three concise bullet points: Local language models "
        "can run on a user's own hardware. This can improve privacy and reduce "
        "network dependence, but performance varies with the model, quantization, "
        "and available memory. Benchmarking helps compare configurations."
    ),
}

console = Console()


@dataclass(frozen=True)
class RunMetrics:
    category: str
    prompt: str
    ttft_ms: float | None
    tokens_per_second: float
    total_latency_ms: float
    output_tokens: int


@dataclass(frozen=True)
class PromptSummary:
    category: str
    prompt: str
    runs: int
    output_tokens: float
    ttft_ms: float | None
    tokens_per_second: float
    total_latency_ms: float


def estimate_tokens(text: str) -> int:
    """Estimate tokens by counting words and punctuation; no tokenizer is required."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def summarize_runs(results: Iterable[RunMetrics]) -> list[PromptSummary]:
    grouped: dict[tuple[str, str], list[RunMetrics]] = {}
    for result in results:
        grouped.setdefault((result.category, result.prompt), []).append(result)

    summaries = []
    for (category, prompt), runs in grouped.items():
        ttft_values = [run.ttft_ms for run in runs if run.ttft_ms is not None]
        summaries.append(
            PromptSummary(
                category=category,
                prompt=prompt,
                runs=len(runs),
                output_tokens=sum(run.output_tokens for run in runs) / len(runs),
                ttft_ms=(
                    sum(ttft_values) / len(ttft_values) if ttft_values else None
                ),
                tokens_per_second=(
                    sum(run.tokens_per_second for run in runs) / len(runs)
                ),
                total_latency_ms=(
                    sum(run.total_latency_ms for run in runs) / len(runs)
                ),
            )
        )
    return summaries


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    text_parts = []
    for part in content:
        if isinstance(part, dict):
            text = part.get("text")
        else:
            text = getattr(part, "text", None)
        if isinstance(text, str):
            text_parts.append(text)
    return "".join(text_parts)


def run_prompt(
    client: OpenAI,
    model: str,
    category: str,
    prompt: str,
    max_tokens: int,
) -> RunMetrics:
    started_at = time.perf_counter()
    first_content_at: float | None = None
    content_parts = []

    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        content = _content_text(chunk.choices[0].delta.content)
        if content:
            if first_content_at is None:
                first_content_at = time.perf_counter()
            content_parts.append(content)

    finished_at = time.perf_counter()
    elapsed_seconds = finished_at - started_at
    output_tokens = estimate_tokens("".join(content_parts))
    ttft_seconds = (
        first_content_at - started_at if first_content_at is not None else None
    )
    generation_seconds = (
        finished_at - first_content_at if first_content_at is not None else 0.0
    )
    tokens_per_second = (
        output_tokens / generation_seconds if generation_seconds > 0 else 0.0
    )

    return RunMetrics(
        category=category,
        prompt=prompt,
        ttft_ms=ttft_seconds * 1000 if ttft_seconds is not None else None,
        tokens_per_second=tokens_per_second,
        total_latency_ms=elapsed_seconds * 1000,
        output_tokens=output_tokens,
    )


class HardwareMonitor:
    """Track peak system RAM and per-GPU VRAM while prompts are running."""

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._max_ram_used = 0
        self._max_ram_percent = 0.0
        self._gpus: dict[int, dict[str, int | float | str]] = {}
        self._nvidia_smi_found = False

    def __enter__(self) -> HardwareMonitor:
        self._sample()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._sample()

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(GPU_SAMPLE_INTERVAL_SECONDS):
            self._sample()

    def _sample(self) -> None:
        memory = psutil.virtual_memory()
        gpu_stats = self._read_gpu_stats()
        with self._lock:
            self._max_ram_used = max(self._max_ram_used, memory.used)
            self._max_ram_percent = max(self._max_ram_percent, memory.percent)
            if gpu_stats is not None:
                self._nvidia_smi_found = True
                for gpu in gpu_stats:
                    index = int(gpu["index"])
                    previous = self._gpus.get(index)
                    if previous is None:
                        self._gpus[index] = gpu
                    else:
                        previous["memory_used_mib"] = max(
                            int(previous["memory_used_mib"]),
                            int(gpu["memory_used_mib"]),
                        )
                        previous["utilization_percent"] = max(
                            float(previous["utilization_percent"]),
                            float(gpu["utilization_percent"]),
                        )
                        previous["memory_total_mib"] = gpu["memory_total_mib"]
                        previous["name"] = gpu["name"]

    @staticmethod
    def _read_gpu_stats() -> list[dict[str, int | float | str]] | None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None

        if result.returncode != 0:
            return None

        stats = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) != 5:
                continue
            try:
                stats.append(
                    {
                        "index": int(row[0]),
                        "name": row[1].strip(),
                        "memory_total_mib": int(row[2]),
                        "memory_used_mib": int(row[3]),
                        "utilization_percent": float(row[4]),
                    }
                )
            except ValueError:
                continue
        return stats

    def report(self) -> dict[str, object]:
        with self._lock:
            return {
                "cpu": platform.processor() or platform.machine(),
                "logical_cpus": psutil.cpu_count(logical=True) or 0,
                "physical_cpus": psutil.cpu_count(logical=False) or 0,
                "ram_total": psutil.virtual_memory().total,
                "ram_peak_used": self._max_ram_used,
                "ram_peak_percent": self._max_ram_percent,
                "gpus": [dict(gpu) for gpu in self._gpus.values()],
                "nvidia_smi_found": self._nvidia_smi_found,
            }


def _format_mib(value: int) -> str:
    return f"{value / 1024:.1f} GiB"


def _format_ttft(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "N/A"


def _averages(summaries: list[PromptSummary]) -> PromptSummary:
    ttft_values = [summary.ttft_ms for summary in summaries if summary.ttft_ms is not None]
    return PromptSummary(
        category="Overall average",
        prompt="",
        runs=sum(summary.runs for summary in summaries),
        output_tokens=sum(summary.output_tokens for summary in summaries) / len(summaries),
        ttft_ms=sum(ttft_values) / len(ttft_values) if ttft_values else None,
        tokens_per_second=(
            sum(summary.tokens_per_second for summary in summaries) / len(summaries)
        ),
        total_latency_ms=(
            sum(summary.total_latency_ms for summary in summaries) / len(summaries)
        ),
    )


def _render_terminal(
    summaries: list[PromptSummary],
    hardware: dict[str, object],
    model: str,
    base_url: str,
) -> None:
    hardware_table = Table(title="Hardware (peak readings during benchmark)")
    hardware_table.add_column("Component", style="cyan")
    hardware_table.add_column("Details")
    hardware_table.add_row("CPU", str(hardware["cpu"]))
    hardware_table.add_row(
        "CPU cores",
        f"{hardware['physical_cpus']} physical / {hardware['logical_cpus']} logical",
    )
    hardware_table.add_row(
        "System RAM",
        f"{_format_mib(int(hardware['ram_total']) // (1024 * 1024))} total; "
        f"{int(hardware['ram_peak_used']) / (1024**3):.1f} GiB peak used "
        f"({float(hardware['ram_peak_percent']):.1f}%)",
    )
    gpus = hardware["gpus"]
    if gpus:
        for gpu in gpus:
            hardware_table.add_row(
                f"NVIDIA GPU {gpu['index']}",
                f"{gpu['name']}; {gpu['memory_used_mib']} / "
                f"{gpu['memory_total_mib']} MiB peak VRAM; "
                f"{gpu['utilization_percent']:.0f}% peak utilization",
            )
    else:
        hardware_table.add_row(
            "NVIDIA GPU",
            "Not detected (nvidia-smi unavailable or no NVIDIA GPU found)",
        )
    console.print(hardware_table)

    results_table = Table(title=f"Benchmark results — {model} ({base_url})")
    results_table.add_column("Category", style="cyan")
    results_table.add_column("Prompt")
    results_table.add_column("Runs", justify="right")
    results_table.add_column("Approx. tokens", justify="right")
    results_table.add_column("TTFT (ms)", justify="right")
    results_table.add_column("Speed (tok/s)", justify="right")
    results_table.add_column("Total (ms)", justify="right")
    for summary in summaries:
        results_table.add_row(
            summary.category,
            summary.prompt,
            str(summary.runs),
            f"{summary.output_tokens:.1f}",
            _format_ttft(summary.ttft_ms),
            f"{summary.tokens_per_second:.2f}",
            f"{summary.total_latency_ms:.1f}",
        )
    average = _averages(summaries)
    results_table.add_section()
    results_table.add_row(
        average.category,
        "",
        str(average.runs),
        f"{average.output_tokens:.1f}",
        _format_ttft(average.ttft_ms),
        f"{average.tokens_per_second:.2f}",
        f"{average.total_latency_ms:.1f}",
        style="bold green",
    )
    console.print(results_table)


def _markdown_report(
    summaries: list[PromptSummary],
    hardware: dict[str, object],
    model: str,
    base_url: str,
) -> str:
    lines = [
        "# Local LLM Benchmark Report",
        "",
        f"- **Generated:** {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- **Model:** `{model}`",
        f"- **Server:** `{base_url}`",
        "- **Token count:** approximate word-and-punctuation estimate",
        "",
        "## Hardware",
        "",
        "| Component | Details |",
        "| --- | --- |",
        f"| CPU | {hardware['cpu']} |",
        f"| CPU cores | {hardware['physical_cpus']} physical / "
        f"{hardware['logical_cpus']} logical |",
        f"| System RAM | {_format_mib(int(hardware['ram_total']) // (1024 * 1024))} "
        f"total; {int(hardware['ram_peak_used']) / (1024**3):.1f} GiB peak used "
        f"({float(hardware['ram_peak_percent']):.1f}%) |",
    ]
    gpus = hardware["gpus"]
    if gpus:
        for gpu in gpus:
            lines.append(
                f"| NVIDIA GPU {gpu['index']} | {gpu['name']}; "
                f"{gpu['memory_used_mib']} / {gpu['memory_total_mib']} MiB peak "
                f"VRAM; {gpu['utilization_percent']:.0f}% peak utilization |"
            )
    else:
        lines.append(
            "| NVIDIA GPU | Not detected (nvidia-smi unavailable or no NVIDIA GPU found) |"
        )

    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Category | Runs | Approx. output tokens | TTFT (ms) | Speed (tok/s) | Total latency (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for summary in summaries:
        lines.append(
            f"| {summary.category} | {summary.runs} | {summary.output_tokens:.1f} | "
            f"{_format_ttft(summary.ttft_ms)} | {summary.tokens_per_second:.2f} | "
            f"{summary.total_latency_ms:.1f} |"
        )
    average = _averages(summaries)
    lines.append(
        f"| **Overall average** | {average.runs} | {average.output_tokens:.1f} | "
        f"{_format_ttft(average.ttft_ms)} | {average.tokens_per_second:.2f} | "
        f"{average.total_latency_ms:.1f} |"
    )
    lines.append("")
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Benchmark a local OpenAI-compatible LLM server."
    )
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", DEFAULT_API_KEY))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--runs", type=_positive_int, default=1)
    parser.add_argument("--max-tokens", type=_positive_int, default=256)
    parser.add_argument(
        "--category",
        choices=sorted(PROMPTS),
        action="append",
        help="Run only this category; repeat to select multiple categories.",
    )
    parser.add_argument(
        "--export-md",
        nargs="?",
        const="benchmark_report.md",
        default=None,
        metavar="FILENAME",
        help="Write a Markdown report (default filename: benchmark_report.md).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=120)
    categories = args.category or list(PROMPTS)
    results: list[RunMetrics] = []

    try:
        with HardwareMonitor() as monitor:
            for category in categories:
                prompt = PROMPTS[category]
                for run_number in range(1, args.runs + 1):
                    console.print(
                        f"[cyan]Running {category} prompt "
                        f"({run_number}/{args.runs})...[/cyan]"
                    )
                    results.append(
                        run_prompt(
                            client,
                            args.model,
                            category,
                            prompt,
                            args.max_tokens,
                        )
                    )
    except OpenAIError as error:
        console.print(f"[red]API request failed: {error}[/red]", file=sys.stderr)
        return 1

    summaries = summarize_runs(results)
    hardware = monitor.report()
    _render_terminal(summaries, hardware, args.model, args.base_url)

    if args.export_md:
        report_path = Path(args.export_md)
        try:
            report_path.write_text(
                _markdown_report(summaries, hardware, args.model, args.base_url),
                encoding="utf-8",
            )
        except OSError as error:
            console.print(
                f"[red]Could not write report to {report_path}: {error}[/red]",
                file=sys.stderr,
            )
            return 1
        console.print(f"[green]Markdown report written to {report_path}[/green]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
