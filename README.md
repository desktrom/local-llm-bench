# local-llm-bench

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rich](https://img.shields.io/badge/terminal-Rich-7B2CBF)](https://github.com/Textualize/rich)
[![Local LLM](https://img.shields.io/badge/LLM-local%20%26%20private-2ea44f)](#supported-servers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A lightweight, privacy-first CLI benchmark and VRAM profiler for local language
models exposed through an OpenAI-compatible API. Measure time-to-first-token,
generation speed, total latency, approximate output size, system RAM, and
NVIDIA GPU memory without sending benchmark results to a third party.

## Features

- Streaming measurements for time-to-first-token (TTFT) and generation speed.
- Built-in coding, reasoning, and summary prompts, with repeatable runs.
- Per-GPU NVIDIA VRAM and utilization peak sampling via `nvidia-smi`.
- Peak system RAM sampling with `psutil`; NVIDIA telemetry gracefully reports
  unavailable when no supported GPU is detected.
- Rich terminal tables and an optional Markdown report for sharing results.
- Works with LM Studio, Ollama, llama.cpp, and other OpenAI-compatible servers.

Output token counts are estimates based on words and punctuation, not a model's
tokenizer. Generation speed uses the time from the first non-empty streamed
content delta until the stream ends.

## Supported servers

| Server | Example base URL | Example model |
| --- | --- | --- |
| LM Studio | `http://localhost:1234/v1` | `local-model` |
| Ollama | `http://localhost:11434/v1` | `llama3.2` |
| llama.cpp | `http://localhost:8080/v1` | model name configured by the server |

The endpoint must support OpenAI-compatible streaming chat completions.

## Requirements

- Python 3.10 or newer
- A running OpenAI-compatible local LLM server
- NVIDIA drivers and `nvidia-smi` for NVIDIA VRAM telemetry (optional)

## Setup

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to match your server and model. The defaults target LM Studio:

```dotenv
LLM_BASE_URL=http://localhost:1234/v1
LLM_API_KEY=lm-studio
LLM_MODEL=local-model
```

For Ollama, use its OpenAI-compatible endpoint and the name of a model you have
pulled:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.2
```

The API key is sent only to the configured endpoint. Local servers commonly
ignore it; use the authentication requirements of your own server.

## Usage

Run the three built-in prompt categories:

```bash
python bench.py
```

Average five runs per prompt, cap each response at 512 tokens, and save a
Markdown report:

```bash
python bench.py --runs 5 --max-tokens 512 --export-md
```

Choose a report filename or run selected categories:

```bash
python bench.py --export-md results.md
python bench.py --category coding --category reasoning
```

Override configuration without editing `.env`:

```bash
python bench.py --base-url http://localhost:11434/v1 --api-key ollama --model llama3.2
```

Use `python bench.py --help` to see all options. `--export-md` writes
`benchmark_report.md` when no filename is supplied; the generated report is
ignored by Git by default.

## Example Markdown results

The report includes hardware readings and a results table similar to:

| Category | Runs | Approx. output tokens | TTFT (ms) | Speed (tok/s) | Total latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| coding | 1 | 82.0 | 421.5 | 31.24 | 3098.2 |
| reasoning | 1 | 57.0 | 389.1 | 28.72 | 2372.8 |
| summary | 1 | 49.0 | 402.7 | 34.18 | 1836.6 |
| **Overall average** | 3 | 62.7 | 404.4 | 31.38 | 2435.9 |

Values above are illustrative. Results depend on the server, hardware, model,
and system load.

## Privacy

Prompts and requests are sent only to the base URL you configure. This tool
does not upload telemetry or benchmark reports. Markdown exports contain
hardware and performance metrics; review them before sharing.

## License

MIT. See [LICENSE](LICENSE).
