# RoLE

Run open-source LLMs on local consumer GPU engine (RoLE) — deployment, benchmarking and powering Agent workflows.

## Supported Models

Currently, RoLE supports the following models:

| Model | Version | KV Cache | TPS (Narr/Code) | Context Length |
| :---: | :---: | :---: | :---: | :---: |
| **qwen3.6-27b** | int4-AutoRound | fp8 | 51 / 65 | 82K |

## Prerequisites

Clone the repository to your local machine:

```bash
git clone https://github.com/monkeywithenter/RoLE.git role
cd role
```

## Environment

### 1. Synchronize

Use `uv` to align Python environment and dependencies.

```bash
uv sync
```

> **Note:** If the official PyPI source is slow or inaccessible, you can modify the `[[tool.uv.index]]` section in `pyproject.toml`.

### 2. Setup

Configure the environment and download the required model weights and patches.

```bash
bash scripts/setup.sh qwen3.6-27b
```

> **Note:** If the official Hugging Face source fails, you can modify [`HF_ENDPOINT`](scripts/setup.sh#L32) in `scripts/setup.sh` to switch the mirror.

## Launch

Start the optimized vLLM container:

```bash
bash scripts/launch.sh
```

Once launched, the API endpoint is available at:
**http://localhost:8020**

## Monitor

RoLE provides a real-time monitor to track GPU status and inference performance:

```bash
uv run utils/monitor.py
```

This tool allows you to monitor:
- **GPU Metrics**: VRAM usage, temperature, and load.
- **Inference Stats**: Current session context length, TPS (Tokens Per Second), etc.

## Credits

Special thanks to [club-3090](https://github.com/noonghunna/club-3090) for the inspiration and foundation of this project.
