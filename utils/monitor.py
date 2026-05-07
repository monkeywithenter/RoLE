#!/usr/bin/env python3
from __future__ import annotations

"""vLLM proxy + JSONL logger + TUI monitor.

Usage:
    python3 main.py                          # proxy localhost:8080 → vLLM :8020
    python3 main.py --listen 8100 --vllm localhost:9001
    python3 main.py --no-tui                # proxy only, no TUI

Client calls:
    curl http://localhost:8080/v1/chat/completions \
        -H "X-Session-ID: user-abc" \
        -d '{"model":"...","messages":[...],...}'

Logs: requests are written to log/requests-YYYY-MM-DD.jsonl
"""

import argparse
import http.client
import json
import os
import re
import sys
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import urlopen

VLLM_METRICS_URL = os.environ.get("VLLM_METRICS_URL", "http://localhost:8020/metrics")
VLLM_MODELS_URL = os.environ.get("VLLM_MODELS_URL", "http://localhost:8020/v1/models")
LOG_DIR = Path(os.environ.get("VLLM_LOG_DIR", str(Path(__file__).parent.parent / "logs")))
MAX_MODEL_LEN = 0
_CONTEXT_CACHE = {"value": 0, "ts": 0}

# ── JSONL logger ──────────────────────────────────────────────────────────────

class SessionStore:
    """Writes each request to a daily JSONL log file — no in-memory accumulation."""

    def __init__(self):
        pass

    def record(self, session_id: str, model: str, usage: dict, stream: bool = False):
        """Persist request to JSONL log only — no in-memory accumulation."""
        ts = time.time()
        entry = {
            "ts": ts,
            "ts_iso": datetime.fromtimestamp(ts).isoformat(),
            "session_id": session_id,
            "model": model,
            "prompt_tokens": usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
            "completion_tokens": usage.get("completion_tokens") or usage.get("output_tokens") or 0,
            "total_tokens": usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0)) or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)),
            "stream": stream,
        }

        # Write to JSONL log file (one per day)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_file = LOG_DIR / f"requests-{datetime.fromtimestamp(ts).strftime('%Y-%m-%d')}.jsonl"
            with open(log_file, "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass


store = SessionStore()


class ProxyHTTPRequestHandler(BaseHTTPRequestHandler):
    """HTTP proxy: forward to vLLM, intercept usage for session tracking."""

    proxy_vllm_host = "localhost"
    proxy_vllm_port = 8020
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        """Wrap the base handler to suppress connection-reset noise on stderr."""
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass

    def _json_response(self, status: int, data):
        result = json.dumps(data, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(result))
        self.end_headers()
        self.wfile.write(result)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        session_id = self.headers.get("X-Session-ID") or "anonymous"
        content_type = self.headers.get("Content-Type", "")

        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            data = {}

        model = data.get("model", "unknown")
        is_stream = data.get("stream", False)

        # Inject stream_options so vLLM returns usage in the last SSE event
        if is_stream:
            data.setdefault("stream_options", {"include_usage": True})
            body = json.dumps(data).encode()

        try:
            conn = http.client.HTTPConnection(
                self.__class__.proxy_vllm_host,
                self.__class__.proxy_vllm_port,
                timeout=300,
            )
            conn.request("POST", self.path, body=body, headers={"Content-Type": content_type})
            resp = conn.getresponse()

            status = resp.status
            resp_headers = resp.getheaders()

            if is_stream:
                # Send headers to client first
                self.send_response(status)
                for k, v in resp_headers:
                    if k.lower() not in ("transfer-encoding", "content-length"):
                        self.send_header(k, v)
                self.end_headers()

                # Stream SSE events, forward to client, collect usage
                buffer = b""
                final_usage = {}

                try:
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        buffer += chunk
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            line_str = line.decode(errors="replace").rstrip("\r")

                            if line_str.startswith("data: "):
                                data_json = line_str[6:]
                                if data_json.strip() == "[DONE]":
                                    self.wfile.write(line + b"\n")
                                    self.wfile.flush()
                                    break
                                else:
                                    try:
                                        parsed = json.loads(data_json)
                                        if parsed.get("usage"):
                                            final_usage = parsed["usage"]
                                    except json.JSONDecodeError:
                                        pass

                            try:
                                self.wfile.write(line + b"\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                break

                    # Handle remaining buffer
                    if buffer.strip():
                        line_str = buffer.decode(errors="replace").strip()
                        if line_str.startswith("data: "):
                            try:
                                parsed = json.loads(line_str[6:])
                                if parsed.get("usage"):
                                    final_usage = parsed["usage"]
                            except json.JSONDecodeError:
                                pass

                    store.record(session_id, model, final_usage, stream=True)

                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    self.close_connection = True

            else:
                resp_body = resp.read()

                try:
                    resp_json = json.loads(resp_body)
                    store.record(session_id, model, resp_json.get("usage") or {}, stream=False)
                except (json.JSONDecodeError, KeyError):
                    pass

                self.send_response(status)
                for k, v in resp_headers:
                    if k.lower() != "transfer-encoding":
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(resp_body)

            conn.close()

        except Exception as e:
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            body_err = json.dumps({"error": str(e)}).encode()
            self.send_header("Content-Length", len(body_err))
            self.end_headers()
            self.wfile.write(body_err)

    def do_GET(self):
        if self.path == "/sessions":
            self._json_response(200, [])

        elif self.path.startswith("/sessions/"):
            self._json_response(404, {"error": "not available — use JSONL logs"})

        elif self.path == "/recent":
            self._json_response(200, [])

        elif self.path in ("/metrics", "/health", "/v1/models"):
            try:
                conn = http.client.HTTPConnection(
                    self.__class__.proxy_vllm_host,
                    self.__class__.proxy_vllm_port,
                    timeout=5,
                )
                conn.request("GET", self.path)
                resp = conn.getresponse()
                body = resp.read()
                self.send_response(resp.status)
                # Set Content-Length for HTTP/1.1 keep-alive
                self.send_header("Content-Length", len(body))
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "content-length"):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                conn.close()
            except Exception as e:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                err = json.dumps({"error": str(e)}).encode()
                self.send_header("Content-Length", len(err))
                self.end_headers()
                self.wfile.write(err)

        else:
            self.send_response(404)
            self.end_headers()

# ── TUI Monitor ───────────────────────────────────────────────────────────────

def nvidia_smi() -> list[dict]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        return []
    gpus = []
    for line in out.split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        gpus.append({
            "name": parts[0],
            "mem_used": float(parts[1]),
            "mem_total": float(parts[2]),
            "temp": float(parts[3]),
            "power": float(parts[4]),
        })
    return gpus


def fetch_vllm_metrics() -> dict:
    try:
        with urlopen(VLLM_METRICS_URL, timeout=3) as resp:
            text = resp.read().decode()
    except Exception:
        return {}

    kv_cache = 0.0
    model = "(unknown)"
    kv_cache_dtype = "N/A"
    running = 0
    waiting = 0
    prompt_total = 0.0
    gen_total = 0.0

    for line in text.split("\n"):
        if line.startswith("#") or not line.strip() or " " not in line:
            continue
        metric, val_str = line.rsplit(" ", 1)
        try:
            val = float(val_str)
        except ValueError:
            continue

        if "kv_cache_usage_perc" in metric or "gpu_cache_usage_perc" in metric:
            kv_cache = val * 100
            m = re.search(r'model_name="([^"]*)"', metric)
            if m:
                model = m.group(1)
        elif "cache_config_info" in metric:
            m = re.search(r'cache_dtype="([^"]*)"', metric)
            if m:
                kv_cache_dtype = m.group(1)
        elif "num_requests_running" in metric:
            running = int(val)
        elif "num_requests_waiting" in metric:
            waiting = int(val)
        elif metric.startswith("vllm:prompt_tokens_total{"):
            prompt_total = val
        elif metric.startswith("vllm:generation_tokens_total{"):
            gen_total = val

    return {
        "kv_cache": kv_cache,
        "model": model,
        "kv_cache_dtype": kv_cache_dtype,
        "running": running,
        "waiting": waiting,
        "prompt_total": prompt_total,
        "gen_total": gen_total,
    }


def _bar(value: float, maximum: float, width: int = 30) -> str:
    if maximum <= 0:
        return "░" * width
    filled = max(0, min(int(value / maximum * width), width))
    return f"\033[92m{'█' * filled}\033[0m\033[90m{'░' * (width - filled)}\033[0m"


def _bar_gradient(stops: list[tuple[float, tuple[int, int, int]]], fill: float, width: int) -> str:
    """Build a per-character gradient bar using ANSI truecolor."""
    filled = max(0, min(int(fill * width), width))
    parts: list[str] = []
    for i in range(filled):
        t = i / width if width > 0 else 0
        for b in range(len(stops) - 1):
            if stops[b][0] <= t <= stops[b + 1][0]:
                r = int(stops[b][1][0] + (stops[b + 1][1][0] - stops[b][1][0]) * (t - stops[b][0]) / (stops[b + 1][0] - stops[b][0]))
                g = int(stops[b][1][1] + (stops[b + 1][1][1] - stops[b][1][1]) * (t - stops[b][0]) / (stops[b + 1][0] - stops[b][0]))
                b_ = int(stops[b][1][2] + (stops[b + 1][1][2] - stops[b][1][2]) * (t - stops[b][0]) / (stops[b + 1][0] - stops[b][0]))
                parts.append(f"\x1b[38;2;{r};{g};{b_}m█")
                break
    empty = "\x1b[90m" + "░" * (width - filled)
    return "".join(parts) + empty + "\x1b[0m"


_MEM_STOPS = [
    (0, (140, 255, 140)),
    (1, (0, 160, 0)),
]

_CTX_STOPS = [
    (0, (0, 200, 0)),
    (1, (255, 50, 50)),
]

_TEMP_STOPS = [
    (0, (50, 100, 255)),
    (0.5, (255, 220, 50)),
    (1, (255, 50, 50)),
]

_PWR_STOPS = [
    (0, (0, 0, 0)),
    (0.25, (60, 0, 90)),
    (0.5, (140, 10, 80)),
    (0.75, (230, 100, 30)),
    (1, (255, 255, 180)),
]


def _bar_mem(value: float, maximum: float, width: int = 35) -> str:
    return _bar_gradient(_MEM_STOPS, value / maximum if maximum > 0 else 0, width)


def _bar_temp(temp: float, width: int = 35) -> str:
    return _bar_gradient(_TEMP_STOPS, temp / 100, width)


def _bar_power(power: float, maximum: float = 450, width: int = 35) -> str:
    return _bar_gradient(_PWR_STOPS, power / maximum if maximum > 0 else 0, width)


def _fmt(n: float, decimals: int = 1) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.{decimals}f}M"
    if n >= 1_000:
        return f"{n / 1_000:.{decimals}f}K"
    return f"{n:.0f}"


def fetch_max_model_len() -> int:
    global MAX_MODEL_LEN
    if MAX_MODEL_LEN > 0:
        return MAX_MODEL_LEN
    try:
        with urlopen(VLLM_MODELS_URL, timeout=5) as resp:
            data = json.loads(resp.read())
        if data.get("data"):
            MAX_MODEL_LEN = data["data"][0].get("max_model_len", 0)
    except Exception:
        pass
    return MAX_MODEL_LEN


def max_recent_context() -> int:
    """Return total_tokens from the most recent JSONL entry, 5-second cache."""
    global _CONTEXT_CACHE
    now = time.time()
    if now - _CONTEXT_CACHE["ts"] < 5 and _CONTEXT_CACHE["value"] > 0:
        return _CONTEXT_CACHE["value"]
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        log_file = LOG_DIR / f"requests-{today}.jsonl"
        if not log_file.exists():
            _CONTEXT_CACHE = {"value": 0, "ts": now}
            return 0
        lines = log_file.read_text().strip().split("\n")
        if lines and lines[-1].strip() == "":
            lines = lines[:-1]
        if not lines:
            _CONTEXT_CACHE = {"value": 0, "ts": now}
            return 0
        try:
            entry = json.loads(lines[-1])
            tokens = entry.get("total_tokens", 0)
        except json.JSONDecodeError:
            tokens = 0
        _CONTEXT_CACHE = {"value": tokens, "ts": now}
        return tokens
    except Exception:
        _CONTEXT_CACHE = {"value": 0, "tps": 0, "ts": now}
        return (0, 0)


def run_tui_loop(listen_addr: str, vllm_addr: str, stop_event):
    """Run TUI refresh loop in a background thread."""
    # Save cursor before any TUI output — cleanup restores here and clears to EOF
    print("\033[s", end="", flush=True)
    run_tui_loop._max_lines = 0
    run_tui_loop._prev_gen_total = None

    try:
        while not stop_event.is_set():
            gpus = nvidia_smi()
            metrics = fetch_vllm_metrics()
            fetch_max_model_len()
            ctx = max_recent_context()
            gen_total = metrics.get("gen_total", 0)
            if run_tui_loop._prev_gen_total is not None:
                tps = gen_total - run_tui_loop._prev_gen_total
            else:
                tps = 0
            run_tui_loop._prev_gen_total = gen_total

            lines = []
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"\033[1mvLLM Proxy Monitor  {now}\033[0m")
            lines.append("")

            for i, g in enumerate(gpus):
                lines.append(f" \033[1mGPU {i}:\033[0m \033[36m{g['name']}\033[0m")
                lines.append(f" Mem  {_bar_mem(g['mem_used'], g['mem_total'])}  {g['mem_used'] / 1024:4.1f} / {g['mem_total'] / 1024:4.1f} GiB")
                lines.append(f" Temp {_bar_temp(g['temp'])}  {g['temp']:.0f}°C")
                lines.append(f" Pwr  {_bar_power(g['power'])}  {g['power']:.0f}W / 450W")
                lines.append("")

            lines.append(f" \033[1mModel:\033[0m \033[36m{metrics.get('model', 'N/A')}\033[0m  \033[90m(kv: {metrics.get('kv_cache_dtype', 'N/A')})\033[0m")
            lines.append(f" \033[1mContext \033[0m  {_bar(ctx if MAX_MODEL_LEN > 0 else 0, MAX_MODEL_LEN if MAX_MODEL_LEN > 0 else 1)}  {ctx / MAX_MODEL_LEN * 100 if MAX_MODEL_LEN > 0 else 0:.1f}% ({_fmt(MAX_MODEL_LEN, 0)})")
            lines.append(f" \033[1mKV Cache\033[0m  {_bar(metrics.get('kv_cache', 0), 100)}  {metrics.get('kv_cache', 0):.1f}%")
            lines.append(f" \033[1mQueue:\033[0m  Running: \033[92m{metrics.get('running', 0)}\033[0m   Waiting: \033[93m{metrics.get('waiting', 0)}\033[0m   TPS: \033[35m{tps:.1f}\033[0m tok/s")
            lines.append("")
            lines.append(f"\033[90mCtrl+C to stop\033[0m")

            num_lines = len(lines)

            # First render: just print. Subsequent: move cursor up, overwrite.
            if not hasattr(run_tui_loop, "_printed"):
                print("\n".join(lines), flush=True)
                run_tui_loop._printed = True
                run_tui_loop._last_lines = num_lines
                run_tui_loop._max_lines = num_lines
            else:
                # Move cursor up to the start of the previous frame
                print(f"\033[{run_tui_loop._last_lines}A", end="", flush=True)
                print("\n".join(lines), flush=True)
                # Erase leftover lines if previous frame was longer
                leftover = run_tui_loop._last_lines - num_lines
                if leftover > 0:
                    for _ in range(leftover):
                        print("\033[2K", flush=True)
                    print(f"\033[{leftover}F", end="", flush=True)
                run_tui_loop._last_lines = num_lines
                run_tui_loop._max_lines = max(run_tui_loop._max_lines, num_lines)

            stop_event.wait(1)
    finally:
        # Restore to pre-TUI position, clear all TUI output to EOF
        print("\033[u\033[0J\n", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_addr(addr: str):
    if ":" not in addr:
        return ("0.0.0.0", int(addr))
    host, port = addr.rsplit(":", 1)
    return (host, int(port))


def main():
    parser = argparse.ArgumentParser(description="vLLM Proxy + Session Token Tracker")
    parser.add_argument("--listen", default="localhost:8080", help="Listen address (default: localhost:8080)")
    parser.add_argument("--vllm", default="localhost:8020", help="vLLM address (default: localhost:8020)")
    parser.add_argument("--no-tui", action="store_true", help="Disable TUI monitor (proxy only)")
    args = parser.parse_args()

    listen_host, listen_port = parse_addr(args.listen)
    vllm_host, vllm_port = parse_addr(args.vllm)

    # Configure the handler class
    ProxyHTTPRequestHandler.proxy_vllm_host = vllm_host
    ProxyHTTPRequestHandler.proxy_vllm_port = vllm_port

    server = HTTPServer((listen_host, listen_port), ProxyHTTPRequestHandler)
    server.daemon_threads = True

    print()

    if not args.no_tui:
        stop_event = threading.Event()

        tui_thread = threading.Thread(
            target=run_tui_loop,
            args=(f"{listen_host}:{listen_port}", f"{vllm_host}:{vllm_port}", stop_event),
            daemon=False,
        )
        tui_thread.start()

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            stop_event.set()
            tui_thread.join(timeout=2)
            server.shutdown()
            server.server_close()
            sys.stdout.flush()
            return
    else:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            server.shutdown()
            server.server_close()
            return


if __name__ == "__main__":
    main()
