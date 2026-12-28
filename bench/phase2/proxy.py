"""Local HTTP OpenAI-compatible metering proxy forwarding to OpenRouter.

Every memory wrapper (Mem0, Graphiti, MachineDB+Extractor, pgvector RAG) and the
shared QA answerer/judge sends OpenAI SDK requests through this proxy so that:
  1. Hidden write-path LLM/embedding calls are captured at the wire level.
  2. Bare model names (`gpt-4.1-mini`, `text-embedding-3-small`) map cleanly to
     OpenRouter model IDs (`openai/gpt-4.1-mini`, `openai/text-embedding-3-small`).
  3. Exact prompt tokens, completion tokens, latency, and OpenRouter USD cost
     are attributed per (track, system, phase, endpoint).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Fallback pricing ($ per 1M tokens) if upstream omits `usage.cost`
FALLBACK_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/text-embedding-3-small": (0.02, 0.0),
    "openai/text-embedding-3-large": (0.13, 0.0),
}

MODEL_ALIASES: dict[str, str] = {
    "gpt-4.1-mini": "openai/gpt-4.1-mini",
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4.1-nano": "openai/gpt-4.1-nano",
    "text-embedding-3-small": "openai/text-embedding-3-small",
    "text-embedding-3-large": "openai/text-embedding-3-large",
}


@dataclass
class MeterBucket:
    calls: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_ms: float = 0.0

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        cost_usd: float,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        self.calls += 1
        if error:
            self.errors += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += total_tokens
        self.cost_usd += cost_usd
        self.total_latency_ms += latency_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


class MeteredOpenRouterProxy:
    """Thread-safe local OpenAI-compatible proxy that meters every LLM & embedding request."""

    def __init__(self, api_key: str, *, upstream_base: str = OPENROUTER_BASE_URL) -> None:
        self._api_key = api_key.strip()
        self._upstream_base = upstream_base.rstrip("/")
        self._lock = threading.Lock()
        self._system_phase: dict[str, str] = {}
        self._current_track: str = "default"
        # buckets[(track, system, phase, kind)] -> MeterBucket
        self._buckets: dict[tuple[str, str, str, str], MeterBucket] = {}
        self._http = httpx.Client(
            transport=httpx.HTTPTransport(
                local_address="0.0.0.0",
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            ),
            timeout=httpx.Timeout(120.0, connect=20.0),
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @classmethod
    def from_secret_file(cls, path: str | Path) -> "MeteredOpenRouterProxy":
        key = Path(path).read_text(encoding="utf-8").strip()
        if not key:
            raise ValueError(f"Empty API key in secret file: {path}")
        return cls(key)

    def start(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # silence stdlib HTTP access logs

            def do_POST(self) -> None:
                self.close_connection = True
                proxy._handle_post(self)

            def do_GET(self) -> None:
                self.close_connection = True
                if self.path.rstrip("/").endswith("/health"):
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        class _BacklogThreadingHTTPServer(ThreadingHTTPServer):
            request_queue_size = 128
            allow_reuse_address = True

        self._server = _BacklogThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        self._http.close()

    def set_track(self, track: str) -> None:
        with self._lock:
            self._current_track = track

    def set_system_phase(self, system: str, phase: str) -> None:
        with self._lock:
            self._system_phase[system] = phase

    def base_url_for_system(self, system: str) -> str:
        """URL whose phase is dynamically resolved from set_system_phase(system, ...)."""
        return f"http://127.0.0.1:{self.port}/sys/{system}/v1"

    def base_url_for_tag(self, system: str, phase: str) -> str:
        """URL with a fixed (system, phase) attribution — safe under any concurrency."""
        return f"http://127.0.0.1:{self.port}/tag/{system}/{phase}/v1"

    def _parse_route(self, raw_path: str) -> tuple[str, str, str]:
        path = urlparse(raw_path).path
        parts = [p for p in path.split("/") if p]
        # /sys/<system>/v1/<endpoint...>
        if len(parts) >= 4 and parts[0] == "sys" and parts[2] == "v1":
            system = parts[1]
            with self._lock:
                phase = self._system_phase.get(system, "write")
            endpoint = "/" + "/".join(parts[3:])
            return system, phase, endpoint
        # /tag/<system>/<phase>/v1/<endpoint...>
        if len(parts) >= 5 and parts[0] == "tag" and parts[3] == "v1":
            system = parts[1]
            phase = parts[2]
            endpoint = "/" + "/".join(parts[4:])
            return system, phase, endpoint
        # fallback /v1/<endpoint...>
        if len(parts) >= 2 and parts[0] == "v1":
            return "unknown", "unknown", "/" + "/".join(parts[1:])
        return "unknown", "unknown", path

    def _normalize_model(self, model: str | None) -> str | None:
        if not model:
            return model
        return MODEL_ALIASES.get(model, model)

    def _estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = FALLBACK_PRICING_PER_M.get(model, (0.40, 1.60))
        return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0

    def _record_usage(
        self,
        *,
        system: str,
        phase: str,
        kind: str,
        model: str,
        usage: dict[str, Any] | None,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        usage = usage or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        raw_cost = usage.get("cost")
        cost = float(raw_cost) if raw_cost is not None else self._estimate_cost(model, pt, ct)
        with self._lock:
            track = self._current_track
            key = (track, system, phase, kind)
            bucket = self._buckets.setdefault(key, MeterBucket())
            bucket.record(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=tt,
                cost_usd=cost,
                latency_ms=latency_ms,
                error=error,
            )

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        content_len = int(handler.headers.get("Content-Length", "0"))
        raw_body = handler.rfile.read(content_len) if content_len > 0 else b"{}"
        system, phase, endpoint = self._parse_route(handler.path)
        kind = "embed" if "embedding" in endpoint else "llm"

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            payload = {}

        if isinstance(payload, dict) and "model" in payload:
            payload["model"] = self._normalize_model(payload.get("model"))
        model_name = str(payload.get("model", "")) if isinstance(payload, dict) else ""

        upstream_url = f"{self._upstream_base}{endpoint}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://machinedb.dev/bench",
            "X-Title": "machinedb-bench-phase2",
        }

        t0 = time.perf_counter()
        last_resp: httpx.Response | None = None
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._http.post(upstream_url, headers=headers, json=payload)
                last_resp = resp
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(0.6 * (2**attempt))
                    continue
                break
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(0.6 * (2**attempt))
                    continue
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if last_resp is None:
            self._record_usage(
                system=system,
                phase=phase,
                kind=kind,
                model=model_name,
                usage=None,
                latency_ms=latency_ms,
                error=True,
            )
            err_body = json.dumps({"error": {"message": str(last_err)}}).encode("utf-8")
            handler.send_response(502)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(err_body)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(err_body)
            return

        resp_bytes = last_resp.content
        usage: dict[str, Any] | None = None
        try:
            parsed = last_resp.json()
            if isinstance(parsed, dict):
                usage = parsed.get("usage")
        except Exception:
            pass

        self._record_usage(
            system=system,
            phase=phase,
            kind=kind,
            model=model_name,
            usage=usage,
            latency_ms=latency_ms,
            error=last_resp.status_code >= 400,
        )

        handler.send_response(last_resp.status_code)
        handler.send_header("Content-Type", last_resp.headers.get("Content-Type", "application/json"))
        handler.send_header("Content-Length", str(len(resp_bytes)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(resp_bytes)

    def snapshot_summary(self, track: str | None = None) -> dict[str, Any]:
        """Return nested dict[system][phase_kind] = MeterBucket stats + rollups."""
        with self._lock:
            items = list(self._buckets.items())

        by_system: dict[str, dict[str, Any]] = {}
        for (trk, sys_name, phase, kind), bucket in items:
            if track is not None and trk != track:
                continue
            sys_entry = by_system.setdefault(
                sys_name,
                {
                    "by_bucket": {},
                    "write_llm": MeterBucket(),
                    "write_embed": MeterBucket(),
                    "read_llm": MeterBucket(),
                    "read_embed": MeterBucket(),
                    "answer_llm": MeterBucket(),
                    "judge_llm": MeterBucket(),
                    "operational_total": MeterBucket(),  # write + read + answer (excludes judge)
                },
            )
            bkey = f"{phase}_{kind}"
            cur = sys_entry["by_bucket"].setdefault(bkey, MeterBucket())
            cur.record(
                prompt_tokens=bucket.prompt_tokens,
                completion_tokens=bucket.completion_tokens,
                total_tokens=bucket.total_tokens,
                cost_usd=bucket.cost_usd,
                latency_ms=bucket.total_latency_ms,
                error=False,
            )
            cur.calls = cur.calls - 1 + bucket.calls
            cur.errors += bucket.errors

            # Add to canonical rollup
            if bkey in sys_entry and isinstance(sys_entry[bkey], MeterBucket):
                target: MeterBucket = sys_entry[bkey]
                target.calls += bucket.calls
                target.errors += bucket.errors
                target.prompt_tokens += bucket.prompt_tokens
                target.completion_tokens += bucket.completion_tokens
                target.total_tokens += bucket.total_tokens
                target.cost_usd += bucket.cost_usd
                target.total_latency_ms += bucket.total_latency_ms

            if phase != "judge":
                op: MeterBucket = sys_entry["operational_total"]
                op.calls += bucket.calls
                op.errors += bucket.errors
                op.prompt_tokens += bucket.prompt_tokens
                op.completion_tokens += bucket.completion_tokens
                op.total_tokens += bucket.total_tokens
                op.cost_usd += bucket.cost_usd
                op.total_latency_ms += bucket.total_latency_ms

        out: dict[str, Any] = {}
        for sys_name, entry in by_system.items():
            out[sys_name] = {
                "write_llm": entry["write_llm"].to_dict(),
                "write_embed": entry["write_embed"].to_dict(),
                "read_llm": entry["read_llm"].to_dict(),
                "read_embed": entry["read_embed"].to_dict(),
                "answer_llm": entry["answer_llm"].to_dict(),
                "judge_llm": entry["judge_llm"].to_dict(),
                "operational_total": entry["operational_total"].to_dict(),
                "raw_buckets": {k: v.to_dict() for k, v in entry["by_bucket"].items()},
            }
        return out
