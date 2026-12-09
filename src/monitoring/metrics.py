"""In-process metrics: request counters, latency percentiles, model health, LLM cost. Prometheus text exposition."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager


class Metrics:
    def __init__(self, window: int = 2000) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, float] = defaultdict(float)
        self.latency: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.gauges: dict[str, float] = {}

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self.counters[_key(name, labels)] += value

    def gauge(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self.gauges[_key(name, labels)] = value

    def observe_latency(self, endpoint: str, ms: float) -> None:
        with self._lock:
            self.latency[endpoint].append(ms)

    @contextmanager
    def timer(self, endpoint: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.observe_latency(endpoint, (time.perf_counter() - t) * 1000)

    def percentile(self, endpoint: str, q: float) -> float | None:
        with self._lock:
            xs = sorted(self.latency.get(endpoint, []))
        if not xs:
            return None
        return xs[min(int(q * len(xs)), len(xs) - 1)]

    def record_llm_usage(self, tokens_in: int, tokens_out: int, est_cost_usd: float, tenant_id: str) -> None:
        self.inc("llm_tokens_in_total", tokens_in, tenant=tenant_id)
        self.inc("llm_tokens_out_total", tokens_out, tenant=tenant_id)
        self.inc("llm_cost_usd_total", est_cost_usd, tenant=tenant_id)

    def snapshot(self) -> dict:
        with self._lock:
            lat = {e: {"count": len(v), "p50_ms": _pct(v, .5), "p95_ms": _pct(v, .95)} for e, v in self.latency.items()}
            return {"counters": dict(self.counters), "gauges": dict(self.gauges), "latency": lat}

    def render_prometheus(self) -> str:
        s = self.snapshot()
        lines = [f"kharchify_ml_{k} {v}" for k, v in sorted(s["counters"].items())]
        lines += [f"kharchify_ml_{k} {v}" for k, v in sorted(s["gauges"].items())]
        for e, d in sorted(s["latency"].items()):
            lines.append(f'kharchify_ml_latency_p95_ms{{endpoint="{e}"}} {d["p95_ms"]}')
            lines.append(f'kharchify_ml_requests_observed{{endpoint="{e}"}} {d["count"]}')
        return "\n".join(lines) + "\n"


def _pct(v, q):
    xs = sorted(v)
    return round(xs[min(int(q * len(xs)), len(xs) - 1)], 2) if xs else None


def _key(name: str, labels: dict) -> str:
    if not labels:
        return name
    return name + "{" + ",".join(f'{k}="{labels[k]}"' for k in sorted(labels)) + "}"
