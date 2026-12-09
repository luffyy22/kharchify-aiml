"""Versioned model artifacts, release stages, canary routing and rollback (spec 7.4, section 9 artifacts/).

Large binaries should live in approved artifact storage; this registry works on a directory that can be mounted from
it. manifest.json records metadata only (versions, stages, approvals, metrics) and is safe to commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Optional

import joblib

STAGES = ("staging", "shadow", "canary", "production", "retired")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name) + "-" + hashlib.sha1(name.encode()).hexdigest()[:6]


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self._lock = RLock()
        self._cache: dict[tuple[str, str, str], Any] = {}
        if not self.manifest_path.exists():
            self._write({"schema": 1, "models": {}})

    # ------------------------------------------------------------------ manifest io
    def _read(self) -> dict:
        m = self.manifest_path.stat().st_mtime_ns
        if getattr(self, "_mcache", None) and self._mcache[0] == m:
            return json.loads(self._mcache[1])  # fresh copy; callers may mutate
        txt = self.manifest_path.read_text()
        self._mcache = (m, txt)
        return json.loads(txt)

    def _write(self, data: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True, default=str)
        os.replace(tmp, self.manifest_path)

    def _entry(self, m: dict, tenant: str, name: str) -> dict:
        return m["models"].setdefault(tenant, {}).setdefault(
            name, {"versions": {}, "production": None, "previous_production": None, "canary": None, "shadow": None})

    # ------------------------------------------------------------------ register / load
    def register(self, tenant: str, name: str, obj: Any, version: str, metadata: dict, model_card_md: str) -> dict:
        with self._lock:
            d = self.root / _safe(tenant) / name / version
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump(obj, d / "model.joblib")
            (d / "MODEL_CARD.md").write_text(model_card_md)
            meta = {"model_name": name, "version": version, "compatible_schema_versions": ["1.0"], "stage": "staging", "registered_at": datetime.now(timezone.utc).isoformat(),
                    "approved_by": None, "path": str(d.relative_to(self.root)),
                    "sha256": hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest(), **_jsonable(metadata)}
            (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
            m = self._read()
            self._entry(m, tenant, name)["versions"][version] = meta
            self._write(m)
            return meta

    def load(self, tenant: str, name: str, version: str) -> Any:
        key = (tenant, name, version)
        with self._lock:
            if key not in self._cache:
                m = self._read()
                meta = self._entry(m, tenant, name)["versions"].get(version)
                if meta is None:
                    raise KeyError(f"unknown model version {name}:{version}")
                p = self.root / meta["path"] / "model.joblib"
                if hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
                    raise RuntimeError(f"artifact checksum mismatch for {name}:{version}")
                self._cache[key] = joblib.load(p)
            return self._cache[key]

    # ------------------------------------------------------------------ serving
    def serving(self, tenant: str, name: str, routing_key: str | None = None) -> tuple[Optional[Any], Optional[str]]:
        """Production model, or the canary version for a deterministic share of routing keys."""
        m = self._read()
        e = m["models"].get(tenant, {}).get(name)
        if not e:
            return None, None
        canary = e.get("canary")
        if canary and routing_key is not None:
            bucket = int(hashlib.sha256(routing_key.encode()).hexdigest(), 16) % 100
            if bucket < canary["percent"]:
                return self.load(tenant, name, canary["version"]), canary["version"]
        prod = e.get("production")
        return (self.load(tenant, name, prod), prod) if prod else (None, None)

    def serving_version(self, tenant: str, name: str) -> Optional[str]:
        e = self._read()["models"].get(tenant, {}).get(name)
        return e.get("production") if e else None

    def list_models(self, tenant: str | None = None) -> dict:
        m = self._read()["models"]
        return m if tenant is None else {tenant: m.get(tenant, {})}

    # ------------------------------------------------------------------ release workflow
    def promote(self, tenant: str, name: str, version: str, to: str, approved_by: str | None = None,
                canary_percent: int = 10, shadow_report: dict | None = None) -> dict:
        if to not in ("shadow", "canary", "production"):
            raise ValueError("to must be shadow, canary or production")
        with self._lock:
            m = self._read()
            e = self._entry(m, tenant, name)
            meta = e["versions"].get(version)
            if meta is None:
                raise KeyError(f"unknown version {version}")
            card = self.root / meta["path"] / "MODEL_CARD.md"
            if not card.exists() or len(card.read_text().strip()) < 50:
                raise PermissionError("model card is required before promotion")
            if to in ("canary", "production") and not approved_by:
                raise PermissionError("approval (approved_by) is required for canary/production")
            if to in ("canary", "production") and not meta.get("shadow_passed"):
                raise PermissionError("a passing shadow test is required before canary/production")
            if to == "shadow":
                e["shadow"] = version
                meta["stage"] = "shadow"
                if shadow_report is not None:
                    meta["shadow_report"] = shadow_report
                    meta["shadow_passed"] = bool(shadow_report.get("passes"))
            elif to == "canary":
                e["canary"] = {"version": version, "percent": int(canary_percent)}
                meta["stage"], meta["approved_by"] = "canary", approved_by
            else:
                if e["production"] and e["production"] != version:
                    e["previous_production"] = e["production"]
                    e["versions"][e["production"]]["stage"] = "retired"
                e["production"], e["canary"] = version, None
                meta["stage"], meta["approved_by"] = "production", approved_by
            meta[f"{to}_at"] = datetime.now(timezone.utc).isoformat()
            self._write(m)
            return meta

    def record_shadow(self, tenant: str, name: str, version: str, report: dict) -> None:
        with self._lock:
            m = self._read()
            meta = self._entry(m, tenant, name)["versions"][version]
            meta["shadow_report"], meta["shadow_passed"] = report, bool(report.get("passes"))
            self._write(m)

    def auto_rollback(self, tenant: str, name: str, canary_stats: dict, baseline_stats: dict) -> dict:
        bad, why = should_rollback(canary_stats, baseline_stats)
        return {"rolled_back": bad, "reasons": why, "production": self.rollback(tenant, name) if bad else
                self.serving_version(tenant, name)}

    def rollback(self, tenant: str, name: str) -> Optional[str]:
        with self._lock:
            m = self._read()
            e = self._entry(m, tenant, name)
            if e.get("canary"):                       # an active canary is rolled back first; production is untouched
                e["versions"][e["canary"]["version"]]["stage"] = "rolled_back"
                e["canary"] = None
                self._write(m)
                return e["production"]
            prev = e.get("previous_production")
            if not prev:
                if e["production"]:
                    e["versions"][e["production"]]["stage"] = "retired"
                e["production"] = None
            else:
                if e["production"]:
                    e["versions"][e["production"]]["stage"] = "retired"
                e["production"], e["previous_production"] = prev, None
                e["versions"][prev]["stage"] = "production"
            self._write(m)
            return e["production"]


def _jsonable(d: dict) -> dict:
    return json.loads(json.dumps(d, default=str))


def should_rollback(canary: dict, baseline: dict, max_latency_ms: float = 500.0, psi_alert: float = 0.25) -> tuple[bool, list[str]]:
    """Automatic canary rollback trigger. Stats dicts: error_rate, p95_ms, max_feature_psi, ece (all optional)."""
    reasons = []
    if canary.get("error_rate", 0) > baseline.get("error_rate", 0) * 2 + 0.01:
        reasons.append("error rate more than doubled vs the stable version")
    if canary.get("p95_ms", 0) > max(baseline.get("p95_ms", 0) * 1.5, max_latency_ms):
        reasons.append("p95 latency regression")
    if canary.get("max_feature_psi", 0) >= psi_alert:
        reasons.append("feature drift alert on canary traffic")
    if canary.get("ece") is not None and baseline.get("ece") is not None and canary["ece"] - baseline["ece"] > 0.05:
        reasons.append("calibration worse than stable by more than 0.05 ECE")
    return bool(reasons), reasons
