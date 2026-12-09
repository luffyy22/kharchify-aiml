"""Typed settings loaded from configs/default.yaml with environment overrides."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]


class FeatureConfig(BaseModel):
    windows_days: list[int] = [30, 90, 180]
    count_fully_refunded_as_visit: bool = False
    max_data_staleness_hours: int = 72
    snapshot_granularity_minutes: int = 60
    active_lookback_days: int = 180


class SegmentConfig(BaseModel):
    min_orders_for_segmentation: int = 2
    new_customer_days: int = 30
    lapsed_days: int = 120
    at_risk_days: int = 60
    at_risk_min_days: int = 30
    at_risk_gap_multiplier: float = 2.0
    recovered_prior_gap_days: int = 120
    recovered_window_days: int = 45
    vip_spend_percentile: float = 0.80
    vip_min_orders_180d: int = 4
    discount_sensitive_share: float = 0.35
    discount_sensitive_min_orders: int = 3
    active_regular_orders_90d: int = 3


class ChurnConfig(BaseModel):
    supported_horizons: list[int] = [14, 30, 60]
    default_horizon_days: int = 30
    band_medium_min: float = 0.30
    band_high_min: float = 0.60
    min_orders_to_score: int = 2
    observation_step_days: int = 7
    min_train_rows: int = 500
    min_positives: int = 50
    min_negatives: int = 50
    min_improvement_over_baseline: float = 0.01
    embargo_days: Optional[int] = None


class AffinityConfig(BaseModel):
    half_life_days: float = 60
    weight_customer: float = 0.5
    weight_cooccurrence: float = 0.3
    weight_popularity: float = 0.2
    cf_min_orders: int = 5000
    default_top_n: int = 10


class RewardConfig(BaseModel):
    prior_rate: float = 0.10
    smoothing_k: float = 20
    rate_scale_cap: float = 0.5
    fatigue_exposures: int = 3
    objective_cost_weight: dict[str, float] = {"retention": 0.15, "revenue": 0.25, "margin": 0.5}
    segment_reward_prior: dict[str, dict[str, float]] = {}


class CampaignConfig(BaseModel):
    min_arm_size: int = 200
    min_exposed_for_propensity: int = 1000
    min_responders_for_propensity: int = 50
    uplift_min_arm_size: int = 500
    uplift_min_top_bottom_gap: float = 0.02
    srm_p_threshold: float = 0.001
    max_standardized_mean_diff: float = 0.10
    default_margin_rate: float = 0.30
    bootstrap_samples: int = 400
    response_smoothing_k: float = 20


class ApiConfig(BaseModel):
    max_batch_size: int = 500
    max_page_size: int = 200
    rate_limit_per_minute: int = 600
    supported_schema_versions: list[str] = ["1.0"]
    max_request_bytes: int = 2_000_000


class LLMConfig(BaseModel):
    enabled: bool = False
    model: str = "claude-sonnet-5-5"
    max_question_chars: int = 500
    min_sample_size: int = 30
    allowed_roles: list[str] = ["owner", "manager", "analyst"]
    max_tool_calls: int = 3


class MonitoringConfig(BaseModel):
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    max_latency_ms_p95: float = 500
    fairness_max_auc_gap: float = 0.10


class MenuConfig(BaseModel):
    window_days_default: int = 28
    abc_a_share: float = 0.80
    abc_b_share: float = 0.95
    trend_window_days: int = 7
    trend_min_units: int = 10
    trend_change_threshold: float = 0.30
    trend_z: float = 2.0
    forecast_min_days: int = 21
    forecast_min_train_days: int = 14
    forecast_max_horizon: int = 14
    forecast_min_improvement: float = 0.03
    forecast_shrink_k: float = 2.0
    item_forecast_min_days_sold: int = 10
    min_days_for_weekday_pattern: int = 14


class KnowledgeConfig(BaseModel):
    top_k: int = 6
    max_context_chunks: int = 5
    min_score: float = 0.30
    chunk_words: int = 180
    overlap_words: int = 30
    max_question_chars: int = 1000
    answer_cache_ttl_s: int = 300
    max_claims_lifetime_s: int = 900
    max_document_chars: int = 400_000
    enforce_role_module_policy: bool = True
    # role -> {"modules": ["*"] or [...], "max_sensitivity": public|internal|confidential|restricted}
    # EXAMPLE policy from spec 19.4; Kharchify must finalise it. Unknown roles are denied.
    role_policy: dict[str, dict] = {}


class Settings(BaseModel):
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    segments: SegmentConfig = Field(default_factory=SegmentConfig)
    churn: ChurnConfig = Field(default_factory=ChurnConfig)
    affinity: AffinityConfig = Field(default_factory=AffinityConfig)
    rewards: RewardConfig = Field(default_factory=RewardConfig)
    campaigns: CampaignConfig = Field(default_factory=CampaignConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    menu: MenuConfig = Field(default_factory=MenuConfig)
    app_env: str = "development"
    inference_timeout_ms: int = 1500
    model_pins: dict[str, str] = Field(default_factory=dict)   # e.g. {"churn": "churn_hgb_202611201200"}
    claims_secrets: list[str] = Field(default_factory=list, exclude=True)
    ingestion_quarantine_reject_share: float = 0.5
    ingestion_quarantine_min_batch: int = 20
    data_dir: str = str(REPO_ROOT / "data")
    artifact_dir: str = str(REPO_ROOT / "artifacts")
    # token -> {"service": str, "tenants": ["tenant_a", ...] or ["*"]}; loaded from env only.
    service_tokens: dict[str, dict[str, Any]] = Field(default_factory=dict, exclude=True)

    @classmethod
    def load(cls, path: str | os.PathLike | None = None, overrides: dict | None = None) -> "Settings":
        path = path or os.environ.get("KHARCHIFY_ML_CONFIG") or REPO_ROOT / "configs" / "default.yaml"
        data: dict[str, Any] = {}
        if Path(path).exists():
            data = yaml.safe_load(Path(path).read_text()) or {}
        if overrides:
            data = _deep_merge(data, overrides)
        s = cls.model_validate(data)
        if os.environ.get("KHARCHIFY_ML_DATA_DIR"):
            s.data_dir = os.environ["KHARCHIFY_ML_DATA_DIR"]
        if os.environ.get("KHARCHIFY_ML_ARTIFACT_DIR"):
            s.artifact_dir = os.environ["KHARCHIFY_ML_ARTIFACT_DIR"]
        env = os.environ
        s.app_env = env.get("APP_ENV", s.app_env)
        if env.get("MAX_BATCH_CUSTOMERS"):
            s.api.max_batch_size = int(env["MAX_BATCH_CUSTOMERS"])
        if env.get("INFERENCE_TIMEOUT_MS"):
            s.inference_timeout_ms = int(env["INFERENCE_TIMEOUT_MS"])
        if env.get("MODEL_REGISTRY_URI"):
            s.artifact_dir = env["MODEL_REGISTRY_URI"]
        if env.get("SOURCE_EVENT_SCHEMA_VERSION"):
            v = env["SOURCE_EVENT_SCHEMA_VERSION"].lstrip("v")
            s.api.supported_schema_versions = [v if "." in v else v + ".0"]
        for key, name in (("MODEL_CHURN_VERSION", "churn"), ("MODEL_AFFINITY_VERSION", "affinity")):
            if env.get(key):
                s.model_pins[name] = env[key]
        if env.get("KHARCHIFY_CLAIMS_SECRETS"):
            s.claims_secrets = [x for x in env["KHARCHIFY_CLAIMS_SECRETS"].split(",") if x]
        # Safety switches that must never be relaxed
        if env.get("TENANT_ISOLATION_ENFORCED", "true").lower() != "true":
            raise ValueError("TENANT_ISOLATION_ENFORCED must be true; cross-tenant operation is not supported")
        if env.get("PII_LOGGING_ENABLED", "false").lower() == "true":
            raise ValueError("PII_LOGGING_ENABLED=true is not supported; payloads are never logged")
        if env.get("FEATURE_STORE_MODE", "batch") != "batch":
            raise ValueError("only FEATURE_STORE_MODE=batch is implemented")
        tokens = os.environ.get("KHARCHIFY_ML_SERVICE_TOKENS")
        if tokens:
            s.service_tokens = json.loads(tokens)
        return s

    def config_hash(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
