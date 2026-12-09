"""Documentation must not drift from the code."""
import json
from pathlib import Path

from src.features.compute import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def test_feature_catalogue_documents_every_feature():
    text = (ROOT / "docs" / "feature_catalogue.md").read_text()
    missing = [c for c in FEATURE_COLUMNS if c not in text]
    assert not missing, missing


def test_every_endpoint_is_documented_and_in_openapi():
    api = (ROOT / "docs" / "api_spec.md").read_text()
    spec = json.loads((ROOT / "docs" / "openapi.json").read_text())
    for path in spec["paths"]:
        stem = path.split("{")[0].rstrip("/")
        assert stem in api, f"{path} missing from docs/api_spec.md"


def test_required_handoff_documents_exist():
    for f in ("README.md", "docs/data_contract.md", "docs/api_spec.md", "docs/feature_catalogue.md", "docs/runbook.md",
              "docs/security_and_privacy.md", "docs/integration_guide.md", "docs/evaluation_and_experiments.md",
              "docs/benchmark_reelo_petpooja.md", "docs/spec_traceability.md", "docs/model_cards/churn.md",
              "docs/model_cards/segmentation_rules.md", "docs/model_cards/product_affinity.md", "docs/model_cards/reward_ranker.md",
              "docs/model_cards/campaign_models.md", "docs/model_cards/insights_assistant.md",
              "docs/model_cards/knowledge_chatbot.md", "docs/model_cards/menu_insights.md", "docs/data_findings_sales_dishes.md",
              "data/samples/sales.csv", "data/samples/dishes.csv", ".env.example", "Dockerfile", ".github/workflows/ci.yml"):
        assert (ROOT / f).exists(), f


def test_schemas_are_current():
    """schemas/ must match the code (run scripts/export_schemas.py if this fails)."""
    from src.ingestion import contracts as C
    for m in (C.OrderEvent, C.CampaignEvent, C.ConsentEvent, C.RecommendationEvent):
        on_disk = json.loads((ROOT / "schemas" / "events" / f"{m.__name__}.v1.json").read_text())
        assert on_disk == json.loads(json.dumps(m.model_json_schema(), sort_keys=True))
