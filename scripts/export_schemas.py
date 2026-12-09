"""Export versioned JSON schemas (events + API requests) and the OpenAPI document. CI fails if they drift."""
import json
from pathlib import Path

from _common import parse_dt  # noqa: F401
from src.api import schemas as S
from src.api.app import create_app
from src.common.config import Settings
from src.ingestion import contracts as C
from src.knowledge.models import ChatAnswerRequestBody

root = Path(__file__).resolve().parents[1]
out = root / "schemas"
out.mkdir(exist_ok=True)
(out / "events").mkdir(exist_ok=True)
(out / "api").mkdir(exist_ok=True)
events = [C.OutletEvent, C.CustomerEvent, C.MenuItemEvent, C.OrderEvent, C.LoyaltyEvent, C.RewardEvent, C.CampaignEvent,
         C.FeedbackEvent, C.ConsentEvent, C.RecommendationEvent, C.ItemSalesDailyEvent]
for m in events:
    (out / "events" / f"{m.__name__}.v1.json").write_text(json.dumps(m.model_json_schema(), indent=2, sort_keys=True))
(out / "events" / "Event.v1.json").write_text(json.dumps(C.EVENT_ADAPTER.json_schema(), indent=2, sort_keys=True))
reqs = [S.SegmentsScoreRequest, S.ChurnScoreRequest, S.RewardsRankRequest, S.ProductsAffinityRequest, S.AudienceScoreRequest,
        S.UpliftEstimateRequest, S.InsightsQueryRequest, S.IngestRequest, S.PrivacyEraseRequest, S.MenuPerformanceRequest, S.MenuForecastRequest, S.KnowledgeIngestRequest,
        S.KnowledgeReindexRequest, S.KnowledgeRevokeRequest, S.ChatFeedbackRequest, ChatAnswerRequestBody, S.ErrorEnvelope,
        S.ResponseEnvelope]
for m in reqs:
    (out / "api" / f"{m.__name__}.v1.json").write_text(json.dumps(m.model_json_schema(), indent=2, sort_keys=True))
s = Settings.load()
s.data_dir = ""
s.artifact_dir = str(root / "artifacts")
api = create_app(s)
(root / "docs" / "openapi.json").write_text(json.dumps(api.openapi(), indent=2, sort_keys=True))
print(f"exported {len(events) + 1} event schemas, {len(reqs)} API schemas and docs/openapi.json")
