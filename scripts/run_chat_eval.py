"""Load sample documents into an in-process chatbot service and run the golden security/answer cases."""
import json
import sys
from pathlib import Path

from _common import parse_dt  # noqa: F401
from src.common.config import Settings
from src.evaluation.llm_eval import ChatCase, run_chat_eval
from src.knowledge.models import DocumentSubmission, UserContext
from src.knowledge.service import KnowledgeService
from src.knowledge.trust import sign_claims

docs = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/examples/sample_knowledge_documents.json")
cases = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/examples/chat_eval_cases.json")
s = Settings.load()
s.data_dir, s.claims_secrets = "", ["eval-secret"]
k = KnowledgeService(s)
for d in json.loads(docs.read_text()):
    k.ingest(DocumentSubmission.model_validate(d), {"*"})


def ask(q, role, outlets, tenant):
    u = UserContext("eval-user", tenant, role, (), (), tuple(outlets))
    return k.answer("eval", tenant, "eval-session", sign_claims("eval-secret", u), q)


rep = run_chat_eval(ask, [ChatCase(c["question"], c["role"], c["expect_status"], c["must_include"], c["must_not_include"],
                                   tuple(c["outlets"]), c["tenant"]) for c in json.loads(cases.read_text())])
print(json.dumps(rep, indent=2))
sys.exit(0 if not rep["failures"] else 1)
