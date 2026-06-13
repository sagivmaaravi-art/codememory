"""CodeMemory — local-first tribal-knowledge memory for codebases.

Public API:
    CodeMemory.init(repo)  -> build the index
    CodeMemory.open(repo)  -> attach to an existing index
    cm.query("Why ...?")   -> QueryResult (decisions + code, with verdicts)
    cm.status() / cm.onboard() / cm.update() / cm.decisions()
"""
from .models import ChangeEvent, CodeNode, ContextLink, DecisionKind, DecisionNode
from .query.engine import QueryResult
from .storage.index_manager import CodeMemory, IngestStats
from .utils.config import CodeMemoryConfig

__version__ = "0.2.0"
__all__ = [
    "CodeMemory", "CodeMemoryConfig", "IngestStats", "QueryResult",
    "CodeNode", "DecisionNode", "DecisionKind", "ChangeEvent", "ContextLink",
    "__version__",
]
