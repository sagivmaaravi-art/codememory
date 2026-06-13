"""Configuration for a CodeMemory index. Lives at <repo>/.codememory/config.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

INDEX_DIR = ".codememory"

DEFAULT_IGNORES: list[str] = [
    ".git", INDEX_DIR, "__pycache__", ".venv", "venv", "env",
    "node_modules", "dist", "build", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", ".eggs", "*.egg-info",
]

# Extensions indexed by the fallback text parser (real parsing for .py;
# tree-sitter extra unlocks deeper multi-language parsing).
TEXT_EXTENSIONS: set[str] = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".rb", ".php",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".swift", ".kt", ".scala", ".sh",
    ".md", ".rst", ".toml", ".yaml", ".yml", ".json", ".sql",
}


class DecayConfig(BaseModel):
    """Staleness = w_age * age/horizon + w_churn * churn + w_neighbor * neighbor_churn.

    Defaults match the spec formula: min(1.0, (age/365)*0.4 + churn*0.6).
    """
    w_age: float = 0.4
    w_churn: float = 0.6
    w_neighbor: float = 0.0
    horizon_days: int = 365
    # churn saturation: churn_rate = w / (w + saturation) where w is the
    # recency-weighted commit count for a file.
    churn_half_life_days: float = 90.0
    churn_saturation: float = 3.0
    # verdict thresholds
    fresh_below: float = 0.35
    stale_above: float = 0.70
    # extraction-confidence half-life: how fast a heuristic/LLM extraction's
    # *trustworthiness* decays with age (distinct from code staleness).
    confidence_half_life_days: float = 540.0
    # True once `codememory calibrate` has tuned the thresholds to this repo.
    # While False, verdicts are presented with an explicit "uncalibrated" note.
    calibrated: bool = False


class EmbeddingConfig(BaseModel):
    backend: str = "hashing"  # "hashing" (zero-dep) | "sentence-transformers"
    dim: int = 384
    model: str = "sentence-transformers/all-MiniLM-L6-v2"


class LLMConfig(BaseModel):
    provider: str = "none"  # "none" | "ollama" | "anthropic"
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    max_tokens: int = 600
    timeout_s: int = 60


class GitHubConfig(BaseModel):
    enabled: bool = False
    token_env: str = "GITHUB_TOKEN"
    max_prs: int = 100


class CodeMemoryConfig(BaseModel):
    ignore: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORES))
    extensions: list[str] = Field(default_factory=lambda: sorted(TEXT_EXTENSIONS))
    max_file_kb: int = 512
    snippet_chars: int = 1500
    full_reindex_ratio: float = 0.25  # incremental update falls back to full above this
    full_reindex_every: int = 100     # force a full reindex after this many incremental commits
    decay: DecayConfig = Field(default_factory=DecayConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)

    # --- persistence -----------------------------------------------------
    @classmethod
    def config_path(cls, repo: Path) -> Path:
        return Path(repo) / INDEX_DIR / "config.yaml"

    @classmethod
    def load(cls, repo: Path) -> "CodeMemoryConfig":
        p = cls.config_path(repo)
        if p.exists():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            return cls.model_validate(data)
        return cls()

    def save(self, repo: Path) -> Path:
        p = self.config_path(repo)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return p
