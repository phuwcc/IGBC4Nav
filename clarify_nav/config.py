"""Configuration dataclasses, YAML loading and a stable config hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
FROZEN_PARAMS = REPO_ROOT / "data" / "frozen_params.yaml"

#: Attributes that can be asked about, in canonical order (also the IG tie-break order).
ATTRIBUTES: tuple[str, ...] = ("type", "area", "landmark")


@dataclass(frozen=True)
class GroundingParams:
    """Parameters of the TF-IDF + alias grounder."""

    ngram_min: int = 2
    ngram_max: int = 4
    alias_bonus: float = 0.3
    attr_bonus: float = 0.25
    min_match: float = 0.45
    T: float = 0.1
    max_candidates: int = 5
    cand_margin: float = 0.35

    def __post_init__(self) -> None:
        if self.T <= 0:
            raise ValueError("temperature T must be > 0")


@dataclass(frozen=True)
class LLMGroundingParams:
    """Turns LLM relevance scores (0-10, divided by 10) into candidates and a belief."""

    min_match: float = 0.45
    T: float = 0.1
    max_candidates: int = 5
    cand_margin: float = 0.35

    def __post_init__(self) -> None:
        if self.T <= 0:
            raise ValueError("temperature T must be > 0")


@dataclass(frozen=True)
class LLMParams:
    """LLM endpoint. The key itself is never stored, only the name of its environment variable."""

    provider: str = "openai_compat"  # openai_compat | anthropic
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    temperature: float | None = None  # None = not sent (the Claude API rejects it)
    seed: int | None = None
    effort: str | None = None
    max_tokens: int = 1200
    max_regen: int = 2
    timeout_s: float = 120.0


@dataclass(frozen=True)
class PolicyParams:
    """Parameters of the decision loop (tau, delta, eps are tuned on dev).

    Temperatures belong to the score source (TF-IDF or LLM), see the grounding parameters.
    """

    tau: float = 0.8
    delta: float = 0.05
    eps: float = 0.1
    max_turns: int = 2
    split_min: float = 0.05

    def __post_init__(self) -> None:
        if not self.eps > 0:
            raise ValueError("model eps must be > 0")


@dataclass(frozen=True)
class ExecutorParams:
    """Goal executor selection. ``sim`` and ``real`` share Nav2Executor; only config differs."""

    kind: str = "fake"  # fake | sim | real
    namespace: str = ""
    use_sim_time: bool = False
    map_frame: str = "map"
    map_file: str = ""
    action_name: str = "navigate_to_pose"
    server_wait_s: float = 10.0
    timeout_s: float = 120.0
    domain_id: int = 0
    limits: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    """Top-level configuration."""

    grounding: GroundingParams = field(default_factory=GroundingParams)
    llm_grounding: LLMGroundingParams = field(default_factory=LLMGroundingParams)
    policy: PolicyParams = field(default_factory=PolicyParams)
    llm: LLMParams = field(default_factory=LLMParams)
    executor: ExecutorParams = field(default_factory=ExecutorParams)
    attributes: tuple[str, ...] = ATTRIBUTES
    map_path: str = "data/places.yaml"

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict view (JSON serialisable)."""
        d = asdict(self)
        d["attributes"] = list(self.attributes)
        return d


def _build(cls: type, data: dict[str, Any] | None) -> Any:
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_llm_params(path: str | Path) -> LLMParams:
    """Load an LLM profile (``config/llm_*.yaml``)."""
    return _build(LLMParams, yaml.safe_load(resolve(path).read_text()))


def config_from_dict(d: dict[str, Any]) -> Config:
    """Build a :class:`Config` from a nested dict (missing keys use defaults)."""
    return Config(
        grounding=_build(GroundingParams, d.get("grounding")),
        llm_grounding=_build(LLMGroundingParams, d.get("llm_grounding")),
        policy=_build(PolicyParams, d.get("policy")),
        llm=load_llm_params(d["llm"]) if d.get("llm") else LLMParams(),
        executor=_build(ExecutorParams, d.get("executor")),
        attributes=tuple(d.get("attributes", ATTRIBUTES)),
        map_path=d.get("map_path", "data/places.yaml"),
    )


def load_config(
    path: str | Path | None = None,
    frozen: str | Path | None | bool = None,
    executor_path: str | Path | None = None,
) -> Config:
    """Load the YAML config, optionally overlaying frozen (dev-tuned) parameters.

    Args:
        path: base config YAML (defaults to ``config/default.yaml``).
        frozen: path to ``frozen_params.yaml``; ``True`` uses the default location; ``None`` or
            ``False`` skips the overlay.
        executor_path: optional YAML with an ``executor:`` section (fake/sim/real profile).
    """
    base = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {}
    cfg = config_from_dict(base)
    if frozen:
        fpath = FROZEN_PARAMS if frozen is True else Path(frozen)
        fz = yaml.safe_load(Path(fpath).read_text())
        cfg = apply_frozen(cfg, fz)
    if executor_path:
        ex = yaml.safe_load(Path(executor_path).read_text())["executor"]
        cfg = replace(cfg, executor=_build(ExecutorParams, ex))
    return cfg


def apply_frozen(cfg: Config, fz: dict[str, Any]) -> Config:
    """Overlay the dev-tuned parameters of ``frozen_params.yaml``."""
    return replace(
        cfg,
        grounding=replace(cfg.grounding, **fz["grounding"]),
        llm_grounding=replace(cfg.llm_grounding, **fz["llm_grounding"]),
        policy=replace(cfg.policy, **fz["policy"]),
    )


def config_hash(cfg: Config) -> str:
    """SHA-256 of the canonical JSON of the config (first 16 hex chars)."""
    blob = json.dumps(cfg.to_dict(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
