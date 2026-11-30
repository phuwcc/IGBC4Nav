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
ATTRIBUTES: tuple[str, ...] = ("type", "floor", "area", "landmark")


@dataclass(frozen=True)
class GroundingParams:
    """Parameters of the TF-IDF + alias grounder."""

    ngram_min: int = 2
    ngram_max: int = 4
    alias_bonus: float = 0.3
    attr_bonus: float = 0.15
    min_match: float = 0.45
    max_candidates: int = 5
    cand_margin: float = 0.35


@dataclass(frozen=True)
class PolicyParams:
    """Parameters of the belief / decision loop (T, tau, delta, eps are tuned on dev)."""

    T: float = 0.1
    tau: float = 0.8
    tau_floor: float = 0.5
    delta: float = 0.05
    eps: float = 0.1
    max_turns: int = 2
    split_min: float = 0.05

    def __post_init__(self) -> None:
        if not self.eps > 0:
            raise ValueError("model eps must be > 0")
        if self.T <= 0:
            raise ValueError("temperature T must be > 0")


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
    policy: PolicyParams = field(default_factory=PolicyParams)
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


def config_from_dict(d: dict[str, Any]) -> Config:
    """Build a :class:`Config` from a nested dict (missing keys use defaults)."""
    return Config(
        grounding=_build(GroundingParams, d.get("grounding")),
        policy=_build(PolicyParams, d.get("policy")),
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
        cfg = replace(cfg, policy=replace(cfg.policy, **fz["policy"]))
    if executor_path:
        ex = yaml.safe_load(Path(executor_path).read_text())["executor"]
        cfg = replace(cfg, executor=_build(ExecutorParams, ex))
    return cfg


def config_hash(cfg: Config) -> str:
    """SHA-256 of the canonical JSON of the config (first 16 hex chars)."""
    blob = json.dumps(cfg.to_dict(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
