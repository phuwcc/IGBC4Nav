"""Semantic map: places with names, aliases, attributes and Nav2 poses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .config import ATTRIBUTES, resolve


@dataclass(frozen=True)
class Pose2D:
    """Planar pose in the map frame."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Place:
    """A navigable place in the semantic map."""

    id: str
    name: str
    aliases: tuple[str, ...]
    type: str
    floor: str
    area: str
    landmark: str
    pose: Pose2D

    def attr(self, name: str) -> str:
        """Return the value of a categorical attribute (type, floor, area, landmark)."""
        if name not in ATTRIBUTES:
            raise KeyError(name)
        return str(getattr(self, name))


@dataclass(frozen=True)
class SemanticMap:
    """Collection of places plus alias dictionaries and question labels."""

    places: tuple[Place, ...]
    type_aliases: dict[str, tuple[str, ...]]
    attribute_aliases: dict[str, dict[str, tuple[str, ...]]]
    value_labels: dict[str, dict[str, dict[str, str]]]
    frame_id: str = "map"

    def __post_init__(self) -> None:
        ids = [p.id for p in self.places]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate place ids")

    @property
    def ids(self) -> tuple[str, ...]:
        """Place ids in map order."""
        return tuple(p.id for p in self.places)

    def index(self, place_id: str) -> int:
        """Index of a place id."""
        return self.ids.index(place_id)

    def get(self, place_id: str) -> Place:
        """Place by id."""
        return self.places[self.index(place_id)]

    def place_strings(self, place: Place) -> tuple[str, ...]:
        """Name, aliases and generic type aliases of a place (raw, not normalised)."""
        return (place.name, *place.aliases, *self.type_aliases.get(place.type, ()))

    def label(self, attr: str, value: str, lang: str = "en") -> str:
        """Human-readable label of an attribute value."""
        return self.value_labels.get(lang, {}).get(attr, {}).get(value, value)

    def with_poses(self, poses: dict[str, Pose2D]) -> SemanticMap:
        """Return a copy with some poses replaced (e.g. simulator poses)."""
        new = tuple(replace(p, pose=poses.get(p.id, p.pose)) for p in self.places)
        return replace(self, places=new)


def _place(d: dict[str, Any]) -> Place:
    pose = d["pose"]
    return Place(
        id=d["id"],
        name=d["name"],
        aliases=tuple(d.get("aliases", ())),
        type=str(d["type"]),
        floor=str(d["floor"]),
        area=str(d["area"]),
        landmark=str(d["landmark"]),
        pose=Pose2D(float(pose["x"]), float(pose["y"]), float(pose.get("yaw", 0.0))),
    )


def load_map(path: str | Path = "data/places.yaml") -> SemanticMap:
    """Load a semantic map YAML file."""
    raw = yaml.safe_load(resolve(path).read_text())
    return SemanticMap(
        places=tuple(_place(d) for d in raw["places"]),
        type_aliases={k: tuple(v) for k, v in (raw.get("type_aliases") or {}).items()},
        attribute_aliases={
            a: {str(v): tuple(al) for v, al in vals.items()}
            for a, vals in (raw.get("attribute_aliases") or {}).items()
        },
        value_labels=raw.get("value_labels") or {},
        frame_id=raw.get("frame_id", "map"),
    )


def load_pose_overlay(path: str | Path) -> dict[str, Pose2D]:
    """Load ``{id: {x, y, yaw}}`` poses (e.g. recorded in the simulator map frame)."""
    raw = yaml.safe_load(resolve(path).read_text()) or {}
    poses = raw.get("poses", raw)
    return {
        k: Pose2D(float(v["x"]), float(v["y"]), float(v.get("yaw", 0.0))) for k, v in poses.items()
    }
