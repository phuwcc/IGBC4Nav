"""Field step 3: build the semantic map from the taught tags (no ROS needed).

Every place of data/places.yaml keeps its name, aliases, type, area and landmark (what people know
about the building); its pose becomes the tag recorded in that room in step 2. Each pose is
checked on the SCANNED map: free cell, clearance for the robot, reachable from the dock. A pose that
fails is moved to the nearest valid cell within 0.5 m, or reported as unusable.

    python -m experiments.field_semantic [--tags results/field/tags.yaml]

Output: data/field_poses.yaml (pose overlay for the ROS node), results/field/semantic_check.csv,
results/field/semantic_map.png. The tag error against the Gazebo ground truth (tag_err_m) is for
scoring only.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage

from clarify_nav.config import load_config, resolve
from clarify_nav.semantic_map import load_map
from experiments.field_common import TAGS

CLEARANCE = 0.30  # m from the nearest obstacle or unknown cell (robot radius 0.175 m + margin)
SNAP = 0.5  # m, largest correction of a tag


class GridMap:
    """A map_saver map: trinary PGM + YAML (origin, resolution)."""

    def __init__(self, yaml_path) -> None:
        self.path = resolve(yaml_path)
        meta = yaml.safe_load(self.path.read_text())
        self.img = np.array(Image.open(self.path.parent / meta["image"]).convert("L"))
        self.res = float(meta["resolution"])
        self.ox, self.oy = (float(v) for v in meta["origin"][:2])
        self.h, self.w = self.img.shape
        free = self.img >= 250  # 254 free, 0 occupied, 205 unknown
        self.free = free
        self.clear = ndimage.distance_transform_edt(free) * self.res

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return self.h - 1 - int((y - self.oy) / self.res), int((x - self.ox) / self.res)

    def xy(self, r: int, c: int) -> tuple[float, float]:
        return self.ox + (c + 0.5) * self.res, self.oy + (self.h - 1 - r + 0.5) * self.res

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.h and 0 <= c < self.w

    def reachable_from(self, x: float, y: float, clearance: float) -> np.ndarray:
        ok = self.clear >= clearance
        lab, _ = ndimage.label(ok)
        r, c = self.cell(x, y)
        if not self.inside(r, c) or lab[r, c] == 0:  # dock against its wall: nearest ok cell
            rr, cc = np.nonzero(ok)
            k = np.argmin((rr - r) ** 2 + (cc - c) ** 2)
            r, c = rr[k], cc[k]
        return lab == lab[r, c]


def check(grid: GridMap, reach: np.ndarray, x: float, y: float) -> tuple[str, float, float]:
    """('ok' | 'moved' | 'unusable', x, y)."""
    r, c = grid.cell(x, y)
    if grid.inside(r, c) and reach[r, c]:
        return "ok", x, y
    n = int(SNAP / grid.res)
    best = None
    for dr in range(-n, n + 1):
        for dc in range(-n, n + 1):
            rr, cc = r + dr, c + dc
            d = math.hypot(dr, dc) * grid.res
            if (
                d <= SNAP
                and grid.inside(rr, cc)
                and reach[rr, cc]
                and (best is None or d < best[0])
            ):
                best = (d, rr, cc)
    if best is None:
        return "unusable", x, y
    return ("moved", *grid.xy(best[1], best[2]))


def draw(grid: GridMap, rows: list[dict], dock: dict, path, label: str = "simulation") -> None:
    """Scanned map with the tagged places (for the report)."""
    import experiments.plotstyle as ps

    ps.setup()
    plt = ps.plt
    ext = (grid.ox, grid.ox + grid.w * grid.res, grid.oy, grid.oy + grid.h * grid.res)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(grid.img, cmap="gray", extent=ext, vmin=0, vmax=255)
    for row in rows:
        if row["status"] in ("unusable", "not tagged"):
            continue
        ax.plot(row["x"], row["y"], "o", ms=4, color="#1f5fbf")
        ax.annotate(
            row["id"].replace("_", " "),
            (row["x"], row["y"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6,
            color="#1f5fbf",
        )
    ax.plot(dock["x"], dock["y"], "s", ms=6, color="#b3481c")
    ax.annotate(
        "dock",
        (dock["x"], dock["y"]),
        xytext=(4, -9),
        textcoords="offset points",
        fontsize=7,
        color="#b3481c",
    )
    ax.set_xlabel("x (m, map frame of the scanned map)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Semantic map built from the scan ({label})", fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None, help="model config YAML (e.g. config/real.yaml)")
    ap.add_argument("--tags", default=TAGS)
    ap.add_argument("--out", default="data/field_poses.yaml")
    ap.add_argument("--results", default="results/field")
    args = ap.parse_args()

    scan = yaml.safe_load(resolve(args.tags).read_text())
    grid = GridMap(scan["map"])
    dock = scan["pre_dock"]  # the dock itself touches its wall; the robot leaves from here
    reach = grid.reachable_from(dock["x"], dock["y"], CLEARANCE)
    smap = load_map(load_config(args.config).map_path)
    log = resolve(args.results) / "teach_log.csv"
    gt = None
    if log.exists():  # ground truth at the moment of each tag: last successful visit per room
        legs = pd.read_csv(log)
        gt = legs[legs.status == "succeeded"].dropna(subset=["place"]).groupby("place").last()
    rows, poses = [], {}
    for p in smap.places:
        tag = scan["tags"].get(p.id)
        row = {"id": p.id, "name": p.name, "type": p.type, "area": p.area, "landmark": p.landmark}
        if tag is None:
            rows.append({**row, "status": "not tagged"})
            continue
        status, x, y = check(grid, reach, tag["x"], tag["y"])
        row.update(
            status=status,
            x=round(x, 3),
            y=round(y, 3),
            yaw=tag["yaw"],
            moved_m=round(math.hypot(x - tag["x"], y - tag["y"]), 3),
            clearance_m=round(float(grid.clear[grid.cell(x, y)]), 2),
        )
        if gt is not None and p.id in gt.index and not pd.isna(gt.loc[p.id, "gt_x"]):
            g = gt.loc[p.id]
            row["tag_err_m"] = round(math.hypot(tag["x"] - g.gt_x, tag["y"] - g.gt_y), 3)
        rows.append(row)
        if status != "unusable":
            poses[p.id] = {"x": row["x"], "y": row["y"], "yaw": round(tag["yaw"], 3)}
    df = pd.DataFrame(rows)
    out_dir = resolve(args.results)
    df.to_csv(out_dir / "semantic_check.csv", index=False)
    doc = {
        "source": f"field run: taught tags checked on {scan['map']}",
        "frame_id": "map",
        "map": scan["map"],
        "dock": scan["dock"],
        "pre_dock": scan["pre_dock"],
        "poses": poses,
    }
    resolve(args.out).write_text(
        "# Generated by experiments/field_semantic.py from the taught tags. Do not edit by hand.\n"
        + yaml.safe_dump(doc, sort_keys=False)
    )
    draw(
        grid, rows, scan["pre_dock"], out_dir / "semantic_map.png", scan.get("label", "simulation")
    )
    print(df.status.value_counts().to_string())
    if "tag_err_m" in df:
        print(
            f"tag error vs ground truth: mean {df.tag_err_m.mean():.3f} m,"
            f" max {df.tag_err_m.max():.3f} m"
        )
    bad = df[df.status.isin(["not tagged", "unusable"])].id.tolist()
    print(f"wrote {len(poses)} poses to {args.out}" + (f"; NOT usable: {bad}" if bad else ""))


if __name__ == "__main__":
    main()
