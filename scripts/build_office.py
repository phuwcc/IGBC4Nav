"""Build the simulated office: one floor with the 24 places of the semantic map.

    python scripts/build_office.py            # write sim_world/ and data/sim_poses.yaml
    python scripts/build_office.py --models   # also download the furniture from Gazebo Fuel (50 MB)

One description (ROOMS, OPENINGS, FURNITURE below) produces everything, so the parts always agree:
* sim_world/office.sdf    Gazebo world: walls, doors, windows, lift, stairs, furniture
* sim_world/office.pgm/.yaml   occupancy map for AMCL and Nav2
* data/sim_poses.yaml     goal pose inside every room, checked for clearance and reachability

Area (wing) and nearest landmark of each room follow data/places.yaml. Plan coordinates: metres,
origin at the south-west corner, x east, y north. The robot starts at ORIGIN in the reception, which
is (0, 0) of the Gazebo world and of the map frame.
Furniture meshes: OpenRobotics on Gazebo Fuel, CC BY 4.0 (sim_world/CREDITS.md); they are stored in
~/.cache/igbc4nav/gazebo_models, not in the repository.
"""

from __future__ import annotations

import argparse
import functools
import io
import itertools
import math
import os
import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import sim_labels
from PIL import Image, ImageDraw

from clarify_nav.semantic_map import load_map

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "sim_world"
MODELS = Path(os.environ.get("SIM_MODELS", Path.home() / ".cache/igbc4nav/gazebo_models"))

W, H = 36.0, 22.0  # building
WALL, HEIGHT = 0.15, 2.4
ORIGIN = (13.0, 2.4)  # robot start (dock) in the reception
RES = 0.05  # map resolution
MARGIN = 1.0  # unknown border of the map

# id: (x0, y0, x1, y1, floor). Rooms without an entry in the semantic map start with "_".
ROOMS = {
    # west wing
    "meeting_room_a": (0.0, 0.0, 5.5, 4.5, "carpet_blue"),
    "cafeteria": (0.0, 4.5, 5.5, 10.5, "tile_warm"),
    "staff_lounge": (0.0, 10.5, 5.5, 14.5, "wood"),
    "meeting_room_c": (0.0, 14.5, 5.5, 18.5, "carpet_blue"),
    "printer_room_2": (0.0, 18.5, 5.5, 22.0, "tile_grey"),
    "meeting_room_b": (7.7, 7.2, 12.2, 14.8, "carpet_blue"),
    # north wing
    "printer_room_1": (7.7, 17.0, 11.3, 22.0, "tile_grey"),
    "restroom_1": (11.3, 17.0, 15.3, 22.0, "tile_white"),
    "vision_lab": (15.3, 17.0, 21.5, 22.0, "lab"),
    "_open_space": (21.5, 17.0, 28.3, 22.0, "wood"),
    "quiet_room": (30.5, 16.0, 36.0, 22.0, "carpet_green"),
    "it_helpdesk": (12.2, 11.0, 16.8, 14.8, "carpet_grey"),
    "phone_booth": (19.2, 11.0, 23.8, 14.8, "carpet_grey"),
    # east wing
    "meeting_room_d": (23.8, 11.0, 28.3, 14.8, "carpet_blue"),
    "electronics_lab": (23.8, 7.2, 28.3, 11.0, "lab"),
    "robotics_lab": (30.5, 10.0, 36.0, 16.0, "lab"),
    "restroom_2": (30.5, 6.0, 36.0, 10.0, "tile_white"),
    # south wing
    "mail_room": (7.7, 0.0, 11.0, 5.0, "tile_grey"),
    "reception_desk": (11.0, 0.0, 16.6, 5.0, "tile_warm"),
    "first_aid_room": (16.6, 0.0, 20.2, 5.0, "tile_white"),
    "director_office": (20.2, 0.0, 24.4, 5.0, "wood"),
    "finance_office": (24.4, 0.0, 28.3, 5.0, "carpet_grey"),
    "library": (30.5, 0.0, 36.0, 6.0, "wood"),
    "hr_office": (12.2, 7.2, 16.8, 11.0, "carpet_grey"),
    "restroom_3": (19.2, 7.2, 23.8, 11.0, "tile_white"),
    "_lift": (16.8, 7.2, 19.2, 14.8, "tile_grey"),
}

# Gaps in the walls: (room, side, centre along the wall, width, has a door leaf)
OPENINGS = [
    ("meeting_room_a", "E", 3.6, 1.2, True),
    ("cafeteria", "E", 7.5, 2.0, False),
    ("staff_lounge", "E", 12.5, 1.4, False),
    ("meeting_room_c", "E", 15.5, 1.2, True),
    ("printer_room_2", "E", 19.3, 1.2, True),
    ("meeting_room_b", "W", 8.3, 1.2, True),
    ("printer_room_1", "S", 9.5, 1.2, True),
    ("restroom_1", "S", 12.3, 1.2, True),
    ("vision_lab", "S", 18.4, 1.2, True),
    ("_open_space", "S", 24.9, 5.6, False),
    ("quiet_room", "W", 18.5, 1.2, True),
    ("it_helpdesk", "N", 14.5, 1.2, True),
    ("phone_booth", "N", 21.5, 1.2, True),
    ("meeting_room_d", "E", 13.0, 1.2, True),
    ("electronics_lab", "E", 9.0, 1.2, True),
    ("robotics_lab", "W", 12.0, 1.2, True),
    ("restroom_2", "W", 7.0, 1.2, True),
    ("mail_room", "N", 9.6, 1.2, True),
    ("reception_desk", "N", 13.8, 4.0, False),
    ("first_aid_room", "N", 18.6, 1.2, True),
    ("director_office", "N", 21.4, 1.2, True),
    ("finance_office", "N", 25.5, 1.2, True),
    ("library", "W", 4.0, 1.2, True),
    ("hr_office", "S", 14.5, 1.2, True),
    ("restroom_3", "S", 20.5, 1.2, True),
]

# Fuel model: footprint (x0, y0, x1, y1) in its own frame, metres (measured from the meshes)
FUEL = {
    "ConfTable": (-1.70, -0.65, 1.70, 0.65),
    "AdjTable": (-0.80, -0.41, 0.80, 0.41),
    "CoffeeTable": (-0.36, -0.36, 0.36, 0.36),
    "OfficeChairBlack": (-0.37, -0.39, 0.37, 0.36),
    "OfficeChairBlue": (-0.35, -0.25, 0.36, 0.44),
    "OfficeChairGrey": (-0.35, -0.25, 0.36, 0.45),
    "VisitorChair": (-0.35, -0.34, 0.35, 0.47),
    "WoodenChair": (-0.22, -0.18, 0.18, 0.18),
    "MonitorAndKeyboard": (-0.13, -0.41, 0.12, 0.38),
    "Sofa": (-0.50, -0.90, 0.54, 0.90),
    "MiniSofa": (-0.36, -0.36, 0.33, 0.36),
    "Fridge": (-0.29, -0.27, 0.29, 0.27),
    "VendingMachine": (-0.30, -0.46, 0.31, 0.46),
    "KitchenSink": (-0.36, -0.38, 0.43, 0.38),
    "Toilet": (-0.43, -0.29, 0.29, 0.29),
    "BathroomSink": (-0.25, -0.46, 0.25, 0.0),
    "SquareShelf": (-0.38, -0.20, 0.38, 0.19),
    "StorageRack": (-0.63, -0.36, 0.63, 0.36),
    "MetalCabinet": (-0.40, -0.22, 0.40, 0.22),
    "WhiteCabinet": (-0.45, -0.22, 0.45, 0.22),
    "TrolleyBed": (-0.99, -0.42, 0.99, 0.43),
    "InstrumentCart2": (-0.35, -0.18, 0.35, 0.31),
}

N, S, E_, W_ = math.pi / 2, -math.pi / 2, 0.0, math.pi  # headings

Box = tuple[float, float, float, float]


class Scene:
    """Collects Gazebo visuals/collisions and the obstacle footprints for the map."""

    def __init__(self) -> None:
        self.parts: list[str] = []  # collision shapes (SDF)
        self.mesh: dict[str, list[tuple]] = {}  # material -> [(vertices, uv, normals)], triangles
        self.mtl: dict[str, str] = {}  # material -> MTL body
        self.walls: list[Box] = []  # axis-aligned rectangles (plan coordinates)
        self.furniture: list[tuple[str, np.ndarray]] = []  # name, 4 corner points
        self.n = self.n_models = 0

    def tris(self, material: str, v, uv, nrm) -> None:
        """Add triangles: arrays of shape (3 n, 3), (3 n, 2), (3 n, 3)."""
        self.mesh.setdefault(material, []).append((v, uv, nrm))

    def color(self, rgb: str, alpha: float) -> str:
        name = "c_" + rgb.replace(".", "").replace(" ", "_") + f"_{int(alpha * 100)}"
        self.mtl[name] = f"Ka {rgb}\nKd {rgb}\nKs 0.05 0.05 0.05\nd {alpha}\nillum 2\n"
        return name

    def collision(self, pose: str, geo: str) -> None:
        self.n += 1
        self.parts.append(
            f'<collision name="c{self.n}"><pose>{pose}</pose><geometry>{geo}</geometry></collision>'
        )

    def box(self, x, y, z, sx, sy, sz, color, yaw=0.0, solid=True, alpha=1.0) -> None:
        """Box centred at (x, y, z)."""
        v, nrm = [], []
        for ax in range(3):
            for sg in (-1, 1):
                a, b = (ax + 1) % 3, (ax + 2) % 3
                q = np.zeros((4, 3))
                q[:, ax] = sg
                q[:, a] = np.array([-1, 1, 1, -1]) * sg
                q[:, b] = [-1, -1, 1, 1]
                v.append(q[[0, 1, 2, 0, 2, 3]])
                n = np.zeros(3)
                n[ax] = sg
                nrm.append(np.tile(n, (6, 1)))
        v = np.concatenate(v) * np.array([sx, sy, sz]) / 2
        rot = rot_z(yaw)
        x, y = x - ORIGIN[0], y - ORIGIN[1]
        self.tris(
            self.color(color, alpha),
            v @ rot.T + [x, y, z],
            np.zeros((len(v), 2)),
            np.concatenate(nrm) @ rot.T,
        )
        if solid:
            size = f"<box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box>"
            self.collision(f"{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}", size)

    def cyl(self, x, y, z, r, h, color, solid=True) -> None:
        """Vertical cylinder centred at (x, y, z)."""
        k = 14
        x, y = x - ORIGIN[0], y - ORIGIN[1]
        ang = np.linspace(0, 2 * math.pi, k + 1)
        ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(k + 1)], 1)
        up = np.array([0.0, 0.0, 1.0])
        v, nrm = [], []
        for a, b in itertools.pairwise(ring):
            lo, hi = -up * h / 2, up * h / 2
            v += [a * r + lo, b * r + lo, b * r + hi, a * r + lo, b * r + hi, a * r + hi]
            nrm += [a, b, b, a, b, a]
            v += [hi, a * r + hi, b * r + hi]
            nrm += [up, up, up]
        v = np.array(v) + [x, y, z]
        self.tris(self.color(color, 1.0), v, np.zeros((len(v), 2)), np.array(nrm))
        if solid:
            geo = f"<cylinder><radius>{r}</radius><length>{h}</length></cylinder>"
            self.collision(f"{x:.3f} {y:.3f} {z:.3f} 0 0 0", geo)

    def block(self, name, x, y, sx, sy, yaw=0.0) -> None:
        """Footprint of a piece of furniture, for the map and the layout checks."""
        self.footprint(name, (-sx / 2, -sy / 2, sx / 2, sy / 2), x, y, yaw)

    def footprint(self, name, b: Box, x, y, yaw) -> None:
        c, s = math.cos(yaw), math.sin(yaw)
        pts = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        self.furniture.append(
            (name, np.array([(x + c * px - s * py, y + s * px + c * py) for px, py in pts]))
        )

    def fuel(self, name, x, y, yaw=0.0, z=0.0) -> None:
        """Furniture mesh from Gazebo Fuel with a plain box for collisions.

        (The collision meshes of the original models made Gazebo hang at start-up.)
        """
        at = np.array([x - ORIGIN[0], y - ORIGIN[1], z])
        rot = rot_z(yaw)
        for material, body, v, uv, nrm in fuel_mesh(name):
            self.mtl[material] = body
            self.tris(material, v @ rot.T + at, uv, nrm @ rot.T)
        self.n_models += 1
        if z == 0:
            b = FUEL[name]
            c = rot @ [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.4] + at
            size = f"<box><size>{b[2] - b[0]:.3f} {b[3] - b[1]:.3f} 0.8</size></box>"
            self.collision(f"{c[0]:.3f} {c[1]:.3f} 0.4 0 0 {yaw:.4f}", size)
            self.footprint(name, b, x, y, yaw)

    def write_mesh(self, path: Path) -> int:
        """One OBJ with one group per material: few draw calls, so the many simulated sensors
        of the robot stay fast. Returns the number of triangles."""
        path.with_suffix(".mtl").write_text(
            "".join(f"newmtl {k}\n{self.mtl[k]}\n" for k in self.mesh)
        )
        n = 0
        with path.open("w") as f:
            f.write(f"mtllib {path.stem}.mtl\no office\n")
            for material, chunks in self.mesh.items():
                v, uv, nrm = (np.concatenate([c[i] for c in chunks]) for i in range(3))
                f.writelines("v {:.4f} {:.4f} {:.4f}\n".format(*p) for p in v)
                f.writelines("vt {:.4f} {:.4f}\n".format(*p) for p in uv)
                f.writelines("vn {:.3f} {:.3f} {:.3f}\n".format(*p) for p in nrm)
                f.write(f"usemtl {material}\n")
                for k in range(n + 1, n + len(v) + 1, 3):
                    f.write("f " + " ".join(f"{m}/{m}/{m}" for m in (k, k + 1, k + 2)) + "\n")
                n += len(v)
        return n // 3


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def read_mtl(path: Path, prefix: str) -> dict[str, str]:
    """Colour, opacity and colour texture of each material; textures are copied next to the mesh."""
    out: dict[str, str] = {}
    name = ""
    for line in path.read_text(errors="replace").splitlines():
        t = line.split(None, 1)
        if len(t) < 2:
            continue
        if t[0] == "newmtl":
            name = t[1].strip()
            out[name] = "Ka 0.8 0.8 0.8\nKs 0.05 0.05 0.05\nillum 2\n"
        elif t[0] in ("Kd", "d"):
            out[name] += f"{t[0]} {t[1].strip()}\n"
        elif t[0] == "map_Kd":
            src = path.parent / t[1].strip().replace("\\", "/").split("/")[-1]
            if not src.exists():
                src = path.parent / t[1].strip()
            if src.exists():
                tex = f"{prefix}_{src.name}".replace(" ", "_")
                shutil.copyfile(src, OUT / "mesh" / tex)
                out[name] += f"map_Kd {tex}\n"
    return out


@functools.cache
def fuel_mesh(name: str) -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """(material, MTL body, vertices, uv, normals) of a downloaded model, in the model frame."""
    sdf = MODELS / name / "model.sdf"
    if not sdf.exists():
        raise SystemExit(f"{sdf} missing; run: python scripts/build_office.py --models")

    def pose(el) -> tuple[np.ndarray, np.ndarray]:
        p = [float(t) for t in (el.findtext("pose") or "0 0 0 0 0 0").split()]
        return rot_z(p[5]), np.array(p[:3])

    out = []
    for link in ET.parse(sdf).getroot().iter("link"):
        lr, lt = pose(link)
        for vis in link.iter("visual"):
            vr, vt = pose(vis)
            mesh = vis.find("geometry/mesh")
            scale = np.array([float(t) for t in (mesh.findtext("scale") or "1 1 1").split()])
            obj = MODELS / mesh.findtext("uri").strip().removeprefix("model://")
            for mat, body, v, uv, nrm in read_obj(obj, name):
                v = ((v * scale) @ vr.T + vt) @ lr.T + lt
                out.append((f"{name}_{obj.stem}_{mat}", body, v, uv, nrm @ (lr @ vr).T))
    return out


def read_obj(path: Path, prefix: str) -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Minimal OBJ reader: triangles grouped by material."""
    vs, uvs, ns = [], [(0.0, 0.0)], [(0.0, 0.0, 1.0)]
    mtl: dict[str, str] = {}
    faces: dict[str, list] = {}
    mat = ""
    for line in path.read_text(errors="replace").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            vs.append([float(a) for a in t[1:4]])
        elif t[0] == "vt":
            uvs.append((float(t[1]), float(t[2])))
        elif t[0] == "vn":
            ns.append(tuple(float(a) for a in t[1:4]))
        elif t[0] == "mtllib":
            mtl |= read_mtl(path.parent / line.split(None, 1)[1].strip(), prefix)
        elif t[0] == "usemtl":
            mat = line.split(None, 1)[1].strip()
        elif t[0] == "f":
            idx = [([int(a) if a else 0 for a in c.split("/")] + [0, 0])[:3] for c in t[1:]]
            for k in range(1, len(idx) - 1):
                faces.setdefault(mat, []).extend((idx[0], idx[k], idx[k + 1]))
    out = []
    for m, f in faces.items():
        i = np.array(f)
        body = mtl.get(m, "Kd 0.7 0.7 0.7\n")
        name = "".join(c if c.isalnum() else "_" for c in m)
        out.append(
            (name, body, np.array(vs)[i[:, 0] - 1], np.array(uvs)[i[:, 1]], np.array(ns)[i[:, 2]])
        )
    return out


# ------------------------------------------------------------------ building shell


def wall_segments() -> dict[tuple[str, float], list[list[float]]]:
    """Union of all room edges per line ("x" or "y", coordinate), minus the openings."""
    lines: dict[tuple[str, float], list[list[float]]] = {
        ("x", 0.0): [[0.0, H]],
        ("x", W): [[0.0, H]],
        ("y", 0.0): [[0.0, W]],
        ("y", H): [[0.0, W]],
    }
    for x0, y0, x1, y1, _ in ROOMS.values():
        for key, iv in (
            (("x", x0), [y0, y1]),
            (("x", x1), [y0, y1]),
            (("y", y0), [x0, x1]),
            (("y", y1), [x0, x1]),
        ):
            lines.setdefault(key, []).append(list(iv))
    for key, ivs in lines.items():
        merged: list[list[float]] = []
        for a, b in sorted(ivs):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        lines[key] = merged
    for room, side, c, w, _ in OPENINGS:
        key = opening_line(room, side)
        cut = []
        for a, b in lines[key]:
            if a < c - w / 2 and c + w / 2 < b:
                cut += [[a, c - w / 2], [c + w / 2, b]]
            else:
                cut.append([a, b])
        lines[key] = cut
    return lines


def opening_line(room: str, side: str) -> tuple[str, float]:
    x0, y0, x1, y1, _ = ROOMS[room]
    return {"W": ("x", x0), "E": ("x", x1), "S": ("y", y0), "N": ("y", y1)}[side]


def build_shell(s: Scene) -> None:
    """Walls, windows, doors, floors."""
    paint, frame, glass = "0.93 0.92 0.89", "0.35 0.37 0.40", "0.55 0.75 0.85"
    for (axis, c), ivs in wall_segments().items():
        outer = c in (0.0, W if axis == "x" else H)
        for a, b in ivs:
            mid, ln = (a + b) / 2, b - a + WALL

            def put(m, length, z, h, color, alpha=1.0, t=WALL, axis=axis, c=c):
                if axis == "x":
                    s.box(c, m, z, t, length, h, color, alpha=alpha)
                else:
                    s.box(m, c, z, length, t, h, color, alpha=alpha)

            if outer:  # parapet, glass, lintel and a pillar every 2 m or so
                put(mid, ln, 0.45, 0.9, paint)
                put(mid, ln, 1.5, 1.2, glass, alpha=0.35, t=0.03)
                put(mid, ln, 2.25, 0.3, paint)
                n = max(1, round((b - a) / 2.2))
                for k in range(n + 1):
                    put(a + (b - a) * k / n, 0.14, 1.5, 1.2, frame, t=WALL)
            else:
                put(mid, ln, HEIGHT / 2, HEIGHT, paint)
                put(mid, ln, 0.05, 0.1, frame, t=WALL + 0.02)  # skirting board
            r = (a - WALL / 2, b + WALL / 2)
            t = WALL / 2
            s.walls.append(
                (c - t, r[0], c + t, r[1]) if axis == "x" else (r[0], c - t, r[1], c + t)
            )
    for room, side, c, w, leaf in OPENINGS:
        axis, line = opening_line(room, side)
        ln = (WALL, w) if axis == "x" else (w, WALL)
        at = (line, c) if axis == "x" else (c, line)
        s.box(*at, HEIGHT - 0.15, *ln, 0.3, paint, solid=False)  # lintel
        if leaf:  # door leaf, open 90 degrees into the room, hinged at the side away from centre
            x0, y0, x1, y1, _ = ROOMS[room]
            inward = {"W": (1, 0), "E": (-1, 0), "S": (0, 1), "N": (0, -1)}[side]
            lo, hi = (y0, y1) if axis == "x" else (x0, x1)
            hinge = c - w / 2 if c - lo < hi - c else c + w / 2
            lw = w - 0.1
            d = lw / 2 + WALL / 2
            wood = "0.55 0.36 0.20"
            if axis == "x":
                x, y, sx, sy = line + inward[0] * d, hinge, lw, 0.05
            else:
                x, y, sx, sy = hinge, line + inward[1] * d, 0.05, lw
            s.box(x, y, 1.03, sx, sy, 2.06, wood)
            s.block("door", x, y, sx, sy)


# ------------------------------------------------------------------ own furniture (plain shapes)


def plant(s: Scene, x, y) -> None:
    s.cyl(x, y, 0.2, 0.18, 0.4, "0.85 0.83 0.78")
    for dx, dy, z, r in ((0, 0, 0.75, 0.22), (0.1, 0.05, 1.0, 0.18), (-0.08, -0.05, 1.15, 0.14)):
        s.cyl(x + dx, y + dy, z, r, 0.35, "0.16 0.45 0.20", solid=False)
    s.block("plant", x, y, 0.4, 0.4)


def copier(s: Scene, x, y) -> None:
    """Office copier against the north wall, front to the south."""
    s.box(x, y, 0.45, 0.7, 0.65, 0.9, "0.86 0.87 0.88")
    s.box(x, y, 0.98, 0.7, 0.6, 0.16, "0.25 0.27 0.30")
    for z in (0.2, 0.4, 0.6):
        s.box(x, y - 0.33, z, 0.6, 0.02, 0.14, "0.65 0.67 0.70", solid=False)
    s.box(x + 0.22, y - 0.3, 1.1, 0.22, 0.04, 0.14, "0.15 0.45 0.80", solid=False)
    s.block("copier", x, y, 0.7, 0.68)


def bookshelf(s: Scene, x, y, length, along="y") -> None:
    """Shelf with books, 0.35 m deep."""
    colors = (
        "0.60 0.15 0.15",
        "0.15 0.30 0.55",
        "0.20 0.45 0.25",
        "0.75 0.60 0.20",
        "0.4 0.25 0.5",
    )
    sx, sy = (0.35, length) if along == "y" else (length, 0.35)
    for z in (0.05, 0.5, 0.95, 1.4, 1.85):
        s.box(x, y, z, sx, sy, 0.05, "0.45 0.30 0.18")
    s.box(
        x,
        y,
        0.95,
        0.04 if along == "y" else sx,
        sy if along == "y" else 0.04,
        1.85,
        "0.4 0.26 0.15",
    )
    n = int(length / 0.22)
    for k in range(n):
        off = -length / 2 + (k + 0.5) * length / n
        for j, z in enumerate((0.25, 0.7, 1.15, 1.6)):
            c = colors[(k * 3 + j * 2) % 5]
            bx, by = (x, y + off) if along == "y" else (x + off, y)
            bs = (0.27, length / n * 0.9) if along == "y" else (length / n * 0.9, 0.27)
            s.box(bx, by, z, *bs, 0.30 - 0.04 * ((k + j) % 3), c, solid=False)
    s.block("bookshelf", x, y, sx, sy)


def counter(s: Scene, x, y, sx, sy, h=1.05, body="0.50 0.34 0.22", top="0.90 0.90 0.88") -> None:
    s.box(x, y, h / 2, sx, sy, h, body)
    s.box(x, y, h + 0.02, sx + 0.06, sy + 0.06, 0.04, top)
    s.block("counter", x, y, sx, sy)


def screen(s: Scene, x, y, width, along) -> None:
    """Wall-mounted screen."""
    sz = (0.05, width) if along == "y" else (width, 0.05)
    s.box(x, y, 1.5, *sz, width * 0.56, "0.04 0.05 0.07", solid=False)


def whiteboard(s: Scene, x, y, width, along) -> None:
    sz = (0.04, width) if along == "y" else (width, 0.04)
    s.box(x, y, 1.45, *sz, 1.0, "0.98 0.98 0.98", solid=False)


def desk(s: Scene, x, y, facing, chair="OfficeChairBlack") -> None:
    """Desk with monitor; the person sits on the side `facing` points away from."""
    s.fuel("AdjTable", x, y, facing - math.pi / 2)
    c, sn = math.cos(facing), math.sin(facing)
    s.fuel("MonitorAndKeyboard", x + 0.12 * c, y + 0.12 * sn, facing + math.pi, z=0.80)
    s.fuel(chair, x - 0.78 * c, y - 0.78 * sn, facing + math.pi / 2)


def stairs(s: Scene, x0, x1, y_low, y_high) -> None:
    """Steps rising from y_low to y_high with hand rails."""
    n = 8
    for k in range(n):
        y = y_low + (y_high - y_low) * (k + 0.5) / n
        h = 0.17 * (k + 1)
        s.box((x0 + x1) / 2, y, h / 2, x1 - x0, abs(y_high - y_low) / n, h, "0.62 0.62 0.60")
        s.box((x0 + x1) / 2, y, h + 0.005, x1 - x0, 0.04, 0.012, "0.95 0.75 0.10", solid=False)
    s.block("stairs", (x0 + x1) / 2, (y_low + y_high) / 2, x1 - x0, abs(y_high - y_low))


def lift_doors(s: Scene, y, out) -> None:
    """Two lift doors on the shaft wall at y; out = -1 south, +1 north."""
    face = y + out * (WALL / 2 + 0.01)
    for cx in (17.45, 18.55):
        s.box(cx, face, 1.05, 0.96, 0.03, 2.1, "0.30 0.32 0.35", solid=False)
        for d in (-0.21, 0.21):
            s.box(cx + d, face + out * 0.015, 1.0, 0.40, 0.03, 2.0, "0.75 0.77 0.80", solid=False)
    s.box(18.0, face + out * 0.01, 1.15, 0.08, 0.03, 0.2, "0.95 0.80 0.2", solid=False)


def stalls(s: Scene, x0, n, y_wall, depth=1.5, width=1.1) -> None:
    """Toilet cubicles against the north wall, doors to the south."""
    c = "0.45 0.60 0.68"
    y = y_wall - WALL / 2 - depth / 2
    for k in range(n + 1):
        s.box(x0 + k * width, y, 1.05, 0.04, depth, 1.9, c)
        s.block("partition", x0 + k * width, y, 0.06, depth)
    for k in range(n):
        cx = x0 + (k + 0.5) * width
        s.fuel("Toilet", cx, y_wall - WALL / 2 - 0.46, S)
        front = y_wall - WALL / 2 - depth
        s.box(cx, front, 1.05, width - 0.06, 0.03, 1.8, "0.55 0.70 0.78")
        s.block("stall door", cx, front, width, 0.06)


def sinks(s: Scene, x_wall, ys) -> None:
    """Washbasins with mirrors on the east wall."""
    x = x_wall - WALL / 2
    for y in ys:
        s.fuel("BathroomSink", x, y, -math.pi / 2, z=0.62)
        s.box(x - 0.2, y, 0.31, 0.2, 0.2, 0.62, "0.9 0.9 0.9")
        s.box(x - 0.01, y, 1.5, 0.02, 0.5, 0.7, "0.70 0.82 0.88", solid=False)
        s.block("sink", x - 0.23, y, 0.46, 0.5)


def booths(s: Scene) -> None:
    """Three glass phone booths along the south wall of the phone booth room."""
    x0, w, y0, d = 19.4, 1.35, 11.075, 1.35
    for k in range(4):
        x = min(x0 + k * w, 23.7)
        s.box(x, y0 + d / 2, 0.12, 0.06, d, 0.24, "0.2 0.22 0.25")
        s.box(x, y0 + d / 2, 1.2, 0.04, d, 1.9, "0.55 0.78 0.85", alpha=0.4)
        s.block("booth wall", x, y0 + d / 2, 0.08, d)
    for k in range(3):
        cx = x0 + (k + 0.5) * w
        s.box(cx, y0 + 0.2, 0.95, w - 0.1, 0.35, 0.05, "0.6 0.42 0.25")
        s.box(cx - 0.3, y0 + 0.08, 1.2, 0.16, 0.08, 0.28, "0.1 0.1 0.12", solid=False)
        s.cyl(cx, y0 + 0.75, 0.35, 0.18, 0.7, "0.20 0.35 0.60")
        s.block("booth", cx, y0 + 0.5, w, 1.0)


def furnish(s: Scene) -> None:
    """Furniture of every room."""
    # --- west
    meeting_table(s, 2.4, 1.95, rows=(1.2, 2.4, 3.6), y_off=1.05, chair="OfficeChairBlue")
    screen(s, 0.11, 1.95, 1.6, "y")
    counter(s, 0.42, 6.0, 0.6, 2.3, h=0.9, body="0.85 0.86 0.84", top="0.30 0.30 0.32")
    s.fuel("KitchenSink", 0.5, 7.6, 0.0)
    s.fuel("Fridge", 0.42, 8.5, 0.0)
    s.fuel("VendingMachine", 0.45, 9.5, 0.0)
    for y in (5.7, 9.3):
        s.fuel("AdjTable", 2.8, y, 0.0)
        for dx in (-0.4, 0.4):
            s.fuel("WoodenChair", 2.8 + dx, y - 0.62, N)
            s.fuel("WoodenChair", 2.8 + dx, y + 0.62, S)
    s.fuel("Sofa", 0.75, 12.5, 0.0)
    s.fuel("CoffeeTable", 2.0, 12.5)
    s.fuel("MiniSofa", 2.1, 11.2, N)
    s.fuel("MiniSofa", 2.1, 13.8, S)
    plant(s, 0.45, 14.1)
    plant(s, 5.0, 14.0)
    meeting_table(s, 2.4, 16.7, rows=(1.2, 2.4, 3.6), y_off=1.05, chair="OfficeChairGrey")
    screen(s, 0.11, 16.7, 1.6, "y")
    copier(s, 1.0, 21.5)
    copier(s, 2.1, 21.5)
    s.fuel("AdjTable", 0.55, 19.5, N)
    s.fuel("StorageRack", 4.0, 21.5, 0.0)
    meeting_table(
        s, 10.35, 11.6, rows=(-1.15, 0.0, 1.15), y_off=1.05, chair="OfficeChairBlack", yaw=N
    )
    screen(s, 10.35, 14.69, 1.8, "x")
    whiteboard(s, 12.1, 11.6, 2.4, "y")
    # --- north
    copier(s, 8.5, 21.5)
    copier(s, 9.6, 21.5)
    s.fuel("StorageRack", 10.75, 19.8, N)
    s.fuel("AdjTable", 8.2, 19.2, N)
    stalls(s, 11.95, 3, 22.0)
    sinks(s, 15.3, (18.3, 19.2))
    for x in (16.5, 18.4, 20.3):
        desk(s, x, 21.4, N)
    s.fuel("StorageRack", 21.0, 19.0, N)
    s.fuel("AdjTable", 15.95, 18.9, N)
    for dx, dy in ((0.12, 0.0), (-0.06, 0.1), (-0.06, -0.1)):  # camera on a tripod
        s.cyl(16.9 + dx, 19.2 + dy, 0.6, 0.015, 1.2, "0.1 0.1 0.1")
    s.box(16.9, 19.2, 1.27, 0.2, 0.12, 0.14, "0.12 0.12 0.14")
    s.block("tripod", 16.9, 19.2, 0.4, 0.35)
    s.fuel("Sofa", 23.2, 21.2, S)
    s.fuel("Sofa", 26.2, 21.2, S)
    s.fuel("CoffeeTable", 23.2, 19.9)
    s.fuel("CoffeeTable", 26.2, 19.9)
    plant(s, 21.95, 21.5)
    plant(s, 27.8, 21.5)
    for x, y, h in ((34.9, 17.2, W_), (34.9, 18.8, W_), (34.9, 20.4, W_)):
        s.fuel("MiniSofa", x, y, h)
    s.box(33.6, 18.9, 0.006, 1.6, 3.6, 0.008, "0.55 0.20 0.18", solid=False)  # rug
    s.fuel("SquareShelf", 32.2, 21.6)
    s.fuel("SquareShelf", 33.2, 21.6)
    plant(s, 35.4, 21.5)
    desk(s, 13.2, 11.65, S)
    desk(s, 15.8, 11.65, S)
    s.fuel("MetalCabinet", 12.6, 14.0, N)
    s.fuel("StorageRack", 16.35, 13.7, N)
    booths(s)
    # --- east
    for y in (12.5, 13.32):
        s.fuel("AdjTable", 25.4, y)
    for dx in (-0.42, 0.42):
        s.fuel("VisitorChair", 25.4 + dx, 11.7, W_)
        s.fuel("VisitorChair", 25.4 + dx, 14.15, 0.0)
    screen(s, 23.91, 12.9, 1.4, "y")
    desk(s, 24.4, 8.2, W_, chair="OfficeChairGrey")
    desk(s, 24.4, 10.0, W_, chair="OfficeChairGrey")
    s.fuel("MetalCabinet", 26.2, 10.65)
    s.fuel("InstrumentCart2", 26.6, 7.6)
    robot_cell(s)
    stalls(s, 31.45, 4, 10.0)
    sinks(s, 36.0, (6.6, 7.4))
    # --- south
    bookshelf(s, 7.98, 2.2, 2.8)  # pigeonholes
    s.fuel("AdjTable", 9.9, 0.6)
    for x, y, a in ((10.5, 2.3, 0.5), (10.55, 1.7, 0.4), (10.5, 2.32, 0.35)):  # parcels
        z = a / 2 if a != 0.35 else 0.5 + a / 2
        s.box(x, y, z, a, a, a, "0.72 0.55 0.35")
        s.block("parcel", x, y, a, a)
    counter(s, 15.35, 2.3, 0.6, 2.8)
    s.fuel("OfficeChairBlack", 16.05, 2.3, W_ / 2 * 3)
    s.fuel("MonitorAndKeyboard", 15.4, 2.3, W_, z=1.09)
    for y in (0.75, 3.9):
        s.fuel("VisitorChair", 11.6, y, S)
    plant(s, 11.5, 4.6)
    plant(s, 16.1, 4.5)
    for d in (-0.48, 0.48):  # glass entrance
        s.box(13.3 + d, 0.11, 1.1, 0.92, 0.04, 2.2, "0.25 0.45 0.55", solid=False)
    s.box(13.3, 0.9, 0.006, 1.8, 1.0, 0.008, "0.22 0.22 0.24", solid=False)  # door mat
    s.fuel("TrolleyBed", 17.25, 1.4, N)
    s.fuel("WhiteCabinet", 19.8, 2.4, N)
    s.fuel("InstrumentCart2", 18.2, 0.5)
    s.fuel("VisitorChair", 19.5, 0.6, 0.0)
    s.box(16.69, 3.4, 1.5, 0.02, 0.5, 0.14, "0.80 0.08 0.08", solid=False)  # red cross
    s.box(16.69, 3.4, 1.5, 0.02, 0.14, 0.5, "0.80 0.08 0.08", solid=False)
    desk(s, 22.4, 1.7, N)
    bookshelf(s, 24.1, 1.9, 2.4)
    plant(s, 20.6, 0.5)
    desk(s, 25.2, 1.3, W_, chair="OfficeChairBlue")
    s.fuel("AdjTable", 27.3, 0.6)
    s.fuel("MetalCabinet", 27.95, 2.2, N)
    s.fuel("MetalCabinet", 27.95, 3.1, N)
    for y in (0.35, 5.6):
        bookshelf(s, 33.9, y, 3.6, along="x")
    bookshelf(s, 35.7, 3.0, 3.6)
    s.fuel("ConfTable", 33.5, 2.9)
    for dx in (-0.9, 0.3):
        s.fuel("WoodenChair", 33.5 + dx, 2.0, N)
        s.fuel("WoodenChair", 33.5 + dx, 3.8, S)
    desk(s, 13.3, 10.35, N)
    desk(s, 15.7, 10.35, N)
    s.fuel("MetalCabinet", 12.6, 8.1, N)
    plant(s, 16.35, 7.7)
    stalls(s, 20.4, 3, 11.0)
    sinks(s, 23.8, (7.75, 8.5))
    # --- lift, stairs, corridors
    lift_doors(s, 7.2, -1)
    lift_doors(s, 14.8, +1)
    stairs(s, 5.58, 7.62, 20.2, 21.92)
    stairs(s, 28.38, 30.42, 1.8, 0.08)
    plant(s, 6.0, 0.5)
    plant(s, 29.9, 21.5)


def meeting_table(s: Scene, x, y, rows, y_off, chair, yaw=0.0) -> None:
    """Conference table with chairs on both long sides."""
    s.fuel("ConfTable", x, y, yaw)
    for r in rows:
        if yaw:
            s.fuel(chair, x - y_off, y + r, yaw)
            s.fuel(chair, x + y_off, y + r, yaw + math.pi)
        else:
            s.fuel(chair, r, y - y_off, math.pi)
            s.fuel(chair, r, y + y_off, 0.0)


def robot_cell(s: Scene) -> None:
    """Robotics lab: work benches, an arm built from plain shapes, storage."""
    desk(s, 35.4, 11.2, E_)
    desk(s, 35.4, 14.8, E_)
    s.box(33.4, 13.2, 0.4, 1.0, 1.0, 0.8, "0.30 0.32 0.36")
    s.block("robot table", 33.4, 13.2, 1.0, 1.0)
    s.cyl(33.4, 13.2, 0.9, 0.12, 0.2, "0.2 0.2 0.22")
    s.cyl(33.4, 13.2, 1.25, 0.08, 0.6, "0.95 0.45 0.05")
    s.box(33.15, 13.2, 1.55, 0.6, 0.12, 0.12, "0.95 0.45 0.05")
    s.cyl(32.9, 13.2, 1.38, 0.05, 0.3, "0.2 0.2 0.22")
    s.fuel("StorageRack", 32.0, 15.5)
    s.fuel("StorageRack", 33.4, 15.5)


# ------------------------------------------------------------------ floors


PPM = 80  # floor image, pixels per metre


def floor_image(kind: str, w: float, h: float) -> Image.Image:
    """Draw one floor covering."""
    rng = np.random.default_rng(0)
    pw, ph = round(w * PPM), round(h * PPM)
    base = {
        "carpet_blue": (92, 116, 150),
        "carpet_grey": (140, 143, 148),
        "carpet_green": (118, 142, 116),
        "tile_warm": (214, 201, 178),
        "tile_grey": (186, 188, 190),
        "tile_white": (222, 228, 230),
        "lab": (176, 190, 198),
        "wood": (178, 132, 86),
        "corridor": (205, 203, 197),
    }[kind]
    im = Image.new("RGB", (pw, ph), base)
    d = ImageDraw.Draw(im)
    if kind == "wood":
        for j, y in enumerate(range(0, ph, 12)):
            for x in range(-(j % 3) * 40, pw, 120):
                k = int(rng.integers(-14, 14))
                d.rectangle((x, y, x + 118, y + 11), fill=tuple(c + k for c in base))
                d.line((x, y, x, y + 11), fill=tuple(c - 35 for c in base))
            d.line((0, y, pw, y), fill=tuple(c - 25 for c in base))
    elif not kind.startswith("carpet"):
        for x in range(0, pw, 48):
            d.line((x, 0, x, ph), fill=tuple(c - 18 for c in base), width=2)
        for y in range(0, ph, 48):
            d.line((0, y, pw, y), fill=tuple(c - 18 for c in base), width=2)
    noise = rng.integers(-5, 6, (ph, pw, 1))
    return Image.fromarray(np.clip(np.asarray(im) + noise, 0, 255).astype(np.uint8))


def build_floor(s: Scene) -> None:
    """One textured rectangle with all floor coverings and the room names."""
    areas = [v for k, v in ROOMS.items() if k != "_lift"]
    areas += [
        (5.5, 0.0, 7.7, H, "corridor"),
        (28.3, 0.0, 30.5, H, "corridor"),
        (7.7, 5.0, 28.3, 7.2, "corridor"),
        (7.7, 14.8, 28.3, 17.0, "corridor"),
    ]
    im = Image.new("RGB", (round(W * PPM), round(H * PPM)), (90, 90, 90))
    for x0, y0, x1, y1, kind in areas:
        im.paste(floor_image(kind, x1 - x0, y1 - y0), (round(x0 * PPM), round((H - y1) * PPM)))
    plate = OUT / "mesh" / "plate.png"
    poses = goal_poses()
    for p in load_map(REPO / "data/places.yaml").places:  # for people; the robot does not read it
        sim_labels.draw_plate({"name": p.name, "color": sim_labels.color(p.type)}, plate)
        with Image.open(plate) as png:
            img = png.resize((round(1.3 * PPM), round(0.6 * PPM)), Image.LANCZOS)
        x, y, _ = poses[p.id]
        im.paste(img, (round((x - 0.65) * PPM), round((H - y - 0.3) * PPM)))
    plate.unlink()
    im.save(OUT / "mesh" / "floor.jpg", quality=90)
    s.mtl["floor"] = "Ka 1 1 1\nKd 1 1 1\nKs 0.02 0.02 0.02\nillum 2\nmap_Kd floor.jpg\n"
    corners = np.array([(0, 0), (W, 0), (W, H), (0, 0), (W, H), (0, H)], float)
    v = np.column_stack([corners - ORIGIN, np.full(6, 0.004)])
    s.tris("floor", v, corners / [W, H], np.tile([0.0, 0.0, 1.0], (6, 1)))


# ------------------------------------------------------------------ poses, map, checks


def goal_poses() -> dict[str, tuple[float, float, float]]:
    """1.05 m inside the door, looking into the room (plan coordinates)."""
    out = {}
    for room, side, c, _, _ in OPENINGS:
        if room.startswith("_"):
            continue
        axis, line = opening_line(room, side)
        sign, yaw = {"W": (1, E_), "E": (-1, W_), "S": (1, N), "N": (-1, S)}[side]
        inside = line + sign * 1.05
        out[room] = (inside, c, yaw) if axis == "x" else (c, inside, yaw)
    return out


def occupancy(s: Scene) -> np.ndarray:
    """Boolean grid (row 0 = south) of everything solid, walls and furniture."""
    nx, ny = round((W + 2 * MARGIN) / RES), round((H + 2 * MARGIN) / RES)
    im = Image.new("L", (nx, ny), 0)
    d = ImageDraw.Draw(im)

    def px(p):
        return ((p[0] + MARGIN) / RES - 0.5, (p[1] + MARGIN) / RES - 0.5)

    for x0, y0, x1, y1 in s.walls:
        d.rectangle((*px((x0, y0)), *px((x1, y1))), fill=255)
    for _, pts in s.furniture:
        d.polygon([px(p) for p in pts], fill=255)
    return np.asarray(im) > 0


def dilate(grid: np.ndarray, radius: float) -> np.ndarray:
    """Grow obstacles by `radius` metres."""
    r = math.ceil(radius / RES)
    out = grid.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= (radius / RES) ** 2:
                out |= np.roll(np.roll(grid, dy, 0), dx, 1)
    return out


def reachable(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Cells connected to `start` (4-neighbourhood)."""
    seen = np.zeros_like(free)
    seen[start] = free[start]
    while True:
        grown = seen.copy()
        grown[1:] |= seen[:-1]
        grown[:-1] |= seen[1:]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= free
        if (grown == seen).all():
            return seen
        seen = grown


def cell(x: float, y: float) -> tuple[int, int]:
    return int((y + MARGIN) / RES), int((x + MARGIN) / RES)


def check_layout(s: Scene) -> list[str]:
    """Problems with the layout: unreachable or tight goals, furniture outside the building."""
    grid = occupancy(s)
    ok = reachable(~dilate(grid, 0.30), cell(*ORIGIN))  # robot radius 0.19 m plus margin
    bad = [
        f"{k}: goal not reachable" for k, (x, y, _) in goal_poses().items() if not ok[cell(x, y)]
    ]
    for name, pts in s.furniture:
        if pts.min() < 0 or pts[:, 0].max() > W or pts[:, 1].max() > H:
            bad.append(f"{name} at {pts.mean(0).round(2)} sticks out of the building")
    return bad


def write_map(s: Scene) -> None:
    grid = occupancy(s)
    img = np.full(grid.shape, 254, np.uint8)
    xs = (np.arange(grid.shape[1]) + 0.5) * RES - MARGIN
    ys = (np.arange(grid.shape[0]) + 0.5) * RES - MARGIN
    outside = (xs[None, :] < 0) | (xs[None, :] > W) | (ys[:, None] < 0) | (ys[:, None] > H)
    img[outside] = 205
    img[grid] = 0
    Image.fromarray(img[::-1]).save(OUT / "office.pgm")
    (OUT / "office.yaml").write_text(
        f"image: office.pgm\nmode: trinary\nresolution: {RES}\n"
        f"origin: [{-MARGIN - ORIGIN[0]:.3f}, {-MARGIN - ORIGIN[1]:.3f}, 0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.1\n"
    )


WORLD = """<?xml version="1.0"?>
<!-- Generated by scripts/build_office.py. Do not edit by hand. -->
<sdf version="1.8">
<world name="office">
<physics name="1ms" type="ignored"><max_step_size>0.003</max_step_size>
<real_time_factor>1</real_time_factor><real_time_update_rate>1000</real_time_update_rate></physics>
<plugin name="ignition::gazebo::systems::Physics" filename="ignition-gazebo-physics-system"/>
<plugin name="ignition::gazebo::systems::UserCommands"
 filename="ignition-gazebo-user-commands-system"/>
<plugin name="ignition::gazebo::systems::SceneBroadcaster"
 filename="ignition-gazebo-scene-broadcaster-system"/>
<plugin name="ignition::gazebo::systems::Contact" filename="ignition-gazebo-contact-system"/>
<gravity>0 0 -9.8</gravity>
<scene><ambient>0.75 0.75 0.75 1</ambient><background>0.80 0.86 0.92 1</background>
<shadows>1</shadows></scene>
<light name="sun" type="directional"><cast_shadows>1</cast_shadows><pose>0 0 20 0 0 0</pose>
<diffuse>0.75 0.74 0.70 1</diffuse><specular>0.1 0.1 0.1 1</specular>
<direction>-0.25 0.2 -0.95</direction></light>
<model name="ground_plane"><static>1</static><link name="link">
<collision name="c"><geometry><plane><normal>0 0 1</normal><size>120 120</size></plane></geometry>
</collision>
<visual name="v"><geometry><plane><normal>0 0 1</normal><size>120 120</size></plane></geometry>
<material><ambient>0.55 0.62 0.50 1</ambient><diffuse>0.55 0.62 0.50 1</diffuse></material></visual>
</link></model>
<model name="building"><static>1</static><link name="link">
<visual name="v"><geometry><mesh><uri>mesh/office.obj</uri></mesh></geometry></visual>
%s
</link></model>
</world>
</sdf>
"""


def build_scene() -> Scene:
    (OUT / "mesh").mkdir(parents=True, exist_ok=True)
    s = Scene()
    build_floor(s)
    build_shell(s)
    furnish(s)
    return s


def download_models() -> None:
    """Fetch the furniture from Gazebo Fuel (skips what is already there)."""
    for name in FUEL:
        dest = MODELS / name
        if dest.exists():
            continue
        url = f"https://fuel.gazebosim.org/1.0/OpenRobotics/models/{urllib.parse.quote(name)}.zip"
        with urllib.request.urlopen(url, timeout=120) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        if any(n.startswith("/") or ".." in n.split("/") for n in z.namelist()):
            raise SystemExit(f"unsafe path in {url}")
        dest.mkdir(parents=True)
        z.extractall(dest)
        print(f"downloaded {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", action="store_true", help="only download the furniture models")
    args = ap.parse_args()
    if args.models:
        download_models()
        return
    s = build_scene()
    bad = check_layout(s)
    if bad:
        raise SystemExit("layout problems:\n  " + "\n  ".join(bad))
    n_tri = s.write_mesh(OUT / "mesh" / "office.obj")
    (OUT / "office.sdf").write_text(WORLD % "\n".join(s.parts))
    write_map(s)
    lines = [
        "# Generated by scripts/build_office.py (simulated office). Do not edit by hand.",
        "source: simulated office, sim_world/office.yaml",
        "frame_id: map",
        "poses:",
    ]
    for k, (x, y, yaw) in goal_poses().items():
        lines += [f"  {k}:", f"    x: {x - ORIGIN[0]:.2f}", f"    y: {y - ORIGIN[1]:.2f}"]
        lines += [f"    yaw: {yaw:.3f}"]
    (REPO / "data/sim_poses.yaml").write_text("\n".join(lines) + "\n")
    print(f"office: {s.n_models} pieces of furniture, {n_tri} triangles, {len(goal_poses())} goals")


if __name__ == "__main__":
    main()
