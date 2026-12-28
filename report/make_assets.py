"""Tables and figures of the report, read from results/ (run from the repository root).

python -m experiments.compare_papers && python report/make_assets.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

R = Path("report")
A = Path("results/baselines/analysis")
NAME = {"B-dev": "B", "E-1q": "E-1", "CLARA-style": "CLARA*", "AtA-prune": "AtA-prune*",
        "AtA-rerun": "AtA-rerun*"}  # fmt: skip
ORDER = ["A", "A-LLM", "B-dev", "C", "D", "E", "E-1q", "F", "CLARA-style", "AtA-prune", "AtA-rerun"]
LONG = {"A": "A: không hỏi", "A-LLM": "A-LLM: không hỏi", "B-dev": "B: thứ tự cố định",
        "C": "C: IG, Bayes", "D": "D: IG, lọc cứng", "E": "\\textbf{E: đề xuất}",
        "E-1q": "E-1: tối đa một câu", "F": "F: LLM tự hỏi"}  # fmt: skip
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def nm(c):
    return NAME.get(c, c)


def vn(v, sign=False):
    if pd.isna(v):
        return "--"
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return s.replace(".", "{,}").join("$$")


def row(m, i):
    """Values of a condition, or None while its LLM responses are not recorded."""
    return m.loc[i] if i in m.index else None


def cells(m, i, keys):
    r = row(m, i)
    return [r"\chuaco"] * len(keys) if r is None else [vn(r[k]) for k in keys]


def tab(name, caption, cols, head, rows, size="\\small"):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (R / "generated" / f"{name}.tex").write_text(
        f"\\begin{{table}}[H]\n\\centering{size}\n"
        f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
        f"{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def tables():
    m = pd.read_csv(A / "main.csv").set_index(["eps_level", "condition"])
    mid = m.loc["mid"]
    cols = ["goal_acc", "wrong", "unresolved", "acc_all", "qe", "J"]
    tab("chinh", "Kết quả chính ở mức nhiễu vừa ($\\varepsilon_{\\text{thật}} = 0{,}1$). "
        "Ba cột đầu tính trên 40 lệnh có đích, ba cột sau trên cả 45 lệnh.", "lcccccc",
        "Phương pháp & Đúng & Sai & Chưa & Acc & Q/E & $J$",
        [[LONG.get(c, nm(c)), *cells(mid, c, cols)] for c in ORDER])  # fmt: skip
    keep = ["A", "B-dev", "C", "E", "E-1q", "F", "CLARA-style", "AtA-prune", "AtA-rerun"]
    tab("nhieu", "Tỷ lệ đi đúng và đi sai theo mức nhiễu trả lời.", "lcccccc",
        " & \\multicolumn{3}{c}{Đúng} & \\multicolumn{3}{c}{Sai} \\\\\n"
        "Phương pháp & 0 & 0{,}1 & 0{,}2 & 0 & 0{,}1 & 0{,}2".replace("{,}", ","),
        [[nm(c), *(x for k in ("goal_acc", "wrong") for e in ("low", "mid", "high")
                   for x in cells(m.loc[e], c, [k]))] for c in keep])  # fmt: skip
    c = pd.read_csv(A / "clara.csv").set_index("condition")
    k = ["cls_acc", "auroc", "f1_ask", "before", "after_mid", "gap_mid"]
    tab("clara", "Đánh giá theo chỉ số của CLARA (mức nhiễu vừa).", "lcccccc",
        " & & & & \\multicolumn{3}{c}{Tỷ lệ đúng trên lệnh mơ hồ} \\\\\n"
        "Phương pháp & Phân loại & AUROC & F1 & Trước hỏi & Sau hỏi & Mức tăng",
        [[nm(i), *cells(c, i, k)] for i in ("C", "E", "F", *ORDER[-3:])])  # fmt: skip
    a = pd.read_csv(A / "ask_to_act.csv").set_index("condition")
    k = ["ambig5", "asked_share", "answerable5", "wasted5", "auroc", "auprc"]
    tab("ata", "Đánh giá theo chỉ số của Ask-to-Act.", "lcccccc",
        "Phương pháp & Ambig@5 & Tỷ lệ hỏi & Answerable@5 & Wasted@5 & AUROC & AUPRC",
        [[nm(i), *(vn(r[x]) for x in k)] for i, r in a.iterrows()])  # fmt: skip
    p = pd.read_csv(A / "paired.csv")
    rows = []
    for pair in ("E - CLARA-style", "E - AtA-prune", "E - AtA-rerun", "E-1q - CLARA-style",
                 "E-1q - AtA-prune", "E-1q - AtA-rerun"):  # fmt: skip
        d = p[(p.pair == pair) & (p.eps_level == "mid")].set_index("metric")
        x, y = pair.split(" - ")
        vals = [r"\chuaco"] * 3
        if not d.empty:
            ds = [d.loc[q] for q in ("correct", "wrong", "turns")]
            vals = [f"{vn(r['diff'], 1)} [{vn(r.lo, 1)}; {vn(r.hi, 1)}]" for r in ds]
        rows.append([f"{nm(x)} $-$ {nm(y)}", *vals])
    tab("cap", "Chênh lệch theo cặp ở mức nhiễu vừa, kèm KTC 95\\%.", "lccc",
        "So sánh & Đúng & Sai & Q/E", rows, "\\footnotesize")  # fmt: skip
    f = yaml.safe_load(Path("data/frozen_baselines.yaml").read_text())
    g = lambda v: f"{v:.2f}".replace(".", "{,}")  # noqa: E731
    (R / "generated" / "thresholds.tex").write_text(
        f"Ngưỡng chọn trên dev: $\\sigma \\le {g(f['sigma'])}$ cho CLARA* (từ 8 lệnh rõ); "
        f"$\\tau = {g(f['tau']['AtA-prune'])}$ cho AtA-prune* và "
        f"$\\tau = {g(f['tau']['AtA-rerun'])}$ cho AtA-rerun*.\n"
    )
    return m


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=INK2, length=0)
    ax.grid(color="#ececec", lw=0.7)
    ax.set_axisbelow(True)


def comma(ax, d=1):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.{d}f}".replace(".", ","))
    ax.xaxis.set_major_formatter(f)
    ax.yaxis.set_major_formatter(f)


def figures(m):
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    series = [("E", BLUE, "o", "-"), ("CLARA-style", ORANGE, "s", "-"),
              ("AtA-prune", AQUA, "^", "-"), ("C", INK2, "D", "--")]  # fmt: skip
    for ax, k, t in ((axes[0], "goal_acc", "Đi đúng đích"), (axes[1], "wrong", "Đi sai đích")):
        for c, col, mk, ls in series:
            if ("mid", c) not in m.index:
                continue
            y = [m.loc[(e, c), k] for e in ("low", "mid", "high")]
            ax.plot([0, 0.1, 0.2], y, color=col, marker=mk, ls=ls, lw=2, ms=6.5, mec="white",
                    label=LINE.get(c, nm(c)))  # fmt: skip
        style(ax)
        ax.set_title(t, loc="left", fontsize=9.5)
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_xlabel("Xác suất trả lời sai")
        comma(ax)
    axes[0].set_ylim(0.4, 1)
    axes[1].set_ylim(0, 0.6)
    axes[0].set_ylabel("Tỷ lệ trên 40 lệnh có đích")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(R / "figures" / "theo_nhieu.pdf")

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    d = m.loc["mid"]
    same = d.loc["AtA-prune"].equals(d.loc["AtA-rerun"])  # one point, one label
    assert same, "AtA-rerun differs now: plot it separately"
    groups = [("TF-IDF", ["A", "B-dev", "C"], INK2, "D"),
              ("LLM + IG (đề xuất)", ["E", "E-1q"], BLUE, "o"),
              ("LLM, phương pháp khác", ["A-LLM", "F", "CLARA-style", "AtA-prune"],
               ORANGE, "s")]  # fmt: skip
    for lab, cs, col, mk in groups:
        cs = [c for c in cs if c in d.index]
        ax.scatter(d.loc[cs, "qe"], d.loc[cs, "acc_all"], s=52, color=col, marker=mk,
                   edgecolor="white", lw=1, label=lab, zorder=3)  # fmt: skip
        for c in cs:
            dx, dy, ha = OFFSET.get(c, (7, -3, "left"))
            lab_c = "AtA-prune*, AtA-rerun*" if same and c == "AtA-prune" else nm(c)
            ax.annotate(lab_c, (d.loc[c, "qe"], d.loc[c, "acc_all"]), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=8.5)  # fmt: skip
    style(ax)
    comma(ax)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("Số câu hỏi trung bình mỗi lệnh (Q/E)")
    ax.set_ylabel("Acc trên 45 lệnh")
    ax.set_xlim(-0.05, 1.25)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(R / "figures" / "acc_qe.pdf")


def scanned_map():
    """The map the robot scanned, with the 24 taught poses; the five goals are highlighted."""
    meta = yaml.safe_load(Path("maps/field_office.yaml").read_text())
    img = plt.imread(Path("maps") / meta["image"])
    x0, y0, res = *meta["origin"][:2], meta["resolution"]
    h, w = img.shape
    doc = yaml.safe_load(Path("data/field_poses.yaml").read_text())
    goals = set(pd.read_csv("results/field/runs_field.csv").target)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.imshow(img, cmap="gray", extent=(x0, x0 + w * res, y0, y0 + h * res), vmin=0, vmax=255)
    for k, p in doc["poses"].items():
        g = k in goals
        up = k not in BELOW
        ax.plot(p["x"], p["y"], "o", ms=6.5 if g else 4.5, color=ORANGE if g else BLUE, mec="white")
        ax.annotate(VN[k], (p["x"], p["y"]), xytext=(0, 5 if up else -5), ha="center",
                    va="bottom" if up else "top", textcoords="offset points", fontsize=6.5,
                    fontweight="bold" if g else "normal",
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.6})  # fmt: skip
    ax.plot(doc["dock"]["x"], doc["dock"]["y"], "s", ms=6, color=INK, mec="white")
    ax.annotate("Trạm sạc", (doc["dock"]["x"], doc["dock"]["y"]), xytext=(0, -5), ha="center",
                va="top", textcoords="offset points", fontsize=6.5)  # fmt: skip
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_yticks(range(0, 20, 5))
    ax.spines[:].set_color("#cccccc")
    ax.tick_params(colors=INK2, length=0)
    fig.tight_layout()
    fig.savefig(R / "figures" / "ban_do_quet.pdf", dpi=200)


BELOW = {"restroom_1", "it_helpdesk", "phone_booth", "director_office", "mail_room"}
VN = {
    "meeting_room_a": "Phòng họp A", "meeting_room_b": "Phòng họp B",
    "meeting_room_c": "Phòng họp C", "meeting_room_d": "Phòng họp D",
    "cafeteria": "Nhà ăn", "staff_lounge": "Phòng nghỉ", "printer_room_1": "Phòng in 1",
    "printer_room_2": "Phòng in 2", "restroom_1": "Vệ sinh 1", "restroom_2": "Vệ sinh 2",
    "restroom_3": "Vệ sinh 3", "robotics_lab": "PTN robot", "electronics_lab": "PTN điện tử",
    "vision_lab": "PTN thị giác", "it_helpdesk": "Hỗ trợ CNTT", "quiet_room": "Phòng yên tĩnh",
    "phone_booth": "Buồng điện thoại", "reception_desk": "Lễ tân", "mail_room": "Phòng thư",
    "first_aid_room": "Phòng y tế", "director_office": "VP giám đốc", "hr_office": "VP nhân sự",
    "finance_office": "VP tài chính", "library": "Thư viện",
}  # fmt: skip
LINE = {"AtA-prune": "AtA-prune*, AtA-rerun*"}  # identical in every run
OFFSET: dict = {}

if __name__ == "__main__":
    figures(tables())
    scanned_map()
