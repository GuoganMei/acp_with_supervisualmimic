"""Rebuild the ACP release comparison from the audited per-job evaluation summaries."""
import argparse
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/acp_post"
LABELS = ("默认三项    / 3", "平地直推    / 5", "翻箱直推    / 5", "上楼直推    / 7",
          "配对总计   / 62", "程序目标   / 30", "连续路线    / 3", "速度误差   m/s")
SCORE = LinearSegmentedColormap.from_list("passed", ("#f0f6f5", "#9bd2c5", "#065e60"))
ERROR = LinearSegmentedColormap.from_list("error", ("#faf5ed", "#f8c38e", "#a34216"))


def values(row):
    tasks = row["successes"]
    paired = [v for k, v in tasks.items() if k.startswith("paired_")]
    goals = row.get("goals", {})
    return [(sum(row["default_cases"].values()), 3),
            *(tasks[k] for k in ("free_flat", "free_box", "free_stairs")),
            (sum(p for p, _ in paired), 62) if len(paired) == 3 else None,
            (sum(v["passed"] for v in goals.values()), 30) if len(goals) == 3 else None,
            row.get("course"), (row["flat_speed_error"], .40)]


def plot(output):
    registry = json.loads((ROOT / "configs/acp/versions.json").read_text())
    fig = Figure(figsize=(16, 10.7), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-3.25, 20.55), ylim=(23.8, -2.6))
    ax.set_axis_off()

    def label(x, y, text, size=11, color="#19354a", bold=False, align="center"):
        font = FontProperties(family=["DejaVu Sans", "Noto Sans CJK JP", "Noto Sans CJK SC"],
                              weight="bold" if bold else "normal", size=size)
        ax.text(x, y, text, ha=align, va="center", fontproperties=font, color=color)

    label(-2.85, -1.63, "T3_27   /   ACP  检查点对比", 22, bold=True, align="left")
    label(20, -1.63, "MuJoCo   ·   理想高程   ·   接触分支   ·   50 Hz", 13, align="right")
    label(-2.85, -.56, "每 500 轮独立评测。绿色越深，通过比例越高。橙色越深，平地平均速度误差越大。蓝框标出定版权重。",
          12, color="#526579", align="left")
    for stage, top, title in (("2", 1.6, "第二阶段    接触规划"), ("3", 12.8, "第三阶段    目标强化")):
        entry = registry[stage]
        job = json.loads((REPORTS / "experiments" / f"{entry['dlc_id']}.json").read_text())
        selected = int(Path(entry["checkpoint"]).stem.split("_")[-1])
        rows = {r["iteration"]: r for r in job["by_checkpoint"]}
        if job["job_name"] != entry["run"] or rows[selected]["sha256"] != entry["sha256"]:
            raise ValueError("Evaluation does not match the selected checkpoint")
        label(-2.85, top-.94, title, 15, bold=True, align="left")
        label(20, top-.94, f"DLC {entry['dlc_id']}    /    定版 {selected:,} 轮", 13, "#2448ba", True, "right")
        for i, title_row in enumerate(LABELS):
            label(-.25, top+i+.5, title_row, 11.5, align="right")
        label(-.25, top+8.53, "千轮", 11, "#526579", align="right")
        for j, step in enumerate(range(500, 10001, 500)):
            cells = values(rows[step]) if step in rows else [None] * len(LABELS)
            for i, cell in enumerate(cells):
                fill, text, color = "#f3f5f8", "–", "#a8b3c1"
                if cell is not None:
                    number, denominator = cell
                    error = i == len(LABELS)-1
                    value = min(1., number / denominator)
                    fill = (ERROR if error else SCORE)(value)
                    text = f"{number:.2f}" if error else str(number)
                    color = "white" if value >= .80 else "#132f3b"
                ax.add_patch(Rectangle((j+.022, top+i+.036), .956, .928, facecolor=fill, edgecolor="none"))
                label(j+.5, top+i+.50, text, 10.5, color, step == selected)
            if step == selected:
                ax.add_patch(Rectangle((j-.025, top-.04), 1.05, 8.08, fill=False, edgecolor="#2750cf", lw=2.5))
            label(j+.5, top+8.53, f"{step/1000:g}", 11, "#2448ba" if step == selected else "#526579", step == selected)
    label(-2.85, 22.65, "默认三项使用平地 0.85 m/s、翻 58 cm 箱 0.70 m/s、上 6 级 15 cm 楼梯 0.62 m/s。程序目标使用实时方向修正，种子 2719。",
          11, color="#526579", align="left")
    fig.savefig(output, dpi=135)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "checkpoints.png")
    plot(parser.parse_args().output)
