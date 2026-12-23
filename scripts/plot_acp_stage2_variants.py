"""Draw the registered Stage 2 comparisons without loading models or motion files."""
import argparse
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

if __package__:
    from .compare_acp_stage2 import REPORT, diagnostic, read
else:
    from compare_acp_stage2 import REPORT, diagnostic, read

NAMES = {"base": "基线   单接触分支", "A": "A     冻结解码器", "B": "B     双分支混训", "C": "C     固定参考教师"}
INK, MUTED, GUIDE = "#172f46", "#476077", "#d0dce6"
TEAL, OCHRE = "#04655d", "#92410e"
GOOD = LinearSegmentedColormap.from_list("hit", ("#f1f6f7", "#84ccc0", "#005a57"))
ERROR = LinearSegmentedColormap.from_list("error", ("#fbf7ee", "#fad1a0", "#ae481b"))
FONT = Path("/usr/share/fonts/opentype/noto")
COLUMNS = (
    ("平地", "/ 5", 5), ("翻箱", "/ 5", 5), ("上楼", "/ 7", 7), ("连续", "/ 13", 13),
    ("速度差", "m/s", -.30), ("横偏", "m", -1.0),
    ("三地形", "/ 62", 62), ("全身", "rad", -.24), ("上肢", "rad", -.24), ("足滑", "cm/s", -5.),
    ("平地", "/ 100", 100), ("翻箱", "/ 100", 100), ("上楼", "/ 100", 100),
)


def metrics(r):
    p, f = r["paired_flat"], r["flat"]
    return [*r["free"], r["sweep"]["passed"], f["mean_speed_error"], f["mean_lateral"],
            sum(r["paired"]), p["joint_rmse"], p["body_rmse_rad"]["arms"], 100*p["mean_slip"],
            *(r["validation"][k]["passed"] for k in ("flat", "box", "stairs"))]


def plot(results, anchor, output):
    fig = Figure(figsize=(16.9, 10.1), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-3.8, 13.4), ylim=(16.2, -3.2))
    ax.set_axis_off()

    def label(x, y, text, size=12, color=INK, bold=False, align="center"):
        filename = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
        family = FontProperties(fname=FONT/filename, size=size)
        ax.text(x, y, text, fontproperties=family, va="center", ha=align, color=color)

    label(-3.43, -2.49, "ACP 第二阶段     /     四组策略的步态与通过率", 21, bold=True, align="left")
    label(13.05, -2.49, "T3_27      ·      理想高程      ·      同一起点和训练种子", 12, MUTED, align="right")
    for a,b,title in ((0,6,"手柄直推    ·    无转向修正"),(6,10,"配对轨迹    ·    与动作参考比较"),(10,13,"目标反馈    ·    独立场景")):
        ax.add_patch(Rectangle((a+.02,-1.81), b-a-.04,.79, facecolor="#e6eef4"))
        label((a+b)/2, -1.44, title, 12, INK, True)
    for i,(name,unit,limit) in enumerate(COLUMNS):
        label(i+.5, -.54, name, 12, TEAL if limit>0 else OCHRE, True)
        label(i+.5, -.02, unit, 10, MUTED)
    label(-3.43, -.38, "训练方案", 12, INK, True, "left")
    label(-.65, -.38, "轮次", 12, INK, True)
    y = .43
    for match, title in ((8000,"同轮比较     /     8,000 轮"), (8500,"同轮比较     /     8,500 轮"),
                         (None, "按统一规则选出     /     基线 5 个候选，A 组 4 个，B 组 3 个，C 组 2 个。独立目标及路线扩测不参与筛选。")):
        ax.plot([-3.45, 13.02], [y,y], color=GUIDE, linewidth=.8)
        label(-3.43, y+.39, title, 11, MUTED, True, "left")
        y += .82
        for group, data in results.items():
            n = match or data["selected"]
            row, = [r for r in data["checkpoints"] if r["iteration"] == n]
            label(-3.43, y+.43, NAMES[group], 12, INK, group!="base", "left")
            label(-.65, y+.43, f"{n:,}", 11, MUTED)
            for i,(value,(_,_,limit)) in enumerate(zip(metrics(row), COLUMNS, strict=True)):
                if value is None:
                    label(i+.5, y+.43, "—", 11, MUTED)
                    continue
                frac = min(float(value/abs(limit)),1.)
                shade = GOOD(frac) if limit>0 else ERROR(frac)
                ax.add_patch(Rectangle((i+.02,y), .96,.88, facecolor=shade))
                display = str(value) if limit>0 else f"{value:.2f}" if i in (5,9) else f"{value:.3f}"
                label(i+.5, y+.43, display, 12, "white" if frac>(.70 if limit>0 else .84) else INK, True)
            y += .92
        y += .15
    ax.plot([-3.45, 13.05], [y,y], color=GUIDE, linewidth=.8)
    label(-3.43, y+.53, "绿色为通过数，越高越好。橙色为误差或足滑，越低越好。关节误差和足滑取 16 条平地配对轨迹的均值。", 11, MUTED, align="left")
    label(-3.43, y+1.17, f"第一阶段 L 使用参考接触点，同批平地全身 RMSE {anchor['joint_rmse']:.3f} rad，"
          f"上肢 {anchor['body_rmse_rad']['arms']:.3f} rad，足滑 {100*anchor['mean_slip']:.2f} cm/s。第二阶段四组均只用学习到的规划器。", 11, MUTED, align="left")
    fig.savefig(output, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT/"comparison.png")
    args = parser.parse_args()
    baseline = diagnostic(read(REPORT/"raw/L_16000_reference-flat.json.gz"),
                          read(REPORT/"raw/L_16000_paired.json.gz"))
    plot(read(REPORT/"comparison.json"), baseline, args.output)
