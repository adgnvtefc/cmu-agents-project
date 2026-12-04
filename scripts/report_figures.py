"""Figures for the ACL report (vector PDF, sized for one column / full width). Values: STATUS.md §8.

  uv run python -m scripts.report_figures      # writes report/figures/{short_tasks,long_tasks,controls}.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "report" / "figures"
FIN, WAY, FIN_HI, WAY_HI, EDGE, INK, MUTED = "#D9D9D9", "#6B6B6B", "#F2B6BF", "#C8102E", "#9A9A9A", "#1F1F1F", "#5C5C5C"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": "#BDBDBD", "pdf.fonttype": 42})


def _style(ax, xmax, xlabel):
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def paired(ax, rows, total, xlabel, legend=True):
    h = 0.38
    for i, (lab, fin, way) in enumerate(rows):
        hi = i == len(rows) - 1
        ax.barh(i + h / 2 + 0.01, fin, h, color=FIN_HI if hi else FIN, edgecolor="none" if hi else EDGE, linewidth=0.4)
        ax.barh(i - h / 2 - 0.01, way, h, color=WAY_HI if hi else WAY)
        ax.text(fin + total * 0.012, i + h / 2, str(fin), va="center", fontsize=6.5, color=MUTED)
        ax.text(way + total * 0.012, i - h / 2, str(way), va="center", fontsize=6.5, color=INK,
                fontweight="bold" if hi else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    _style(ax, total, xlabel)
    if legend:
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=FIN, ec=EDGE, lw=0.4), plt.Rectangle((0, 0), 1, 1, fc=WAY)],
                  labels=["Task completed", "Joint success (task + every preference)"], loc="lower center",
                  bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / f"{name}.pdf")


def main():
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    paired(ax, [("Zero-shot (C0)", 18, 0), ("Demos in prompt (C1)", 22, 7), ("Skill file, 7B (C2)", 16, 9),
                ("Skill file, 32B (C2)", 20, 8), ("Skill file + shots (C2)", 14, 7), ("Skill file, habits (C2)", 21, 10),
                ("LoRA + skill file (C4)", 21, 16), ("Per-user LoRA (C3)", 32, 30)], 36, "Test tasks (of 36)")
    save(fig, "short_tasks")

    fig, ax = plt.subplots(figsize=(3.1, 2.1))
    rows = [("Zero-shot (C0)", 14), ("Skill file, long (C2)", 21), ("LoRA, short only", 35),
            ("Demos in prompt (C1)", 35), ("LoRA + skill file (C4)", 57), ("LoRA, long demos (C3)", 68)]
    for i, (lab, v) in enumerate(rows):
        hi = i == len(rows) - 1
        ax.barh(i, v, 0.62, color=WAY_HI if hi else WAY)
        ax.text(v + 1.2, i, f"{v}%", va="center", fontsize=6.5, color=INK, fontweight="bold" if hi else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    _style(ax, 100, "Sub-goals completed (%), Alice, 9 long tasks")
    save(fig, "long_tasks")

    fig, ax = plt.subplots(figsize=(3.1, 1.9))
    paired(ax, [("Zero-shot (C0)", 7, 0), ("Other users' LoRA (C5)", 15, 0), ("Pooled LoRA (C6)", 15, 0),
                ("This user's LoRA (C3)", 15, 14)], 18, "Test tasks (of 18), email + calendar")
    save(fig, "controls")


if __name__ == "__main__":
    main()
