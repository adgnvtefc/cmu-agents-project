"""Poster charts (Results 1-3) with labelled axes. Values are the final numbers in STATUS.md §8.

  uv run python -m scripts.poster_plots        # writes poster/result{1,2,3}.{png,svg}
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "poster"
FIN, WAY = "#D9D9D9", "#6B6B6B"            # finished the task / finished it the user's way
FIN_HI, WAY_HI = "#F2B6BF", "#C8102E"      # same, for the highlighted (per-user LoRA) bar
EDGE, INK, MUTED = "#9A9A9A", "#1F1F1F", "#5C5C5C"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#BDBDBD",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})


def style(ax, xmax, xlabel):
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def paired(path, rows, total, xlabel, hi_last=True, size=(9, 5.2)):
    """rows: (label, finished, users_way), bottom to top."""
    fig, ax = plt.subplots(figsize=size)
    h = 0.38
    for i, (lab, fin, way) in enumerate(rows):
        hi = hi_last and i == len(rows) - 1
        ax.barh(i + h / 2 + 0.01, fin, h, color=FIN_HI if hi else FIN, edgecolor=EDGE if not hi else "none", linewidth=0.6)
        ax.barh(i - h / 2 - 0.01, way, h, color=WAY_HI if hi else WAY)
        ax.text(fin + total * 0.01, i + h / 2, f"{fin}", va="center", fontsize=10, color=MUTED)
        ax.text(way + total * 0.01, i - h / 2, f"{way}", va="center", fontsize=10.5,
                color=INK, fontweight="bold" if hi else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.get_yticklabels()[-1].set_fontweight("bold") if hi_last else None
    style(ax, total, xlabel)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=FIN, ec=EDGE, lw=0.6),
                       plt.Rectangle((0, 0), 1, 1, color=WAY)],
              labels=["Finished the task", "Finished it the user's way (task + every preference)"],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10.5)
    fig.tight_layout()
    save(fig, path)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / f"{name}.png")


def main():
    # Result 1: 36 short tasks, all 12 user x skill pairs (STATUS §8b, §8g)
    paired("result1", [
        ("No demos (C0)", 18, 0),
        ("Demos in prompt (C1)", 22, 7),
        ("Skill file, Qwen-7B (C2)", 16, 9),
        ("Skill file, Qwen-32B (C2)", 20, 8),
        ("Skill file + screenshots (C2)", 14, 7),
        ("Skill file, habits only (C2)", 21, 10),
        ("LoRA + skill file (C4)", 21, 16),
        ("Per-user LoRA (C3)", 32, 30),
    ], 36, "Test tasks (out of 36)", size=(9.5, 6.2))

    # Result 2: long tasks, Alice, 3 templates, mean sub-goals completed (STATUS §8f, §8e)
    rows = [("No demos (C0)", 14), ("Skill file from long demos (C2)", 21),
            ("LoRA on short tasks only (C3-short)", 35), ("Demos in prompt (C1)", 35),
            ("LoRA + skill file (C4)", 57), ("LoRA on long demos (C3-long)", 68)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (lab, v) in enumerate(rows):
        hi = i == len(rows) - 1
        ax.barh(i, v, 0.62, color=WAY_HI if hi else WAY)
        ax.text(v + 1, i, f"{v}%", va="center", fontsize=11, color=INK, fontweight="bold" if hi else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    style(ax, 100, "Sub-goals completed (%) · Alice · 3 long task templates, 9 tasks")
    fig.tight_layout()
    save(fig, "result2")

    # Result 3: controls, email + calendar, 18 tasks (STATUS §8j)
    paired("result3", [
        ("No demos (C0)", 7, 0),
        ("LoRA on other users' demos (C5)", 15, 0),
        ("One LoRA pooled over all users (C6)", 15, 0),
        ("This user's LoRA (C3)", 15, 14),
    ], 18, "Test tasks (out of 18) · email + calendar", size=(9, 4.4))


if __name__ == "__main__":
    main()
