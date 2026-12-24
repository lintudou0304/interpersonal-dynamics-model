"""绘制不同解释倾向下的解释偏差函数曲线。

f(x) = tanh(x - a) + tanh(a)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = Path(__file__).resolve().parent.name
OUTPUT = ROOT / "img" / CASE_DIR / "interpretation-bias.png"


def pretty_number(value):
    text = f"{value:.2f}"
    if text == "-0.00":
        text = "0.00"
    return text.replace("-", "−")


def draw_curve(ax, x, a, color, linestyle="-", label=None, linewidth=2.2):
    y = np.tanh(x - a) + np.tanh(a)
    ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        label=label,
        zorder=3,
    )


def draw_asymptotes(ax, a, color):
    upper = 1.0 + np.tanh(a)
    lower = -1.0 + np.tanh(a)
    ax.axhline(upper, color=color, linestyle=":", linewidth=1.35, alpha=0.85, zorder=1)
    ax.axhline(lower, color=color, linestyle=":", linewidth=1.35, alpha=0.85, zorder=1)
    ax.text(
        6.75,
        upper + 0.025,
        pretty_number(upper),
        color=color,
        ha="right",
        va="bottom",
        fontsize=10.5,
    )
    ax.text(
        6.75,
        lower - 0.025,
        pretty_number(lower),
        color=color,
        ha="right",
        va="top",
        fontsize=10.5,
    )
    ax.scatter(
        [a],
        [np.tanh(a)],
        s=48,
        facecolor=color,
        edgecolor="black",
        linewidth=0.9,
        zorder=6,
    )


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "stix"

    x = np.linspace(-7.0, 7.0, 2801)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.25),
        dpi=200,
        sharey=True,
        facecolor="white",
    )
    fig.subplots_adjust(left=0.068, right=0.987, bottom=0.13, top=0.83, wspace=0.045)

    panels = [
        (
            axes[0],
            r"$a<0$",
            [
                (-1.2, "#1f77b4", r"$a=-1.2$"),
                (-0.6, "#d62728", r"$a=-0.6$"),
            ],
        ),
        (
            axes[1],
            r"$a>0$",
            [
                (0.6, "#9467bd", r"$a=0.6$"),
                (1.2, "#2ca02c", r"$a=1.2$"),
            ],
        ),
    ]

    for ax, title, curves in panels:
        # a = 0 在左右两图中都作为对称参考。
        draw_curve(
            ax,
            x,
            0.0,
            "#8c8c8c",
            linestyle="--",
            label=r"$a=0$ 参考: $\tanh(x)$",
            linewidth=1.9,
        )
        for a, color, label in curves:
            draw_asymptotes(ax, a, color)
            draw_curve(ax, x, a, color, label=label)

        # 所有曲线的拐点都在 (a, tanh(a))；a = 0 时即原点。
        ax.scatter([0], [0], s=46, facecolor="black", edgecolor="black", zorder=7)
        ax.text(0.28, -0.18, r"$(0,\,0)$", fontsize=11, color="#222222")

        ax.axhline(0, color="black", linewidth=1.05, zorder=2)
        ax.axvline(0, color="black", linewidth=1.05, zorder=2)
        ax.set_xlim(-7, 7)
        ax.set_ylim(-2.3, 2.3)
        ax.set_xticks(np.arange(-6, 7, 2))
        ax.set_yticks(np.arange(-2, 3, 1))
        ax.set_xlabel(r"$x$", fontsize=13)
        ax.set_title(title, fontsize=17, pad=9)
        ax.grid(True, color="#c8c8c8", linestyle="-", linewidth=0.75, alpha=0.48)
        ax.tick_params(axis="both", labelsize=10.5)
        ax.legend(
            loc="upper left",
            fontsize=10.5,
            frameon=True,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#c9c9c9",
        )

    axes[0].set_ylabel(r"$f(x)=\tanh(x-a)+\tanh(a)$", fontsize=12.5)
    fig.suptitle(
        r"$f(x)=\tanh(x-a)+\tanh(a)$ 的定性图像（虚线：渐近线；圆点：拐点 $(a,\tanh a)$）",
        fontsize=17.5,
        y=0.965,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
