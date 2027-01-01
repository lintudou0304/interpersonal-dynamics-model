"""IMG002_03：v2.0.2 与 v2.0.3 的边界演化与 P(R) 曲线。"""

import numpy as np

from model import P, base_params
from style import DPI, STYLE, draw_escape_boundary, fill_escape_region, style_axis

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt


def _draw_version_phase(ax, kind, p, R_min, R_max, r_max, legend_loc="lower right"):
    """画单版的 R–r 相平面：翻转区、逃逸域与逃逸边界。"""
    R_c = p["R_c"]
    ax.axvspan(R_min, R_c, facecolor=STYLE["flip_fill"], edgecolor="none", zorder=0)
    R_grid = np.linspace(R_min, R_c - 1e-6, 1801)
    P_values = P(kind, R_grid, p)
    rb, curve_mask = fill_escape_region(ax, R_grid, P_values, p, r_max)
    draw_escape_boundary(ax, R_grid, rb, curve_mask, r_max)
    ax.axvline(R_c, color=STYLE["main"], linestyle=(0, (5, 3)), linewidth=1.7, zorder=4)
    handles = [
        Patch(facecolor=STYLE["flip_fill"], edgecolor="none", label=r"翻转区 $P<0$"),
        Patch(facecolor=STYLE["escape_fill"], edgecolor="none", label=r"逃逸域 $D+P<0$"),
        Line2D([0], [0], color=STYLE["hard"], lw=1.8, label=r"逃逸边界 $D+P=0$"),
    ]
    ax.legend(
        handles=handles,
        loc=legend_loc,
        frameon=False,
        fontsize=9.8,
        handlelength=1.9,
        labelspacing=0.35,
        borderaxespad=0.7,
    )
    ax.set_xlim(R_min, R_max)
    ax.set_ylim(0.0, r_max)
    ax.set_xticks([-4, -3, -2, -1, 0, 1])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.grid(True, color=STYLE["grid"], linewidth=0.78, alpha=0.72, zorder=2)
    ax.set_axisbelow(False)
    ax.text(
        R_c + 0.10,
        r_max * 0.93,
        r"$R=R_c$",
        ha="left",
        va="top",
        fontsize=10.8,
        color=STYLE["main"],
        zorder=8,
    )


def figure_img002_03():
    """IMG002_03：v2.0.2 与 v2.0.3 的边界演化及 P(R) 曲线。"""
    # 两版均取 epsilon=0.8、R_c=-1；这次对照只展示 P 的函数形状如何改变逃逸域，
    # 不据此比较两版的区域面积。
    p = base_params(eps=0.8, R_c=-1.0)
    R_min, R_max, r_max = -4.6, 1.6, 5.0

    fig = plt.figure(figsize=(15.6, 8.4), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.985,
        top=0.965,
        bottom=0.075,
        hspace=0.34,
        wspace=0.18,
        height_ratios=[1.08, 1.0],
    )

    ax202_phase = fig.add_subplot(gs[0, 0])
    ax203_phase = fig.add_subplot(gs[0, 1])
    ax202_P = fig.add_subplot(gs[1, 0])
    ax203_P = fig.add_subplot(gs[1, 1])

    _draw_version_phase(ax202_phase, "v2.0.2", p, R_min, R_max, r_max, legend_loc="lower right")
    _draw_version_phase(ax203_phase, "v2.0.3", p, R_min, R_max, r_max, legend_loc="lower right")
    ax202_phase.text(R_min + 0.12, r_max * 0.96, r"v2.0.2　$R_c=-1$", ha="left", va="top", fontsize=12.2, color=STYLE["ink"], zorder=8)
    ax203_phase.text(R_min + 0.12, r_max * 0.96, r"v2.0.3　$R_c=-1$", ha="left", va="top", fontsize=12.2, color=STYLE["ink"], zorder=8)
    style_axis(ax202_phase, "", r"距离　$r$", fontsize=11.8)
    style_axis(ax203_phase, "", r"距离　$r$", fontsize=11.8)
    ax202_phase.tick_params(labelbottom=False)
    ax203_phase.tick_params(labelbottom=False)

    # v2.0.2 的 P(R)：上下饱和于 ±1
    R_left = np.linspace(R_min, R_max, 1401)
    P202 = np.tanh(p["eps"] * (R_left - p["R_c"]))
    ax202_P.plot(R_left, P202, color=STYLE["main"], linewidth=2.6, zorder=4)
    ax202_P.axhline(1.0, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=1.0, alpha=0.85, zorder=2)
    ax202_P.axhline(-1.0, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=1.0, alpha=0.85, zorder=2)
    ax202_P.axvline(p["R_c"], color=STYLE["axis"], linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.9, zorder=2)
    ax202_P.axhline(0.0, color=STYLE["grid"], linewidth=0.8, zorder=1)
    ax202_P.scatter([p["R_c"]], [0.0], s=44, color=STYLE["hard"], edgecolor="white", linewidth=1.1, zorder=7)
    ax202_P.text(R_min + 0.12, 0.90, r"$P$ 的上下限始终在 $\pm 1$ 内", ha="left", va="top", fontsize=10.2, color=STYLE["muted"])
    ax202_P.text(R_max - 0.08, 0.86, r"$R=R_c$", ha="right", va="top", fontsize=10.2, color=STYLE["ink"])
    ax202_P.set_xlim(R_min, R_max)
    ax202_P.set_ylim(-1.16, 1.16)
    ax202_P.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax202_P.set_yticklabels(["-1", "-0.5", "0", "0.5", "1"])
    ax202_P.grid(True, color=STYLE["grid"], linewidth=0.78, alpha=0.72, zorder=2)
    ax202_P.set_axisbelow(False)
    style_axis(ax202_P, r"关系存量　$R$", r"偏心效应　$P(t)$", fontsize=11.8)
    ax202_P.text(0.99, 0.04, "v2.0.2", transform=ax202_P.transAxes, ha="right", va="bottom", fontsize=10.6, color=STYLE["muted"])

    # v2.0.3 的 P(R)：在 R=R_c 两侧分别趋于 -inf 与 +inf
    R_left3 = np.linspace(R_min, p["R_c"] - 1e-4, 1401)
    R_right3 = np.linspace(p["R_c"] + 1e-4, R_max, 1401)
    P_left3 = p["eps"] / (1.0 - np.exp(-(R_left3 - p["R_c"])))
    P_right3 = p["eps"] / (1.0 - np.exp(-(R_right3 - p["R_c"])))
    ax203_P.plot(R_left3, P_left3, color=STYLE["main"], linewidth=2.6, zorder=4)
    ax203_P.plot(R_right3, P_right3, color=STYLE["main"], linewidth=2.6, zorder=4)
    ax203_P.axvline(p["R_c"], color=STYLE["axis"], linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.9, zorder=2)
    ax203_P.axhline(0.0, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=0.9, alpha=0.75, zorder=2)
    ax203_P.axhline(p["eps"], color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=0.95, alpha=0.85, zorder=2)
    ax203_P.text(R_min + 0.12, 0.35, r"$R\to-\infty:\ P\to 0^-$", ha="left", va="bottom", fontsize=10.0, color=STYLE["muted"])
    ax203_P.text(R_max - 0.08, p["eps"] + 0.12, r"$P\to\epsilon$", ha="right", va="bottom", fontsize=10.0, color=STYLE["muted"])
    ax203_P.text(p["R_c"] - 0.12, -3.35, r"$P\to-\infty$", ha="right", va="bottom", fontsize=10.0, color=STYLE["ink"])
    ax203_P.text(p["R_c"] + 0.12, 2.15, r"$P\to+\infty$", ha="left", va="bottom", fontsize=10.0, color=STYLE["ink"])
    ax203_P.text(p["R_c"] + 0.10, 0.10, r"$R=R_c$ 处无定义", ha="left", va="bottom", fontsize=9.8, color=STYLE["hard"])
    ax203_P.set_xlim(R_min, R_max)
    ax203_P.set_ylim(-4.0, 3.0)
    ax203_P.set_yticks([-4, -2, 0, 2])
    ax203_P.grid(True, color=STYLE["grid"], linewidth=0.78, alpha=0.72, zorder=2)
    ax203_P.set_axisbelow(False)
    style_axis(ax203_P, r"关系存量　$R$", r"偏心效应　$P(t)$", fontsize=11.8)
    ax203_P.text(0.99, 0.04, "v2.0.3", transform=ax203_P.transAxes, ha="right", va="bottom", fontsize=10.6, color=STYLE["muted"])

    return fig
