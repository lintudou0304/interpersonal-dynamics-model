"""IMG002_02：v2.0.1 的翻转区、逃逸域与边界定义图。"""

import numpy as np

from model import D, base_params, rhs
from style import (
    DPI,
    SINGLE_FIGSIZE,
    STYLE,
    draw_escape_boundary,
    fill_escape_region,
    phase_arrow,
    style_axis,
)

import matplotlib.pyplot as plt


def figure_img002_02():
    """IMG002_02：v2.0.1 的翻转区、逃逸域与边界定义图。"""
    p = base_params(eps=0.8, R_c=1.0)
    r_min, r_max = 0.0, 5.0
    R_min, R_max = -4.2, 2.2
    fig = plt.figure(figsize=SINGLE_FIGSIZE, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.078, 0.11, 0.895, 0.86])

    # 翻转区：R<0 的竖直条带
    ax.axvspan(R_min, 0.0, facecolor=STYLE["flip_fill"], edgecolor="none", zorder=0)
    # 逃逸域：R<0 且 r>r_b(R)
    R_grid = np.linspace(R_min, 0.0, 1601)
    P_values = p["eps"] * np.tanh(R_grid / p["R_c"])
    rb, curve_mask = fill_escape_region(ax, R_grid, P_values, p, r_max)
    draw_escape_boundary(ax, R_grid, rb, curve_mask, r_max)
    # 翻转边界 R=0
    ax.axvline(0.0, color=STYLE["main"], linestyle=(0, (5, 3)), linewidth=1.8, zorder=4)
    # r=0 处不画颜色边界之外的多余线
    # 粗浅的两条水平相线（I=2 时箭头方向由实际 \dot R 的符号决定）
    for r_value, arrow_positions in [
        (2.5, [-3.35, -2.45, -1.55, -0.65, 0.35, 1.05, 1.75]),
        (1.2, [-3.35, -2.45, -1.55, -0.65, 0.35, 1.05, 1.75]),
    ]:
        ax.plot([R_min, R_max], [r_value, r_value], color=STYLE["ink"], linewidth=0.95, alpha=0.72, zorder=3)
        for x_position in arrow_positions:
            slope = rhs("v2.0.1", x_position, 2.0, r_value, p)
            if np.isfinite(slope) and abs(slope) > 1e-6:
                phase_arrow(ax, x_position, r_value, np.sign(slope), length=0.30, zorder=5)

    # 相线进入逃逸域的交点（D(r)+P=0）
    for r_value in (1.2, 2.5):
        Dv = float(D(r_value, p))
        R_cross = p["R_c"] * np.arctanh(-Dv / p["eps"])
        ax.scatter([R_cross], [r_value], s=34, facecolor="white", edgecolor=STYLE["hard"], linewidth=1.4, zorder=8)

    # 图内直接标出两条边界和区域
    ax.text(-4.08, 4.62, "逃逸域", ha="left", va="top", fontsize=12.5, color=STYLE["ink"])
    ax.text(-4.08, 4.20, r"$D(t)+P(t)<0$", ha="left", va="top", fontsize=11.2, color=STYLE["ink"])
    ax.text(-3.95, 0.27, "翻转区", ha="left", va="bottom", fontsize=11.5, color="#9b4511")
    ax.text(-0.08, 4.72, r"边界 $R=0$", ha="right", va="top", fontsize=10.6, color=STYLE["main"])
    ax.annotate(
        r"边界 $D(t)+P(t)=0$",
        xy=(-0.58, 1.12),
        xytext=(0.30, 1.72),
        fontsize=10.4,
        color=STYLE["hard"],
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=STYLE["hard"], lw=0.9, shrinkA=2, shrinkB=3),
        zorder=9,
    )
    ax.text(R_max - 0.06, 0.16, r"箭头：$I=2$ 时 $R$ 的移动方向", ha="right", va="bottom", fontsize=9.6, color=STYLE["ink"])
    ax.text(
        R_max - 0.06,
        4.78,
        r"示性参数" + "\n" + r"$\epsilon=0.8,\ R_c=1,\ r_c=1$" + "\n" + r"$\beta=2,\ \alpha=0.2$",
        ha="right",
        va="top",
        fontsize=9.4,
        color=STYLE["muted"],
        linespacing=1.35,
    )

    ax.set_xlim(R_min, R_max)
    ax.set_ylim(r_min, r_max)
    ax.set_xticks([-4, -3, -2, -1, 0, 1, 2])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.grid(True, color=STYLE["grid"], linewidth=0.8, alpha=0.72, zorder=2)
    ax.set_axisbelow(False)
    style_axis(ax, r"关系存量　$R$", r"距离　$r$")
    ax.set_title("")
    return fig
