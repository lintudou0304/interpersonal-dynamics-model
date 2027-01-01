"""IMG002_04：同一场景下四版的响应对照与两条脱出路径。"""

import numpy as np

from model import D, P, base_params, integrate
from style import (
    DPI,
    STYLE,
    draw_escape_boundary,
    fill_escape_region,
    phase_arrow,
    style_axis,
)

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt


def figure_img002_04():
    """IMG002_04：四版响应对照与等时间、见面两条脱出路径。"""
    eps = 0.6
    R0 = -2.4
    r_far = 2.0
    r_near = 0.5
    t_pulse = 1.0
    t_end = 8.0
    versions = [
        ("v2.0.1", 1.0, "适得其反"),
        ("v2.0.2", -1.0, "仍会适得其反"),
        ("v2.0.3", -1.0, "于事无补"),
        ("v2.0.4", 1.0, "不再翻转"),
    ]

    fig = plt.figure(figsize=(15.6, 8.6), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(
        2,
        4,
        left=0.06,
        right=0.985,
        top=0.96,
        bottom=0.085,
        hspace=0.47,
        wspace=0.30,
        height_ratios=[1.0, 1.12],
    )
    top_axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_wait = fig.add_subplot(gs[1, 0:2])
    ax_meet = fig.add_subplot(gs[1, 2:4])

    for index, (ax, (kind, R_c, verdict)) in enumerate(zip(top_axes, versions)):
        p = base_params(eps=eps, R_c=R_c)
        t_with, R_with = integrate(
            kind,
            R0,
            p,
            [(0.0, t_pulse, 1.0, r_far), (t_pulse, t_end, 0.0, r_far)],
        )
        t_without, R_without = integrate(kind, R0, p, [(0.0, t_end, 0.0, r_far)])
        ax.axvspan(0.0, t_pulse, facecolor=STYLE["habit_band"], edgecolor="none", zorder=0)
        ax.plot(t_without, R_without, color=STYLE["muted"], linestyle=(0, (4, 3)), linewidth=1.7, zorder=3)
        ax.plot(t_with, R_with, color=STYLE["main"], linewidth=2.3, zorder=4)
        ax.axhline(0.0, color=STYLE["axis"], linewidth=0.8, alpha=0.55, zorder=1)
        ax.set_xlim(0.0, t_end)
        ax.set_ylim(-3.8, 0.15)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([-3, -2, -1, 0])
        ax.grid(True, color=STYLE["grid"], linewidth=0.78, alpha=0.72, zorder=2)
        ax.set_axisbelow(False)
        style_axis(ax, r"时间　$t$", r"关系存量　$R(t)$" if index == 0 else "", fontsize=11.4)
        if index > 0:
            ax.tick_params(labelleft=False)
        ax.text(0.03, 0.96, kind, transform=ax.transAxes, ha="left", va="top", fontsize=11.6, color=STYLE["ink"])
        ax.text(0.03, 0.87, rf"$R_c={R_c:g}$", transform=ax.transAxes, ha="left", va="top", fontsize=9.0, color=STYLE["muted"])
        verdict_color = STYLE["hard"] if kind in ("v2.0.1", "v2.0.2") else STYLE["muted"] if kind == "v2.0.3" else STYLE["soft"]
        ax.text(0.97, 0.95, verdict, transform=ax.transAxes, ha="right", va="top", fontsize=11.8, color=verdict_color, fontweight="bold")
        if index == 0:
            handles = [
                Line2D([0], [0], color=STYLE["main"], lw=2.2, label="有善意交互"),
                Line2D([0], [0], color=STYLE["muted"], lw=1.6, linestyle=(0, (4, 3)), label="无交互"),
            ]
            ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.8, handlelength=1.9, borderaxespad=0.5)
            ax.text(0.5, 0.06, r"$I=1$", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.6, color=STYLE["muted"])

    # 两条脱出路径：v2.0.1，eps=0.6，R_c=1
    p = base_params(eps=eps, R_c=1.0)
    R_min, R_max, r_max = -3.8, 1.6, 3.0
    for ax, title in [(ax_wait, "等时间：停止交互（$I=0$）"), (ax_meet, "见面：$r$ 由 2 降到 0.5，继续 $I=1$")]:
        ax.axvspan(R_min, 0.0, facecolor=STYLE["flip_fill"], edgecolor="none", zorder=0)
        R_grid = np.linspace(R_min, 0.0, 1601)
        P_values = p["eps"] * np.tanh(R_grid / p["R_c"])
        rb, curve_mask = fill_escape_region(ax, R_grid, P_values, p, r_max)
        draw_escape_boundary(ax, R_grid, rb, curve_mask, r_max)
        ax.axvline(0.0, color=STYLE["main"], linestyle=(0, (5, 3)), linewidth=1.4, alpha=0.8, zorder=3)
        ax.set_xlim(R_min, R_max)
        ax.set_ylim(0.0, r_max)
        ax.set_xticks([-3, -2, -1, 0, 1])
        ax.set_yticks([0, 1, 2, 3])
        ax.grid(True, color=STYLE["grid"], linewidth=0.78, alpha=0.72, zorder=2)
        ax.set_axisbelow(False)
        style_axis(ax, r"关系存量　$R$", r"距离　$r$", fontsize=11.6)
        ax.text(0.02, 0.96, title, transform=ax.transAxes, ha="left", va="top", fontsize=11.3, color=STYLE["ink"])
        handles = [
            Patch(facecolor=STYLE["flip_fill"], edgecolor="none", label="翻转区"),
            Patch(facecolor=STYLE["escape_fill"], edgecolor="none", label="逃逸域"),
            Line2D([0], [0], color=STYLE["hard"], lw=1.7, label=r"逃逸边界 $D+P=0$"),
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=False,
            fontsize=9.0,
            handlelength=1.7,
            labelspacing=0.32,
            borderaxespad=0.5,
        )

    # 等时间：沿 r=2 水平向右，靠遗忘把 R 拉回 0；越过边界后离开逃逸域。
    t_wait = np.linspace(0.0, 15.0, 900)
    R_wait = R0 * np.exp(-p["alpha"] * t_wait)
    ax_wait.plot(R_wait, np.full_like(R_wait, r_far), color=STYLE["soft"], linewidth=2.7, zorder=5)
    R_cross_wait = -p["R_c"] * np.arctanh(float(D(r_far, p)) / p["eps"])
    ax_wait.scatter([R_cross_wait], [r_far], s=62, facecolor="white", edgecolor=STYLE["hard"], linewidth=1.6, zorder=8)
    ax_wait.annotate(
        "离开逃逸域",
        xy=(R_cross_wait, r_far),
        xytext=(-1.45, 2.45),
        fontsize=9.8,
        color=STYLE["hard"],
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=STYLE["hard"], lw=1.0, shrinkA=2, shrinkB=4),
        zorder=9,
    )
    phase_arrow(ax_wait, -1.65, r_far, +1, length=0.7, color=STYLE["soft"], lw=2.2, zorder=6)
    ax_wait.scatter([R0], [r_far], s=38, color=STYLE["soft"], edgecolor="white", linewidth=1.0, zorder=7)

    # 见面：先在远处给 1.5 个时间单位的善意交互，随后把 r 降到 0.5 并继续 I=1。
    t_far, R_far = integrate("v2.0.1", R0, p, [(0.0, 1.5, 1.0, r_far)])
    R_turn = float(R_far[-1])
    t_near, R_near = integrate("v2.0.1", R_turn, p, [(1.5, 4.5, 1.0, r_near)])
    ax_meet.plot(R_far, np.full_like(R_far, r_far), color=STYLE["main"], linewidth=2.6, zorder=5)
    ax_meet.plot([R_turn, R_turn], [r_far, r_near], color=STYLE["main"], linestyle=(0, (3, 2.5)), linewidth=2.2, zorder=5)
    ax_meet.plot(R_near, np.full_like(R_near, r_near), color=STYLE["main"], linewidth=2.6, zorder=5)
    phase_arrow(ax_meet, R_turn + 0.35, r_far, -1, length=0.55, color=STYLE["main"], lw=2.0, zorder=6)
    ax_meet.annotate("见面", xy=(R_turn, 1.25), xytext=(R_turn + 0.55, 1.55), fontsize=10.0, color=STYLE["main"], ha="left", va="bottom",
                     arrowprops=dict(arrowstyle="->", color=STYLE["main"], lw=1.0, shrinkA=2, shrinkB=3), zorder=9)
    phase_arrow(ax_meet, 0.45, r_near, +1, length=0.55, color=STYLE["main"], lw=2.0, zorder=6)
    # 竖直跳变跨过逃逸边界的点
    r_cross_meet = p["r_c"] * (1.0 / (-float(P("v2.0.1", R_turn, p))) - 1.0) ** (1.0 / p["beta"])
    ax_meet.scatter([R_turn], [r_cross_meet], s=62, facecolor="white", edgecolor=STYLE["hard"], linewidth=1.6, zorder=8)
    ax_meet.annotate(
        "离开逃逸域",
        xy=(R_turn, r_cross_meet),
        xytext=(R_turn + 0.55, 1.02),
        fontsize=9.8,
        color=STYLE["hard"],
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=STYLE["hard"], lw=1.0, shrinkA=2, shrinkB=4),
        zorder=9,
    )
    ax_meet.scatter([R0], [r_far], s=38, color=STYLE["main"], edgecolor="white", linewidth=1.0, zorder=7)

    return fig
