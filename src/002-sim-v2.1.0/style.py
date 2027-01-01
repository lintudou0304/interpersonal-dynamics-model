"""v2.0.0–v2.1.0 专题的统一视觉标准和公共绘图辅助函数。

沿用 001 专题：白底、微软雅黑正文、STIX 数学字体；主色深蓝，问题阶段
锈橙，终点与解耦青绿。这里只放跨图复用的样式、保存与绘图工具；每张图
自己的布局在 figures/ 下。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from model import escape_lower_boundary


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURE_DIR = ROOT / "img" / "002-sim-v2.1.0"

DPI = 220
SINGLE_FIGSIZE = (11.8, 6.4)

STYLE = {
    "ink": "#1f2937",
    "muted": "#5f6b7a",
    "grid": "#dce4ec",
    "axis": "#7d8a98",
    "main": "#0b4f9c",
    "n1": "#56aadb",
    "n4": "#3f6fc4",
    "soft": "#168f8a",
    "hard": "#c2570c",
    "accent": "#c2570c",
    "flip_fill": "#fdf1e6",
    "escape_fill": "#f4d1ad",
    "teal_fill": "#eaf5f3",
    "blue_fill": "#edf4fb",
    "gray_fill": "#f2f5f8",
    "legend_edge": "#d4dce6",
    "habit_band": "#edf6fb",
}


# ---------------------------------------------------------------------------
# 公共样式与绘图工具
# ---------------------------------------------------------------------------


def configure_style():
    """设置所有图共用的字体、数学公式与白底样式。"""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, figure_id):
    """以统一分辨率和命名保存成图。"""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / f"{figure_id}.png"
    fig.savefig(output, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return output


def style_axis(ax, xlabel, ylabel, fontsize=12.5):
    """坐标轴共用的刻度、边框和标签样式。"""
    ax.set_xlabel(xlabel, fontsize=fontsize, color=STYLE["ink"], labelpad=8)
    ax.set_ylabel(ylabel, fontsize=fontsize, color=STYLE["ink"], labelpad=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(STYLE["axis"])
        ax.spines[side].set_linewidth(1.1)
    ax.tick_params(axis="both", which="major", labelsize=10.5, colors=STYLE["muted"], length=4, width=1.0)


def fill_escape_region(ax, R_values, P_values, p, r_max):
    """在 R–r 相平面上填充逃逸域，并返回边界数组。"""
    rb, curve_mask = escape_lower_boundary(R_values, P_values, p)
    valid = np.isfinite(rb) & (rb < r_max)
    lower = np.where(valid, rb, r_max)
    ax.fill_between(
        R_values,
        lower,
        r_max,
        where=valid,
        color=STYLE["escape_fill"],
        linewidth=0,
        zorder=1,
    )
    return rb, curve_mask


def draw_escape_boundary(ax, R_values, rb, curve_mask, r_max):
    """画出可见的逃逸边界 D(t)+P(t)=0。"""
    visible = curve_mask & np.isfinite(rb) & (rb <= r_max)
    ax.plot(
        R_values,
        np.where(visible, rb, np.nan),
        color=STYLE["hard"],
        linewidth=1.9,
        zorder=4,
    )


def phase_arrow(ax, x, y, direction, length=0.30, color=None, lw=1.5, zorder=6):
    """在水平相线上画一个指向 R 变化方向的箭头。"""
    color = color or STYLE["ink"]
    if direction > 0:
        x0, x1 = x - length / 2.0, x + length / 2.0
    else:
        x0, x1 = x + length / 2.0, x - length / 2.0
    ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x0, y),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_box(ax, x0, y0, x1, y1, facecolor, edgecolor, lw=1.4, rounding=1.2, zorder=2):
    """画圆角矩形卡片，供示意图复用。"""
    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch
