"""v2.0.0–v2.1.0 偏心效应专题：六张叙事图的生成入口。

内容范围只到 v2.1.0：使用当时的“偏心效应” P(t)，以及 D(t)、S(I)、
R(t)、r(t)、R_c、epsilon 等符号。所有参数都是示性取值，不表示现实标定。

绘图约定沿用 001 专题：
1. 白底，微软雅黑正文、STIX 数学字体；主色深蓝，问题阶段用锈橙，终点与解耦用青绿。
2. 分区用低饱和底色，边界、曲线之外再用线型区分；图上字少，解读交给 README。
3. 图例不加框，文字与图例不遮挡曲线；不设图外标题、副标题或页脚。
4. 热图色带统一在 [-1, 1] 上对称，零值居中。

运行：
    python "src/002-sim-v2.1.0/simulate.py"
    python "src/002-sim-v2.1.0/simulate.py" --figure IMG002_04
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch
from scipy.integrate import solve_ivp


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURE_DIR = ROOT / "img" / "002-sim-v2.1.0"

DPI = 220
SINGLE_FIGSIZE = (11.8, 6.4)
DOUBLE_FIGSIZE = (15.6, 6.4)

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

COMMON = {
    "alpha": 0.2,
    "k": 1.0,
    "delta": 4.0,
    "I_c": 1.0,
    "n": 2,
    "r_c": 1.0,
    "beta": 2.0,
}

FIGURE_IDS = [f"IMG002_0{i}" for i in range(1, 7)]


def configure_style():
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
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / f"{figure_id}.png"
    fig.savefig(output, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return output


def style_axis(ax, xlabel, ylabel, fontsize=12.5):
    ax.set_xlabel(xlabel, fontsize=fontsize, color=STYLE["ink"], labelpad=8)
    ax.set_ylabel(ylabel, fontsize=fontsize, color=STYLE["ink"], labelpad=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(STYLE["axis"])
        ax.spines[side].set_linewidth(1.1)
    ax.tick_params(axis="both", which="major", labelsize=10.5, colors=STYLE["muted"], length=4, width=1.0)


# ---------------------------------------------------------------------------
# 模型函数：只实现 v2.0.0–v2.1.0 的公式。
# ---------------------------------------------------------------------------


def lam(I, p=COMMON):
    I = np.asarray(I, dtype=float)
    return np.exp(-np.log(2.0) * (I / p["I_c"]) ** (2 * p["n"]))


def S(I, p=COMMON):
    I = np.asarray(I, dtype=float)
    weight = lam(I, p)
    return weight * np.tanh(p["k"] * I) + (1.0 - weight) * (p["k"] + p["delta"]) * I


def D(r, p=COMMON):
    r = np.asarray(r, dtype=float)
    return p["r_c"] ** p["beta"] / (r ** p["beta"] + p["r_c"] ** p["beta"])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def P(kind, R, p):
    """各版本的 P(t)，把当前关系 R 代入；v2.0.3 在 R=R_c 处未定义。"""
    R = np.asarray(R, dtype=float)
    eps = p["eps"]
    if kind in ("v2.0.0", "v2.0.1", "v2.0.4"):
        return eps * np.tanh(R / p["R_c"])
    if kind == "v2.0.2":
        return np.tanh(eps * (R - p["R_c"]))
    if kind == "v2.0.3":
        return eps / (1.0 - np.exp(-(R - p["R_c"])))
    raise ValueError(f"no P formula for {kind}")


def rhs(kind, R, I, r, p):
    """给定版本、R、I、r 时的 dR/dt（标量或数组）。"""
    alpha = p["alpha"]
    R = np.asarray(R, dtype=float)
    Dv = D(r, p)
    Sv = S(I, p)
    if kind == "v2.0.0":
        return Dv * S(I + P(kind, R, p), p) - alpha * R
    if kind == "v2.1.0":
        Pv = p["eps"] * np.tanh(R) * sigmoid(R * I)
        return Dv * Sv + Pv - alpha * R
    if kind == "v2.0.4":
        return Dv * Sv + P(kind, R, p) - alpha * R
    # v2.0.1–v2.0.3：乘法结构。I=0 时 S(0)=0，等价于纯遗忘，
    # 必须直接返回 -alpha R，避免 v2.0.3 在 R=R_c 处出现 0*inf。
    if np.all(np.asarray(I, dtype=float) == 0.0):
        return -alpha * R
    Pv = P(kind, R, p)
    return (Dv + Pv) * Sv - alpha * R


def integrate(kind, R0, p, segments, points_per_unit=120):
    """按 (t0, t1, I, r) 分段积分；返回拼接后的 (t, R)。

    分段点落在网格上，避免把脉冲跳变或 r 的跳变平均掉。
    """
    t_parts = []
    R_parts = []
    state = float(R0)
    for index, (t0, t1, I_value, r_value) in enumerate(segments):
        if t1 <= t0:
            continue
        count = max(20, int(np.ceil((t1 - t0) * points_per_unit)) + 1)
        grid = np.linspace(t0, t1, count)
        sol = solve_ivp(
            lambda t, y: [rhs(kind, y[0], I_value, r_value, p)],
            (t0, t1),
            [state],
            t_eval=grid,
            method="LSODA",
            rtol=1e-10,
            atol=1e-12,
        )
        if not sol.success:
            raise RuntimeError(f"integration failed for {kind}: {sol.message}")
        t_values = sol.t
        R_values = sol.y[0]
        if index > 0:
            t_values = t_values[1:]
            R_values = R_values[1:]
        t_parts.append(t_values)
        R_parts.append(R_values)
        state = float(sol.y[0][-1])
    return np.concatenate(t_parts), np.concatenate(R_parts)


def base_params(eps, R_c):
    p = dict(COMMON)
    p.update({"eps": eps, "R_c": R_c})
    return p


def escape_lower_boundary(R_values, P_values, p):
    """逃逸边界 r_b(R)：满足 D(r)+P=0 的 r；没有边界时为 nan。

    返回 (rb, curve_mask)。curve_mask 只在 0 < -P < 1 时为真；
    -P >= 1 时所有有限 r 都在逃逸域，没有有限 r 的边界。
    """
    negP = -np.asarray(P_values, dtype=float)
    rb = np.full_like(negP, np.nan, dtype=float)
    all_r = negP >= 1.0
    rb[all_r] = 0.0
    middle = (negP > 0.0) & (negP < 1.0)
    rb[middle] = p["r_c"] * (1.0 / negP[middle] - 1.0) ** (1.0 / p["beta"])
    return rb, middle


def fill_escape_region(ax, R_values, P_values, p, r_max):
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
    visible = curve_mask & np.isfinite(rb) & (rb <= r_max)
    ax.plot(
        R_values,
        np.where(visible, rb, np.nan),
        color=STYLE["hard"],
        linewidth=1.9,
        zorder=4,
    )


def phase_arrow(ax, x, y, direction, length=0.30, color=None, lw=1.5, zorder=6):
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


# ---------------------------------------------------------------------------
# IMG002_01：版本结构谱系
# ---------------------------------------------------------------------------


def figure_img002_01():
    fig = plt.figure(figsize=(15.6, 6.8), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    cards = [
        {
            "x0": 3.0,
            "x1": 27.5,
            "fc": "#f4f7fb",
            "ec": "#c7d3e2",
            "accent": STYLE["main"],
            "stage": "换输入",
            "eq": [
                r"$\dot R(t)=D(t)\,S\left(I(t)+P(t)\right)$",
                r"$-\ \alpha R(t)$",
            ],
            "desc_left": "偏心进入交互的输入",
            "desc_right": "有关系存量参与判断",
            "rows": [("v2.0.0", "偏心改变 $S$ 的输入")],
            "summary": "翻转区、逃逸域：尚未出现",
        },
        {
            "x0": 34.0,
            "x1": 66.5,
            "fc": "#fdf4eb",
            "ec": "#e2b388",
            "accent": STYLE["hard"],
            "stage": "乘系数",
            "eq": [
                r"$\dot R(t)=\left(D(t)+P(t)\right)\,S(I(t))$",
                r"$-\ \alpha R(t)$",
            ],
            "desc_left": "偏心与距离一起放缩贡献",
            "desc_right": "第一次解耦： $P$ 从输入移到系数",
            "rows": [
                ("v2.0.1", "翻转区、逃逸域出现"),
                ("v2.0.2", "翻转边界移到 $R_c$，区域缩小"),
                ("v2.0.3", "深层自锁消失，两区仍在"),
            ],
            "summary": "翻转区、逃逸域：出现 → 缩小 → 局部残留",
        },
        {
            "x0": 73.0,
            "x1": 97.0,
            "fc": "#eaf5f3",
            "ec": "#8fc5bf",
            "accent": STYLE["soft"],
            "stage": "相加",
            "eq": [
                r"$\dot R(t)=D(t)\,S(I(t))+P(t)$",
                r"$-\ \alpha R(t)$",
            ],
            "desc_left": "偏心独立成项",
            "desc_right": "第二次解耦： $P$ 与 $S$ 分离",
            "rows": [
                ("v2.0.4", "翻转区、逃逸域不复存在"),
                ("v2.1.0", "保持解耦，加入 $\\sigma(RI)$，终点"),
            ],
            "summary": "翻转区、逃逸域：不再存在",
        },
    ]

    y0, y1 = 5.0, 52.0
    for card in cards:
        x0, x1 = card["x0"], card["x1"]
        cx = (x0 + x1) / 2.0
        draw_box(ax, x0, y0, x1, y1, card["fc"], card["ec"], lw=1.6, rounding=1.6, zorder=1)
        # 顶部色条，强调该列属于哪一阶段
        ax.plot([x0 + 4.0, x1 - 4.0], [y1 - 2.2, y1 - 2.2], color=card["accent"], lw=3.0, solid_capstyle="round")
        ax.text(cx, y1 - 6.2, card["stage"], ha="center", va="center", fontsize=18.5, color=card["accent"], fontweight="bold")
        ax.text(cx, y1 - 13.4, card["eq"][0], ha="center", va="center", fontsize=13.2, color=STYLE["ink"])
        ax.text(cx, y1 - 17.2, card["eq"][1], ha="center", va="center", fontsize=12.6, color=STYLE["ink"])
        ax.text(cx, y1 - 22.8, card["desc_left"], ha="center", va="center", fontsize=10.5, color=STYLE["muted"])
        ax.text(cx, y1 - 26.4, card["desc_right"], ha="center", va="center", fontsize=10.5, color=STYLE["muted"])

        row_y = 20.8
        pill_w = 8.2
        for label, text in card["rows"]:
            pill_x0 = x0 + 2.2
            pill_y0 = row_y - 1.55
            draw_box(ax, pill_x0, pill_y0, pill_x0 + pill_w, row_y + 1.55, "white", card["accent"], lw=1.25, rounding=1.2, zorder=3)
            ax.text(pill_x0 + pill_w / 2.0, row_y, label, ha="center", va="center", fontsize=10.6, color=card["accent"], zorder=4)
            ax.text(pill_x0 + pill_w + 0.9, row_y, text, ha="left", va="center", fontsize=9.9, color=STYLE["ink"], zorder=4)
            row_y -= 4.25

        ax.text(
            cx,
            y0 + 2.3,
            card["summary"],
            ha="center",
            va="center",
            fontsize=11.3,
            color=card["accent"],
            fontweight="bold",
        )

    # 两种接入方式之间的演化箭头
    ax.add_patch(
        FancyArrowPatch(
            (28.3, 31.0),
            (33.2, 31.0),
            arrowstyle="-|>",
            mutation_scale=17,
            lw=2.0,
            color=STYLE["muted"],
            zorder=5,
        )
    )
    ax.text(30.75, 34.0, "P 移出输入", ha="center", va="bottom", fontsize=9.9, color=STYLE["muted"])
    ax.add_patch(
        FancyArrowPatch(
            (67.3, 31.0),
            (72.2, 31.0),
            arrowstyle="-|>",
            mutation_scale=17,
            lw=2.0,
            color=STYLE["muted"],
            zorder=5,
        )
    )
    ax.text(69.75, 34.0, "P 独立成项", ha="center", va="bottom", fontsize=9.9, color=STYLE["muted"])
    return fig


# ---------------------------------------------------------------------------
# IMG002_02：v2.0.1 定义图
# ---------------------------------------------------------------------------


def figure_img002_02():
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


# ---------------------------------------------------------------------------
# IMG002_03：v2.0.2 与 v2.0.3 的边界演化
# ---------------------------------------------------------------------------


def _draw_version_phase(ax, kind, p, R_min, R_max, r_max, legend_loc="lower right"):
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


# ---------------------------------------------------------------------------
# IMG002_04：同一场景下四版响应对照，以及两条脱出路径
# ---------------------------------------------------------------------------


def figure_img002_04():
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


# ---------------------------------------------------------------------------
# IMG002_05：v2.0.4 结构与 v2.1.0 四象限
# ---------------------------------------------------------------------------


def _draw_term_box(ax, x0, y0, x1, y1, symbol, caption, edge, face, caption_color=None):
    draw_box(ax, x0, y0, x1, y1, face, edge, lw=1.5, rounding=0.55, zorder=3)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    ax.text(cx, cy + 0.24, symbol, ha="center", va="center", fontsize=12.2, color=STYLE["ink"], zorder=4)
    ax.text(cx, cy - 0.25, caption, ha="center", va="center", fontsize=8.3, color=caption_color or STYLE["muted"], zorder=4)


def figure_img002_05():
    fig = plt.figure(figsize=(15.6, 7.4), dpi=DPI, facecolor="white")
    ax_scheme = fig.add_axes([0.03, 0.055, 0.44, 0.90])
    ax_heat = fig.add_axes([0.555, 0.405, 0.335, 0.54])
    cax = fig.add_axes([0.902, 0.405, 0.016, 0.54])
    ax_sigma = fig.add_axes([0.555, 0.085, 0.335, 0.205])

    # ---- 左：D(t) S(I(t)) + P(t) 的结构示意 ----
    ax_scheme.set_xlim(0.0, 10.5)
    ax_scheme.set_ylim(0.0, 9.5)
    ax_scheme.axis("off")
    ax_scheme.text(0.35, 9.05, "v2.0.4–v2.1.0：相加结构", ha="left", va="top", fontsize=12.4, color=STYLE["ink"])

    # 各框
    draw_box(ax_scheme, 0.15, 5.15, 1.35, 6.45, STYLE["gray_fill"], STYLE["axis"], lw=1.3, rounding=0.5)
    ax_scheme.text(0.75, 5.80, r"$I(t)$", ha="center", va="center", fontsize=12.0, color=STYLE["ink"])
    draw_box(ax_scheme, 1.95, 5.05, 4.05, 6.55, STYLE["blue_fill"], STYLE["main"], lw=1.5, rounding=0.55)
    ax_scheme.text(3.00, 6.10, r"$S\left(I(t)\right)$", ha="center", va="center", fontsize=12.5, color=STYLE["ink"])
    ax_scheme.text(3.00, 5.48, "交互贡献", ha="center", va="center", fontsize=8.2, color=STYLE["muted"])
    _draw_term_box(ax_scheme, 4.15, 2.85, 5.55, 4.15, r"$D(t)$", "系数恒正", STYLE["soft"], STYLE["teal_fill"], caption_color="#0e6b67")
    _draw_term_box(ax_scheme, 5.55, 2.85, 6.95, 4.15, r"$P(t)$", "独立加项", STYLE["hard"], STYLE["flip_fill"], caption_color="#9b4511")
    _draw_term_box(ax_scheme, 6.95, 2.85, 8.35, 4.15, r"$\alpha R(t)$", "遗忘项", STYLE["axis"], STYLE["gray_fill"])

    for cx in (4.85, 6.25, 7.65):
        ax_scheme.add_patch(Circle((cx, 5.80), 0.28, facecolor="white", edgecolor=STYLE["ink"], linewidth=1.4, zorder=5))
        symbol = "×" if cx == 4.85 else ("+" if cx == 6.25 else "−")
        ax_scheme.text(cx, 5.80, symbol, ha="center", va="center", fontsize=14.0, color=STYLE["ink"], zorder=6)

    def arrow(x0, y0, x1, y1, color=STYLE["ink"], lw=1.5, style="-|>", scale=12):
        ax_scheme.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle=style,
                mutation_scale=scale,
                lw=lw,
                color=color,
                zorder=2,
                shrinkA=0,
                shrinkB=0,
            )
        )

    arrow(1.35, 5.80, 1.95, 5.80)
    arrow(4.05, 5.80, 4.57, 5.80)
    arrow(4.85, 4.15, 4.85, 5.52)
    arrow(5.13, 5.80, 5.97, 5.80)
    arrow(6.25, 4.15, 6.25, 5.52)
    arrow(6.53, 5.80, 7.37, 5.80)
    arrow(7.65, 4.15, 7.65, 5.52)
    arrow(7.93, 5.80, 8.50, 5.80, scale=13)
    ax_scheme.text(9.05, 5.80, r"$\dot R(t)$", ha="center", va="center", fontsize=13.6, color=STYLE["ink"])

    ax_scheme.text(
        0.35,
        1.85,
        r"旧乘法结构：$S(I)$ 前的系数是 $D(t)+P(t)$，可以变负；",
        ha="left",
        va="top",
        fontsize=10.2,
        color=STYLE["muted"],
    )
    ax_scheme.text(
        0.35,
        1.18,
        r"新结构：$P(t)$ 只从加法节点进入，$S(I)$ 前的系数始终是 $D(t)>0$。",
        ha="left",
        va="top",
        fontsize=10.2,
        color=STYLE["muted"],
    )

    # ---- 右上：P(R,I) 四象限热图 ----
    eps = 1.0
    r_span = 3.0
    rr = np.linspace(-r_span, r_span, 321)
    ii = np.linspace(-r_span, r_span, 321)
    RR, II = np.meshgrid(rr, ii)
    PP = eps * np.tanh(RR) * sigmoid(RR * II)
    cmap = LinearSegmentedColormap.from_list(
        "bias",
        [(0.0, "#a84a0a"), (0.25, "#df9a62"), (0.50, "#fbf7f0"), (0.75, "#82a8d4"), (1.0, "#0b4f9c")],
    )
    image = ax_heat.imshow(
        PP,
        origin="lower",
        extent=[-r_span, r_span, -r_span, r_span],
        cmap=cmap,
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
        interpolation="bilinear",
    )
    ax_heat.axhline(0.0, color=STYLE["axis"], linewidth=1.0, linestyle=(0, (4, 3)), alpha=0.9, zorder=3)
    ax_heat.axvline(0.0, color=STYLE["axis"], linewidth=1.0, linestyle=(0, (4, 3)), alpha=0.9, zorder=3)
    quad_labels = [
        (1.55, 2.25, "好关系做好事", "加分多", "white"),
        (-1.55, 2.25, "坏关系做好事", "扣分少", STYLE["ink"]),
        (1.55, -2.25, "好关系做坏事", "加分少", STYLE["ink"]),
        (-1.55, -2.25, "坏关系做坏事", "扣分多", "white"),
    ]
    for x, y, line1, line2, color in quad_labels:
        ax_heat.text(x, y + 0.24, line1, ha="center", va="center", fontsize=9.6, color=color, zorder=5)
        ax_heat.text(x, y - 0.24, line2, ha="center", va="center", fontsize=12.0, color=color, fontweight="bold", zorder=5)
    ax_heat.set_xlim(-r_span, r_span)
    ax_heat.set_ylim(-r_span, r_span)
    ax_heat.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax_heat.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    style_axis(ax_heat, r"关系存量　$R$", r"交互性质　$I$", fontsize=11.4)
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_ticklabels(["-1", "-0.5", "0", "0.5", "1"])
    cbar.ax.tick_params(labelsize=9.5, colors=STYLE["muted"], length=3, width=0.9)
    cbar.outline.set_visible(False)
    cbar.set_label(r"偏心效应　$P(t)$", fontsize=10.6, color=STYLE["ink"], labelpad=9)

    # ---- 右下：软开关 sigma(RI) ----
    x_sigma = np.linspace(-8.0, 8.0, 1001)
    y_sigma = sigmoid(x_sigma)
    ax_sigma.plot(x_sigma, y_sigma, color=STYLE["main"], linewidth=2.4, zorder=4)
    ax_sigma.axhline(0.5, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=1.0, alpha=0.9, zorder=2)
    ax_sigma.axvline(0.0, color=STYLE["grid"], linewidth=0.9, zorder=1)
    ax_sigma.scatter([0.0], [0.5], s=46, color=STYLE["hard"], edgecolor="white", linewidth=1.1, zorder=7)
    ax_sigma.annotate(
        r"$RI=0$ 时 $\sigma(0)=1/2$",
        xy=(0.0, 0.5),
        xytext=(1.5, 0.30),
        fontsize=9.8,
        color=STYLE["ink"],
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=STYLE["hard"], lw=0.9, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_sigma.text(-7.8, 0.13, "接近关", ha="left", va="bottom", fontsize=9.2, color=STYLE["muted"])
    ax_sigma.text(7.8, 0.80, "接近开", ha="right", va="bottom", fontsize=9.2, color=STYLE["muted"])
    ax_sigma.set_xlim(-8.0, 8.0)
    ax_sigma.set_ylim(0.0, 1.02)
    ax_sigma.set_xticks([-8, -4, 0, 4, 8])
    ax_sigma.set_yticks([0, 0.5, 1])
    ax_sigma.set_yticklabels(["0", "0.5", "1"])
    ax_sigma.grid(True, color=STYLE["grid"], linewidth=0.75, alpha=0.72, zorder=2)
    ax_sigma.set_axisbelow(False)
    style_axis(ax_sigma, r"关系与交互的乘积　$RI$", r"$\sigma(RI)$", fontsize=10.8)
    ax_sigma.text(0.99, 0.06, r"$\sigma(x)=\frac{1}{1+e^{-x}}$", transform=ax_sigma.transAxes, ha="right", va="bottom", fontsize=9.8, color=STYLE["muted"])
    return fig


# ---------------------------------------------------------------------------
# IMG002_06：总结图
# ---------------------------------------------------------------------------


def figure_img002_06():
    fig = plt.figure(figsize=(15.6, 8.0), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")

    # 六版时间线
    xs = [10.0, 26.0, 42.0, 58.0, 74.0, 90.0]
    labels = ["v2.0.0", "v2.0.1", "v2.0.2", "v2.0.3", "v2.0.4", "v2.1.0"]
    keywords = ["P 进入输入", "两区出现", "边界移到 $R_c$", "深层自锁消失", "解耦，两区消失", "保持解耦，终点"]
    colors = [STYLE["axis"], STYLE["hard"], STYLE["hard"], STYLE["hard"], STYLE["soft"], STYLE["soft"]]
    y_time = 62.0
    ax.plot([7.0, 93.0], [y_time, y_time], color=STYLE["grid"], linewidth=2.2, zorder=0)
    ax.plot([26.0, 58.0], [y_time, y_time], color=STYLE["hard"], linewidth=3.0, zorder=1)
    ax.plot([74.0, 90.0], [y_time, y_time], color=STYLE["soft"], linewidth=3.0, zorder=1)
    for x, label, keyword, color in zip(xs, labels, keywords, colors):
        ax.scatter([x], [y_time], s=126, color=color, edgecolor="white", linewidth=1.8, zorder=5)
        ax.text(x, 66.0, keyword, ha="center", va="bottom", fontsize=10.3, color=color)
        ax.text(x, 57.9, label, ha="center", va="top", fontsize=11.6, color=STYLE["ink"])

    # 乘法阶段：原因 → 现象
    ax.text(
        50.0,
        52.4,
        r"v2.0.1–v2.0.3：乘法结构 $(D(t)+P(t))\,S(I(t))$",
        ha="center",
        va="center",
        fontsize=11.4,
        color=STYLE["muted"],
    )
    draw_box(ax, 6.0, 36.0, 38.0, 49.0, STYLE["flip_fill"], STYLE["hard"], lw=1.7, rounding=1.4, zorder=3)
    ax.text(22.0, 45.0, "翻转区（原因）", ha="center", va="center", fontsize=15.2, color=STYLE["ink"], zorder=4)
    ax.text(22.0, 40.0, r"$P(t)<0$", ha="center", va="center", fontsize=14.4, color=STYLE["ink"], zorder=4)
    draw_box(ax, 62.0, 36.0, 94.0, 49.0, STYLE["escape_fill"], STYLE["hard"], lw=1.7, rounding=1.4, zorder=3)
    ax.text(78.0, 45.0, "逃逸域（现象）", ha="center", va="center", fontsize=15.2, color=STYLE["ink"], zorder=4)
    ax.text(78.0, 40.0, r"$D(t)+P(t)<0$", ha="center", va="center", fontsize=14.4, color=STYLE["ink"], zorder=4)
    ax.add_patch(
        FancyArrowPatch(
            (38.8, 42.5),
            (61.2, 42.5),
            arrowstyle="-|>",
            mutation_scale=22,
            lw=2.4,
            color=STYLE["hard"],
            zorder=5,
        )
    )
    ax.text(50.0, 45.0, "导致", ha="center", va="bottom", fontsize=12.3, color=STYLE["hard"])
    ax.text(50.0, 39.7, r"逃逸域 $\subset$ 翻转区", ha="center", va="top", fontsize=10.8, color=STYLE["muted"])

    # 向下的解耦箭头与终点
    ax.add_patch(
        FancyArrowPatch(
            (50.0, 34.8),
            (50.0, 23.8),
            arrowstyle="-|>",
            mutation_scale=26,
            lw=2.8,
            color=STYLE["soft"],
            zorder=4,
        )
    )
    ax.text(52.0, 31.7, r"v2.0.4 第二次解耦", ha="left", va="center", fontsize=12.4, color=STYLE["soft"])
    ax.text(52.0, 27.7, r"$P(t)$ 独立成项，不再缩放 $S(I)$", ha="left", va="center", fontsize=10.8, color=STYLE["muted"])

    draw_box(ax, 6.0, 4.5, 94.0, 22.0, STYLE["teal_fill"], STYLE["soft"], lw=1.8, rounding=1.6, zorder=3)
    ax.text(
        50.0,
        16.6,
        r"新结构 $D(t)\,S(I(t))+P(t)$：翻转区、逃逸域不复存在",
        ha="center",
        va="center",
        fontsize=14.0,
        color=STYLE["ink"],
        zorder=4,
    )
    ax.text(
        50.0,
        9.7,
        "v2.1.0 保持这一结构，加入 $\\sigma(RI)$，是终点",
        ha="center",
        va="center",
        fontsize=12.2,
        color="#0e6b67",
        zorder=4,
    )
    return fig


FIGURES = {
    "IMG002_01": figure_img002_01,
    "IMG002_02": figure_img002_02,
    "IMG002_03": figure_img002_03,
    "IMG002_04": figure_img002_04,
    "IMG002_05": figure_img002_05,
    "IMG002_06": figure_img002_06,
}


def main():
    configure_style()
    parser = argparse.ArgumentParser(description="生成 002 v2.0.0–v2.1.0 偏心效应专题的六张图。")
    parser.add_argument(
        "--figure",
        action="append",
        choices=FIGURE_IDS,
        help="只生成指定图号；可重复。缺省生成全部六张。",
    )
    args = parser.parse_args()
    selected = args.figure if args.figure else FIGURE_IDS
    for figure_id in selected:
        output = save_figure(FIGURES[figure_id](), figure_id)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
