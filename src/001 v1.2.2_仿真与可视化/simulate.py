"""v1.2.2 叙事图生成入口。

已实现 IMG001_01 至 IMG001_08；单图、1x2 输入—响应图与上下联动图共用同一套视觉标准。

绘图约定：
1. 白底，微软雅黑正文、STIX 数学字体；主色深蓝，关键交点用橙色，配色保持克制。
2. 同组曲线除颜色外还用线形、线宽区分；图例只写符号或必要名称，不塞解读。
3. 需要分区的图用低饱和底色表达，文字只留简明名称，数值由刻度与色带表达。
4. 图上文字从简，解读交给配套文本；公式、简短分区名等必要信息可留在图内。
5. 排版以信息清楚为先，任何文字和说明框都不得遮挡曲线。
6. 坐标图占版面主体，不设图外标题、副标题或页脚。
运行：
    python "src/001 v1.2.2_仿真与可视化/simulate.py" --figure IMG001_01
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from model import D, S, lam, rhs, validate_parameters


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "configs" / "baseline.json"
FIGURE_DIR = ROOT / "img" / "001 v1.2.2_仿真与可视化"

# ---------------------------------------------------------------------------
# 全专题统一的图形标准。后续图从这里取颜色、字号、分辨率和保存方式。
# ---------------------------------------------------------------------------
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
    "transition_band": "#e1e5ec",
    "habit_band_02": "#d5ebfa",
    "deep_band_02": "#ffe9c4",
    "accent": "#c2570c",
    "habit_band": "#edf6fb",
    "deep_band": "#fff5ea",
    "legend_edge": "#d4dce6",
}


def configure_style():
    """设置所有图共用的字体与数学公式样式。"""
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


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("model_version") != "v1.2.2":
        raise ValueError("configuration is not for model version v1.2.2")
    return config


def save_figure(fig, figure_id):
    """以统一的分辨率和命名保存最终成图。"""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / f"{figure_id}.png"
    fig.savefig(output, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return output


def make_single_axes():
    """单坐标轴图的标准画布：坐标区占绝对主体，分区名放在图内。"""
    fig = plt.figure(figsize=SINGLE_FIGSIZE, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.075, 0.11, 0.90, 0.865])
    return fig, ax


def make_double_axes():
    """1x2 输入—响应图的画布：左右两个等宽坐标区，共享时间范围。"""
    fig = plt.figure(figsize=DOUBLE_FIGSIZE, dpi=DPI, facecolor="white")
    ax_left = fig.add_axes([0.065, 0.125, 0.41, 0.845])
    ax_right = fig.add_axes([0.565, 0.125, 0.41, 0.845])
    return fig, ax_left, ax_right


def rectangular_input(t, amplitude, t_on, t_off):
    """矩形脉冲：只在 [t_on, t_off) 内取值 amplitude，其余为 0。"""
    return np.where((t >= t_on) & (t < t_off), amplitude, 0.0)


def periodic_rectangular_input(t, amplitude, period, duty, t0=0.0):
    """周期矩形波：每个周期前 duty 比例时间为 amplitude，其余为 0。"""
    phase = np.mod(t - t0, period)
    return np.where(phase < duty * period, amplitude, 0.0)


def _dense_time_grid(t_start, t_end, breaks, points_per_unit=90):
    """在每两个相邻分段点之间取点；开关点本身落在网格上。"""
    bounds = sorted({float(t_start), float(t_end), *(float(b) for b in breaks if t_start < b < t_end)})
    chunks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = max(8, int(np.ceil((b - a) * points_per_unit)) + 1)
        chunks.append(np.linspace(a, b, n))
    return np.unique(np.concatenate(chunks))


def integrate_piecewise(parameters, input_function, t_start, t_end, switches, R0=0.0, distance_function=None):
    """在开关点分段积分 v1.2.2 的 rhs；返回 (t, R) 供响应曲线使用。

    distance_function 缺省为恒定 r(t)=r_c；也可传入随时间变化的 r(t)。
    """
    bounds = sorted({float(t_start), float(t_end), *(float(s) for s in switches if t_start < s < t_end)})
    state = float(R0)
    ts, rs = [], []
    if distance_function is None:
        r_fixed = parameters["r_c"]
        distance_function = lambda _: r_fixed
    for a, b in zip(bounds[:-1], bounds[1:]):
        t_eval = np.linspace(a, b, max(4, int(np.ceil((b - a) * 100)) + 1))
        solution = solve_ivp(
            rhs,
            (a, b),
            [state],
            t_eval=t_eval,
            args=(parameters, input_function, distance_function),
            method="RK45",
            rtol=1e-9,
            atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(f"rhs integration failed on [{a}, {b}]: {solution.message}")
        if ts:
            t_eval = t_eval[1:]
            values = solution.y[0][1:]
        else:
            values = solution.y[0]
        ts.append(t_eval)
        rs.append(values)
        state = float(solution.y[0][-1])
    return np.concatenate(ts), np.concatenate(rs)


def style_axis(ax, xlabel, ylabel):
    """后续坐标轴共用的线条、刻度和网格样式。"""
    ax.set_xlabel(xlabel, fontsize=13.5, color=STYLE["ink"], labelpad=9)
    ax.set_ylabel(ylabel, fontsize=13.5, color=STYLE["ink"], labelpad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(STYLE["axis"])
        ax.spines[side].set_linewidth(1.15)
    ax.tick_params(axis="both", which="major", labelsize=11, colors=STYLE["muted"], length=4, width=1.0)


def figure_img001_01(config, parameters):
    """IMG001_01：习惯权重 lambda-I 曲线，I_c 定位置，n 定锐度。"""
    Ic = parameters["I_c"]
    n_main = parameters["n"]
    fig, ax = make_single_axes()
    x = np.linspace(-3.0, 3.0, 1201)

    # 用极浅的底色标出两条判据线划出的三个区域；曲线仍是最前面的主体。
    ax.axhspan(0.75, 1.10, color=STYLE["habit_band"], zorder=0)
    ax.axhspan(-0.03, 0.25, color=STYLE["deep_band"], zorder=0)
    ax.set_axisbelow(False)
    ax.grid(True, color=STYLE["grid"], linewidth=0.85, alpha=0.8, zorder=1)

    ax.axhline(0.75, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=1.05, alpha=0.85, zorder=2)
    ax.axhline(0.25, color=STYLE["axis"], linestyle=(0, (3, 3)), linewidth=1.05, alpha=0.85, zorder=2)
    for x_ref in (-1.0, 1.0):
        ax.axvline(x_ref, color=STYLE["axis"], linestyle=(0, (1.5, 3.4)), linewidth=1.05, alpha=0.7, zorder=2)

    curves = [
        (1, STYLE["n1"], (0, (6, 3)), 2.25, r"$n=1$", 2.5),
        (n_main, STYLE["main"], "-", 3.35, rf"$n={n_main}$", 3.3),
        (4, STYLE["n4"], (0, (5, 1.8, 1.4, 1.8)), 2.35, r"$n=4$", 2.8),
    ]
    for n_value, color, linestyle, linewidth, label, zorder in curves:
        ax.plot(
            x,
            lam(x * Ic, Ic, n_value),
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=label,
            zorder=zorder,
        )

    # 关键交点：所有 n 的曲线都经过这三处，用橙色实心圆静默强调。
    ax.scatter([0.0], [1.0], s=66, color=STYLE["accent"], edgecolor="white", linewidth=1.2, zorder=8)
    ax.scatter([-1.0, 1.0], [0.5, 0.5], s=58, color=STYLE["accent"], edgecolor="white", linewidth=1.2, zorder=8)

    # 只把表达式放进坐标系内：放在拱形下方、两侧下降支之间的空白处。
    ax.text(
        0.0,
        0.125,
        r"$\lambda(I)=\exp\left[-\ln 2\cdot\left(I/I_c\right)^{2n}\right]$",
        fontsize=14.0,
        color=STYLE["ink"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.46", facecolor="white", edgecolor=STYLE["legend_edge"], alpha=0.96, linewidth=0.9),
        zorder=9,
    )

    # 三个分区名直接写在各自色带的右上角；不写数值范围，由色带与刻度表达。
    ax.text(2.94, 1.035, "习惯化主导区", color="#155e8a", fontsize=11.5, va="center", ha="right", zorder=10)
    ax.text(2.94, 0.705, "过渡区", color=STYLE["muted"], fontsize=11.5, va="center", ha="right", zorder=10)
    ax.text(2.94, 0.205, "深刻性主导区", color="#9b4511", fontsize=11.5, va="center", ha="right", zorder=10)

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-0.03, 1.105)
    ax.set_xticks(np.arange(-3, 4, 1))
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    style_axis(ax, r"无量纲交互强度　$I/I_c$", r"习惯权重　$\lambda(I)$")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.012, 0.985),
        fontsize=10.6,
        handlelength=2.6,
        borderpad=0.65,
        labelspacing=0.55,
        frameon=True,
        framealpha=0.94,
        facecolor="white",
        edgecolor=STYLE["legend_edge"],
    )
    return fig


def figure_img001_02(config, parameters):
    """IMG001_02：交互贡献 S-I 曲线，展示日常软通道、极端硬通道及加权过渡。"""
    Ic = parameters["I_c"]
    k = parameters["k"]
    delta = parameters["delta"]
    n_main = parameters["n"]
    fig, ax = make_single_axes()
    x_range = 2.0
    x = np.linspace(-x_range, x_range, 1001)
    I_values = x * Ic

    # lambda=.75 与 lambda=.25 对应的无量纲位置；它们只作叙事分区。
    x_habit = (-np.log(0.75) / np.log(2.0)) ** (1.0 / (2.0 * n_main))
    x_deep = (-np.log(0.25) / np.log(2.0)) ** (1.0 / (2.0 * n_main))

    # 竖直色带：习惯区（蓝）→ 过渡区（灰）→ 深刻区（暖黄），左右对称。
    # 三种底色拉开明度和色相差，并在边界加虚线，避免相邻色带混在一起。
    ax.axvspan(-x_habit * Ic, x_habit * Ic, color=STYLE["habit_band_02"], zorder=0)
    for left, right in ((-x_deep, -x_habit), (x_habit, x_deep)):
        ax.axvspan(left * Ic, right * Ic, color=STYLE["transition_band"], zorder=0)
    ax.axvspan(-x_range * Ic, -x_deep * Ic, color=STYLE["deep_band_02"], zorder=0)
    ax.axvspan(x_deep * Ic, x_range * Ic, color=STYLE["deep_band_02"], zorder=0)
    ax.set_axisbelow(False)
    ax.grid(True, color=STYLE["grid"], linewidth=0.85, alpha=0.8, zorder=1)
    ax.axhline(0, color=STYLE["axis"], linewidth=1.0, alpha=0.72, zorder=2)
    ax.axvline(0, color=STYLE["axis"], linewidth=1.0, alpha=0.58, zorder=2)
    for boundary in (-x_deep, -x_habit, x_habit, x_deep):
        ax.axvline(
            boundary * Ic,
            color="#6f7c8c",
            linestyle=(0, (3.2, 3.0)),
            linewidth=1.15,
            alpha=0.9,
            zorder=2,
        )

    # 完整贡献画在最下层；两条纯通道画在上层，方便看清远端与哪条通道重合。
    full = S(I_values, k, delta, Ic, n_main)
    soft = np.tanh(k * I_values)
    hard = (k + delta) * I_values
    ax.plot(x, full, color=STYLE["main"], linewidth=3.45, label=r"$S(I)$", zorder=3)
    ax.plot(
        x,
        soft,
        color=STYLE["soft"],
        linestyle=(0, (5.0, 3.0)),
        linewidth=2.25,
        label=r"$\tanh(kI)$",
        zorder=4,
    )
    ax.plot(
        x,
        hard,
        color=STYLE["hard"],
        linestyle=(0, (6.2, 2.1, 1.25, 2.1)),
        linewidth=2.15,
        label=r"$(k+\delta)I$",
        zorder=4,
    )
    # tanh(kI) 的两条水平渐近线；不与硬通道共用颜色，用同色点线呼应软通道。
    for asymptote in (-1.0, 1.0):
        ax.axhline(
            asymptote,
            color=STYLE["soft"],
            linestyle=(0, (1.2, 2.8)),
            linewidth=1.35,
            alpha=0.8,
            zorder=2,
        )

    # 只放主公式本身：一行，放在横轴下方、蓝色习惯区内的空白处，不压任何曲线。
    ax.text(
        0.0,
        -7.15,
        r"$S(I)=\lambda(I)\tanh(kI)+\left[1-\lambda(I)\right](k+\delta)I$",
        fontsize=12.6,
        color=STYLE["ink"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.46", facecolor="white", edgecolor=STYLE["legend_edge"], alpha=0.96, linewidth=0.9),
        zorder=6,
    )

    # 习惯区与两个过渡带的名称放在顶部空白。
    y_label_top = 8.0
    ax.text(-x_habit * Ic - 0.5 * (x_deep - x_habit) * Ic, y_label_top, "过渡区", color=STYLE["muted"], fontsize=9.8, va="center", ha="center", zorder=10)
    ax.text(0.0, 5.0, "习惯化主导区", color="#155e8a", fontsize=11.3, va="center", ha="center", zorder=10)
    ax.text(x_habit * Ic + 0.5 * (x_deep - x_habit) * Ic, y_label_top, "过渡区", color=STYLE["muted"], fontsize=9.8, va="center", ha="center", zorder=10)
    # 两个深刻区分别位于曲线对角线外侧的空白三角区，避开左上图例和右下图例。
    ax.text(-1.60, 5.0, "深刻性主导区", color="#9b4511", fontsize=11.3, va="center", ha="center", zorder=10)
    ax.text(1.60, 5.0, "深刻性主导区", color="#9b4511", fontsize=11.3, va="center", ha="center", zorder=10)

    ax.set_xlim(-x_range, x_range)
    ax.set_ylim(-10.0, 10.0)
    ax.set_xticks(np.arange(-2, 3, 1))
    ax.set_yticks([-10, -5, 0, 5, 10])
    style_axis(ax, r"无量纲交互强度　$I/I_c$", r"交互贡献　$S(I)$")
    legend = ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.982, 0.043),
        fontsize=11.0,
        handlelength=2.9,
        borderpad=0.65,
        labelspacing=0.55,
        frameon=True,
        framealpha=0.94,
        facecolor="white",
        edgecolor=STYLE["legend_edge"],
    )
    parameter_note = ax.text(
        0.972,
        0.245,
        rf"$k={k:g},\quad \delta={delta:g}$",
        transform=ax.transAxes,
        fontsize=11.5,
        color=STYLE["ink"],
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.48", facecolor="white", edgecolor=STYLE["legend_edge"], alpha=0.96, linewidth=0.9),
        zorder=10,
    )
    # 按实际像素边界把取值框的右边缘与图例框的右边缘对齐。
    # 绘制后字体度量才完全确定，因此迭代几次直到误差小于 0.05 px。
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_right = legend.get_window_extent(renderer).x1
        note_right = parameter_note.get_bbox_patch().get_window_extent(renderer).x1
        dx_display = legend_right - note_right
        if abs(dx_display) < 0.05:
            break
        x_axes, y_axes = parameter_note.get_position()
        delta_axes = dx_display / ax.get_window_extent(renderer).width
        parameter_note.set_position((x_axes + delta_axes, y_axes))
    return fig


def figure_img001_03(config, parameters):
    """IMG001_03：距离衰减 D-r 的 beta 系列，r_c 是共同半衰点。"""
    rc = parameters["r_c"]
    beta_default = parameters["beta"]
    fig, ax = make_single_axes()

    # 画图区间无量纲化：横轴 x=r/r_c，取正距离；x->0+ 时曲线趋近 1。
    x = np.linspace(1e-3, 5.0, 1201)

    # beta 系列：从 1.8 到 2.4，步长 0.2。默认 beta=2 用深蓝粗实线强调；
    # 其余值同时用不同颜色和不同虚线线型区分，所有曲线都过 (1, 0.5)。
    beta_styles = {
        1.8: ("#c2570c", (0, (6.0, 2.4)), 2.15),
        2.0: (STYLE["main"], "-", 3.45),
        2.2: ("#168f8a", (0, (6.0, 1.8, 1.2, 1.8)), 2.15),
        2.4: ("#6a51a3", (0, (8.0, 2.2)), 2.10),
    }
    for beta_value in np.round(np.arange(1.8, 2.4 + 0.001, 0.2), 1):
        color, linestyle, linewidth = beta_styles[float(beta_value)]
        is_default = np.isclose(beta_value, beta_default)
        ax.plot(
            x,
            D(x * rc, rc, float(beta_value)),
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=rf"$\beta={beta_value:.1f}$",
            zorder=5 if is_default else 4,
        )

    # 半衰点与读数辅助线。
    ax.axhline(0.5, color=STYLE["axis"], linestyle=(0, (3.2, 3.2)), linewidth=1.15, alpha=0.82, zorder=2)
    ax.axvline(1.0, color=STYLE["axis"], linestyle=(0, (3.2, 3.2)), linewidth=1.15, alpha=0.82, zorder=2)
    ax.scatter([1.0], [0.5], s=74, color=STYLE["accent"], edgecolor="white", linewidth=1.25, zorder=8)
    ax.text(
        1.08,
        0.555,
        r"$(r/r_c,\ D)=(1,\ 0.5)$",
        color=STYLE["accent"],
        fontsize=11.6,
        ha="left",
        va="center",
        zorder=9,
    )

    # 白底无框：公式下移到曲线族肩部下方、尾巴上方的空白带，贴近曲线但不遮挡。
    ax.text(
        3.20,
        0.255,
        r"$D(t)=\frac{r_c^{\beta}}{r^{\beta}(t)+r_c^{\beta}}$",
        fontsize=13.8,
        color=STYLE["ink"],
        ha="center",
        va="center",
        zorder=9,
    )

    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 1.06)
    ax.set_xticks(np.arange(0, 6, 1))
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    style_axis(ax, r"无量纲交互距离　$r/r_c$", r"距离衰减　$D(t)$")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=10.8,
        handlelength=2.9,
        labelspacing=0.34,
        borderaxespad=0.0,
        frameon=False,
    )
    return fig


def figure_img001_04(config, parameters):
    """IMG001_04：无新交互时的纯遗忘，按实际时间 t 比较 alpha 系列。"""
    alpha_default = parameters["alpha"]
    fig, ax = make_single_axes()

    # 横轴直接用时间 t，范围 0..25（默认 alpha=0.2 下约五个时间常数）。
    t = np.linspace(0.0, 25.0, 1001)
    # alpha 系列：默认 alpha=0.2 用深蓝粗实线；其余值用不同颜色加不同虚线线型。
    alpha_styles = {
        0.1: ("#c2570c", (0, (6.0, 2.4)), 2.15),
        0.2: (STYLE["main"], "-", 3.45),
        0.3: ("#168f8a", (0, (6.0, 1.8, 1.2, 1.8)), 2.15),
        0.4: ("#6a51a3", (0, (8.0, 2.2)), 2.10),
    }
    for alpha_value, (color, linestyle, linewidth) in alpha_styles.items():
        ax.plot(
            t,
            np.exp(-alpha_value * t),
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=rf"$\alpha={alpha_value:.1f}$",
            zorder=5 if np.isclose(alpha_value, alpha_default) else 4,
        )

    # 每条曲线的半衰点都在 R/R0=0.5 线上，t_half=ln2/alpha；
    # 用同一水平虚线和四个橙点把“alpha 越大，半衰越早”直接画出来。
    half_times = np.log(2.0) / np.array(list(alpha_styles))
    ax.hlines(0.5, 0.0, half_times.max(), color=STYLE["axis"], linestyle=(0, (3.2, 3.2)), linewidth=1.15, alpha=0.82, zorder=2)
    ax.scatter(half_times, np.full_like(half_times, 0.5), s=68, color=STYLE["accent"], edgecolor="white", linewidth=1.2, zorder=8)

    # 白底无框：公式放在曲线族肩部上方、右侧尾部上方的空白带，贴近曲线但不遮挡。
    ax.text(
        16.7,
        0.34,
        r"$R(t)=R_0e^{-\alpha t}$",
        fontsize=14.0,
        color=STYLE["ink"],
        ha="center",
        va="center",
        zorder=9,
    )

    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(np.arange(0, 26, 5))
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    style_axis(ax, r"时间　$t$", r"归一化关系存量　$R(t)/R_0$")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=10.8,
        handlelength=2.9,
        labelspacing=0.4,
        borderaxespad=0.0,
        frameon=False,
    )
    return fig


def _legend_without_frame(ax, handles, labels, title):
    legend = ax.legend(
        handles,
        labels,
        title=title,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=10.3,
        handlelength=2.9,
        labelspacing=0.34,
        borderaxespad=0.0,
        frameon=False,
    )
    legend.get_title().set_fontsize(10.0)
    legend.get_title().set_color(STYLE["ink"])
    return legend


def _finish_input_response_axes(fig, ax_in, ax_out, t_end, x_ticks, input_ylim, input_yticks, response_ylim, response_yticks):
    """左右输入/响应坐标轴共用的范围、刻度和网格样式。"""
    for ax in (ax_in, ax_out):
        ax.set_xlim(0.0, t_end)
        ax.set_xticks(x_ticks)
        ax.grid(True, color=STYLE["grid"], linewidth=0.82, alpha=0.78, zorder=1)
    ax_in.set_ylim(*input_ylim)
    ax_in.set_yticks(input_yticks)
    ax_out.set_ylim(*response_ylim)
    ax_out.set_yticks(response_yticks)
    style_axis(ax_in, r"时间　$t$", r"交互强度　$I(t)$")
    style_axis(ax_out, r"时间　$t$", r"关系存量　$R(t)$")


def figure_img001_05(config, parameters):
    """IMG001_05：单次低幅矩形脉冲扫时长；左输入族，右对应 R 响应族。"""
    Ic = parameters["I_c"]
    tau = 1.0 / parameters["alpha"]
    amplitude = 0.5 * Ic
    multipliers = [0.25, 0.5, 1.0, 2.0, 4.0]
    durations = [m * tau for m in multipliers]
    colors = ["#8ecae6", "#4ea8d8", "#1d7fb8", "#0e5a96", "#083b6f"]
    styles = [
        (0, (1.5, 2.0)),
        (0, (4.0, 2.0)),
        (0, (7.0, 1.8, 1.3, 1.8)),
        (0, (8.0, 2.2)),
        "-",
    ]
    widths = [2.15, 2.2, 2.25, 2.35, 2.65]
    t_end = durations[-1] + 5.0 * tau
    fig, ax_in, ax_out = make_double_axes()
    handles = {}
    labels = [rf"$T_p={duration:g}$" for duration in durations]

    # 从长到短叠放，使较短脉冲在重叠段仍可见；两栏同色同线型一一对应。
    for i in range(len(durations) - 1, -1, -1):
        duration = durations[i]
        input_fn = lambda t, value=amplitude, end=duration: rectangular_input(t, value, 0.0, end)
        switch_points = [duration]
        t_input = _dense_time_grid(0.0, t_end, switch_points)
        (line,) = ax_in.plot(
            t_input,
            input_fn(t_input),
            color=colors[i],
            linestyle=styles[i],
            linewidth=widths[i],
            drawstyle="steps-post",
            zorder=4 + (len(durations) - i),
        )
        handles[i] = line
        t_response, response = integrate_piecewise(parameters, input_fn, 0.0, t_end, switch_points, R0=0.0)
        ax_out.plot(t_response, response, color=colors[i], linestyle=styles[i], linewidth=widths[i], zorder=4 + (len(durations) - i))

    _legend_without_frame(
        ax_in,
        [handles[i] for i in range(len(durations))],
        labels,
        rf"$A={amplitude:g},\quad \tau={tau:g}$",
    )
    _finish_input_response_axes(
        fig,
        ax_in,
        ax_out,
        t_end,
        np.arange(0.0, t_end + 0.1, 5.0),
        (-0.06, 0.78),
        [0.0, 0.25, 0.5],
        (-0.04, 1.52),
        [0.0, 0.5, 1.0, 1.5],
    )
    return fig


def figure_img001_06(config, parameters):
    """IMG001_06：单次高幅近冲激扫幅值；左输入族，右对应 R 响应族。"""
    Ic = parameters["I_c"]
    amplitudes = [2.0, 3.0, 4.0, 5.0, 6.0]
    colors = ["#f4a261", "#ee844b", "#e35e32", "#bd2f22", "#7f1010"]
    styles = [
        (0, (1.5, 2.0)),
        (0, (4.0, 2.0)),
        (0, (7.0, 1.8, 1.3, 1.8)),
        (0, (8.0, 2.2)),
        "-",
    ]
    widths = [2.15, 2.2, 2.25, 2.35, 2.65]
    width_t = 0.25
    t_on = 2.0
    t_end = 25.0
    switches = [t_on, t_on + width_t]
    fig, ax_in, ax_out = make_double_axes()
    handles = {}
    labels = [rf"$A={a:g}I_c$" for a in amplitudes]

    for i in range(len(amplitudes) - 1, -1, -1):
        pulse_height = amplitudes[i] * Ic
        input_fn = lambda t, value=pulse_height: rectangular_input(t, value, t_on, t_on + width_t)
        t_input = _dense_time_grid(0.0, t_end, switches)
        (line,) = ax_in.plot(
            t_input,
            input_fn(t_input),
            color=colors[i],
            linestyle=styles[i],
            linewidth=widths[i],
            drawstyle="steps-post",
            zorder=4 + (len(amplitudes) - i),
        )
        handles[i] = line
        t_response, response = integrate_piecewise(parameters, input_fn, 0.0, t_end, switches, R0=0.0)
        ax_out.plot(t_response, response, color=colors[i], linestyle=styles[i], linewidth=widths[i], zorder=4 + (len(amplitudes) - i))

    _legend_without_frame(
        ax_in,
        [handles[i] for i in range(len(amplitudes))],
        labels,
        rf"$\Delta t={width_t:g},\quad t_{{\mathrm{{on}}}}={t_on:g}$",
    )
    _finish_input_response_axes(
        fig,
        ax_in,
        ax_out,
        t_end,
        np.arange(0.0, 25.1, 5.0),
        (-0.32, 7.6),
        [0, 2, 4, 6],
        (-0.15, 4.15),
        [0, 1, 2, 3, 4],
    )
    return fig


def figure_img001_07(config, parameters):
    """IMG001_07：周期低幅矩形波扫占空比；左输入族，右对应 R 响应族。"""
    Ic = parameters["I_c"]
    tau = 1.0 / parameters["alpha"]
    duties = [0.10, 0.25, 0.50, 0.75]
    colors = ["#b6a1df", "#9276c9", "#6a4db3", "#422a86"]
    styles = [
        (0, (1.5, 2.0)),
        (0, (7.0, 1.8, 1.3, 1.8)),
        (0, (8.0, 2.2)),
        "-",
    ]
    widths = [2.15, 2.25, 2.35, 2.65]
    period = tau
    amplitude = 0.5 * Ic
    n_periods = 8
    t_end = n_periods * period
    fig, ax_in, ax_out = make_double_axes()
    handles = {}
    labels = [rf"$d={duty:.2f}$" for duty in duties]

    for i in range(len(duties) - 1, -1, -1):
        duty = duties[i]
        input_fn = lambda t, d=duty: periodic_rectangular_input(t, amplitude, period, d)
        switches = []
        for k in range(n_periods):
            for edge in (k * period, k * period + duty * period):
                if 0.0 < edge < t_end:
                    switches.append(edge)
        t_input = _dense_time_grid(0.0, t_end, switches)
        (line,) = ax_in.plot(
            t_input,
            input_fn(t_input),
            color=colors[i],
            linestyle=styles[i],
            linewidth=widths[i],
            drawstyle="steps-post",
            zorder=4 + (len(duties) - i),
        )
        handles[i] = line
        t_response, response = integrate_piecewise(parameters, input_fn, 0.0, t_end, switches, R0=0.0)
        ax_out.plot(t_response, response, color=colors[i], linestyle=styles[i], linewidth=widths[i], zorder=4 + (len(duties) - i))

    _legend_without_frame(
        ax_in,
        [handles[i] for i in range(len(duties))],
        labels,
        rf"$P={period:g},\quad A={amplitude:g}$",
    )
    _finish_input_response_axes(
        fig,
        ax_in,
        ax_out,
        t_end,
        np.arange(0.0, t_end + 0.1, 5.0),
        (-0.06, 0.78),
        [0.0, 0.25, 0.5],
        (-0.04, 1.30),
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25],
    )
    return fig


def figure_img001_08(config, parameters):
    """IMG001_08：基准态—离别态—重逢态，上栏 D(t) 与 I/Ic，下栏 R(t)。"""
    Ic = parameters["I_c"]
    rc = parameters["r_c"]
    alpha = parameters["alpha"]
    tau = 1.0 / alpha
    t1 = 5.0 * tau
    t2 = 10.0 * tau
    t_end = 15.0 * tau

    I_base = 0.5 * Ic
    I_away = 0.1 * Ic
    r_far = 100.0 * rc

    def input_function(t):
        t = np.asarray(t)
        return np.where(t < t1, I_base, np.where(t < t2, I_away, I_base))

    def distance_function(t):
        t = np.asarray(t)
        return np.where((t >= t1) & (t < t2), r_far, rc)

    fig = plt.figure(figsize=(12.4, 8.9), dpi=DPI, facecolor="white")
    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 1.32],
        hspace=0.075,
        left=0.085,
        right=0.975,
        top=0.975,
        bottom=0.09,
    )
    ax_top = fig.add_subplot(grid[0])
    ax_bottom = fig.add_subplot(grid[1], sharex=ax_top)

    # 三个阶段等长：各占约 5 个遗忘时间常数。浅底色只负责区分阶段。
    phase_specs = [
        (0.0, t1, "#f1f7fb", "基准态", "#2f5871"),
        (t1, t2, "#fcf1e7", "离别态", "#934717"),
        (t2, t_end, "#eef7f0", "重逢态", "#236556"),
    ]
    for a, b, color, _, _ in phase_specs:
        for ax in (ax_top, ax_bottom):
            ax.axvspan(a, b, color=color, zorder=0)
    for ax in (ax_top, ax_bottom):
        ax.set_axisbelow(False)
        ax.grid(True, color=STYLE["grid"], linewidth=0.82, alpha=0.78, zorder=1)
        for boundary in (t1, t2):
            ax.axvline(boundary, color="#7b8897", linestyle=(0, (3.2, 3.0)), linewidth=1.1, alpha=0.86, zorder=2)

    # 上栏：D(t) 与归一化输入 I/Ic 同轴取对数；基线处两者同为 0.5。
    t_top = _dense_time_grid(0.0, t_end, [t1, t2], points_per_unit=90)
    D_top = D(distance_function(t_top), rc, parameters["beta"])
    I_norm = input_function(t_top) / Ic
    ax_top.plot(
        t_top,
        D_top,
        color=STYLE["hard"],
        linewidth=2.9,
        solid_joinstyle="miter",
        drawstyle="steps-post",
        zorder=5,
    )
    ax_top.plot(
        t_top,
        I_norm,
        color=STYLE["soft"],
        linestyle=(0, (6.0, 2.6)),
        linewidth=2.55,
        drawstyle="steps-post",
        zorder=6,
    )
    ax_top.set_yscale("log")
    ax_top.set_ylim(4.5e-5, 1.65)
    ax_top.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax_top.set_yticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
    style_axis(ax_top, "", r"衰减因子与归一化输入（对数纵轴）")
    ax_top.tick_params(axis="x", which="both", labelbottom=False)
    for a, b, _, name, color in phase_specs:
        ax_top.text((a + b) / 2.0, 1.14, name, ha="center", va="center", fontsize=12.0, fontweight="bold", color=color, zorder=9)

    ax_top.text(37.5, 1.6e-4, r"$D(t)\approx1.0\times10^{-4}$", color=STYLE["hard"], fontsize=11.2, ha="center", va="center", zorder=9)
    ax_top.text(37.5, 0.17, r"$I(t)/I_c=0.1$", color=STYLE["soft"], fontsize=11.2, ha="center", va="center", zorder=9)
    for center in (12.5, 62.5):
        ax_top.text(center - 6.0, 0.70, r"$D(t)=0.5$", color=STYLE["hard"], fontsize=11.2, ha="center", va="center", zorder=9)
        ax_top.text(center + 6.0, 0.70, r"$I(t)/I_c=0.5$", color=STYLE["soft"], fontsize=11.2, ha="center", va="center", zorder=9)

    # 下栏：真实的 R(t)；离别段叠加从 R(t1) 出发、只保留遗忘项的参考虚线。
    t_response, R_response = integrate_piecewise(
        parameters,
        input_function,
        0.0,
        t_end,
        [t1, t2],
        R0=0.0,
        distance_function=distance_function,
    )
    ax_bottom.plot(t_response, R_response, color=STYLE["main"], linewidth=3.35, zorder=5)
    R_at_t1 = float(R_response[np.abs(t_response - t1) < 1e-9][0])
    t_ref = np.linspace(t1, t2, 401)
    R_ref = R_at_t1 * np.exp(-alpha * (t_ref - t1))
    ax_bottom.plot(t_ref, R_ref, color="#697684", linestyle=(0, (5.2, 2.7)), linewidth=2.0, zorder=6)
    ax_bottom.text(37.8, 0.31, "纯遗忘参考", color="#566370", fontsize=11.0, ha="center", va="center", zorder=9)

    ax_bottom.set_xlim(0.0, t_end)
    ax_bottom.set_xticks([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
    ax_bottom.set_ylim(0.0, 1.56)
    ax_bottom.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ax_bottom.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"])
    style_axis(ax_bottom, r"时间　$t$", r"关系存量　$R(t)$")
    return fig


FIGURES = {
    "IMG001_01": figure_img001_01,
    "IMG001_02": figure_img001_02,
    "IMG001_03": figure_img001_03,
    "IMG001_04": figure_img001_04,
    "IMG001_05": figure_img001_05,
    "IMG001_06": figure_img001_06,
    "IMG001_07": figure_img001_07,
    "IMG001_08": figure_img001_08,
}


def main():
    parser = argparse.ArgumentParser(description="Generate v1.2.2 narrative figures.")
    parser.add_argument("--figure", required=True, choices=sorted(FIGURES))
    args = parser.parse_args()
    configure_style()
    config = load_config()
    parameters = validate_parameters(config["parameters"])
    fig = FIGURES[args.figure](config, parameters)
    output = save_figure(fig, args.figure)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
