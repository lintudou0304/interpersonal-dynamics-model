"""v1.2.2 叙事图生成入口。

目前实现 IMG001_01（习惯权重 lambda-I 曲线），其版式同时作为后续图的基准。

绘图约定：
1. 白底，微软雅黑正文、STIX 数学字体；主色深蓝，关键交点用橙色，配色保持克制。
2. 同组曲线除颜色外还用线形、线宽区分；图例只写符号或必要名称，不塞解读。
3. 需要分区的图用低饱和底色表达，文字只留简明名称，数值由刻度与色带表达。
4. 图上文字从简，解读交给配套文本；公式、简短分区名等必要信息可留在图内。
5. 排版以信息清楚为先，任何文字和说明框都不得遮挡曲线。
6. 坐标图占版面主体，不设图外标题、副标题或页脚。
运行：
    python "src/001 v1.2.2_模型可视化/simulate.py" --figure IMG001_01
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from model import lam, validate_parameters


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "configs" / "baseline.json"
FIGURE_DIR = ROOT / "img" / "001 v1.2.2_模型可视化"

# ---------------------------------------------------------------------------
# 全专题统一的图形标准。后续图从这里取颜色、字号、分辨率和保存方式。
# ---------------------------------------------------------------------------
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


FIGURES = {
    "IMG001_01": figure_img001_01,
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
