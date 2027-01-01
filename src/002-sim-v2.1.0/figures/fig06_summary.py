"""IMG002_06：翻转区（原因）到逃逸域（现象）的总结图。"""

from style import DPI, STYLE, draw_box

from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt


def figure_img002_06():
    """IMG002_06：翻转区、逃逸域与第二次解耦的总结图。"""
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
