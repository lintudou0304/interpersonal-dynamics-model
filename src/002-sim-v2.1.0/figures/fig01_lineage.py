"""IMG002_01：三种接入方式与六个版本的结构谱系（示意图）。"""

from style import DPI, STYLE, draw_box

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def figure_img002_01():
    """IMG002_01：三种接入方式与六个版本的结构谱系。"""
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
