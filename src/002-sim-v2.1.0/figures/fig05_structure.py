"""IMG002_05：相加结构、四象限热图与软开关曲线。"""

import numpy as np

from model import sigmoid
from style import DPI, STYLE, draw_box, style_axis

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch
import matplotlib.pyplot as plt


def _draw_term_box(ax, x0, y0, x1, y1, symbol, caption, edge, face, caption_color=None):
    """画相加结构示意中的单个术语框。"""
    draw_box(ax, x0, y0, x1, y1, face, edge, lw=1.5, rounding=0.55, zorder=3)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    ax.text(cx, cy + 0.24, symbol, ha="center", va="center", fontsize=12.2, color=STYLE["ink"], zorder=4)
    ax.text(cx, cy - 0.25, caption, ha="center", va="center", fontsize=8.3, color=caption_color or STYLE["muted"], zorder=4)


def figure_img002_05():
    """IMG002_05：v2.0.4 的相加结构与 v2.1.0 的四象限偏心强度。"""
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
