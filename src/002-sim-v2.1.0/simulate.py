"""v2.0.0–v2.1.0 偏心效应专题：六张叙事图的生成入口。

代码分工：
    configs/baseline.json   公共示性参数
    model.py                公式、分段积分与逃逸边界
    style.py                统一视觉标准与公共绘图函数
    figures/                每张图一个模块
    simulate.py             命令行入口（本文件）

运行：
    python "src/002-sim-v2.1.0/simulate.py"
    python "src/002-sim-v2.1.0/simulate.py" --figure IMG002_04
"""

import argparse

from style import configure_style, save_figure
from figures import FIGURE_IDS, FIGURES


def main():
    parser = argparse.ArgumentParser(description="生成 002 v2.0.0–v2.1.0 偏心效应专题的六张图。")
    parser.add_argument(
        "--figure",
        action="append",
        choices=FIGURE_IDS,
        help="只生成指定图号；可重复。缺省生成全部六张。",
    )
    args = parser.parse_args()
    configure_style()
    selected = args.figure if args.figure else FIGURE_IDS
    for figure_id in selected:
        output = save_figure(FIGURES[figure_id](), figure_id)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
