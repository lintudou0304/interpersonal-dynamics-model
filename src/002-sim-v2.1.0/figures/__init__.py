"""六张叙事图的注册表。

每张图一个模块；simulate.py 只通过这里的 FIGURES 调用具体图函数。
"""

from .fig01_lineage import figure_img002_01
from .fig02_definition import figure_img002_02
from .fig03_boundaries import figure_img002_03
from .fig04_response import figure_img002_04
from .fig05_structure import figure_img002_05
from .fig06_summary import figure_img002_06


FIGURES = {
    "IMG002_01": figure_img002_01,
    "IMG002_02": figure_img002_02,
    "IMG002_03": figure_img002_03,
    "IMG002_04": figure_img002_04,
    "IMG002_05": figure_img002_05,
    "IMG002_06": figure_img002_06,
}
FIGURE_IDS = sorted(FIGURES)
