"""v2.0.0–v2.1.0 偏心效应专题的最小数值校验入口（不绘图）。

运行：
    python "src/002-sim-v2.1.0/validate.py"
"""

from pathlib import Path

import numpy as np

from model import COMMON, D, P, S, base_params, escape_lower_boundary, integrate, rhs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURE_DIR = ROOT / "img" / "002-sim-v2.1.0"
FIGURE_NAMES = [f"IMG002_0{i}.png" for i in range(1, 7)]


def endpoint_difference(kind, R_c):
    """图 4 的上排：同一版本内有/无 1 个时间单位善意脉冲的终点差。"""
    p = base_params(eps=0.6, R_c=R_c)
    _, R_with = integrate(
        kind,
        -2.4,
        p,
        [(0.0, 1.0, 1.0, 2.0), (1.0, 8.0, 0.0, 2.0)],
    )
    _, R_without = integrate(kind, -2.4, p, [(0.0, 8.0, 0.0, 2.0)])
    return float(R_with[-1] - R_without[-1])


def main():
    checks = []

    def check(label, condition):
        checks.append((label, bool(condition)))

    # D：半衰、单调性、值域
    check("D 在 r=r_c 处等于 1/2", abs(float(D(COMMON["r_c"])) - 0.5) < 1e-12)
    radii = np.array([0.25, 0.5, 1.0, 2.0, 100.0]) * COMMON["r_c"]
    values = D(radii)
    check("D 随距离严格递减", bool(np.all(np.diff(values) < 0)))
    check("0 < D < 1", bool(np.all((values > 0) & (values < 1))))

    # S：零点、符号、奇性、极端斜率
    test_I = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
    check("S(0)=0", abs(float(S(0.0))) < 1e-12)
    check(
        "S 与 I 同号",
        bool(np.all(S(test_I[test_I > 0]) > 0) and np.all(S(test_I[test_I < 0]) < 0)),
    )
    check("S 为奇函数", bool(np.allclose(S(-test_I), -S(test_I))))
    check(
        "S(I)/I 在大 I 时趋于 k+delta",
        abs(float(S(1e4) / 1e4) - (COMMON["k"] + COMMON["delta"])) < 1e-6,
    )

    # 各版本 P 的符号与边界
    check(
        "v2.0.1：P 的符号与 R 相同",
        bool(np.all(P("v2.0.1", np.array([-2.0, -0.1]), base_params(0.8, 1.0)) < 0))
        and bool(np.all(P("v2.0.1", np.array([0.1, 2.0]), base_params(0.8, 1.0)) > 0)),
    )
    p202 = base_params(0.8, -1.0)
    check(
        "v2.0.2：翻转边界在 R=R_c，P(R_c)=0",
        abs(float(P("v2.0.2", -1.0, p202))) < 1e-12
        and float(P("v2.0.2", -1.1, p202)) < 0
        and float(P("v2.0.2", -0.9, p202)) > 0,
    )
    check(
        "v2.0.4：P 的符号仍只由 R 决定",
        float(P("v2.0.4", -1.0, base_params(0.6, 1.0))) < 0
        and float(P("v2.0.4", 1.0, base_params(0.6, 1.0))) > 0,
    )

    p203 = base_params(0.8, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        P_far_neg = float(P("v2.0.3", -20.0, p203))
        P_far_pos = float(P("v2.0.3", 30.0, p203))
        P_singular = float(P("v2.0.3", -1.0, p203))
    check("v2.0.3：R<R_c 时 P<0", float(P("v2.0.3", -2.0, p203)) < 0)
    check("v2.0.3：R→-∞ 时 P→0^-", -1e-6 < P_far_neg < 0)
    check("v2.0.3：R→+∞ 时 P→epsilon", abs(P_far_pos - 0.8) < 1e-6)
    check("v2.0.3：R=R_c 处无定义", not np.isfinite(P_singular))

    # 逃逸边界 D(r_b)+P=0，且两侧符号相反
    boundary_ok = True
    for kind, R_c, R_values in [
        ("v2.0.1", 1.0, [-0.5, -1.0, -2.0]),
        ("v2.0.2", -1.0, [-1.2, -2.0, -3.0]),
        ("v2.0.3", -1.0, [-2.0, -2.5, -3.0]),
    ]:
        p = base_params(0.8, R_c)
        for R_value in R_values:
            P_value = float(P(kind, R_value, p))
            if not (0.0 < -P_value < 1.0):
                continue
            rb, _ = escape_lower_boundary(np.array([R_value]), np.array([P_value]), p)
            rb = float(rb[0])
            boundary_ok &= abs(float(D(rb, p)) + P_value) < 1e-9
            boundary_ok &= float(D(rb * 0.99, p)) + P_value > 0
            boundary_ok &= float(D(rb * 1.01, p)) + P_value < 0
    check("逃逸边界满足 D(r_b)+P=0，且两侧符号相反", boundary_ok)

    # 逃逸域是翻转区的子集
    subset_ok = True
    for kind, R_c in [("v2.0.1", 1.0), ("v2.0.2", -1.0), ("v2.0.3", -1.0)]:
        p = base_params(0.8, R_c)
        R_grid = np.linspace(-4.0, 0.9, 37)
        if kind == "v2.0.3":
            R_grid = R_grid[np.abs(R_grid - R_c) > 1e-6]
        P_values = P(kind, R_grid, p)
        escape = D(np.logspace(-1, 1, 25), p)[None, :] + P_values[:, None] < 0
        P_grid = np.broadcast_to(P_values[:, None], escape.shape)
        subset_ok &= bool(np.all(P_grid[escape] < 0))
    check("逃逸域是翻转区的子集（D+P<0 ⇒ P<0）", subset_ok)

    # v2.1.0：P 的符号只由 R 决定；RI=0 时保留一半偏心
    p210 = base_params(1.0, 1.0)
    sign_ok = True
    for R_value in [-2.0, -0.1, 0.1, 2.0]:
        for I_value in [-2.0, 0.0, 2.0]:
            dS = float(D(2.0, p210)) * float(S(I_value, p210))
            implied_P = float(rhs("v2.1.0", R_value, I_value, 2.0, p210)) - (
                dS - p210["alpha"] * R_value
            )
            sign_ok &= (implied_P > 0) if R_value > 0 else (implied_P < 0)
    check("v2.1.0：P 的符号始终与 R 相同", sign_ok)
    implied_at_zero = float(rhs("v2.1.0", 1.0, 0.0, 2.0, p210)) - (
        float(D(2.0, p210)) * float(S(0.0, p210)) - p210["alpha"] * 1.0
    )
    check(
        "v2.1.0：RI=0 时 sigma=1/2，偏心保留一半",
        abs(implied_at_zero - 0.5 * np.tanh(1.0)) < 1e-9,
    )

    # 图 4 的定性结论
    differences = {
        "v2.0.1": endpoint_difference("v2.0.1", 1.0),
        "v2.0.2": endpoint_difference("v2.0.2", -1.0),
        "v2.0.3": endpoint_difference("v2.0.3", -1.0),
        "v2.0.4": endpoint_difference("v2.0.4", 1.0),
    }
    check(
        "图 4：v2.0.1、v2.0.2 中善意低于无交互基线",
        differences["v2.0.1"] < 0 and differences["v2.0.2"] < 0,
    )
    check("图 4：v2.0.3 中两条曲线几乎重合", abs(differences["v2.0.3"]) < 0.05)
    check("图 4：v2.0.4 中善意高于无交互基线", differences["v2.0.4"] > 0)

    # 成图文件
    images_ok = all(
        (FIGURE_DIR / name).is_file() and (FIGURE_DIR / name).stat().st_size > 10000
        for name in FIGURE_NAMES
    )
    check("六张成图文件齐全", images_ok)

    passed = sum(ok for _, ok in checks)
    for label, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    print(f"checks passed: {passed}/{len(checks)}")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
