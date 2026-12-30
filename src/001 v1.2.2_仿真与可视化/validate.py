"""v1.2.2 模型的最小数值校验入口（不绘图）。

运行：
    python "src/001 v1.2.2_仿真与可视化/validate.py"
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from model import D, S, lam, rhs, validate_parameters


HERE = Path(__file__).resolve().parent


def load_config():
    config_path = HERE / "configs" / "baseline.json"
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("model_version") != "v1.2.2":
        raise ValueError("configuration is not for model version v1.2.2")
    return config


def constant_input_solution(config, parameters, R0):
    """恒定输入、固定距离时的 solve_ivp 结果与解析解对照。"""
    test = config["smoke_test"]
    I0 = test["I_over_Ic"] * parameters["I_c"]
    r0 = test["r_over_rc"] * parameters["r_c"]
    t0, t_end = float(test["t0"]), float(test["t_end"])
    t_eval = np.linspace(t0, t_end, int(test["n_points"]))

    solution = solve_ivp(
        rhs,
        (t0, t_end),
        [float(R0)],
        t_eval=t_eval,
        args=(parameters, lambda _: I0, lambda _: r0),
        method=test["method"],
        rtol=test["rtol"],
        atol=test["atol"],
    )
    if not solution.success:
        raise RuntimeError(f"solve_ivp failed: {solution.message}")

    D0 = float(D(r0, parameters["r_c"], parameters["beta"]))
    S0 = float(
        S(
            I0,
            parameters["k"],
            parameters["delta"],
            parameters["I_c"],
            parameters["n"],
        )
    )
    alpha = parameters["alpha"]
    decay = np.exp(-alpha * (t_eval - t0))
    analytic = R0 * decay + (D0 * S0 / alpha) * (1.0 - decay)
    absolute_error = np.abs(solution.y[0] - analytic)
    return {
        "t": t_eval,
        "R": solution.y[0],
        "analytic": analytic,
        "D0": D0,
        "S0": S0,
        "steady_state": D0 * S0 / alpha,
        "max_abs_error": float(np.max(absolute_error)),
        "nfev": int(solution.nfev),
    }


def main():
    config = load_config()
    p = validate_parameters(config["parameters"])
    test = config["smoke_test"]
    I0 = test["I_over_Ic"] * p["I_c"]
    r0 = test["r_over_rc"] * p["r_c"]

    checks = []

    def check(name, condition):
        checks.append((name, bool(condition)))
        if not condition:
            raise AssertionError(name)

    # lambda(I)
    check("lambda(0) == 1", math.isclose(float(lam(0.0, p["I_c"], p["n"])), 1.0, abs_tol=1e-12))
    check("lambda(Ic) == 0.5", math.isclose(float(lam(p["I_c"], p["I_c"], p["n"])), 0.5, abs_tol=1e-12))
    check(
        "lambda is even",
        np.allclose(
            lam(np.array([-2.0, -0.5, 0.5, 2.0]), p["I_c"], p["n"]),
            lam(np.array([2.0, 0.5, -0.5, -2.0]), p["I_c"], p["n"]),
            atol=1e-15,
        ),
    )

    # S(I)
    sample_I = np.array([-3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0])
    sample_S = S(sample_I, p["k"], p["delta"], p["I_c"], p["n"])
    check("S(0) == 0", abs(float(S(0.0, p["k"], p["delta"], p["I_c"], p["n"]))) < 1e-15)
    check("S is odd", np.allclose(sample_S, -sample_S[::-1], atol=1e-14))
    huge = float(S(100.0, p["k"], p["delta"], p["I_c"], p["n"])) / 100.0
    check("extreme slope tends to k + delta", abs(huge - (p["k"] + p["delta"])) < 1e-6)

    # D(r)
    check(
        "D(rc) == 0.5",
        math.isclose(float(D(p["r_c"], p["r_c"], p["beta"])), 0.5, abs_tol=1e-15),
    )
    check(
        "D(100 rc) == 1/10001",
        math.isclose(float(D(100.0 * p["r_c"], p["r_c"], p["beta"])), 1.0 / 10001.0, rel_tol=1e-14),
    )
    radii = np.array([0.25, 0.5, 1.0, 2.0, 10.0]) * p["r_c"]
    check("D is strictly decreasing", bool(np.all(np.diff(D(radii, p["r_c"], p["beta"])) < 0)))

    # solve_ivp 与恒定输入解析解对照
    zero_case = constant_input_solution(config, p, float(test["R0"]))
    nonzero_case = constant_input_solution(config, p, float(test["R0_nonzero"]))
    check("solve_ivp R0=0 success", zero_case["max_abs_error"] < 1e-7)
    check("solve_ivp R0!=0 success", nonzero_case["max_abs_error"] < 1e-7)

    print("v1.2.2 model smoke check")
    print("parameters:", " ".join(f"{k}={v:g}" for k, v in p.items()))
    print(f"reference input: I={I0:g}, r={r0:g}, D={zero_case['D0']:g}, S={zero_case['S0']:.10f}")
    print(f"baseline steady state DS/alpha: {zero_case['steady_state']:.10f}")
    print(f"R0=0   final R: {zero_case['R'][-1]:.10f} (analytic {zero_case['analytic'][-1]:.10f}); max abs error {zero_case['max_abs_error']:.3e}; nfev={zero_case['nfev']}")
    print(f"R0={test['R0_nonzero']:g} final R: {nonzero_case['R'][-1]:.10f} (analytic {nonzero_case['analytic'][-1]:.10f}); max abs error {nonzero_case['max_abs_error']:.3e}; nfev={nonzero_case['nfev']}")
    print(f"checks passed: {sum(ok for _, ok in checks)}/{len(checks)}")
    print("SMOKE CHECK PASSED")


if __name__ == "__main__":
    main()
