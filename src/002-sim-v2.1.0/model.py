"""v2.0.0–v2.1.0 的偏心效应模型函数。

这里只保留公式、分段积分与逃逸边界计算，不涉及绘图。
公共示性参数在 configs/baseline.json；各图函数用 base_params 注入自己的
epsilon 与 R_c。所有参数取值只用于展示性质，不代表现实标定。
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "configs" / "baseline.json"


def load_baseline():
    """读取公共示性参数；模型版本不符时拒绝使用。"""
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("model_version") != "v2.0.0-v2.1.0":
        raise ValueError("configuration is not for model versions v2.0.0–v2.1.0")
    return config["parameters"]


COMMON = load_baseline()


# ---------------------------------------------------------------------------
# 公式函数
# ---------------------------------------------------------------------------


def lam(I, p=COMMON):
    """习惯权重 lambda(I)。"""
    I = np.asarray(I, dtype=float)
    return np.exp(-np.log(2.0) * (I / p["I_c"]) ** (2 * p["n"]))


def S(I, p=COMMON):
    """交互贡献 S(I)：日常 tanh 通路与极端线性通路的加权和。"""
    I = np.asarray(I, dtype=float)
    weight = lam(I, p)
    return weight * np.tanh(p["k"] * I) + (1.0 - weight) * (p["k"] + p["delta"]) * I


def D(r, p=COMMON):
    """距离衰减；入参 r 是当前距离，正文中记作 D(t)。"""
    r = np.asarray(r, dtype=float)
    return p["r_c"] ** p["beta"] / (r ** p["beta"] + p["r_c"] ** p["beta"])


def sigmoid(x):
    """sigmoid 软开关函数。"""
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
    """以公共示性参数为底，附上当前图的 epsilon 与 R_c。"""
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
