"""v1.2.2 人际关系动力学模型的核心函数。

主方程：
    Rdot(t) = D(t) * S(I(t)) - alpha * R(t)

其中：
    lambda(I) = exp(-ln(2) * (I / Ic)^(2n))
    S(I)      = lambda(I) * tanh(kI) + (1 - lambda(I)) * (k + delta) * I
    D(t)      = rc^beta / (r(t)^beta + rc^beta)

这里 D 函数的入参是当前距离值 r(t)；在模型正文中距离因子记作 D(t)。
所有函数同时支持标量和 NumPy 数组。
"""

from numbers import Integral, Real
from typing import Callable, Mapping, Union

import numpy as np


PARAMETER_NAMES = ("alpha", "beta", "r_c", "k", "delta", "I_c", "n")
TimeFunction = Union[Callable[[float], float], float]


def validate_parameters(parameters: Mapping[str, Real]) -> dict:
    """检查并规范化基准参数，返回只含浮点数的独立字典。"""
    missing = [name for name in PARAMETER_NAMES if name not in parameters]
    if missing:
        raise KeyError(f"missing parameters: {', '.join(missing)}")
    result = {}
    for name in PARAMETER_NAMES:
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        result[name] = float(value)
    if isinstance(parameters["n"], bool) or not isinstance(parameters["n"], Integral):
        raise TypeError("n must be a positive integer")
    if parameters["n"] <= 0:
        raise ValueError("n must be a positive integer")
    result["n"] = int(parameters["n"])
    for name in ("alpha", "beta", "r_c", "k", "delta", "I_c"):
        if result[name] <= 0:
            raise ValueError(f"{name} must be positive")
    return result


def lam(I, Ic, n):
    """习惯权重 lambda(I)：中心为 1、两侧平滑衰减到 0 的偶函数。"""
    I = np.asarray(I, dtype=float)
    return np.exp(-np.log(2.0) * (I / Ic) ** (2 * n))


def S(I, k, delta, Ic, n):
    """交互贡献 S(I)：日常 tanh 通路与极端线性通路的加权和。"""
    I = np.asarray(I, dtype=float)
    weight = lam(I, Ic, n)
    return weight * np.tanh(k * I) + (1.0 - weight) * (k + delta) * I


def D(r_value, rc, beta):
    """给定当前距离值 r(t) 计算距离衰减；正文中记作 D(t)。"""
    r_arr = np.asarray(r_value, dtype=float)
    if np.any(r_arr <= 0):
        raise ValueError("interaction distance r(t) must be positive")
    return rc**beta / (r_arr**beta + rc**beta)


def _value_at(source: TimeFunction, t: float):
    """读取输入时序：常数直接返回，函数则求值。"""
    return source(t) if callable(source) else float(source)


def rhs(t, R, parameters, I_of_t, r_of_t):
    """v1.2.2 右端：D(r(t)) * S(I(t)) - alpha * R(t)。"""
    I_value = _value_at(I_of_t, t)
    r_value = _value_at(r_of_t, t)
    d_t = D(r_value, parameters["r_c"], parameters["beta"])
    s_t = S(
        I_value,
        parameters["k"],
        parameters["delta"],
        parameters["I_c"],
        parameters["n"],
    )
    return d_t * s_t - parameters["alpha"] * R
