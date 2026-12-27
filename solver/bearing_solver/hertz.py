from functools import lru_cache
from math import acos, cos, pi, sin

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import elliprd, elliprf, roots_jacobi


def hertz(X, Y, E):
    """主相对曲率 X >= Y > 0，E = 1/sum((1-nu²)/E)。
    返回 Q=K δ^1.5 的 K、单位力峰压和接触椭圆长短半轴比。
    """
    if not (X >= Y > 0 and E > 0):
        raise ValueError("Hertz 主曲率或等效模量无效")

    def ratio(k):
        return elliprd(0, k * k, 1) / elliprd(0, 1, k * k) - X / Y

    k = brentq(ratio, 1.0, 1000.0) if X != Y else 1.0
    b = (elliprd(0, k * k, 1) / (pi * E * X)) ** (1 / 3)
    delta = 3 * elliprf(0, k * k, 1) / (2 * pi * E * b)
    return delta ** (-1.5), 1.5 / (pi * k * b * b), k


@lru_cache(maxsize=24)
def table(R, C, L, sign, E):
    def entry(x):
        return hertz(1 / R + sign * x / (C - sign * x * (R + L)), 1 / R - 1 / (R + L), E)

    t = np.array([entry(x) for x in np.linspace(0.0, 1.0, 1025)])
    t.setflags(write=False)
    return t


def quadrature(nr, nt):
    """Hertz 权重 sqrt(1-r²)；以 r² 为高斯积分变量。"""
    if nr < 1 or nt < 4 or nt % 2:
        raise ValueError("接触积分节点数无效")
    u, w = roots_jacobi(nr, 0.5, 0)
    return np.array(
        [
            (r * cos(t), r * sin(t), weight / nt)
            for r, weight in zip(np.sqrt((u + 1) / 2), w / w.sum())
            for t in (np.arange(nt) + 0.5) * 2 * pi / nt
        ]
    )


def thrust_seed(p, fa):
    """考虑离心力的初始解，未知内外角与轴向力。无摩擦，用作时间积分初态。"""
    R, wi, Z, m = p["R"], p["wi"], p["balls"], p["mb"]
    ci, co = p["C"]
    li, lo = p["D"]
    a0 = acos((ci - co) / (li + lo))
    qz = fa / Z

    def variables(x):
        ai, ao = x
        qi, qo = qz / sin(ai), qz / sin(ao)

        def approach(j, alpha, load):
            k = np.interp(cos(alpha) * 1024, np.arange(1025), p["hertz"][j][:, 0])
            return (load / k) ** (2 / 3)

        di, do = approach(0, ai, qi), approach(1, ao, qo)
        ri, ro = ci - (li + di) * cos(ai), co + (lo + do) * cos(ao)
        r = (ri + ro) / 2
        # 球轴沿两法线夹角平分线的垂向，初始两接触中心取无滑动。
        w = wi * (r - R * cos(ai)) / (2 * r)
        return qi, qo, di, do, ri, ro, r, w

    def res(x):
        qi, qo, _, _, ri, ro, r, w = variables(x)
        return [(ri - ro) / (li + lo), (qi * cos(x[0]) - qo * cos(x[1]) + m * r * w * w) / qz]

    sol = least_squares(res, [a0, a0], bounds=(0.02, 1.38), gtol=1e-13, xtol=1e-13, ftol=1e-13)
    if np.linalg.norm(sol.fun) > 1e-9:
        raise ArithmeticError("初始载荷求解失败")
    ai, ao = sol.x
    qi, qo, di, do, _, _, r, w = variables(sol.x)
    axial = (li + di) * sin(ai) + (lo + do) * sin(ao)
    return dict(
        ai=ai,
        ao=ao,
        qi=qi,
        qo=qo,
        di=di,
        do=do,
        r=r,
        w=w,
        axial=axial,
        ball_z=(lo + do) * sin(ao),
        fc=m * r * w * w,
        axial_approach=axial - (li + lo) * sin(a0),
        residual=np.linalg.norm(sol.fun),
    )
