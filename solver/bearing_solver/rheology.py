"""局部 Couette 分支。在共用极限应力下先反解 Eyring 试应力，再作同一光滑限幅。"""

from types import SimpleNamespace as NS

import numpy as np

from .oil import oil

REFERENCE = 394.0


def layers(p, h, T, v, coef, jac=False, activation=True):
    # h 以微米计，温度以 ℃ 计。每层占半膜相同分数，另一半镜像。
    t0, L, z = coef
    K = T + 273.15
    m = len(T)
    a = t0 * K / REFERENCE if activation else np.full_like(T, t0)
    eta, beta = oil(T)
    pr = 1 + p / 1.96e8
    mult = pr**z
    log = np.log(eta) + 9.67
    fluidity = np.exp(9.67 - log * mult)
    target = 1.0e6 * v / h
    # a*sinh(s/a) 在 s>=0 时随 a 递减。用最冷和最热层夹住正根。
    cold = a.min(0)
    hot = a.max(0)
    g = target / fluidity.mean(0)
    lo = cold * np.arcsinh(g / cold)
    hi = hot * np.arcsinh(g / hot)
    S = hi.copy()
    for _ in range(30):
        w = S / a
        rate = fluidity * a * np.sinh(w)
        U = fluidity * np.cosh(w)
        err = rate.mean(0) - target
        rel = np.max(abs(err) / np.maximum(1.0, target))
        if rel < 2.0e-12:
            break
        hi = np.where(err > 0, S, hi)
        lo = np.where(err < 0, S, lo)
        step = S - err / U.mean(0)
        S = np.where((step >= lo) & (step <= hi), step, (lo + hi) / 2)
    else:
        raise ArithmeticError(("分层滑移约束", rel))
    cap = p * L
    u = S / np.maximum(cap, 1.0e-24)
    y = np.tanh(u)
    tau = cap * y
    tot = rate.sum(0)
    frac = rate / np.maximum(tot, 1.0e-30)
    heat = v * tau
    out = NS(tau=tau, trial=S, heat=heat, q=frac * heat, frac=frac, err=float(rel))
    if not jac:
        return out
    b = 1 - y * y
    up = U / U.sum(0)

    # d(rate_i) = U_i*dS + r_i, sum_i rate_i = m*v/h
    def grad(r, dtotal=0.0, dlimit=0.0):
        delta = dtotal - r.sum(0)
        ds = delta / U.sum(0)
        dtau = b * ds + dlimit * (y - u * b)
        df = (r + up * delta - frac * dtotal) / np.maximum(tot, 1.0e-30)
        return v * (frac * dtau + tau * df)

    out.dp = grad(-rate * log * mult * z / (p + 1.96e8), dlimit=L)
    out.dh = grad(np.zeros_like(rate), -target * m / h)
    temp = rate * beta * mult
    if activation:
        temp += (rate - U * S) / K
    out.dt = np.stack([grad(np.eye(m)[j, :, None] * temp[j]) for j in range(m)], axis=1)
    return out


def traction(a, v):
    T = a.layerT if hasattr(a, "layerT") else a.parts.T + a.t0
    return layers(a.z[3] * a.P, a.z[1], T, v, a.coef).tau


def record(a, state):
    v = np.maximum(a.v, 1.0e-12)
    k = traction(a, v) * a.wetarea / (v * a.N)
    x, y, d = a.X, a.Y, a.dh
    return np.r_[
        state,
        k.sum(),
        k @ d,
        k @ (d * d),
        k @ x,
        k @ y,
        k @ (d * x),
        k @ (d * y),
        k @ (x * x + y * y),
        a.result["pressure_W"] / a.U,
        a.result["oil_share"],
    ]


def vector(a):
    return np.r_[record(a, a.state)[8:], a.result["h0_um"], a.result["hmin_um"]]
