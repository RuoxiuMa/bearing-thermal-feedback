""""""

import numpy as np
from scipy.optimize import root

from .kinematics import seed
from .model import initial
from .rheology import traction


def predict(fields, v0, p, info, guide=1.1):
    R = p["R"]
    E, er, ep = np.eye(3)
    ht = np.array(p["hertz"]).reshape(2, -1, 3)

    def residual(v):
        z, r, u, w, wr, wp = seed(v)
        om = u / r
        W = np.array([w, wr, wp])
        rel = W - om * p["swirl"] * E
        tq = -p["spinDrag"] * np.linalg.norm(rel) ** 0.5 * rel - p["jb"] * om * np.cross(E, W)
        dv = u * (1 - p["swirl"])
        re = p["rePerSpeed"] * abs(dv)
        x, y = re / 5, re / 263000
        cd = 2.6 * x / (1 + x**1.52) + 0.411 * y**0.06 / (1 + y**8) + 0.25 * re / (1e6 + re)
        # 仅预估时采用前次引导轴矩约 1.1 N·m，正式积分始终自由求解。
        force = ep * (
            guide / (p["balls"] * r) - p["dragArea"] * (24 / p["rePerSpeed"] + abs(dv) * cd) * dv
        )
        force += p["mb"] * om * u * er
        origins = initial(p, info, v[-1])["origin"]
        for j, a in enumerate(fields):
            d = np.array([z - origins[j], r, 0])
            di = p["C"][j] * er - d
            dist = np.linalg.norm(di)
            n = di / dist
            eq = np.cross(n, ep)
            idx = abs(n[1]) * 1024
            k = int(idx)
            stiff, pk, ratio = ht[j, k] + (idx - k) * (ht[j, k + 1] - ht[j, k])
            Q = stiff * max(dist - p["D"][j], 0.0) ** 1.5
            B = np.sqrt(1.5 * Q ** (2 / 3) / (np.pi * ratio * pk))
            ring = (1 - j) * p["wi"] * E
            rv = np.cross(ring, d - R * n)
            vw = u * ep - R * np.cross(W, n)
            slip = vw - rv
            dw = W - ring
            geo = 0.5 - R * (p["C"][j] / r - 1) / dist
            U = 0.5 * ((vw + rv) @ ep) - (0.5 + geo) * u
            sx = slip @ ep + a.dh * (dw @ eq) - a.Y * (dw @ n)
            sy = slip @ eq - a.dh * wp + a.X * (dw @ n)
            speed = np.hypot(sx, sy)
            tau = traction(a, speed)
            scale = -tau * a.wetarea * Q / a.N / np.maximum(speed, 1e-12)
            x, y, h = a.X, a.Y, a.dh
            k = -scale
            fac = np.asarray(info["resolution"][j])
            K, H, HH, X, Y, HX, HY, RR = fac[:8] * np.array(
                [
                    k.sum(),
                    k @ h,
                    k @ (h * h),
                    k @ x,
                    k @ y,
                    k @ (h * x),
                    k @ (h * y),
                    k @ (x * x + y * y),
                ]
            )
            vx, vy, wx, wy, s = slip @ ep, slip @ eq, dw @ eq, -wp, dw @ n
            ft = -(K * vx + H * wx - Y * s) * ep - (K * vy + H * wy + X * s) * eq
            tx = H * vy + HH * wy + HX * s
            ty = -(H * vx + HH * wx - HY * s)
            moment = Y * vx - X * vy + HY * wx - HX * wy - RR * s
            J = (fac[8] * a.result["pressure_W"] + 0.1875 * p["alpha"] * Q * B / R * om * p["rm"]) / U
            ff = Q * n + ft + J * geo * ep
            force += ff
            if j == 0:
                axial = ff[0] - info["case"]["axial_N"] / p["balls"]
            tq += -R * np.cross(n, ft) + moment * n + tx * ep + (ty + 0.5 * R * J) * eq
        return np.r_[force, tq / R, axial]

    sol = root(residual, v0, options={"xtol": 1e-11})
    if max(abs(sol.fun)) > 1.0e-4:
        raise ArithmeticError(("预估平衡", sol.fun))
    return sol.x
