"""最小膜厚正性、热量及互补条件保持不变。失败时二分物理状态路径。"""

from types import SimpleNamespace as NS

import numpy as np

from .field import Field
from .finish import finish
from .kinematics import contact_states, seed
from .parameters import STEP, require
from .predictor import predict
from .rheology import record
from .search import step


def direct(j, s, p, info, grid, oil, ref):
    a = make_field(j, s, p, info, grid, oil)
    z0 = ref.state
    x = ref.solution.copy()
    x[a.n] *= (s[0] / ref.N) ** (2 / 3)
    lo, delta, steps, backs = 0.0, 1.0, 0, 0
    while lo < 1.0:
        hi = min(1.0, lo + delta)
        b = a
        if hi < 1.0:
            m = {k: np.asarray(ref.model[k]) * (1 - hi) + np.asarray(p[k]) * hi for k in ("R", "C", "D")}
            wall = (a.t0 + a.wall) * hi + (ref.t0 + ref.wall) * (1 - hi)
            b = Field(
                j,
                z0 * (1 - hi) + s * hi,
                grid,
                tin=a.t0 * hi + ref.t0 * (1 - hi),
                walls=(wall, wall),
                model=m,
                layers=info["layers"],
                **oil,
            )
        try:
            x, it = step(b, x, j, lo, hi, delta)
        except ArithmeticError:
            if delta <= 1 / 128:
                raise
            if lo == 0.0:
                x = ref.solution.copy()
            backs += 1
            delta *= 0.5
            continue
        lo = hi
        delta = min(2 * delta, 1 - lo)
        steps += it
    a.model = p
    a.state = s.copy()
    finish(a, x)
    info.setdefault("continuation", []).append([j, steps, backs, a.result["hmin_um"]])
    require(a.result["hmin_um"] > 0.005, "最小膜厚")
    return a


def anchor(p, info, grid, oil, ref, goal=0.012):
    v = ref.v.copy()
    v[1] += (info["seed"]["r"] - ref.info["seed"]["r"]) * 1.0e6
    fields = ref.fields
    info.update(grid=grid, oil=oil)
    for _ in range(16):
        v = predict(fields, v, p, info, ref.guide)
        states = contact_states(v, p, info)
        fields = [direct(j, s, p, info, grid, oil, fields[j]) for j, s in enumerate(states)]
        nxt = predict(fields, v, p, info, ref.guide)
        err = np.max(abs(contact_states(nxt, p, info) - states) / STEP)
        if err < goal:
            break
    require(err < goal, ("接触中心", err))
    info.update(rolling_start=seed(v), correction_um=float(v[-1]), anchor_err=float(err))
    return NS(v=v, fields=fields, info=info, guide=ref.guide)


def make_field(j, s, p, info, g, oil):
    b = info["fluid"]
    return Field(j, s, g, tin=b["inlet"][j], walls=b["walls"][j], model=p, layers=info["layers"], **oil)


def probe_record(a, x, state):
    # 对收敛点作增量线性化。不将偏导试算当作已收敛的油膜场。
    _, a.z = a.system(x, wall=a.wall)
    p = a.z[3] * a.P
    chi = (1.7 * p + (0.6 / 2.3e-9) * np.log1p(2.3e-9 * p)) / 2.3
    fp = a.z[7] * (a.z[5][a.I] + a.z[5][a.J])
    power = a.sc * fp * (chi[a.I] - chi[a.J])
    a.result = {"pressure_W": power.sum(), "oil_share": 0.0}
    return record(a, state)


def knots(j, a, p, info, grid, oil, step, mode):
    s = a.state
    targets = np.vstack([s + np.diag(step), s - np.diag(step)])
    center = record(a, s)
    if mode == "exact":
        return np.stack([center] + [record(direct(j, y, p, info, grid, oil, a), y) for y in targets])
    if mode == "fixed":
        return np.column_stack((np.vstack([s, targets]), np.tile(center[8:], (17, 1))))
    x = a.solution
    f, _, M = a.system(x, 1.0, True, a.wall)
    slopes = []
    for y in targets[:8]:
        eps = 1.0e-4
        u = s + (y - s) * eps
        b = make_field(j, u, p, info, grid, oil)
        df = b.system(x, wall=b.wall)[0] - f
        z = x + M.solve(-df)
        delta = (probe_record(b, z, u) - center) / eps
        delta[-1] = 0.0
        slopes.append(delta)
    table = np.vstack([center, center + slopes, center - np.array(slopes)])
    table[1:, :8] = targets
    return table


def atlas(p, info, grid, oil, snap, mode="tangent", width=1.0):
    step = width * STEP
    rs = [knots(j, a, p, info, grid, oil, step, mode) for j, a in enumerate(snap.fields)]
    tab = np.array(rs)
    tab[:, :, 8:] *= np.array(info["resolution"])[:, None, :10]
    if not np.isfinite(tab).all() or np.min(tab[:, :, 16:]) < 0 or np.max(tab[:, :, 17]) > 1:
        raise ArithmeticError("切向表异常")
    p.update(atlas=tab.tolist(), scales=[step.tolist()] * 2)
    info["table_type"] = mode
    return tab
