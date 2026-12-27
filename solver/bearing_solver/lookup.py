import numpy as np

from .dense import powers

KEYS = [
    "Fx_N",
    "Fy_N",
    "M_Nm",
    "Tx_Nm",
    "Ty_Nm",
    "pressure_W",
    "oil_share",
    "diff_W",
    "spin_W",
    "shear_W",
]


def lookup(table, step, state):
    q, u, vx, vy, wx, wy, s, cs = state
    d = (state - table[0, :8]) / step
    norm = np.sum(abs(d))
    blend = np.clip(5 * (norm - 0.8), 0, 1)
    e = np.arange(8) + 1 + 8 * (d < 0)
    a = (1 - norm) * table[0, 8:] + abs(d) @ table[e, 8:]
    if blend > 0:
        r2 = np.sum(((state - table[:, :8]) / step) ** 2, axis=1)
        a = (1 - blend) * a + blend * np.average(table[:, 8:], axis=0, weights=1 / (1e-20 + r2 * r2))
    K, H, HH, X, Y, HX, HY, RR = q * a[:8]
    fx = -(K * vx + H * wx - Y * s)
    fy = -(K * vy + H * wy + X * s)
    tx = H * vy + HH * wy + HX * s
    ty = -(H * vx + HH * wx - HY * s)
    m = Y * vx - X * vy + HY * wx - HX * wy - RR * s
    pd = -fx * vx - fy * vy + tx * wy - ty * wx
    ps = -s * m
    return np.array([fx, fy, m, tx, ty, a[8] * abs(u), a[9], pd, ps, pd + ps])


def metrics(group, j, label, pred, true):
    ae = abs(pred - true)

    def wape(k):
        return 100 * ae[:, k].sum() / abs(true[:, k]).sum()

    force = 100 * np.linalg.norm(ae[:, :2], axis=1).sum() / np.linalg.norm(true[:, :2], axis=1).sum()
    vals = [force, wape(2), wape(7), wape(8), wape(9), wape(5)]
    share = ae[:, 6].max()
    return dict(
        样本=group,
        滚道="内外"[j],
        表格=label,
        点数=len(true),
        合力百分数=force,
        自旋矩百分数=vals[1],
        差动百分数=vals[2],
        自旋百分数=vals[3],
        总剪切百分数=vals[4],
        压差流百分数=vals[5],
        最大油份额绝对差=share,
        最大Fx差N=ae[:, 0].max(),
        最大Fy差N=ae[:, 1].max(),
        最大自旋矩差Nm=ae[:, 2].max(),
        最大差动差W=ae[:, 7].max(),
        最大自旋差W=ae[:, 8].max(),
        通过=max(vals) <= 3 and share <= 0.02,
    )


def revised(table, step, state, patch, additive=False):
    if not patch:
        return lookup(table, step, state)
    d = (state - table[0, :8]) / step
    mix = np.clip(2 * (abs(d).sum() - 1.25), 0.0, 1.0)
    y = table[0, 8:] + d @ (table[1:9, 8:] - table[0, 8:])
    u, v = np.clip(np.array(patch[:2]) @ d, -1, 1)
    n = 4 if additive else 8
    y += powers(u, v)[:n] @ np.array(patch[2 : 2 + n])
    if mix:
        r2 = np.sum(((state - table[:, :8]) / step) ** 2, axis=1)
        y = (1 - mix) * y + mix * np.average(table[:, 8:], axis=0, weights=1 / (1.0e-20 + r2 * r2))
    return lookup(np.tile(np.r_[state, y], (17, 1)), np.ones(8), state)
