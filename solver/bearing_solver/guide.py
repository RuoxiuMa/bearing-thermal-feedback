"""每带独立持油量与混合焓。平均密度用于质量和体积换算，黏度由时步局部膜温确定。"""

from .parameters import require


def split(d, rows):
    # 两带分别输出实际充填积分、流体剪切与楔压功、粗糙峰滑动功。
    g = rows[:, 88:94].mean(axis=0)
    d.meta["transient"] = rows[:, 94:118].mean(0).reshape(2, 12).tolist()
    require(min(g) > -1e-7 and abs(g[2:].sum() - d.r["引导W"]) < 1e-7, "引导带独立功率")
    d.lands = g
    d.meta["lands"] = g.tolist()


def correct(s, t):
    # 按时间联合均值计算两壁传热，成对修正不新增热源。
    s.q = list(s.base_q)
    for j, side in enumerate("左右"):
        oil = side + "引导油"
        gt = s.d.meta["transient"][j][6]
        dt = t[oil] - gt / (2 * s.o.oil_k * s.d.lands[j])
        for wall in ("内圈", "保持架"):
            q = 2 * s.o.oil_k * s.d.lands[j] * dt
            s.q.extend([("膜温与热导联合平均", wall, -q), ("膜温与热导联合平均", oil, q)])


def jet(d, f, power):
    m = d.meta["mechanics"]
    from .conditions import C

    wi, w = m["wi"], power["当前旋流rad_s"]
    branch = [
        0.5 * x * (r * (wi - w)) ** 2
        for x, r in zip(f.branch, [C.inner.bottom_radius_m, m["rg"], m["rg"]])
    ]
    g = d.meta["cavity"]["g"]
    radial = 0.5 * (g["Iout"] - g["Iin"]) * w * w
    branch[0] += radial
    require(min(branch) >= 0 and abs(sum(branch) - power["混合耗散W"]) < 1e-6, "射流分区")
    return branch
