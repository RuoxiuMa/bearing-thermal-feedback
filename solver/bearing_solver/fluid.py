"""流体动量和出口动能使用同一个回流比例，湿润系数同步作用于摩阻面和热交换面。"""

from dataclasses import replace

from scipy.optimize import brentq

from .conditions import Option
from .momentum import ball, wall
from .momentum import geometry as original
from .parameters import require


def options(tag):
    base = Option(boundary="ports", thermal="fit")
    back = {"lessFlow": 0.40, "moreFlow": 0.60}.get(tag, base.back)
    scale = {"lessWet": 0.90, "moreWet": 1.10}.get(tag, 1.0)
    return replace(
        base,
        back=back,
        wet_ring=base.wet_ring * scale,
        wet_cage=base.wet_cage * scale,
        wet_ball=base.wet_ball * scale,
    )


def geometry(p, b, tc, renew=1.0, law="turbulent"):
    from .conditions import CFG

    g = original(p, b, tc, renew, law)
    o = options(b["variant"])
    s = CFG.supply
    fraction = s.race + o.back * (s.land_1 + s.land_2)
    if o.back != Option().back:
        g["mcav"] = g["m"] * fraction
        g["Iout"] = g["m"] * (fraction * g["rm"] ** 2 + (1 - fraction) * p["rg"] ** 2)
    for key in "ioc":
        g["A" + key] *= o.wet_ring / Option().wet_ring if key != "c" else o.wet_cage / Option().wet_cage
    require(g["Iout"] >= g["Iin"] and min(g["Ai"], g["Ao"], g["Ac"]) > 0, "更新流量或面积失效")
    return g


def prepare(p, info, t, ref, renew=1.0, law="turbulent"):
    g = geometry(p, info, t["腔油"], renew, law)
    u = ref.v.tolist()
    wc = u[2] / (u[1] * 1e-6)
    correction = ref.info.get("lag8", 0.0)

    def eq(w):
        a = wall(g, w, wc)
        return g["Ljet"] + a["Ti"] + a["Tc"] + ball(g, a, w, u) + correction - a["To"] - g["Iout"] * w

    w = brentq(eq, 0, g["wi"], xtol=1.0e-10)
    a = wall(g, w, wc)
    # 传给预估器的比值与时程引擎使用的恒定角速度分开记录。
    p.update(
        coreOmega=w,
        swirl=w / wc,
        cageK=a["Kc"],
        **{k: a[k] for k in ("dragArea", "spinDrag", "rePerSpeed")},
    )
    info["mechanics"].update(
        {k: p[k] for k in ("coreOmega", "swirl", "cageK", "dragArea", "spinDrag", "rePerSpeed")}
    )
    info["cavity"] = dict(g=g, a=a, w=w, wc=wc, seed=u, lag=correction)
    return a
