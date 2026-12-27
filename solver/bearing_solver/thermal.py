"""Forster 多工况双支承热网。仅开放 H1。"""

from math import isfinite, sqrt
from types import SimpleNamespace as NS

import numpy as np

from .conditions import CASE, CFG, TI, C
from .fluid import options
from .guide import correct, jet
from .momentum import close
from .network import COUNT, NODES, audit, paths
from .parameters import bound, require, switches
from .routing import route
from .transfer import conductances as transfer

GUIDE = "引导半膜导热"


def active(d, o, t, f):
    """实时热导。H1 换热物性与配合取真实温度，面积取 G 给出的尺寸。"""
    require(o.thermal == "fit", "不支持改变热导方程")
    edges, meta, shaft = transfer(d, o, t, f)
    sc = d.meta["expansion"]

    def adjust(a, b, g, law, area):
        scale = 1.0
        if law == GUIDE:
            g = 2 * o.oil_k * d.lands["左右".index(b[0])]
        if law in ("扫掠柱面换热", "孔路入口段"):
            scale = sc["inner" if a.startswith("内") else "outer"]
        if law == "兜孔及架体暴露面":
            scale = sc["cage"]
        if law == "轴内喷油等效湿面":
            scale = sc["shaft"]
        if law == "座外表面对流及辐射等效":
            scale = sc["housing"]
        ratio = (scale / d.meta["support"]["scale"]) ** 2 if scale != 1.0 else 1.0
        return a, b, g * ratio, law, area * ratio

    # 上游由总功反推的均分面积只作临时量。实际导热用两带各自的 ∫θ/h dA。
    meta.pop("引导膜积分m")
    return [adjust(*e) for e in edges], meta, shaft


def _reference(d, o):
    i = d.meta
    require(i["case"] == CASE == bound() and TI == CASE["inlet_C"], "热网工况不一致")
    flags = switches(i["model"])
    require(
        i["switches"] == flags and all(type(x) is bool for x in i["switches"].values()),
        "热网开关与模型不一致",
    )
    require(i["variant"] == "nominal" and o == options(i["variant"]), "热网主模型边界")
    require(flags["H"], "Thermal network feedback required")
    return None


def _edges(d, o, t, f, ref):
    require(d.meta["switches"]["H"] is (ref is None), "热导路径与共同参考状态不符")
    if ref is None:
        edges, meta, shaft = active(d, o, t, f)
        meta["热导模式"] = "H1"
    else:
        raise ValueError("No H0 baseline in this edition")
    require(all(isfinite(e[2]) and e[2] > 0 for e in edges), "热导非正或非有限")
    meta.update(引导膜积分m=sum(d.lands[:2]), 轴段W_K=shaft)
    return edges, meta, shaft


def conductances(d, o, t, f):
    """供固定状态的独立核对。每次读取 H0 都复核原始证据。"""
    return _edges(d, o, t, f, _reference(d, o))


def assemble(pair, y):
    n = len(y)
    A = np.zeros((n, n))
    b = np.zeros(n)
    for k, s in enumerate(pair):
        ids = {key: k * COUNT + i for i, key in enumerate(NODES)}
        t = {key: y[i] for key, i in ids.items()}
        t.update(机架=s.o.frame, 环境=s.o.ambient, 入口=TI, 未捕获=TI, 旁路=TI)
        edges, meta, shaft = _edges(s.d, s.o, t, s.f, s.ref)
        s.t, s.meta, s.edges = t, meta, edges
        correct(s, t)
        for x, r, g, law, area in edges:
            i = ids[x]
            A[i, i] += g
            if r in ids:
                j = ids[r]
                A[i, j] -= g
                A[j, j] += g
                A[j, i] -= g
            else:
                b[i] += g * (t[r] - TI)
        for x, r, v in s.flow:
            if x == "入口":
                continue
            # h(T)-h(Tin) 的割线比热，温度未知量相对共同供油温度。
            c = v * (CFG.oil.cp_intercept + 0.5 * CFG.oil.cp_slope * (t[x] + TI))
            i = ids[x]
            A[i, i] += c
            if r in ids:
                A[ids[r], i] -= c
        for label, x, q in s.q:
            b[ids[x]] += q
        s.shaft = shaft
    bridge = 2 / (1 / pair[0].shaft + 1 / pair[1].shaft)
    for s in pair:
        if s.ref is not None:
            require(bridge == s.ref["bridge"], "H0 轴桥与共同参考不符")
        s.meta["轴桥W_K"] = bridge
    for i, j in [(0, COUNT), (COUNT, 0)]:
        A[i, i] += bridge
        A[i, j] -= bridge
    return A, b, bridge


def solve(d, o, initial=TI, relax=0.65):
    if not 0 < relax <= 1:
        raise ValueError("松弛量")
    # 一个外迭代的两套对称支承共用该次复核的记录。无跨工况或跨轮缓存。
    ref = _reference(d, o)
    pair = [setup(d, o, ref), setup(d, o, ref)]
    y = np.full(2 * COUNT, initial, dtype=float)
    log = []
    count = 0
    for it in range(200):
        A, b, bridge = assemble(pair, y)
        direct = np.linalg.solve(A, b) + TI
        err = max(abs(direct - y))
        if not np.isfinite(direct).all():
            raise ArithmeticError("温度非有限")
        log.append(
            dict(
                轮次=it + 1,
                未松弛最大温差K=err,
                节点最大余差W=max(abs(A @ (y - TI) - b)),
                外径均温C=np.mean(y[6:8]),
                腔油C=y[16],
            )
        )
        count = count + 1 if err < 1e-8 else 0
        if count >= 3:
            y = direct
            A, b, bridge = assemble(pair, y)
            final = max(abs(np.linalg.solve(A, b) + TI - y))
            if final >= 1e-8:
                raise ArithmeticError("最终未松弛回代不通过")
            balance = audit(pair, bridge)
            return NS(pair=pair, main=pair[0], log=log, final=final, balance=balance, A=A)
        y = y + relax * (direct - y)
    raise ArithmeticError(("稳态迭代失败", log[-1]))


def sources(d, o, f):
    r = d.r
    power = close(d)
    records = []

    def add(label, value, portions):
        if abs(sum(portions.values()) - 1) > 1e-12 or min(portions.values()) < 0:
            raise ValueError("分热份额不守恒")
        for node, v in portions.items():
            records.append((label, node, value * v))

    for s in "内外":
        beta = r[s + "油份额"] if o.partition == "P3" else 0.0
        for kind in ("差动", "自旋", "压差流"):
            add(
                s + kind,
                r[s + kind + "W"] * o.power,
                {"腔油": beta, "钢球": 0.5 * (1 - beta), s + "沟表层": 0.5 * (1 - beta)},
            )
        add(s + "滞后", r[s + "滞后W"] * o.power, {"钢球": 0.5, s + "沟表层": 0.5})
    eb = sqrt(o.solid_k * d.meta["assumptions"]["steel_density"] * 460.0)
    ec = sqrt(44.0 * d.meta["assumptions"]["cage_density"] * 475.0)
    add("兜孔", r["兜孔W"] * o.power, {"钢球": eb / (eb + ec), "保持架": ec / (eb + ec)})
    # 实际左右带耗散分别入油，固体微凸体摩擦热按热感率入两壁。
    for side, value in zip("左右", d.lands[2:4]):
        add("引导", value, {side + "引导油": 1.0})
    add("引导", sum(d.lands[4:]), {"内圈": eb / (eb + ec), "保持架": ec / (eb + ec)})
    for s in ("拖曳", "搅油"):
        add(s, r[s + "W"] * o.power, {"腔油": 1.0})
    if abs(sum(q for k, n, q in records) - o.power * r["总损失W"]) > 1e-7:
        raise ArithmeticError("原热源合计不符")

    wi = d.meta["mechanics"]["wi"]
    rg = d.meta["mechanics"]["rg"]
    r0 = CFG.bearing.bore_mm / 2000
    add("轴内加速沉积", 0.5 * f.active * (wi * r0) ** 2, {"轴中油": 1.0})
    for name, rate, rad in zip(
        ("分缝", "左引导", "右引导"), f.branch, (C.inner.bottom_radius_m, rg, rg)
    ):
        add(name + "孔路沉积", 0.5 * rate * wi**2 * (rad**2 - r0**2), {name + "孔油": 1.0})
    for node, w in zip(("腔油", "左引导油", "右引导油"), jet(d, f, power)):
        add("射流混合", w, {node: 1.0})
    for k in ("内壁耗散", "外壁耗散", "架表面耗散", "球相对功修正"):
        add(k, power[k + "W"], {"腔油": 1.0})
    require(
        abs(sum(q for k, n, q in records) - power["十二项W"] - power["附加净热W"]) < 1.0e-6, "热源不符"
    )
    return records, power


def setup(d, o, ref):
    f = route(o)
    q, me = sources(d, o, f)
    flow = list(paths(o, f))
    mass = {n: 0.0 for n in NODES}
    for x, y, v in flow:
        if x in mass:
            mass[x] -= v
        if y in mass:
            mass[y] += v
    require(max(map(abs, mass.values())) < 1e-12, "质量不闭合")
    return NS(d=d, o=o, f=f, ref=ref, base_q=tuple(q), q=q, me=me, flow=flow, mass=mass)


def trial(d):
    return solve(d, options(d.meta["variant"]))
