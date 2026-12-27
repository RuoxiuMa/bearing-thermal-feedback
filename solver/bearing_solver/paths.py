"""Forster 多工况反馈。各路径只读同一份宏观温度，不向热网络写回等效温度。"""

from math import isfinite, pi, sqrt

from .conditions import CASE, TI, Option, prop
from .fluid import prepare as _prepare
from .network import NODES
from .parameters import bound, switches
from .path_geometry import SOLIDS, working_geometry


def _contact(raw, enabled):
    """两沟的入口与壁温传给锚点、响应面、直接解和回放。"""

    def at(node):
        return raw[node] if enabled else TI

    return dict(
        inlet=[at("分缝孔油"), at("腔油")], walls=[(at("钢球"), at(side + "沟表层")) for side in "内外"]
    )


def _friction(p, raw, enabled):
    """腔内与引导区摩擦物性。孔油焓和真实壁温不经过 Vf。"""
    cavity = raw["腔油"] if enabled else TI
    rho, mu, _ = prop(cavity)
    fraction = CASE["xcav_fraction"]
    rhom = rho * fraction + 1.2 * (1 - fraction)
    mix = mu * fraction + 1.9e-5 * (1 - fraction)
    R = p["R"]
    # prepare 按当前旋流重新评价有效含油率及三项气液混合阻力。
    p.update(
        pocketViscosity=mu,
        dragArea=0.5 * rhom * pi * R**2,
        rePerSpeed=2 * R * rhom / mix,
        spinDrag=0.5 * 3.87 * sqrt(rhom * mix) * R**4,
    )

    holes = [raw[side + "引导孔油"] for side in "左右"]
    exits = [raw[side + "引导油"] for side in "左右"]
    bands = [(a + b) / 2 for a, b in zip(holes, exits)] if enabled else [TI, TI]
    density = [prop(t)[0] for t in bands]
    guide = sum(bands) / 2
    # 保持两次体积换算的次序。
    rho0 = prop(sum(exits) / 2 if enabled else TI)[0]
    flow = [v * CASE["rho_kg_m3"] / rho0 for v in p["feed"]]
    if len(flow) != 2:
        raise ValueError("需要左右两带供油")
    p.update(
        feed=[v * rho0 / r for v, r in zip(flow, density)], fixedGuideMu=not enabled, eta=prop(guide)[1]
    )
    # [4:6] 仅为两带初温。推进器保留实际瞬时膜温、焓增与储能。
    # Vf1 以各带步首膜温取黏度，Vf0 的 FilmMu 返回供油黏度。
    p["reservoir"] = [*holes, raw["内圈"], raw["保持架"], *bands, *density, Option().oil_k]
    return dict(cavity=cavity, guide=guide, band_mean_C=bands)


def build(model, t, loads=None):
    """由原始 17 节点温度生成同工况力学输入和可回放的有效温度记录。"""
    if CASE != bound() or CASE["inlet_C"] != TI:
        raise ValueError("进程工况与宏观反馈边界不一致")
    flags = switches(model)
    raw = {node: float(t[node]) for node in NODES}
    if any(not isfinite(value) or value <= -273.15 for value in raw.values()):
        raise ValueError("宏观热反馈温度无效")
    geometry_C = {node: raw[node] if flags["G"] else TI for node in SOLIDS}
    p, info = working_geometry(geometry_C, loads)
    contact = _contact(raw, flags["Vc"])
    fluid = _friction(p, raw, flags["Vf"])
    # 经验牵引参数由局部 TEHL 取代。
    for key in ("mu", "vc"):
        p.pop(key)
    info.update(
        model=model,
        switches=flags,
        feedback=raw,
        variant="nominal",
        fluid={**contact, **fluid},
        mechanics={k: v for k, v in p.items() if k not in ("hertz", "quad")},
    )
    return p, info


def prepare(p, info, ref, renew=1.0, law="turbulent"):
    """沿用分层模型的旋流闭合，腔油温度仅从 Vf 传入。"""
    if info["case"] != CASE or CASE != bound():
        raise ValueError("旋流闭合边界与工况不符")
    return _prepare(p, info, {"腔油": info["fluid"]["cavity"]}, ref, renew, law)
