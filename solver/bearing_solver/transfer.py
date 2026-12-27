"""Forster 几何热导。只在本层求配合与换热，不改变已存力学轨迹。"""

from math import asin, cos, log, pi, sin, sqrt

from .conditions import CFG, TI, C, prop
from .fit import _compliance, interface


def fit(d, o, t):
    a = d.meta["assumptions"]
    E, nu = a["E_GPa"] * 1e9, a["nu"]
    ri, ro = CFG.bearing.bore_mm / 2000, CFG.bearing.od_mm / 2000
    w = C.cage.width_m
    t0 = CFG.geometry.reference_c
    shaft = ri * a["shaft_id_fraction"]
    housing = a["housing_od_mm"] / 2000
    alpha = a["alpha_per_K"]
    rot = d.meta["support"]["rotating"]
    ti, ts, to, th = (t["内圈"], t["轴"], t["外圈"], t["轴承座"]) if o.thermal == "fit" else (TI,) * 4
    di = rot["radial_overlap_um"] * 1e-6 + alpha * (
        (ts - ti) * ri + (ts - TI) * C.shaft_radial_overlap_m
    )
    gap0 = 0.5e-6 * (a["housing_diametral_fit_um"] + o.outer_fit_um)
    do = gap0 * (1 + alpha * (th - t0)) + alpha * (to - th) * ro
    di += o.shaft_fit_um * 0.5e-6 * (1 + alpha * (ts - t0))

    # 均布法向载荷的径向分量作用在两道沟底等效筒，采用装配计算中的平面应变柔度。
    def load(side, r):
        return (
            CFG.bearing.balls
            * d.r[side + "沟均载N"]
            * cos(d.r[side + "角deg"] * pi / 180)
            / (2 * pi * r * w)
        )

    ui = _compliance(ri, C.inner.bottom_radius_m, ri, E, nu, False) * load("内", C.inner.bottom_radius_m)
    uo = _compliance(C.outer.bottom_radius_m, ro, ro, E, nu, True) * load("外", C.outer.bottom_radius_m)
    if o.loaded:
        di -= ui
        do += uo

    def pair(x, y, z, overlap):
        ab = interface(x, y, z, E, nu, E, nu, overlap)
        p = ab["pressure_Pa"]
        gap = ab["remaining_gap_m"]
        hc = 1.25 * o.solid_k * o.slope / (o.rough_um * 1e-6) * (p / (o.hardness_GPa * 1e9)) ** 0.95
        hg = o.air_k / (gap + o.microgap_um * 1e-6)
        return (hc + hg) * 2 * pi * y * w, dict(
            过盈um=overlap * 1.0e6,
            压力MPa=p * 1e-6,
            间隙um=gap * 1e6,
            真实接触热导面密度=hc,
            气隙热导面密度=hg,
            协调余差m=ab["closure_error_m"],
        )

    kin, i = pair(shaft, ri, C.inner.bottom_radius_m, di)
    kout, j = pair(C.outer.bottom_radius_m, ro, housing, do)
    return (
        kin,
        kout,
        dict(
            内圈载荷缩径单边um=-ui * 1e6,
            外圈载荷扩径单边um=uo * 1e6,
            计入载荷变形=o.loaded,
            **{"轴内圈" + k: v for k, v in i.items()},
            **{"外圈座" + k: v for k, v in j.items()},
        ),
    )


def conductances(d, o, t, f):
    a, m = d.meta["assumptions"], d.meta["mechanics"]
    k, ko = o.solid_k, o.oil_k
    ri, ro = CFG.bearing.bore_mm / 2000, CFG.bearing.od_mm / 2000
    si, ho = ri * a["shaft_id_fraction"], a["housing_od_mm"] / 2000
    w = C.cage.width_m
    z = m["balls"]
    D = 2 * m["R"]
    rm = m["rm"]
    kin, kout, meta = fit(d, o, t)
    edges = []

    def link(a, b, g, law, area=0.0):
        if not g > 0:
            raise ArithmeticError((a, b, g))
        edges.append((a, b, g, law, area))

    def series(*x):
        return 1 / sum(1 / g for g in x)

    def shell(r1, r2):
        return 2 * pi * k * w / log(r2 / r1)

    def oil(node):
        return prop(TI if o.thermal == "fixed" else t[node])

    shaftsection = pi * (ri**2 - si**2)
    housingsection = pi * (ho**2 - ro**2)
    # 尺寸缺失时采用径向热阻与轴向导热的串联近似。
    hmid = (ho + ro) / 2
    smid = (ri + si) / 2
    link("轴", "机架", shaftsection * k / o.shaft_path, "等效轴端导热", shaftsection)
    link("轴承座", "机架", housingsection * k / o.housing_path, "等效座端导热", housingsection)
    area = 2 * pi * ho * w + housingsection
    link("轴承座", "环境", area * o.seat_h, "座外表面对流及辐射等效", area)
    link(
        "轴",
        "内圈",
        series(kin, shell(smid, ri), shell(ri, (ri + C.inner.bottom_radius_m) / 2)),
        "轴配合与半壁串联",
        2 * pi * ri * w,
    )
    for key, sign in [("外径12点", -1), ("外径6点", 1)]:
        link("外圈", key, shell((ro + C.outer.bottom_radius_m) / 2, ro) / 2, "外圈半壁", pi * ro * w)
        link(
            key,
            "轴承座",
            0.5 * series(kout, shell(ro, hmid)) * (1 + sign * o.azimuth),
            "座配合及座半壁",
            pi * ro * w,
        )
    link("外径12点", "外径6点", 2 * k * w * C.outer.min_wall_m / (pi * ro), "外圈周向平行路径")
    rho, mu, cp = oil("腔油")
    speed = d.r["球公转rpm"] * pi / 30 * rm
    reyn = rho * speed * D / mu
    pr = mu * cp / ko
    hb = ko / D * pr**0.30 * (0.97 + 0.68 * sqrt(reyn)) * o.exchange
    meta.update(球Re=reyn, 腔油Pr=pr, 球换热系数=hb)
    # Hertz 斑内导热与非接触面积换热分开。椭圆长轴在轴向投影决定环状热带宽。
    spots = 0.0
    for i, (s, rc, sign) in enumerate([("内", C.inner, -1), ("外", C.outer, 1)]):
        r = rc.contact.r_m
        ca = d.r[s + "角deg"] * pi / 180
        aa, bb = [d.r[s + q + "半轴mm"] * 1e-3 for q in "长短"]
        area = pi * aa * bb * z
        spots += area
        band = 2 * aa
        strip = 2 * pi * r * band
        half = rc.min_wall_m / 2
        spread = 4 * pi * k * r / log(1 + 2 * half / (band * cos(ca)))
        link(s + "沟表层", s + "圈", spread, "环状热带一比一扩展", strip)
        link(s + "沟表层", "钢球", ko * area / d.h[i], "接触膜厚等效导热", area)
        phi = asin((rc.edge_z_high_m - rc.edge_z_low_m) / (2 * rc.curvature_m))
        groove = 4 * pi * rc.curvature_m * (rc.center.r_m * phi + sign * rc.curvature_m * sin(phi))
        land = (
            2
            * pi
            * rc.shoulder_radius_m
            * (w - rc.edge_z_high_m + rc.edge_z_low_m - (2 * m["band"] if not i else 0))
        )
        # 将两侧环带视作球列扫过的柱面，圆柱关联式的尺度取球径。
        u = abs((m["wi"] if not i else 0) - d.r["球公转rpm"] * pi / 30) * r
        hr = ko / D * pr**0.31 * (0.35 + 0.56 * sqrt(rho * u * D / mu)) * o.exchange
        for node, A in [(s + "沟表层", strip - area), (s + "圈", groove + land - strip)]:
            link(node, "腔油", hr * A * o.wet_ring, "扫掠柱面换热", A * o.wet_ring)
        meta[s + "沟换热系数"] = hr
        meta[s + "沟表面积m2"] = groove
    surface = z * pi * D**2 - spots
    link("钢球", "腔油", hb * o.wet_ball * surface, "球面换热", o.wet_ball * surface)
    cc = C.cage
    pock = z * pi * cc.pocket_diameter_m * (cc.outer_radius_m - cc.inner_radius_m)
    frame = (
        2
        * pi
        * ((cc.outer_radius_m + cc.inner_radius_m) * w + cc.outer_radius_m**2 - cc.inner_radius_m**2)
    )
    frame -= 2 * z * pi * (cc.pocket_diameter_m / 2) ** 2 + 4 * pi * m["rg"] * m["band"]
    link(
        "保持架",
        "腔油",
        hb * o.wet_cage * (pock + frame),
        "兜孔及架体暴露面",
        o.wet_cage * (pock + frame),
    )
    # 由两带总黏性功反算积分 ∫θ/h dA。两带等分，各壁至油膜中面的路径为 h/2。
    geom = d.guide_visc / (m["eta"] * (m["rg"] * (m["wi"] - d.omega)) ** 2)
    meta["引导膜积分m"] = geom
    for side in "左右":
        for metal in ("保持架", "内圈"):
            link(metal, side + "引导油", ko * geom, "引导半膜导热")
    # 分裂内圈的通道总面积。孔内热入口段近似，孔数来自同台试验说明。
    s = CFG.supply
    wid, hei, dia = s.race_slot_width_mm * 0.001, s.race_slot_height_mm * 0.001, s.land_hole_mm * 0.001
    for j, (node, mass) in enumerate(zip(["分缝孔油", "左引导孔油", "右引导孔油"], f.branch)):
        n = s.passages_reported
        x, per = (wid * hei, 2 * (wid + hei)) if j == 0 else (pi * dia**2 / 4, pi * dia)
        dh = 4 * x / per
        length = (C.inner.bottom_radius_m if j == 0 else m["rg"]) - ri
        _, mu, cp = oil(node)
        Re = mass * dh / (mu * n * x)
        Gz = Re * mu * cp / ko * dh / length
        nu = 3.66 + 0.0668 * Gz / (1 + 0.04 * Gz ** (2 / 3))
        area = per * length * n
        link("内圈", node, ko * nu / dh * area, "孔路入口段", area)
        meta[node + "Re"] = Re
    area = 2 * pi * si * w
    link("轴", "轴中油", hb * area * 0.5, "轴内喷油等效湿面", area * 0.5)
    return edges, meta, shaftsection * k / o.span
