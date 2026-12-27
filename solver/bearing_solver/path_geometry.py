"""热态工作几何。只接收六个固体用于热应变的有效温度。"""

from copy import deepcopy

from .cold import cold
from .conditions import CASE, CFG, C
from .fit import _compliance, interface
from .hertz import hertz, table, thrust_seed
from .support import spin_displacement

SOLIDS = ("内圈", "外圈", "钢球", "保持架", "轴", "轴承座")


def working_geometry(temperatures, loads=None):
    # cold() 仅缓存工况装配模板。各配置的接触表、力学和热反馈记录均独立构建。
    p, info = deepcopy(cold())
    a = info["assumptions"]
    E, nu = a["E_GPa"] * 1e9, a["nu"]
    r, b = CFG.bearing.bore_mm / 2000, CFG.bearing.od_mm / 2000
    shaft, seat = r * a["shaft_id_fraction"], a["housing_od_mm"] * 0.0005
    alpha = a["alpha_per_K"]
    si, so, sb, sc, ss, sh = (
        1 + alpha * (temperatures[node] - CFG.geometry.reference_c) for node in SOLIDS
    )
    ri, ro = C.inner.bottom_radius_m, C.outer.bottom_radius_m
    rot = info["support"]["rotating"]
    di = (
        rot["radial_overlap_um"] * 1.0e-6
        + r * (ss - si)
        + C.shaft_radial_overlap_m * (ss - info["support"]["scale"])
    )
    do = b * (so - sh) + 0.5e-6 * a["housing_diametral_fit_um"] * sh
    if loads is not None:
        qin, qout = loads
        di -= qin * _compliance(r, ri, r, E, nu, False)
        do += qout * _compliance(ro, b, b, E, nu, True)
        info["loads"] = list(loads)
    fi = interface(shaft, r, ri, E, nu, E, nu, di)
    fo = interface(ro, b, seat, E, nu, E, nu, do)
    ui = spin_displacement(r, ri, ri, p["wi"], E, nu, a["steel_density"])
    ui += fi["pressure_Pa"] * _compliance(r, ri, ri, E, nu, True)
    uo = fo["pressure_Pa"] * _compliance(ro, b, ro, E, nu, False)
    if loads is not None:
        ui += qin * _compliance(r, ri, ri, E, nu, False)
        uo += qout * _compliance(ro, b, ro, E, nu, True)

    R = C.ball_radius_m * sb
    cage = C.cage
    rg = C.inner.shoulder_radius_m * si + ui
    gap = cage.pocket_diameter_m * 0.5 * sc - R
    gg = cage.inner_radius_m * sc - rg
    band = a["band_fraction"] * min(C.inner.min_land_width_m * si, cage.axial_ligament_m * sc)
    rim = C.outer.shoulder_radius_m * so + uo - cage.outer_radius_m * sc
    D = [si * C.inner.curvature_m - R, so * C.outer.curvature_m - R]
    center = [si * C.inner.center.r_m + ui, so * C.outer.center.r_m + uo]
    if min(gap, gg, band, rim, *D) <= 0 or not 0 < (center[0] - center[1]) / sum(D) < 1:
        raise ValueError(("热态间隙或自由角失效", gap, gg, D, center))
    p.update(
        R=R,
        jb=0.4 * p["mb"] * R**2,
        C=center,
        D=D,
        gg=gg,
        rg=rg,
        gap=gap,
        band=band,
        arm=cage.width_m * sc / 2 - band / 2,
        kp=hertz(1 / R, 1 / R - 1 / (R + gap), p["reducedPocket"])[0],
    )
    p["hertz"] = [table(R, x, y, j, E / (2 * (1 - nu**2))) for x, y, j in zip(center, D, (1, -1))]
    for key in ("jc", "jt"):
        p[key] *= (sc / info["support"]["scale"]) ** 2
    info["seed"] = thrust_seed(p, CASE["axial_N"])
    # G0 也按恒载平衡更新节圆半径，保证固体温度全为供油温度时 G0 与 G1 相同。
    p["rm"] = info["seed"]["r"]
    p["hertz"] = [row.ravel().tolist() for row in p["hertz"]]
    info["geometry_C"] = temperatures
    info["expansion"] = dict(
        shaft=ss,
        inner=si,
        ball=sb,
        outer=so,
        cage=sc,
        housing=sh,
        shaft_MPa=fi["pressure_Pa"] / 1e6,
        seat_MPa=fo["pressure_Pa"] / 1e6,
        shaft_gap_um=fi["remaining_gap_m"] * 1e6,
        seat_gap_um=fo["remaining_gap_m"] * 1e6,
        inner_shift_um=ui * 1e6,
        outer_shift_um=uo * 1e6,
        clearance_um=2.0e6 * (sum(D) - center[0] + center[1]),
    )
    return p, info
