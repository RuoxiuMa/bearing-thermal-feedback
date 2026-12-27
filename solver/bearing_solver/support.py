"""等温支承与配合情景。原试件中未知的参数只在本阶段假设文件中指定。"""

from math import pi

import numpy as np

from .fit import _compliance, interface
from .geometry import cold_geometry, shifted_geometry


def cage_inertia(c, Z, rho, order=40):
    """对同心环件扣除 Z 个径向圆通孔，沿半径、轴向以高斯积分求质量与惯量。"""
    i, o, w, a = c.inner_radius_m, c.outer_radius_m, c.width_m, c.pocket_diameter_m / 2
    s, weights = np.polynomial.legendre.leggauss(order)
    r = (i + o) / 2 + s[:, None] * (o - i) / 2
    angle = s * pi / 2
    z = a * np.sin(angle)
    width = 2 * Z * np.arcsin(a * np.cos(angle) / r)
    if width.max() >= 2 * pi:
        raise ValueError("保持架兜孔相交")
    dm = rho * width * r * (o - i) / 2 * weights[:, None] * a * np.cos(angle) * pi / 2 * weights
    full = rho * pi * (o * o - i * i) * w
    polar = full * (o * o + i * i) / 2 - np.sum(dm * r * r)
    return full - dm.sum(), polar, polar / 2 + full * w * w / 12 - np.sum(dm * z * z)


def spin_displacement(a, b, r, omega, E, nu, rho):
    # 自由内外表面、零轴向应变旋转圆筒。与旧组配合复核同一约定。
    q = 1 - 2 * nu
    return (
        rho
        * omega**2
        * (1 + nu)
        / (4 * E * (1 + q))
        * ((2 + q) * (q * (a * a + b * b) * r + a * a * b * b / r) - q * r**3)
    )


def prepare(cfg, row, a):
    c = cold_geometry(cfg)
    b, cage = cfg.bearing, c.cage
    E, nu = a["E_GPa"] * 1e9, a["nu"]
    rho = a["steel_density"]
    s = 1 + a["alpha_per_K"] * (row["inlet_C"] - cfg.geometry.reference_c)
    ri, ro = c.inner.bottom_radius_m, c.outer.bottom_radius_m
    r, h = b.bore_mm / 2000, b.od_mm / 2000
    shaft, seat = r * a["shaft_id_fraction"], a["housing_od_mm"] * 0.0005
    press = a["housing_diametral_fit_um"] * 0.5e-6

    def u(i, o, x, w):
        return spin_displacement(i, o, x, w, E, nu, rho)

    def at(w, scale):
        overlap = c.shaft_radial_overlap_m * scale + u(shaft, r, r, w) - u(r, ri, r, w)
        inside = interface(shaft, r, ri, E, nu, E, nu, overlap)
        outside = interface(ro, h, seat, E, nu, E, nu, press * scale)
        di = u(r, ri, ri, w) + inside["pressure_Pa"] * _compliance(r, ri, ri, E, nu, True)
        do = outside["pressure_Pa"] * _compliance(ro, h, ro, E, nu, False)
        geom = shifted_geometry(c, di / scale, do / scale)
        return dict(
            radial_overlap_um=overlap * 1e6,
            shaft_MPa=inside["pressure_Pa"] / 1e6,
            housing_MPa=outside["pressure_Pa"] / 1e6,
            inner_shift_um=di * 1e6,
            outer_shift_um=do * 1e6,
            angle_deg=geom["mounted_angle_deg"],
            play_um=geom["mounted_diametral_clearance_m"] * scale * 1e6,
            closure_m=max(abs(v["closure_error_m"]) for v in (inside, outside)),
        )

    cold, work = at(0, 1), at(row["omega_rad_s"], s)
    di, do = work["inner_shift_um"] * 1e-6, work["outer_shift_um"] * 1e-6
    C = [s * c.inner.center.r_m + di, s * c.outer.center.r_m + do]
    D = [s * (race.curvature_m - c.ball_radius_m) for race in [c.inner, c.outer]]
    mc, jc, jt = cage_inertia(cage, b.balls, a["cage_density"])
    rg = c.inner.shoulder_radius_m * s + di
    gg = cage.inner_radius_m * s - rg
    band = a["band_fraction"] * min(c.inner.min_land_width_m, cage.axial_ligament_m) * s
    arm = cage.width_m * s / 2 - band / 2
    if min(gg, band, arm, c.outer.shoulder_radius_m * s + do - cage.outer_radius_m * s) <= 0:
        raise ValueError("工作几何引导带或肩部干涉")
    m = rho * 4 * pi * c.ball_radius_m**3 / 3
    R = c.ball_radius_m * s
    p = dict(
        R=R,
        mb=m,
        jb=0.4 * m * R * R,
        mc=mc,
        jc=jc * s * s,
        jt=jt * s * s,
        C=C,
        D=D,
        gg=gg,
        rg=rg,
        band=band,
        arm=arm,
        gap=cage.pocket_radial_gap_m * s,
        rm=s * c.ball_center.r_m,
        wi=row["omega_rad_s"],
        balls=b.balls,
    )
    return p, dict(cold=cold, rotating=work, scale=s)
