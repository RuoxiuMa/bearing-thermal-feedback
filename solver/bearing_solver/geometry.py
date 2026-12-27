"""20 ℃、零转速、无外载。坐标 (z, r)，长度一律为 m。"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt

from .config import Config

MM = 1e-3


@dataclass(frozen=True)
class Point:
    z_m: float
    r_m: float

    def distance(self, other: Point):
        return hypot(self.z_m - other.z_m, self.r_m - other.r_m)


@dataclass(frozen=True)
class Race:
    curvature_m: float
    center: Point
    contact: Point
    bottom_radius_m: float
    shoulder_radius_m: float
    edge_z_low_m: float
    edge_z_high_m: float
    min_land_width_m: float
    axial_contact_margin_m: float
    min_wall_m: float


@dataclass(frozen=True)
class Cage:
    width_m: float
    inner_radius_m: float
    outer_radius_m: float
    pocket_diameter_m: float
    guide_radial_gap_m: float
    pocket_radial_gap_m: float
    outer_radial_gap_m: float
    min_web_chord_m: float
    axial_ligament_m: float


@dataclass(frozen=True)
class Cold:
    ball_center: Point
    ball_radius_m: float
    inner: Race
    outer: Race
    centers_distance_m: float
    radial_projection_m: float
    axial_projection_m: float
    diametral_clearance_m: float
    angle_deg: float
    pitch_angle_rad: float
    ball_gap_m: float
    cage: Cage
    shaft_od_free_m: float
    shaft_radial_overlap_m: float
    housing_radial_overlap_m: float | None
    max_closure_error_m: float


def _race(sign, diameter, f, pitch_r, angle, land_r, half_width, boundary_r):
    # sign=+1 为内沟。球心 B=(0,R)，Ci=B+Li*n，Co=B-Lo*n。
    arc = f * diameter
    rb = diameter / 2
    nz, nr = sin(angle), cos(angle)
    center = Point(sign * (arc - rb) * nz, pitch_r + sign * (arc - rb) * nr)
    contact = Point(-sign * rb * nz, pitch_r - sign * rb * nr)
    bottom = center.r_m - sign * arc
    leg = sign * (center.r_m - land_r)
    wall = sign * (bottom - boundary_r)
    if wall <= 0 or not 0 < leg < arc:
        raise ValueError("滚道沟底壁厚或沟道与挡肩交点无效")
    span = sqrt(arc**2 - leg**2)
    lo, hi = center.z_m - span, center.z_m + span
    width = half_width - max(abs(lo), abs(hi))
    margin = min(contact.z_m - lo, hi - contact.z_m)
    if min(width, margin) <= 0:
        raise ValueError("沟道超出套圈宽度或接触点落在挡肩外")
    return Race(arc, center, contact, bottom, land_r, lo, hi, width, margin, wall)


def cold_geometry(cfg: Config) -> Cold:
    """自由角口径。配合量只记录自由重叠，不把它直接施加到沟底。"""
    cfg.check()
    b, g, h = cfg.bearing, cfg.geometry, cfg.support
    bore, od, pitch, d = (v * MM for v in (b.bore_mm, b.od_mm, b.pitch_mm, b.ball_mm))
    rb, rp, alpha = d / 2, pitch / 2, radians(b.angle_deg)
    a = (g.fi + g.fo - 1) * d
    radial, axial = a * cos(alpha), a * sin(alpha)
    pd = 2 * (a - radial)
    if pd <= 0:
        raise ValueError("自由游隙不能为零或负值")
    width = g.width_ball_ratio * d
    ri = (bore + g.inner_shoulder_fraction * (pitch - bore)) / 2
    ro = (pitch + g.outer_shoulder_fraction * (od - pitch)) / 2
    inner = _race(1, d, g.fi, rp, alpha, ri, width / 2, bore / 2)
    outer = _race(-1, d, g.fo, rp, alpha, ro, width / 2, od / 2)
    step = 2 * pi / b.balls
    gap = pitch * sin(step / 2) - d
    if gap <= 0:
        raise ValueError("相邻钢球发生干涉")
    rci = ri + g.guide_diametral_clearance_mm * MM / 2
    rco = rci + g.cage_wall_radial_mm * MM
    pocket = d + g.pocket_diametral_clearance_mm * MM
    # 每个兜孔按径向通孔，最窄处在架内圆。这里给出相邻孔中心弦长余量。
    web = 2 * rci * sin(step / 2) - pocket
    cage = Cage(width, rci, rco, pocket, rci - ri, (pocket - d) / 2, ro - rco, web, (width - pocket) / 2)
    if min(web, cage.axial_ligament_m, cage.outer_radial_gap_m) <= 0:
        raise ValueError("兜孔连通、端部余量不足或保持架碰外肩")
    if max(rci, rp - rb) >= min(rco, rp + rb):
        raise ValueError("保持架径向范围未覆盖钢球")
    ball = Point(0, rp)
    ci, co = inner.center, outer.center
    residuals = [
        ci.distance(co) - a,
        ci.r_m - co.r_m - radial,
        ci.z_m - co.z_m - axial,
        2 * (outer.bottom_radius_m - inner.bottom_radius_m - d) - pd,
    ]
    for race in (inner, outer):
        residuals += [
            race.center.distance(race.contact) - race.curvature_m,
            ball.distance(race.contact) - rb,
            ball.distance(race.center) - (race.curvature_m - rb),
        ]
    error = max(map(abs, residuals))
    if not isfinite(error) or error > 1e-12:
        raise ArithmeticError(f"冷态几何未闭合，最大残差 {error:g} m")
    overlap = g.shaft_diametral_fit_mm * MM / 2
    seat = None if h.housing_bore_mm is None else (od - h.housing_bore_mm * MM) / 2
    return Cold(
        ball,
        rb,
        inner,
        outer,
        a,
        radial,
        axial,
        pd,
        b.angle_deg,
        step,
        gap,
        cage,
        bore + 2 * overlap,
        overlap,
        seat,
        error,
    )


def shifted_geometry(cold: Cold, inner_shift_m: float, outer_shift_m: float, *, angle_reference="free"):
    """给定两沟径向位移，保持曲率不变，允许轴向自由就位。正值沿半径向外。"""
    if angle_reference not in ("free", "mounted"):
        raise ValueError("angle_reference 只接受 free 或 mounted")
    a = cold.centers_distance_m
    di, do = inner_shift_m, outer_shift_m
    if not all(map(isfinite, (di, do))):
        raise ValueError("沟道位移必须有限")
    delta = di - do
    # mounted 表示将输入角度解释为装配后的未加载角，反求自由几何。
    free_r = cold.radial_projection_m - (delta if angle_reference == "mounted" else 0)
    mounted_r = free_r + delta
    if not (0 < free_r <= a and 0 < mounted_r <= a):
        raise ValueError("无载接触角无实解，需改用过盈预载或重新核对输入")
    # 自由节圆半径已知，装配后按沟心到球心的距离加权。
    li = cold.inner.curvature_m - cold.ball_radius_m
    lo = cold.outer.curvature_m - cold.ball_radius_m
    return dict(
        angle_reference=angle_reference,
        free_angle_deg=degrees(acos(free_r / a)),
        mounted_angle_deg=degrees(acos(mounted_r / a)),
        free_diametral_clearance_m=2 * (a - free_r),
        mounted_diametral_clearance_m=2 * (a - mounted_r),
        mounted_axial_projection_m=sqrt(a * a - mounted_r * mounted_r),
        mounted_pitch_m=2 * (cold.ball_center.r_m + (lo * di + li * do) / a),
    )
