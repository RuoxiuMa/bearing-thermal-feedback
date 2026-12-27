from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from math import isclose, isfinite
from pathlib import Path

DEFAULT = Path(__file__).with_name("specimen.json")


@dataclass(frozen=True)
class Bearing:
    bore_mm: float
    od_mm: float
    pitch_mm: float
    ball_mm: float
    balls: int
    angle_deg: float
    ring_material: str
    ball_material: str
    cage_material: str
    inner_ring: str
    guide: str


@dataclass(frozen=True)
class Geometry:
    reference_c: float
    fi: float
    fo: float
    inner_shoulder_fraction: float
    outer_shoulder_fraction: float
    width_ball_ratio: float
    guide_diametral_clearance_mm: float
    pocket_diametral_clearance_mm: float
    cage_wall_radial_mm: float
    shaft_diametral_fit_mm: float


@dataclass(frozen=True)
class Comparison:
    bore_alternative_mm: float
    wall_alternative_mm: float
    fit_low_mm: float
    fit_high_mm: float
    capture_alternative: float


@dataclass(frozen=True)
class Support:
    shaft_id_mm: float | None
    shaft_E_GPa: float | None
    shaft_nu: float | None
    ring_E_GPa: float | None
    ring_nu: float | None
    housing_bore_mm: float | None
    housing_od_mm: float | None
    housing_E_GPa: float | None
    housing_nu: float | None


@dataclass(frozen=True)
class Oil:
    name: str
    rho_intercept: float
    rho_slope: float
    cp_intercept: float
    cp_slope: float
    walther_A: float
    walther_m: float
    walther_offset: float


@dataclass(frozen=True)
class Supply:
    race_slot_width_mm: float
    race_slot_height_mm: float
    land_hole_mm: float
    passages_reported: int
    capture: float
    bypass_of_captured: float
    race: float
    land_1: float
    land_2: float


@dataclass(frozen=True)
class Grid:
    dn_mm_rpm: tuple[float, ...]
    inlet_c: tuple[float, ...]
    axial_N: float
    radial_N: float
    per_bearing_L_min: float


@dataclass(frozen=True)
class Config:
    version: str
    bearing: Bearing
    geometry: Geometry
    comparison: Comparison
    support: Support
    oil: Oil
    supply: Supply
    grid: Grid

    def check(self):
        b, g, a, s, q, h = (
            self.bearing,
            self.geometry,
            self.comparison,
            self.supply,
            self.grid,
            self.support,
        )
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("须提供非空参数版本")
        for group in (b, g, a, s, q, h, self.oil):
            for f in fields(group):
                v = getattr(group, f.name)
                if f.type == "str":
                    if not isinstance(v, str) or not v.strip():
                        raise ValueError(f"{f.name} 应为非空名称")
                    continue
                if v is None and isinstance(group, Support):
                    continue
                if f.type == "int" and type(v) is not int:
                    raise ValueError(f"{f.name} 须为整数")
                seq = v if f.type.startswith("tuple") else (v,)
                if (
                    not isinstance(seq, tuple)
                    or not seq
                    or not all(type(x) in (float, int) and isfinite(x) for x in seq)
                ):
                    raise ValueError(f"{f.name} 必须是有限实数或相应的数列")
        if not (
            0 < b.bore_mm < b.pitch_mm - b.ball_mm < b.pitch_mm + b.ball_mm < b.od_mm and b.balls >= 3
        ):
            raise ValueError("轴承基本尺寸不相容或球数无效")
        if not 0 < b.angle_deg < 90 or min(g.fi, g.fo) <= 0.5:
            raise ValueError("自由角须在 0 至 90 度之间，内外沟曲率系数须大于 0.5")
        if not (0 < g.inner_shoulder_fraction < 1 and 0 < g.outer_shoulder_fraction < 1):
            raise ValueError("肩部插值比例须在 0 至 1 之间")
        if (
            min(
                g.width_ball_ratio,
                g.guide_diametral_clearance_mm,
                g.pocket_diametral_clearance_mm,
                g.cage_wall_radial_mm,
                s.land_hole_mm,
                s.race_slot_width_mm,
                s.race_slot_height_mm,
                s.passages_reported,
                a.wall_alternative_mm,
            )
            <= 0
        ):
            raise ValueError("宽度、间隙、壁厚及供油结构尺寸必须为正")
        if not (0 <= a.fit_low_mm <= g.shaft_diametral_fit_mm <= a.fit_high_mm):
            raise ValueError("轴的直径过盈应位于公开公差区间内，请检查是否误填单边量")
        if not (
            all(
                0 <= x <= 1
                for x in (
                    s.race,
                    s.land_1,
                    s.land_2,
                    s.capture,
                    s.bypass_of_captured,
                    a.capture_alternative,
                )
            )
            and isclose(s.race + s.land_1 + s.land_2, 1, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("捕获率和分流比例应在 0～1，三路设计分流之和须为 1")
        if g.reference_c != 20 or min(q.inlet_c) <= -273.15:
            raise ValueError("本冷态模型仅定义于 20 ℃，油温须高于绝对零度")
        for v in (q.dn_mm_rpm, q.inlet_c):
            if tuple(sorted(set(v))) != v:
                raise ValueError("工况轴必须单调递增且不重复")
        if min(*q.dn_mm_rpm, q.per_bearing_L_min, q.axial_N) <= 0 or q.radial_N < 0:
            raise ValueError("转速、流量或载荷无效")
        if h.shaft_id_mm is not None and not 0 <= h.shaft_id_mm < b.bore_mm:
            raise ValueError("轴内径须小于轴承内径")
        if h.housing_bore_mm is not None and h.housing_bore_mm <= 0:
            raise ValueError("座孔内径无效")
        if h.housing_od_mm is not None and h.housing_od_mm <= max(b.od_mm, h.housing_bore_mm or 0):
            raise ValueError("座外径不足")
        for name, val in asdict(h).items():
            if val is not None and (
                (name.endswith("_GPa") and val <= 0) or (name.endswith("_nu") and not -1 < val < 0.5)
            ):
                raise ValueError(f"{name} 弹性常数无效")


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("JSON 存在重复键")
    return obj


def load_config(path=DEFAULT) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    sections = dict(
        bearing=Bearing,
        geometry=Geometry,
        comparison=Comparison,
        support=Support,
        oil=Oil,
        supply=Supply,
        grid=Grid,
    )
    if not isinstance(raw, dict) or set(raw) != {"version", *sections}:
        raise ValueError("配置分组与版本不相符")
    try:
        for name in ("dn_mm_rpm", "inlet_c"):
            if not isinstance(raw["grid"][name], list):
                raise ValueError(f"{name} 须为数组")
            raw["grid"][name] = tuple(raw["grid"][name])
        cfg = Config(raw["version"], **{k: cls(**raw[k]) for k, cls in sections.items()})
    except (KeyError, TypeError) as e:
        raise ValueError(f"参数缺失或包含未定义字段 {e}") from e
    cfg.check()
    return cfg
