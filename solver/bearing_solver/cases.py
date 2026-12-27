"""工况边界与常压油品性质。只准备输入，不计算运转温度。"""

from __future__ import annotations

from itertools import product
from math import isfinite, log10, pi

from .config import Config, Oil


def properties(oil: Oil, t_c: float):
    """Forster (2011) 式 2～4。密度/比热用 ℃，Walther 式用 K。"""
    if not isfinite(t_c) or t_c <= -273.15:
        raise ValueError("温度无效")
    rho = oil.rho_intercept + oil.rho_slope * t_c
    cp = oil.cp_intercept + oil.cp_slope * t_c
    try:
        mm2_s = 10 ** (10 ** (oil.walther_A - oil.walther_m * log10(t_c + 273.15))) - oil.walther_offset
    except OverflowError as exc:
        raise ValueError("黏温式超出数值范围") from exc
    if not all(isfinite(x) and x > 0 for x in (rho, cp, mm2_s)):
        raise ValueError("常压物性无效")
    return dict(rho_kg_m3=rho, cp_J_kgK=cp, nu_m2_s=mm2_s * 1e-6, mu_Pa_s=rho * mm2_s * 1e-6)


def conditions(cfg: Config):
    cfg.check()
    b, grid, s = cfg.bearing, cfg.grid, cfg.supply
    flow = grid.per_bearing_L_min
    captured = s.capture * flow
    active = captured * (1 - s.bypass_of_captured)
    branches = dict(
        race_L_min=active * s.race,
        land1_L_min=active * s.land_1,
        land2_L_min=active * s.land_2,
        bypass_L_min=captured * s.bypass_of_captured,
        missed_L_min=flow - captured,
    )
    if abs(sum(branches.values()) - flow) > 1e-12 * flow:
        raise ArithmeticError("供油分支不守恒")
    for k, (dn, t) in enumerate(product(grid.dn_mm_rpm, grid.inlet_c), 1):
        n = dn / b.bore_mm
        fluid = properties(cfg.oil, t)
        # 原式 7 的 W 为每套试验供油量 cm³/min，结果为百分数。
        percent = 1e7 * (flow * 1000) ** 0.37 / (n * b.pitch_mm**1.7)
        if not 0 < percent <= 100:
            raise ValueError("含油率越界，请检查流量、转速与单位")
        yield dict(
            case=f"F{k}",
            dn_mm_rpm=dn,
            rpm=n,
            omega_rad_s=2 * pi * n / 60,
            inlet_C=t,
            axial_N=grid.axial_N,
            radial_N=grid.radial_N,
            flow_L_min=flow,
            mass_kg_s=flow * fluid["rho_kg_m3"] / 60000,
            **branches,
            **fluid,
            xcav_pct=percent,
            xcav_fraction=percent / 100,
        )
