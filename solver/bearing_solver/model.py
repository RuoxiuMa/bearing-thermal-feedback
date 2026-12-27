"""建立单一轴向载荷、内圈旋转的时间积分输入。"""

import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from .cases import conditions
from .config import load_config
from .hertz import hertz, quadrature, table, thrust_seed
from .support import prepare

BASE = Path(__file__).resolve().parent


def defaults():
    return json.loads((BASE / "assumptions.json").read_text(encoding="utf8"))


def make(case="F1", overrides=None, cfg=None):
    cfg = cfg or load_config()
    a = defaults()
    if overrides:
        if set(overrides) - set(a):
            raise KeyError("不认识的情景参数")
        a.update(overrides)
    row = {r["case"]: r for r in conditions(cfg)}[case]
    if row["radial_N"] != 0:
        raise ValueError("本阶段仅验证纯推力")
    if not all(np.isfinite(v) for v in a.values()) or not (
        0 < a["traction_limit"] < 1
        and a["traction_scale_m_s"] > 0
        and 0 < a["band_fraction"] <= 1
        and 0 <= a["swirl_of_cage"] <= 1
        and 0 <= a["shaft_id_fraction"] < 1
        and 0 <= a["nu"] < 0.5
        and 0 <= a["cage_nu"] < 0.5
        and 0 <= a["pocket_film_fraction"] <= 1
        and min(a[k] for k in a if k not in ("housing_diametral_fit_um",)) >= 0
    ):
        raise ValueError("支承或摩擦参数越界")
    p, support = prepare(cfg, row, a)
    R, gap = p["R"], p["gap"]
    inv = (1 - a["nu"] ** 2) / (a["E_GPa"] * 1e9)
    E = 1 / (2 * inv)
    Es = 1 / (inv + (1 - a["cage_nu"] ** 2) / (a["cage_E_GPa"] * 1e9))
    rho = row["rho_kg_m3"] * row["xcav_fraction"] + 1.2 * (1 - row["xcav_fraction"])
    eta = row["mu_Pa_s"]
    mu = eta * row["xcav_fraction"] + 1.9e-5 * (1 - row["xcav_fraction"])
    p.update(
        hertz=[table(R, C, D, sign, E) for C, D, sign in zip(p["C"], p["D"], [1, -1])],
        kp=hertz(1 / R, 1 / R - 1 / (R + gap), Es)[0],
        cp=a["pocket_damping_Ns_m"],
        reducedPocket=Es,
        reducedGuide=Es,
        pressureVisc=a["pressure_viscosity_Pa_inv"],
        rough=a["sigma_um"] * 1e-6,
        sig=a["sigma_um"] * 1e-6,
        fr=a["guide_friction"],
        starve=a["pocket_film_fraction"],
        fmu=a["pocket_friction"],
        eta=eta,
        feed=[row[k] / 60000 for k in ("land1_L_min", "land2_L_min")],
        alpha=a["hysteresis"],
        mu=a["traction_limit"],
        vc=a["traction_scale_m_s"],
        damp=a["normal_damping_factor"],
        sectors=a["sectors"],
        dragArea=0.5 * rho * pi * R**2,
        rePerSpeed=2 * R * rho / mu,
        swirl=a["swirl_of_cage"],
        spinDrag=0.5 * 3.87 * sqrt(rho * mu) * R**4,
        quad=quadrature(a["quad_r"], a["quad_theta"]).ravel().tolist(),
    )
    seed = thrust_seed(p, row["axial_N"])
    p["hertz"] = [t.ravel().tolist() for t in p["hertz"]]
    info = dict(
        case=row,
        assumptions=a,
        support=support,
        seed=seed,
        mechanics={k: v for k, v in p.items() if k not in ("quad", "hertz")},
    )
    return p, info


def initial(p, info, correction_um=0):
    seed, a = info["seed"], info["assumptions"]
    Z = p["balls"]
    r, w = seed["r"], seed["w"]
    slope = (seed["ai"] + seed["ao"]) / 2
    spin = r * w / (p["R"] * cos((seed["ai"] - seed["ao"]) / 2))
    z0 = seed["ball_z"]
    d = correction_um * 1e-6
    state = []
    for i in range(Z):
        phi = 2 * pi * i / Z
        c, s = cos(phi), sin(phi)
        # 内部坐标顺序 z,x,y，轴向原点为钢球平面。
        state.extend(
            [
                d / 2,
                r * c,
                r * s,
                0,
                -w * r * s,
                w * r * c,
                -spin * cos(slope),
                spin * sin(slope) * c,
                spin * sin(slope) * s,
            ]
        )
    state.extend(
        [
            a["initial_phase_fraction"] * p["gap"] / r,
            w,
            0,
            0,
            a["initial_offset_um"] * 1e-6,
            0,
            0,
            0,
            a["initial_tilt_urad"] * 1e-6,
            0,
            0,
            0,
        ]
    )
    return dict(state=state, origin=[seed["axial"] - z0 + d, -z0])
