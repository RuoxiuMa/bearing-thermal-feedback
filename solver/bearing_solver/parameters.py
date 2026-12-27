"""One operating condition per process. Set the input path before importing."""

import json
import os
import sys
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from .oil import ALPHA_394, LIMIT, TAU0

STEP = np.array([110.0, 0.9, 0.20, 0.30, 80.0, 36.0, 240.0, 0.003])
DESIGN = dict(M101="1001", M111="1111", Vc_only="1101", Vf_only="1011")


def load_case(path):
    raw = json.loads(Path(path).read_text("utf-8-sig"))
    expected = {"id", "dn_mm_rpm", "mass_kg_s", "axial_N", "inlet_C"}
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError(f"Expected {sorted(expected)}")
    if not isinstance(raw["id"], str) or not raw["id"].strip():
        raise ValueError("A non-empty case identifier is required")
    for k in expected - {"id"}:
        v = raw[k]
        if type(v) not in (int, float) or not isfinite(v) or v <= (-273.15 if k == "inlet_C" else 0):
            raise ValueError(k)
        raw[k] = float(v)
    return raw


INPUT = load_case(os.environ.get("BEARING_INPUT", Path(__file__).with_name("example.json")))


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def bound():
    from .conditions import CASE

    return CASE


def scenarios():
    return {"nominal": dict(alpha=ALPHA_394, tau0=TAU0, limit=LIMIT)}


def switches(label):
    if label not in DESIGN:
        raise ValueError("Unknown model")
    return dict(zip(("G", "Vc", "Vf", "H"), (c == "1" for c in DESIGN[label])))


@dataclass(frozen=True)
class Plan:
    model: str
    dt: int
    grid: tuple = (28, 14)
    layers: int = 4
    turns: int = 96
    interval: int = 20
    extra: int = 110
    limit: int = 24
    protocol: str = "portable"
    extended: bool = False


def policy(model):
    switches(model)
    return Plan(model, dt=1 if INPUT["dn_mm_rpm"] >= 2_200_000 else 2)


def log_event(row):
    print("low-temperature search", json.dumps(row, allow_nan=False), file=sys.stderr, flush=True)
