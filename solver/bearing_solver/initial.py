"""Cold Hertz start and optional import of a user's compatible warm state."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from .conditions import TI
from .contact import make_field
from .dense import observe
from .finish import finish
from .iteration import pack
from .kinematics import contact_states
from .model import initial
from .network import NODES
from .parameters import scenarios
from .paths import build
from .search import step


def _start(field):
    """Hertz pressure, nonnegative initial gap and zero layer superheat."""
    w = field.pstart.copy()
    elastic = field.K @ w
    h = 0.75 * (field.U / 60) ** 0.67 * (field.N / 2300) ** (-0.067)
    offset = h - elastic[field.center]
    offset += max(0.0, 0.18 - np.min(field.geom.ravel() + offset + elastic))
    return np.r_[w, offset, np.zeros(field.n * field.m)]


def cold_field(j, state, p, info):
    """First recover the isothermal film. Then activate all energy terms."""
    b = make_field(j, state, p, info, info["grid"], info["oil"])
    b.model = p
    b.state = state.copy()
    x, _ = b.newton(_start(b), 0.0, 0.0, False, maxiter=32)
    lo, delta = 0.0, 1.0
    while lo < 1.0:
        hi = min(1.0, lo + delta)
        try:
            if hi == 1.0:
                y, _ = step(b, x, j, lo, hi, delta)
            else:
                y, _ = b.newton(x, hi, b.wall, False, maxiter=22)
        except ArithmeticError:
            if delta <= 1 / 128:
                raise
            delta *= 0.5
            continue
        x, lo = y, hi
        delta = min(2 * delta, 1 - lo)
    return finish(b, x)


def cold_start(model, grid, layers=4):
    """All 17 nodes start at inlet temperature. No empirical mesh correction."""
    feedback = dict.fromkeys(NODES, TI)
    p, info = build(model, feedback)
    state = initial(p, info)["state"]
    v = np.r_[np.array(state[:2]) * 1.0e6, state[5:9], 0.0]
    states = contact_states(v, p, info)
    info.update(
        grid=grid,
        oil=scenarios()["nominal"],
        layers=layers,
        resolution=np.ones((2, 12)).tolist(),
        prior="cold",
    )
    fields = [cold_field(j, s, p, info) for j, s in enumerate(states)]
    snap = NS(v=v, fields=fields, info=info, guide=0.0)
    return NS(
        snap=snap,
        p=p,
        x=pack(feedback),
        info=info,
        prior=[dict(radius=0.0, energy=0.0) for _ in range(2)],
        rpm=info["seed"]["w"] * 30.0 / np.pi,
    )


def warm_start(folder, plan):
    """Load local M111 arrays and independently re-evaluate both stationary films."""
    from .replay import restore

    status = json.loads((Path(folder) / "portable.json").read_bytes())
    gates = ("macro_converged", "replayed", "holdouts", "substeps", "passed")
    if (Path(folder) / "failed.json").exists() or not all(status.get(key) is True for key in gates):
        raise ValueError("Warm input did not pass endpoint audits")
    restored = restore(Path(folder), "M111", plan.grid, plan.layers)
    i, p = restored.info, restored.p
    prior = [observe(restored.tr, p, i, j) for j in range(2)]
    for j, q in enumerate(prior):
        q["enabled"] = bool(i["patch"][j])
    i["prior"] = "user-supplied-M111"
    return NS(snap=restored.snap, p=p, x=restored.x, info=i, prior=prior, rpm=restored.d.r["架速rpm"])
