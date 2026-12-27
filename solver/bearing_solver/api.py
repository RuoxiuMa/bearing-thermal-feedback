"""Entrypoints for a coarse demonstration and the full engineering model."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as NS

from . import kernel as k
from .conditions import TI
from .engine import backend
from .initial import cold_start, warm_start
from .network import NODES
from .parameters import DESIGN, INPUT, policy


def inspect_switches():
    """Use an imposed nonuniform temperature vector solely to probe feedback wiring."""
    field = {name: TI + 5 + i for i, name in enumerate(NODES)}
    output = {}
    for model in DESIGN:
        p, info = k.build(model, field)
        output[model] = dict(
            switches=info["switches"],
            actual_C=field,
            effective_C=info["fluid"],
            fixed_guide_mu=p["fixedGuideMu"],
        )
    return output


def film_report(fields):
    items = []
    for side, f in zip(("inner", "outer"), fields):
        f.newton(f.solution, 1.0, f.wall, False, maxiter=1)
        r = f.result
        items.append(
            dict(
                side=side,
                minimum_gap_um=r["hmin_um"],
                peak_pressure_GPa=r["p_GPa"],
                minimum_layer_C=float(f.layerT.min()),
                peak_layer_C=r["layer_max_C"],
                mass_residual=r["mass_err"],
                load_residual=r["load_err"],
                max_layer_energy_residual_W=r["layer_energy_W"],
            )
        )
    return items


def films(model="M111", grid=(8, 4)):
    init = cold_start(model, grid)
    return dict(
        mode="initial_fields",
        case=INPUT,
        model=model,
        grid=grid,
        layers=4,
        fields=film_report(init.snap.fields),
    )


def short_pass(model):
    """Run a short physical integration without claiming a converged outer state."""
    backend()
    grid = (8, 4)
    init = cold_start(model, grid)
    p, info, ref = init.p, init.info, init.snap
    oil = info["oil"]
    ref.guide -= k.prepare(p, info, ref)["Tc"]
    snap = k.anchor(p, info, grid, oil, ref, goal=0.012)
    k.atlas(p, info, grid, oil, snap, "tangent", width=7.5)
    k.enrich(p, info, grid, oil, snap, init.prior)
    dt = policy(model).dt
    ms = max(270, 10 * math.ceil((120 + 12 * 60000 / init.rpm) / 10))
    info.update(ms=ms, turns=12, dt_us=dt, label=model, experiment="demo")
    with k.Engine() as eng:
        t = eng.run(p, info, dt, ms, info["correction_um"], interval_us=20)
    t.meta, t.name = info, model
    d = k.attach8(t, snap)
    snap.guide = d.r["架引导轴矩Nm"]
    heat = k.trial(d)
    info["子步监测"] = k.summarize(t, k.picks(t)[0])
    return NS(d=d, tr=t, snap=snap, heat=heat, x=init.x, y=k.pack(heat.main.t), p=p)


def demo(model="M111"):
    a = short_pass(model)
    h = a.heat.main.summary
    return dict(
        mode="one_pass_demo",
        case=INPUT,
        model=model,
        outer_convergence_tested=False,
        grid=a.snap.info["grid"],
        layers=4,
        dt_us=a.tr.dt_us,
        length_ms=a.tr.meta["ms"],
        records=len(a.tr.sums),
        turns=12,
        fields=film_report(a.snap.fields),
        shaft_load_error_N=a.d.r["轴向偏差N"],
        bearing_heat_W=h["热源合计W"],
        oil_heat_W=h["回油焓增W"],
        energy_residual_W=h["热平衡余差W"],
        two_support_residual_W=a.heat.balance["热平衡余差W"],
        cage_speed_rpm=a.d.r["架速rpm"],
    )


def run(folder, model="M111", warm=None):
    """Write only to a fresh output directory, preserving failed attempts."""
    from .replay import validate

    path = Path(folder)
    plan = policy(model)
    path.mkdir(parents=True, exist_ok=False)
    log = dict(case=INPUT, settings=asdict(plan), initial="warm" if warm else "cold")
    (path / "input.json").write_text(k.dump(log), encoding="utf8")
    try:
        backend()
        init = warm_start(warm, plan) if warm else cold_start(model, plan.grid)
        solved = k._solve(plan, path, init)
        result = dict(
            macro_converged=solved, replayed=False, holdouts=False, substeps=False, passed=False
        )
        if solved:
            result.update(validate(path, plan))
    except Exception as exc:
        (path / "failed.json").write_text(
            json.dumps(dict(passed=False, error=type(exc).__name__)), encoding="utf8"
        )
        raise
    (path / "portable.json").write_text(k.dump(result), encoding="utf8")
    return result
