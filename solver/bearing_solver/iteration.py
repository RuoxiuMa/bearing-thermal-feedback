"""统一外迭代。保存松弛前缺陷和最终独立回代所用的整套输入。"""

import json
from types import SimpleNamespace as NS

import numpy as np

from .audit import LOSS, evaluate, windows
from .network import NODES


def scalar(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def dump(data):
    return json.dumps(data, default=scalar, ensure_ascii=False, allow_nan=False)


def pack(t):
    return np.array([t[n] for n in NODES])


def unpack(x):
    return {n: float(v) for n, v in zip(NODES, x)}


def source_of(t, snap):
    r, blocks = evaluate(t)
    e = windows(t)
    s = t.sums[e[0] :].mean(0)
    return NS(
        r=r,
        parts=blocks,
        meta=t.meta,
        h=[a.result["h0_um"] * 1e-6 for a in snap.fields],
        tag=t.name,
        omega=s[24],
        torque=-s[15] - s[16],
        guide_visc=s[47],
        guide_wedge=s[46],
    )


def status(a, last):
    d = a.d
    r = d.r
    s = last if last is not None else r
    major = [k + "W" for k in LOSS if max(r[k + "W"] / r["总损失W"], s[k + "W"] / s["总损失W"]) > 0.03]
    rel = lambda k: abs(r[k] - s[k]) / max(abs(r[k]), 1.0e-12)
    dv = max(abs(a.y - a.x))
    dq = rel("总损失W")
    dm = max(map(rel, major))
    dn = rel("架速rpm")
    da = max(abs(r[k + "角deg"] - s[k + "角deg"]) for k in "内外")
    ds = abs(a.heat.main.summary["轴功独立复核余差W"]) / r["总损失W"]
    ok = (
        last is not None
        and dv < 0.1
        and dq < 0.005
        and dm < 0.01
        and dn < 0.005
        and da < 0.01
        and ds < 0.005
        and r["平均平衡通过"]
        and r["统计通过"]
    )
    return dict(
        温度残差K=dv,
        总热变化百分数=100 * dq,
        主项最大变化百分数=100 * dm,
        架速变化百分数=100 * dn,
        接触角最大变化deg=da,
        轴热相对余差百分数=100 * ds,
        通过=bool(ok),
    )


def store(path, a, history, converged, stem="main"):
    s = a.snap
    d = a.d
    heat = a.heat
    art = dict(
        info=d.meta,
        r=d.r,
        blocks=d.parts,
        thermal=heat.main.summary,
        thermal_meta=heat.main.meta,
        double=heat.balance,
        mechanical=heat.main.me,
        sources=heat.main.q,
        edges=heat.main.edges,
        flows=heat.main.flow,
        nodes=heat.main.nodes,
        local=[b.result for b in s.fields],
        h=d.h,
        guide=s.guide,
        iterations=history,
        passed=converged,
    )
    (path / (stem + ".json")).write_text(dump(art), encoding="utf8")
    np.savez_compressed(
        path / (stem + "_field.npz"),
        x0=s.fields[0].solution,
        x1=s.fields[1].solution,
        v=s.v,
        table=a.p["atlas"],
        step=a.p["scales"],
        state=[b.state for b in s.fields],
    )
    tr = {k: v for k, v in vars(a.tr).items() if k not in ("meta", "name")}
    np.savez_compressed(path / (stem + "_trajectory.npz"), meta=dump(d.meta), **tr)


def update(x, dx, X, F):
    # Anderson 加速，限制远距离外推，不对返回的温度或残差限幅。
    damp = 0.7
    step = dx * damp
    if X:
        dX = np.diff(np.array(X[-3:] + [x]), axis=0).T
        dF = np.diff(np.array(F[-3:] + [dx]), axis=0).T
        c = np.linalg.lstsq(dF, dx, rcond=0.01)[0]
        proposed = step - (dX + damp * dF) @ c
        if max(abs(proposed)) < 1.6 * max(abs(dx)):
            step = proposed
    X.append(x)
    F.append(dx)
    return x + step
