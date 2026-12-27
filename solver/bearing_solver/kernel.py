import copy
import sys
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np

from .audit import LOSS
from .contact import anchor, atlas
from .dense import enrich, observe
from .engine import Engine
from .guide import split
from .iteration import dump, pack, source_of, status, store, unpack, update
from .monitor import summarize
from .parameters import bound, policy, require, scenarios
from .paths import build, prepare
from .stability import inspect
from .thermal import trial
from .window import extend, picks


def attach8(t, snap):
    d = extend(source_of(t, snap), t)
    d.h = [x * f[10] for x, f in zip(d.h, d.meta["resolution"])]
    interval = t.sums[picks(t)[0] :]
    d.tc, d.pc = interval[:, 86:88].mean(0)
    split(d, interval)
    d.v8 = snap.v.tolist()
    return d


def balance(
    engine,
    prior,
    model,
    x,
    grid,
    oil,
    ref,
    dt,
    *,
    label,
    mode="tangent",
    goal=0.012,
    turns=48,
    width=2.5,
    loads=None,
    fac=None,
    ms=220,
    renew=1.0,
    law="turbulent",
):
    p, info = build(model, unpack(x), loads)
    plan = policy(label)
    require(
        model == plan.model and dt == plan.dt and tuple(grid) == plan.grid and info["case"] == bound(),
        "接触和积分参数与协议不符",
    )
    info.update(
        variant="nominal",
        label=label,
        protocol=plan.protocol,
        experiment="portable",
        extended=plan.extended,
        prior=ref.info.get("prior", "cold"),
        boundary="ports",
        extra_ms=plan.extra,
    )
    a = prepare(p, info, ref, renew, law)
    old = copy.copy(ref)
    old.guide = ref.guide - a["Tc"]
    require(
        ref.info["layers"] == plan.layers and tuple(ref.info["grid"]) == plan.grid, "初场离散与计划不符"
    )
    info["layers"] = plan.layers
    info["resolution"] = fac.tolist()
    snap = anchor(p, info, grid, oil, old, goal=goal)
    atlas(p, info, grid, oil, snap, mode, width)
    enrich(p, info, grid, oil, snap, prior)
    info.update(turns=turns, dt_us=dt, ms=ms, feedback=unpack(x), history=[])
    for correction in range(4):
        c = info["correction_um"]
        t = engine.run(p, info, dt, ms, c, interval_us=plan.interval)
        t.meta = info
        t.name = model
        d = attach8(t, snap)
        err = d.r["轴向偏差N"]
        info["history"].append([c, d.r["轴向力N"], err])
        if abs(err) < 0.0004 * info["case"]["axial_N"]:
            break
        if correction:
            a, y, _ = info["history"][-2]
            slope = (d.r["轴向力N"] - y) / (c - a)
        else:
            slope = 1.5 * info["case"]["axial_N"] / info["seed"]["axial_approach"] / 1.0e6
        if slope <= 0:
            raise ArithmeticError("负轴向刚度")
        info["correction_um"] -= np.clip(err / slope, -2.0, 2.0)
    if abs(err) >= 0.0004 * info["case"]["axial_N"]:
        raise ArithmeticError(("恒载反力", err))
    info["子步监测"] = summarize(t, picks(t)[0])
    for j in range(2):
        prior[j].update(observe(t, p, info, j))
    snap.guide = d.r["架引导轴矩Nm"]
    heat = trial(d)
    return NS(d=d, tr=t, snap=snap, heat=heat, x=x, y=pack(heat.main.t), p=p)


def _solve(plan, dest, init):
    ref = init.snap
    x = init.x.copy()
    fac = np.array(init.info["resolution"])
    oil = scenarios()["nominal"]
    model = plan.model
    dt = plan.dt
    prior = init.prior
    rpm = init.rpm
    turns = plan.turns
    extra = plan.extra
    duration = lambda: 10 * int(np.ceil((400 + extra + turns * 60000 / rpm) / 10))
    ms = duration()
    del init
    limit = plan.limit
    X = []
    F = []
    hist = []
    last = None
    streak = 0
    lastheat = None
    t0 = perf_counter()
    with Engine() as engine:
        for i in range(limit):
            # 第八次后若仍无连续达标，或第十二轮后始终未完成，增加一次统计时长
            if (i == 8 and streak == 0) or (i == 12 and not any(v["切窗"] for v in hist)):
                turns *= 2
                ms = duration()
                X.clear()
                F.clear()
                last = None
                lastheat = None
                streak = 0
                changed = True
            else:
                changed = False
            a = balance(
                engine,
                prior,
                model,
                x,
                plan.grid,
                oil,
                ref,
                dt,
                label=plan.model,
                fac=fac,
                ms=ms,
                turns=turns,
                width=7.5,
            )
            r = a.d.r
            h = a.heat.main.summary
            q = h["热源合计W"]
            check = status(a, last)
            delta = abs((q - lastheat) / q) if lastheat is not None else 1.0
            me = a.heat.main.me
            err = me["回代前余差百分数"]
            gap = abs(me["当前旋流rad_s"] - me["预测旋流rad_s"])
            tau = abs(me["架反矩复核Nm"] - me["架反矩Nm"])
            check.update(
                流体角动量偏差百分数=err,
                旋流差rad_s=gap,
                架力矩差Nm=tau,
                内壁轴功W=me["内圈流体轴功W"],
                旋流rad_s=me["当前旋流rad_s"],
                已回代角动量余差Nm=me["角动量余差Nm"],
                球相对功修正W=me["球相对功修正W"],
            )
            check["通过"] = bool(
                check["通过"]
                and delta < 0.005
                and err < 0.05
                and gap < 0.1
                and tau < 0.002
                and abs(me["球相对功修正W"]) < 0.25
                and me["含油率差"] < 1.0e-5
                and abs(me["角动量余差Nm"]) < 1.0e-8
                and lastheat
                and abs(me["内圈流体轴功W"] / hist[-1]["内壁轴功W"] - 1) < 0.005
            )
            stability = inspect(a.tr, h, me, a.heat.main.flow)
            check.update(stability)
            check["通过"] = bool(check["通过"] and check["引导平稳"])
            audit = streak >= 3
            streak = streak + 1 if check["通过"] else 0
            row = dict(
                架速rpm=r["架速rpm"],
                统计转数=turns,
                切窗=changed,
                投影记录=[
                    dict(投影超出率=v["sat"], 最大跨度比=v["peak"], 单坐标越界率=v["box"]) for v in prior
                ],
                时程ms=ms,
                加密=a.d.meta["adaptation"],
                瞬态=a.d.meta["transient"],
                引导壁温=[a.d.meta["feedback"][w] for w in ("内圈", "保持架")],
                轮次=i + 1,
                回代=audit,
                连续通过=streak,
                耗时s=perf_counter() - t0,
                **check,
                扩展总热变化百分数=delta * 100,
                动力学通过=r["平均平衡通过"],
                统计通过=r["统计通过"],
                十二项W=r["总损失W"],
                热源合计W=q,
                合力余差百分数=r["归一化合力残差百分数"],
                最大倾覆Nm=r["窗口最大倾覆Nm"],
                轴功残差W=r["功率残差W"],
                热余差W=h["热平衡余差W"],
                外径C=h["外径均温C"],
                回油C=h["回油混温C"],
                输入温度=unpack(x),
                计算温度=unpack(a.y),
                分项={k: r[k + "W"] for k in LOSS},
            )
            row["子步监测"] = a.d.meta["子步监测"]
            hist.append(row)
            (dest / "history.json").write_text(dump(hist), encoding="utf8")
            print(
                dest.name,
                i + 1,
                *(
                    round(v, 5)
                    for v in (h["外径均温C"], q, check["温度残差K"], check["主项最大变化百分数"])
                ),
                round(err, 6),
                round(tau, 6),
                row["动力学通过"],
                row["统计通过"],
                streak,
                round(row["引导半窗偏差K"], 4),
                round(row["耗时s"], 1),
                file=sys.stderr,
                flush=True,
            )
            if streak >= 4 or i + 1 == limit:
                store(dest, a, hist, streak >= 4)
                return streak >= 4
            lastheat = q
            last = r
            ref = a.snap
            if streak >= 3:
                x = a.y
            elif check["温度残差K"] < 0.5:
                x = x + 0.68 * (a.y - x)

            else:
                x = update(x, a.y - x, X, F)
            del a
