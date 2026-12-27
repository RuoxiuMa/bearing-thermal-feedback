"""Replay the saved endpoint and evaluate five holdouts per raceway."""

import json
from types import SimpleNamespace as NS

import numpy as np

from .audit import read as read_trace
from .conditions import CASE
from .contact import direct, finish, knots, make_field
from .dense import BORDER, powers
from .iteration import dump, pack
from .kinematics import contact_states, local
from .lookup import KEYS, lookup, metrics, revised
from .monitor import summarize
from .oil import viscosity
from .parameters import STEP, require, scenarios, switches
from .paths import build, prepare
from .rheology import vector
from .window import picks


def finite(data, name):
    """NPZ 数组、嵌套 JSON 和重建结果在参与任何 max 或比较之前逐项检查。"""
    if isinstance(data, dict):
        for k, v in data.items():
            finite(v, f"{name}.{k}")
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            finite(v, f"{name}[{i}]")
    elif isinstance(data, (int, float, np.number, np.ndarray)):
        require(np.isfinite(data).all(), name + " 非有限值")


def same(value, expected, name, atol=1.0e-9, rtol=1.0e-10):
    """避免 np.testing.assert_allclose 默认接受同位 NaN 和标量广播。"""
    if isinstance(expected, dict):
        require(isinstance(value, dict) and value.keys() == expected.keys(), name + " 键名")
        for k, v in expected.items():
            same(value[k], v, f"{name}.{k}", atol, rtol)
    elif isinstance(expected, (list, tuple)):
        require(
            isinstance(value, (list, tuple, np.ndarray)) and len(value) == len(expected), name + " 长度"
        )
        for i, v in enumerate(expected):
            same(value[i], v, f"{name}[{i}]", atol, rtol)
    elif isinstance(expected, str) or expected is None:
        require(value == expected, name)
    elif isinstance(expected, (bool, np.bool_)):
        require(isinstance(value, (bool, np.bool_)) and value == expected, name)
    else:
        x, y = np.asarray(value), np.asarray(expected)
        require(
            x.shape == y.shape
            and np.isfinite(x).all()
            and np.isfinite(y).all()
            and np.allclose(x, y, atol=atol, rtol=rtol, equal_nan=False),
            name,
        )


COORDS = ["Q_N", "U_m_s", "vx_m_s", "vy_m_s", "wx_rad_s", "wy_rad_s", "spin_rad_s", "cos"]


def surface(table, step):
    finite(table, "响应表")
    finite(step, "坐标步长")
    require(table.shape == (17, 18) and step.shape == (8,) and min(step) > 0, "响应表尺寸或步长")
    require(
        np.all(table[:, 16] >= 0) and np.all((0 <= table[:, 17]) & (table[:, 17] <= 1)),
        "训练节点压差阻力或分热异常",
    )
    center = table[0, :8]
    same(table[1:, :8], center + np.vstack((np.diag(step), -np.diag(step))), "响应坐标")


def field_report(a, i, j):
    """只统计收敛解。黏度为正压网格的压温黏度，切应力和每层剪切功单列。"""
    d = a.result
    finite(d, "分层场")
    same(a.t0, i["fluid"]["inlet"][j], "接触入口")
    same(a.wall + a.t0, np.mean(i["fluid"]["walls"][j]), "两壁均温")
    require(
        d["layers"] == i["layers"]
        and d["velocity_err"] < 2.0e-12
        and d["layer_mass_err"] < 1.0e-8
        and d["layer_energy_W"] < 1.0e-9
        and abs(d["energy_err_W"]) < 1.0e-5
        and abs(d["layer_work_W"]) < 1.0e-5
        and abs(d["work_err_W"]) < 1.0e-5,
        "分层质量、功率或能量超差",
    )
    p = a.z[3] * a.P
    T = a.layerT[:, p > 0]
    eta = viscosity(p[p > 0], T, a.coef[-1])
    heat = a.parts.sh.q.sum(axis=1) * a.wetarea
    same(heat.sum(), d["shear_W"], "分层剪切功", atol=1.0e-5)
    out = dict(
        入口C=a.t0,
        球与沟壁C=i["fluid"]["walls"][j],
        壁均温C=a.wall + a.t0,
        最高层温升K=d["layer_max_C"] - a.t0,
        最高层温K=d["layer_max_C"] + 273.15,
        正压区各层最高温度C=T.max(axis=1),
        各层黏度最小Pa_s=eta.min(axis=1),
        各层黏度最大Pa_s=eta.max(axis=1),
        各层剪切功W=heat,
        最大剪应力Pa=a.parts.sh.tau.max(),
        最高层温超过450K=bool(d["layer_max_C"] + 273.15 > 450.0),
    )
    finite(out, "局部润滑")
    return out


def _fields(path, i, p, archived):
    with np.load(path, allow_pickle=False) as db:
        arrays = {key: db[key] for key in db.files}
    finite(arrays, "油膜场")
    table, step, v = arrays["table"], arrays["step"], arrays["v"]
    state = arrays["state"]
    require(
        table.shape == (2, 17, 18) and state.shape == (2, 8) and step.shape == (2, 8), "双沟局部场尺寸"
    )
    same(state, contact_states(v, p, i), "锚点坐标", atol=3.0e-8)
    fields = []
    for j, s in enumerate(state):
        surface(table[j], step[j])
        same(step[j], 7.5 * STEP, "响应面宽度")
        a = make_field(j, s, p, i, i["grid"], i["oil"])
        a.model, a.state = p, s
        finish(a, arrays["x" + str(j)])
        field_report(a, i, j)
        same(a.result, archived[j], "锚点重建", atol=1.0e-7)
        # 重新线性化，拒绝只更换表头或沿用其他配置斜率的表。
        rebuilt = knots(j, a, p, i, i["grid"], i["oil"], step[j], "tangent")
        rebuilt[:, 8:] *= np.asarray(i["resolution"][j][:10])
        same(table[j], rebuilt, "切向表重建", atol=1.0e-14, rtol=1.0e-8)
        patch, note = i["patch"][j], i["adaptation"][j]
        require(bool(patch) == note["active"], "响应面加密状态")
        if patch:
            require(len(patch) == 10 and patch == note["patch"], "二维修正不同步")
            same(step[j], note["step"], "加密步长")
            same(powers(*BORDER.T) @ np.array(patch[2:]), note["residual"], "二维拟合残差", atol=1.0e-12)
            temp = np.r_[a.t0, i["fluid"]["walls"][j]]
            require(
                np.max(abs(temp - note["T"])) <= 0.5 and np.max(abs(s - note["c"]) / step[j]) <= 0.1,
                "加密表温度或中心失效",
            )
        fields.append(a)
    p.update(atlas=table.tolist(), scales=step.tolist(), patch=i["patch"])
    return fields, v


def attach(a, t):
    from .kernel import attach8, trial

    a.tr = t
    a.d = attach8(t, a.snap)
    a.heat = trial(a.d)
    m, b = a.heat.main, a.summary
    a.y = pack(m.t)
    # 核对全部分窗、两带联合平均、逐项热源、支路、节点和双支承能量。
    for key, value in dict(
        r=a.d.r,
        blocks=a.d.parts,
        h=a.d.h,
        mechanical=m.me,
        thermal=m.summary,
        thermal_meta=m.meta,
        sources=m.q,
        edges=m.edges,
        flows=m.flow,
        nodes=m.nodes,
        double=a.heat.balance,
    ).items():
        same(value, b[key], "时程回放." + key, atol=1.0e-7)
    for key in ("transient", "lands", "lag8"):
        same(a.d.meta[key], b["info"][key], "回代." + key)


def score(label, j, pred, direct_values):
    finite(pred, "留出点响应")
    finite(direct_values, "留出点直接解")
    for values in (pred, direct_values):
        require(
            values.shape == (5, 10)
            and np.all(values[:, 5] >= 0)
            and np.all((0 <= values[:, 6]) & (values[:, 6] <= 1)),
            "留出样本数、压差阻力或油份额",
        )
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = metrics("实际时程", j, label, pred, direct_values)
    finite(result, "直接解误差")
    return result


def _scan(a, j, table, step, patch):
    """逐块扫描每一留档时刻和每个球，保持极值优先次序与并列规则。"""
    t, count = a.tr, a.p["balls"]
    start = int(picks(t)[0])
    n = (len(t.state) - start) * count
    all_out = outside = proj_out = 0
    peak = spin = spin_abs = 0.0
    counts = np.zeros(8, dtype=int)
    best, points = {}, {}
    for k in range(0, len(t.state), 2048):
        x = local(t, j, a.p, a.info, rows=slice(k, k + 2048))
        finite(x, "轨迹接触坐标")
        d = (x - table[0, :8]) / step
        all_out += int(np.count_nonzero(np.any(abs(d) > 1, axis=1)))
        skip = max(0, (start - k) * count)
        z, d = x[skip:], d[skip:]
        if not len(z):
            continue
        offset = max(0, (k - start) * count)
        spin += z[:, 6].sum()
        spin_abs += abs(z[:, 6]).sum()
        counts += np.sum(abs(d) > 1, axis=0)
        outside += int(np.count_nonzero(np.any(abs(d) > 1, axis=1)))
        if patch:
            proj = abs(d @ np.array(patch[:2]).T)
            proj_out += int(np.count_nonzero(np.any(proj > 1, axis=1)))
            peak = max(peak, proj.max())
        for rank, values in enumerate((abs(d).sum(1), -z[:, 2], z[:, 2], -z[:, 3], z[:, 3])):
            idx = int(np.argmax(values))
            if rank not in best or values[idx] > best[rank][0]:
                best[rank] = values[idx], offset + idx, z[idx].copy()
        for idx in (n // 2, 0, n - 1):
            if offset <= idx < offset + len(z):
                points[idx] = z[idx - offset].copy()
    same(x[-count:], t.details[:, j, :8], "末步单球坐标", atol=3.0e-8, rtol=1.0e-9)
    end = np.stack([revised(table, step, u, patch)[:7] for u in x[-count:]])
    same(end, t.details[:, j, 8:], "末步查表", atol=2.0e-8, rtol=1.0e-8)
    candidates = {idx: u for _, idx, u in best.values()}
    candidates.update({idx: points[idx] for idx in (n // 2, 0, n - 1)})
    chosen = list(candidates.items())[:5]
    states = np.stack([u for _, u in chosen])
    require(len(np.unique(states, axis=0)) == 5, "不足五个不同轨迹状态")
    nodes = table[:, :8]
    if patch:
        nodes = np.vstack([nodes, a.info["adaptation"][j]["nodes"]])
    distance = np.min(np.linalg.norm((states[:, None, :] - nodes) / step, axis=2))
    require(distance >= 1.0e-9, "抽验点与训练点重合")
    report = dict(
        末段状态数=n,
        末段各坐标越界次数=dict(zip(COORDS, counts)),
        末段单坐标越界次数=outside,
        末段单坐标越界百分数=100 * outside / n,
        末段最大距离=best[0][0],
        全程单坐标越界百分数=100 * all_out / (count * len(t.state)),
        抽验最近距离=distance,
        投影超出率百分数=100 * proj_out / n,
        最大跨度比=peak,
        记录间隔us=t.period * 1.0e6,
        自旋均值口径="正式留档状态，含起止端点",
        自旋均值rad_s=spin / n,
        自旋绝对均值rad_s=spin_abs / n,
    )
    return [(start + idx // count, idx % count, u) for idx, u in chosen], report


def sample(label, a):
    data = []
    for j, ref in enumerate(a.snap.fields):
        table, step = np.asarray(a.p["atlas"][j]), np.asarray(a.p["scales"][j])
        patch = a.info["patch"][j]
        selected, domain = _scan(a, j, table, step, patch)
        detail = []
        # 使用独立字典，使直接解的路径记录不改写主算元数据。
        info = dict(a.info, continuation=[])
        for idx, ball, u in selected:
            b = direct(j, u, a.p, info, info["grid"], info["oil"], ref)
            note = field_report(b, info, j)
            q = np.r_[u, vector(b)[:10] * np.array(info["resolution"][j][:10])]
            true = lookup(np.tile(q, (17, 1)), np.ones(8), u)
            pred = revised(table, step, u, patch)
            detail.append(
                dict(
                    轨迹行=idx,
                    球序号从零起=ball,
                    时刻ms=idx * a.tr.period * 1.0e3,
                    state=u,
                    true=true,
                    estimated=pred,
                    field=b.result,
                    局部=note,
                )
            )
        result = score(
            label, j, np.array([d["estimated"] for d in detail]), np.array([d["true"] for d in detail])
        )
        result.update(domain, 最大原始功差百分数=max(d["field"]["raw_gap_pct"] for d in detail))
        data.append(
            dict(
                summary=result,
                detail=detail,
                输入=a.inputs,
                坐标=COORDS,
                响应=KEYS,
                离散修正=info["resolution"][j],
            )
        )
    return data


def restore(folder, model, grid, layers):
    """Rebuild inputs and response tables, then replay the entire final window."""
    meta = json.loads((folder / "main.json").read_bytes())
    finite(meta, "main")
    if not meta["passed"]:
        raise ValueError("A converged archive is required")
    return _rebuild(folder, meta, model, grid, layers)


def _rebuild(folder, meta, model, grid, layers):
    """Reconstruct stored quantities. Only restore() admits an endpoint."""
    tr = read_trace(folder / "main_trajectory.npz")
    finite(vars(tr), "trajectory")
    i = meta["info"]
    require(tr.meta == i and i["model"] == model and i["case"] == CASE, "Case or trajectory mismatch")
    require(
        i["oil"] == scenarios()["nominal"]
        and tuple(i["grid"]) == grid
        and i["layers"] == layers
        and i["switches"] == switches(model),
        "Model mismatch",
    )
    require(
        i["dt_us"] == tr.dt_us
        and abs(tr.period - 2.0e-5) < 1.0e-12
        and abs(tr.period * len(tr.sums) * 1.0e3 - i["ms"]) < 1.0e-8
        and tr.correction_um == i["correction_um"],
        "Invalid trajectory",
    )
    require(np.shape(i["resolution"]) == (2, 12), "Invalid correction table")
    p, rebuilt = build(model, i["feedback"], i.get("loads"))
    cav = i["cavity"]
    prepare(p, rebuilt, NS(v=np.asarray(cav["seed"]), info={"lag8": cav["lag"]}))
    for key in ("assumptions", "expansion", "geometry_C", "seed", "mechanics", "fluid", "cavity"):
        same(rebuilt[key], i[key], key, atol=1.0e-14)
    tr.name = model
    fields, v = _fields(folder / "main_field.npz", i, p, meta["local"])
    for f in fields:
        f.newton(f.solution, 1.0, f.wall, False, maxiter=1)
    snap = NS(fields=fields, v=v, info=i, guide=meta["guide"])
    audit = NS(snap=snap, p=p, info=i, x=pack(i["feedback"]), summary=meta, inputs=i["fluid"])
    attach(audit, tr)
    return audit


def validate(folder, plan):
    a = restore(folder, plan.model, plan.grid, plan.layers)
    history = json.loads((folder / "history.json").read_bytes())
    require(
        history == a.summary["iterations"]
        and history[-1]["回代"]
        and history[-1]["连续通过"] == 4
        and all(r["通过"] for r in history[-4:]),
        "Outer iteration did not converge",
    )
    stats = summarize(a.tr, picks(a.tr)[0])
    same(stats, a.info["子步监测"], "RK4 checks")
    substeps = all(v["统计"]["单坐标越界次数"] == 0 for v in stats.values())
    data = sample(plan.model, a)
    with (folder / "main_sample.json").open("x", encoding="utf8") as out:
        out.write(dump(data))
    sampled = all(r["summary"]["通过"] and r["summary"]["末段单坐标越界次数"] == 0 for r in data)
    return dict(replayed=True, holdouts=sampled, substeps=substeps, passed=sampled and substeps)
