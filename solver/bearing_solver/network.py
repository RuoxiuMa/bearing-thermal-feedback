"""两支承联立。每条热导边、每股定向焓流、各热源只装配一次。"""

import numpy as np

from .conditions import TI, M, enthalpy, invert

NODES = (
    "轴",
    "内圈",
    "内沟表层",
    "钢球",
    "外沟表层",
    "外圈",
    "外径12点",
    "外径6点",
    "轴承座",
    "保持架",
    "轴中油",
    "分缝孔油",
    "左引导孔油",
    "右引导孔油",
    "左引导油",
    "右引导油",
    "腔油",
)

COUNT = len(NODES)

PORTS = ("腔油", "左引导油", "右引导油", "旁路", "未捕获")


def paths(o, f):
    yield "入口", "轴中油", f.active
    for j, (p, n) in enumerate(zip(("分缝孔油", "左引导孔油", "右引导孔油"), PORTS)):
        yield "轴中油", p, f.branch[j]
        yield p, n, f.branch[j]
        if j:
            yield n, "腔油", f.branch[j] * o.back
    for n, v in zip(PORTS[:3], f.out):
        yield n, "出口", v


def audit(pair, bridge):
    # 与矩阵装配独立，按绝对温度逐条回代，回油再以积分焓单独混合。
    for k, s in enumerate(pair):
        t = s.t
        nodal = {n: np.zeros(3) for n in NODES}
        ext = {"机架": 0.0, "环境": 0.0}
        for label, x, q in s.q:
            nodal[x][0] += q
        for x, r, g, _, _ in s.edges:
            q = g * (t[x] - t[r])
            nodal[x][1] -= q
            if r in nodal:
                nodal[r][1] += q
            else:
                ext[r] += q
        for x, r, v in s.flow:
            q = enthalpy(t[x]) * v
            if x in nodal:
                nodal[x][2] -= q
            if r in nodal:
                nodal[r][2] += q
        cross = bridge * (t["轴"] - pair[1 - k].t["轴"])
        nodal["轴"][1] -= cross
        s.nodes = nodal
        total = sum(q for _, _, q in s.q)
        oil = sum(enthalpy(t[n]) * v for n, v in zip(PORTS, s.f.out))
        out = invert(oil / M)
        od = (t["外径12点"] + t["外径6点"]) / 2
        leak = sum(ext.values()) + cross
        residual = total - oil - leak
        node_err = max(abs(sum(q)) for q in nodal.values())
        me = s.me
        ports = s.o.boundary == "ports"
        ext_input = me["轴输入W"] - me["法向净功W"] - me["动能变化率W"]
        ext_input += me["供油加速总功W"] - me["出口动能W"] if ports else -me["流体所得背景功W"]
        mech = ext_input * s.o.power - leak - oil
        inherited = s.d.r["功率残差W"] * s.o.power
        s.summary = dict(
            原时程=s.d.tag,
            控制体=s.o.boundary,
            传热=s.o.thermal,
            外径均温C=od,
            相对供油温升K=od - TI,
            回油混温C=out,
            回油温升K=out - TI,
            原十二项W=me["十二项W"] * s.o.power,
            热源合计W=total,
            回油焓增W=oil,
            至机架W=ext["机架"],
            至环境W=ext["环境"],
            轴至对侧W=cross,
            热平衡余差W=residual,
            热平衡误差百分数=100 * abs(residual) / max(abs(total), 1.0),
            最大节点余差W=node_err,
            轴功独立复核余差W=mech,
            力学原始余差W=inherited,
            扣除力学原余差后W=mech - inherited,
            最大质量余差kg_s=max(max(map(abs, s.mass.values())), abs(M - sum(s.f.out))),
            轴配合压力MPa=s.meta["轴内圈压力MPa"],
            座配合压力MPa=s.meta["外圈座压力MPa"],
            **{n + "C": t[n] for n in NODES},
        )
        if (
            max(abs(residual), node_err) > 1.0e-5
            or abs(mech - inherited) > 1e-5
            or abs(mech) > 0.005 * max(abs(total), 1.0)
            or abs(M * enthalpy(out) - oil) > 1e-7
        ):
            raise ArithmeticError(s.summary)
    a, b = [s.summary for s in pair]
    if abs(a["轴至对侧W"] + b["轴至对侧W"]) > 1e-9:
        raise ArithmeticError("共轴导热不守恒")
    q = sum(r["热源合计W"] for r in (a, b))
    h = sum(r["回油焓增W"] for r in (a, b))
    env = sum(r["至环境W"] + r["至机架W"] for r in (a, b))
    return dict(
        双轴承热源W=q,
        两套入口kg_s=2 * M,
        混合出口C=invert(h / (2 * M)),
        双回油焓增W=h,
        外界散热W=env,
        热平衡余差W=q - h - env,
        双支承轴功余差W=a["轴功独立复核余差W"] + b["轴功独立复核余差W"],
    )
