"""用时程端点和独立力矩积分复算动量、动能及受载状态。"""

import json
from types import SimpleNamespace

import numpy as np

LOSS = [
    "内滞后",
    "外滞后",
    "内差动",
    "外差动",
    "内自旋",
    "外自旋",
    "兜孔",
    "引导",
    "拖曳",
    "搅油",
    "内压差流",
    "外压差流",
]


def read(file):
    with np.load(file, allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["period"] = float(d["period"])
    d["name"] = file.stem
    return SimpleNamespace(**d)


def windows(t, turns=12):
    phi = t.state[:, -12]
    if turns < 3 or turns % 3 or not np.all(np.diff(phi) > 0) or phi[-1] - phi[0] < 2 * np.pi * turns:
        raise ValueError("可用正向整转数不足")
    # 各整转分界取最近记录点。守恒审计严格采用同一对原始端点。
    return np.rint(
        np.interp(phi[-1] - 2 * np.pi * np.arange(turns, -1, -1), phi, np.arange(len(phi)))
    ).astype(int)


def momenta(state, p):
    Z = p["balls"]
    balls = state[: 9 * Z].reshape(Z, 9)
    c = state[-12:]
    axis = np.array([np.sqrt(1 - c[8] ** 2 - c[9] ** 2), c[8], c[9]])
    ht = np.r_[-axis[1:] @ c[10:] / axis[0], c[10:]]
    pos = np.vstack([balls[:, :3], c[[2, 4, 5]]])
    vel = np.vstack([balls[:, 3:6], c[[3, 6, 7]]])
    spin = np.vstack([balls[:, 6:9], c[1] * axis + ht / p["jt"]])
    linear = np.vstack([p["mb"] * vel[:Z], p["mc"] * vel[Z]])
    ang = np.vstack([p["jb"] * spin[:Z], p["jc"] * c[1] * axis + ht])
    kinetic = (np.sum(linear * vel) + np.sum(ang * spin)) / 2
    H = np.sum(np.cross(pos, linear) + ang, axis=0)
    return np.column_stack([linear, ang]), kinetic, H[0]


def summary(t, i, j):
    sl = slice(i, j)
    period = t.period
    p = t.meta["mechanics"]
    a = t.meta["case"]
    dt = (j - i) * period
    start, end = t.state[i], t.state[j]
    state = t.state[i + 1 : j + 1]
    c = state[:, -12:]
    s = t.sums[sl].mean(axis=0)
    extF = s[17:20] - np.array([a["axial_N"], 0.0, 0.0])
    ef = np.linalg.norm(extF) / a["axial_N"]
    em = np.linalg.norm(s[20:22])
    checks = t.checks[sl]
    m0, k0, h0 = momenta(start, p)
    m1, k1, h1 = momenta(end, p)
    endpoint = np.max(np.abs(np.array([[k0, h0], [k1, h1]]) - t.energy[[i, j]]))
    residual = t.wrench[sl].mean(axis=0) - (m1 - m0) / dt
    errF = np.linalg.norm(residual[:, :3], axis=1)
    errM = np.linalg.norm(residual[:, 3:], axis=1)
    # 绕轴的外力矩：两滚道对球、引导对架、环境流体对球。
    torque = sum(s[k] for k in [36, 37, 38, 39, 77, 15, 16])
    losses = sum(s[:10]) + sum(s[78:80])
    supply = s[12] + s[13] + s[14]
    normal = s[10] + s[28] + s[53]
    errP = supply - losses - normal - (k1 - k0) / dt
    eccentric = np.linalg.norm(c[:, 4:6], axis=1)
    peak = t.peak[sl].max()
    f_window = np.linalg.norm(t.sums[sl, 17:20] - [a["axial_N"], 0, 0], axis=1)
    m_window = np.linalg.norm(t.sums[sl, 20:22], axis=1)
    data = dict(
        算例=t.name,
        起点ms=1000 * i * period,
        终点ms=1000 * j * period,
        架转数=(end[-12] - start[-12]) / (2 * np.pi),
        步长us=t.meta["dt_us"],
        轴向位移um=t.meta["seed"]["axial_approach"] * 1e6 + t.meta["correction_um"],
        轴向力N=s[17],
        轴向偏差N=extF[0],
        横向一N=s[18],
        横向二N=s[19],
        归一化合力残差百分数=100 * ef,
        倾覆一Nm=s[20],
        倾覆二Nm=s[21],
        倾覆合量Nm=em,
        短时合力偏差峰N=max(f_window),
        短时倾覆峰Nm=max(m_window),
        内沟均载N=s[32],
        外沟均载N=s[33],
        内角deg=np.degrees(s[60]),
        外角deg=np.degrees(s[61]),
        内压力GPa=s[54] * 1e-9,
        外压力GPa=s[55] * 1e-9,
        内长半轴mm=s[56] * 1e3,
        内短半轴mm=s[58] * 1e3,
        外长半轴mm=s[57] * 1e3,
        外短半轴mm=s[59] * 1e3,
        内滑速m_s=s[30],
        外滑速m_s=s[31],
        内承载球数下限=int(checks[:, 4].min()),
        外承载球数下限=int(checks[:, 5].min()),
        单球离心力N=s[68],
        球公转rpm=s[26] * 30 / np.pi,
        球自转模rpm=s[67] * 30 / np.pi,
        架速rpm=s[24] * 30 / np.pi,
        架偏心um=eccentric.mean() * 1e6,
        架倾角峰urad=np.arcsin(np.linalg.norm(c[:, 8:10], axis=1)).max() * 1e6,
        兜孔峰N=peak,
        最小引导间隙um=checks[:, 0].min() * 1e6,
        粗糙峰最大力N=checks[:, 1].max(),
        分带流量最大余差m3_s=checks[:, 2].max(),
        引导隐式最大残差N=checks[:, 3].max(),
        滚道输入W=s[12],
        引导输入W=s[13],
        油气背景功W=s[14],
        总损失W=losses,
        法向净功项W=normal,
        动能变化率W=(k1 - k0) / dt,
        功率残差W=errP,
        功率残差百分数=100 * abs(errP) / max(abs(supply), 1e-12),
        总轴矩残差Nm=torque - (h1 - h0) / dt,
        端点复算差=endpoint,
        逐球最大力残差N=max(errF[:-1]),
        逐球最大矩残差Nm=max(errM[:-1]),
        保持架力残差N=errF[-1],
        保持架矩残差Nm=errM[-1],
        保持架轴力矩差Nm=s[22] - s[23],
        架引导轴矩Nm=s[22],
        架兜孔轴矩Nm=-s[23],
        径向平衡项均值N=s[66],
        陀螺力矩Nm=s[70],
        随转切向矩余项Nm=s[69],
    )
    data.update({k + "W": s[l] for l, k in zip([*range(10), 78, 79], LOSS)})
    for side, prefix in enumerate("内外"):
        total = s[side + 2] + s[side + 4] + s[78 + side]
        carried = s[80 + side]
        data.update(
            {
                prefix + "油携热W": carried,
                prefix + "油份额": carried / total,
                prefix + "钢球W": (total - carried) / 2,
                prefix + "套圈W": (total - carried) / 2,
                prefix + "非中心区占比": s[82 + side],
                prefix + "高速外推占比": s[84 + side],
                prefix + "卷吸速率m_s": s[62 + side] / s[64 + side],
            }
        )
    if not all(np.isfinite(v) for k, v in data.items() if k != "算例"):
        raise ArithmeticError("无效的统计量")
    return data


def evaluate(t):
    edges = windows(t)
    if edges[0] * t.period < 0.1:
        raise ValueError("初始段少于 100 ms")
    row = summary(t, edges[0], edges[-1])
    blocks = [summary(t, i, j) for i, j in zip(edges[::4], edges[4::4])]
    for k in ("总损失W", "架速rpm", "架偏心um", "内角deg", "外角deg"):
        v = [b[k] for b in blocks]
        row[k + "窗极差百分数"] = 100 * np.ptp(v) / max(abs(np.mean(v)), 1e-15)
    row["全程兜孔峰N"] = t.peak.max()
    row["逐转峰中位N"] = np.median([t.peak[i:j].max() for i, j in zip(edges, edges[1:])])
    row["窗口最大力残差百分数"] = max(b["归一化合力残差百分数"] for b in blocks)
    row["窗口最大倾覆Nm"] = max(b["倾覆合量Nm"] for b in blocks)
    row["平均平衡通过"] = all(
        b["归一化合力残差百分数"] < 0.5
        and b["倾覆合量Nm"] < 0.5
        and b["功率残差百分数"] < 0.5
        and b["最小引导间隙um"] > 0
        and b["分带流量最大余差m3_s"] < 1e-11
        and abs(b["总轴矩残差Nm"]) < 0.001
        and b["逐球最大力残差N"] < 0.001
        and b["逐球最大矩残差Nm"] < 1e-5
        and b["保持架力残差N"] < 0.001
        and b["保持架矩残差Nm"] < 1e-4
        for b in [row, *blocks]
    )
    row["统计通过"] = all(
        row[k + "窗极差百分数"] < tol for k, tol in [("总损失W", 0.5), ("架速rpm", 0.5), ("架偏心um", 1)]
    )
    return row, blocks
