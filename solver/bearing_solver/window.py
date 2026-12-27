import numpy as np

from .audit import summary, windows


def extended(t):
    edges = picks(t)
    width = (len(edges) - 1) // 3
    if edges[0] * t.period < 0.1:
        raise ValueError("初始段少于 100 ms")
    row = summary(t, edges[0], edges[-1])
    blocks = [summary(t, i, j) for i, j in zip(edges[::width], edges[width::width])]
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


def picks(t):
    return windows(t, t.meta.get("turns", 24 if t.meta["ms"] >= 320 else 12))


def extend(d, t):
    if t.meta["ms"] >= 320:
        d.r, d.parts = extended(t)
        i = picks(t)[0]
        a = t.sums[i:].mean(0)
        d.omega, d.torque, d.guide_visc, d.guide_wedge = a[24], -a[15] - a[16], a[47], a[46]
    return d
