import numpy as np

from .enthalpy import enthalpy, temperature
from .parameters import require
from .window import picks


def inspect(t, thermal, me, flows):
    edges = picks(t)
    b = t.meta
    p = b["mechanics"]
    ix = edges - edges[0]
    a = t.sums[edges[0] :]
    require(ix[-1] == len(a) and edges[0] * t.period >= 0.4, "起始过渡段不足")
    half = ix[(len(ix) - 1) // 2]

    def split(x):
        return np.array([x[:half].mean(), x[half:].mean(), x.mean()])

    gpower = split(a[:, 7])
    dev = max(abs(gpower[:2] / gpower[2] - 1)) * 100
    out = dict(引导半窗偏差百分数=dev, 引导分窗W=gpower.tolist(), 过渡ms=edges[0] * t.period * 1.0e3)
    gap = 0.0
    for j, side in enumerate("左右"):
        m = sum(v for _, k, v in flows if k == side + "引导油")
        g = 2 * p["reservoir"][8] * a[:, 88 + j]
        src = a[:, 90 + j] + g * (thermal["内圈C"] + thermal["保持架C"]) - 2 * a[:, 100 + 12 * j]
        jet = 0.5 * (p["rg"] * (p["wi"] - me["当前旋流rad_s"])) ** 2
        h = enthalpy(thermal[side + "引导孔油C"]) + jet
        temps = temperature(h + split(src) / m)
        require(abs(temps[-1] - thermal[side + "引导油C"]) < 1.0e-7, "窗口等效温度复算")
        out[side + "分窗C"] = temps.tolist()
        gap = max(gap, max(abs(temps[:2] - temps[2])))
    out.update(引导半窗偏差K=gap, 引导平稳=bool(gap < 0.1 and dev < 1.0))
    return out
