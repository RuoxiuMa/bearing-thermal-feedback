"""每个20 μs记录区间、沟别的 RK4 查询计数。原始量随轨迹保存。"""

import numpy as np

from .parameters import require

COORDS = "Q_N U_m_s vx_m_s vy_m_s wx_rad_s wy_rad_s spin_rad_s cos".split()


def summarize(t, first):
    a = t.substeps
    skip = round(t.period * 1e6 / t.dt_us)
    require(a.shape == (len(t.sums), 2, 31) and np.isfinite(a).all(), "子步记录尺寸或非有限值")
    require(
        0 <= first < len(a) and np.all((a[:, :, 0] >= 0) & (a[:, :, 0] <= skip * 4 * 20)), "子步统计范围"
    )
    require(
        np.all(a[:, :, 1:3] >= 0)
        and np.all(a[:, :, 1:3] <= a[:, :, :1])
        and np.all(a[:, :, 23:] >= 0)
        and np.all(a[:, :, 23:] <= a[:, :, 1:2]),
        "越界次数",
    )
    require(
        np.all((a[:, :, 1] > 0) == (a[:, :, 3] > 1)) and np.all((a[:, :, 2] > 0) == (a[:, :, 5] > 1)),
        "越界极值与计数不一致",
    )
    require(np.all(a[first:, :, 0].sum(axis=0) > 0), "统计期每沟必须有正载查询")

    def segment(start, stop, j):
        m = a[start:stop, j]
        valid = m[m[:, 0] > 0]
        keys = dict(
            起行=int(start),
            止行不含=int(stop),
            正载查询数=int(m[:, 0].sum()),
            未查表数=int(len(m) * skip * 4 * 20 - m[:, 0].sum()),
            单坐标越界次数=int(m[:, 1].sum()),
            投影超出次数=int(m[:, 2].sum()),
        )
        if not len(valid):
            return keys
        for col, name in ((3, "最大单坐标比"), (5, "最大投影跨度比")):
            worst = valid[np.argmax(valid[:, col])]
            keys[name] = float(worst[col])
            if col == 5 and not t.meta["patch"][j]:
                continue
            code = int(worst[col + 1])
            step, offset = divmod(code, 80)
            require(start * skip <= step < stop * skip, "子步索引越出本窗")
            keys[name + "位置"] = dict(
                步序从零起=step, RK级从1起=offset // 20 + 1, 球序从零起=offset % 20
            )
        for k, key in enumerate(COORDS):
            keys[key] = dict(
                最小归一偏移=float(valid[:, 7 + k].min()),
                最大归一偏移=float(valid[:, 15 + k].max()),
                越界次数=int(valid[:, 23 + k].sum()),
            )
        return keys

    return {
        side: {"过渡": segment(0, first, j), "统计": segment(first, len(a), j)}
        for j, side in enumerate(("内沟", "外沟"))
    }
