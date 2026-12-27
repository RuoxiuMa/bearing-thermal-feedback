"""只在可定位的低温搜索失败或已跨过旧下限时调用备用法。"""

import numpy as np

from .parameters import log_event
from .rescue import solve


def step(b, x, j, lo, hi, delta):
    n = b.n
    note = None
    if np.min(x[n + 1 :]) >= -80:
        try:
            return b.newton(x, 1.0, b.wall, False, maxiter=22)
        except ArithmeticError as exc:
            if delta > 1 / 128:
                raise
            tb = exc.__traceback__.tb_next
            if tb is None or tb.tb_next is not None or tb.tb_frame.f_code is not b.newton.__func__.__code__:
                raise
            t = tb.tb_frame.f_locals
            if "best" not in t or t["best"] is not None or t["it"] >= 21:
                raise
            mins = [
                float(np.min(t["g"][n + 1 :] + s * t["step"][n + 1 :])) for s in 0.5 ** np.arange(13)
            ]
            if not all(v < -80.0 for v in mins):
                raise
            note = dict(original_error=str(exc), trial_min_delta_K=mins)
    y, it = solve(b, x)
    row = dict(
        j=j,
        lo=lo,
        hi=hi,
        tin_C=b.t0,
        wall_C=b.t0 + b.wall,
        新求解步数=it,
        min_C=b.t0 + y[n + 1 :].min(),
        max_C=b.t0 + y[n + 1 :].max(),
        低于旧保护项数=int((y[n + 1 :] < -80.0).sum()),
        触发=note,
        原判据零步复核=True,
    )
    log_event(row)
    return y, it
