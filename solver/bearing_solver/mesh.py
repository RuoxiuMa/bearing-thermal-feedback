"""选取相同载荷和运动状态，分离通量格式、网格与插值影响。"""

import numpy as np


def ripple(a):
    # 在赫兹中心线的 |x/B|≤0.5 内，用三阶差分检测交替模态。纯交替幅值除以8后还原。
    strip = a.z[3].reshape(a.geom.shape)[len(a.y) // 2, abs(a.x) <= 0.500001]
    return float(max(abs(np.diff(strip, 3))) / 8 * 100)


def diagnostic(a):
    h, q = a.z[1], a.z[3]
    hf = a.face_h @ h + a.penalty @ q
    f = a.cu > 0
    if np.min(hf[f]) <= 0:
        raise ArithmeticError("卷吸面膜厚非正")
    return dict(中心交替指标百分数=ripple(a), 最小面膜厚um=np.min(hf[f]), **a.result)
