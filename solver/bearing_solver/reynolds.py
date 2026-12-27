import math

import numpy as np
from scipy import sparse as sp
from scipy.optimize import brentq
from scipy.special import elliprd

from .oil import E, oil


def _positive_real(value, name):
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(name + "必须为有限正实数")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + "必须为有限正实数") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + "必须为有限正实数")
    return value


def elastic_cell_integral(x, y, dx, dy):
    """式(2.68)的1/r核对矩形单元的精确积分，返回长度量纲。

    x/y为目标与源单元中心之差，输入可广播；dx/dy为源单元全宽。
    原稠密实现可直接导入此函数，避免两个后端使用不同弹性核。
    """
    dx = _positive_real(dx, "dx")
    dy = _positive_real(dy, "dy")
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ValueError("单元中心坐标必须为实数")
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("单元中心坐标必须有限")

    def primitive(a, b):
        a, b = np.broadcast_arrays(a, b)
        out = np.zeros_like(a)
        nz = a != 0
        out[nz] += a[nz] * np.arcsinh(b[nz] / np.abs(a[nz]))
        nz = b != 0
        out[nz] += b[nz] * np.arcsinh(a[nz] / np.abs(b[nz]))
        return out

    return (
        primitive(x + dx / 2, y + dy / 2)
        - primitive(x - dx / 2, y + dy / 2)
        - primitive(x + dx / 2, y - dy / 2)
        + primitive(x - dx / 2, y - dy / 2)
    )


def hertz(N, rx, ry):
    def intx(k):
        return (2 / 3) * elliprd(0, k * k, 1)

    def inty(k):
        return (2 / 3) * elliprd(0, 1, k * k)

    k = brentq(lambda k: intx(k) / inty(k) - ry / rx, 1, 30)
    b = (3 * N * rx * intx(k) / (np.pi * E)) ** (1 / 3)
    return b, k * b, 1.5 * N / (np.pi * k * b * b)


class Point:
    def __init__(self, N, U, m, l, rx, ry, V=0.0, om=0.0, ext=(3, 1.75, 1.5)):
        self.N, self.U, self.V, self.om = N, U, V, om
        b, a, P = self.b, self.a, self.P = hertz(N, rx, ry)
        self.x = x = np.arange(-round(m * ext[0]), round(m * ext[1]) + 1) / m
        self.y = y = np.arange(-round(l * ext[2]), round(l * ext[2]) + 1) / l
        X, Y = np.meshgrid(x, y)
        ny, nx = X.shape
        r, c = np.indices(X.shape)
        self.dx = dx = b / m
        self.dy = dy = a / l
        self.geom = (X * X * b * b / (2 * rx) + Y * Y * a * a / (2 * ry)) * 1.0e6
        ind = (r > 0) & (r < ny - 1) & (c > 0) & (c < nx - 1)
        half = V == 0 and om == 0 and not getattr(self, "full_domain", False)
        pick = ind & (Y >= 0) if half else ind
        self.id = ix = np.flatnonzero(pick)
        self.n = n = len(ix)
        col = np.full_like(c, -1)
        col[pick] = np.arange(n)
        if half:
            col[: ny // 2] = col[: ny // 2 : -1]
        self.L = sp.csr_matrix((np.ones(ind.sum()), (np.flatnonzero(ind), col[ind])), shape=(X.size, n))
        self.weight = np.asarray(self.L.sum(axis=0)).ravel() * (P * dx * dy / N)
        ker = elastic_cell_integral(c * dx, r * dy, dx, dy) * 2e6 * P / (np.pi * E)
        # 解析单元核含自影响。对称工况只合并未知量，保留全域通量。
        if half:
            raise ValueError("需要完整区域")
        from .elastic import Compliance

        self.K = Compliance(ker, ix)
        i = np.arange(X.size).reshape(X.shape)
        self.I = I = np.r_[i[:, :-1].ravel(), i[:-1].ravel()]
        self.J = J = np.r_[i[:, 1:].ravel(), i[1:].ravel()]
        self.cut = ny * (nx - 1)
        self.cu = np.r_[
            ((U - om * Y[:, :-1] * a) / U).ravel(), ((V + om * X[:-1] * b) / U * dx / dy).ravel()
        ]
        self.don = np.where(self.cu >= 0, I, J)
        self.diff = P * 1.0e-12 / (12 * self.eta0 * U * dx) * np.where(J - I == 1, 1.0, (dx / dy) ** 2)
        f = np.arange(len(I))

        def mat(a, t=1.0):
            return sp.csr_matrix((np.broadcast_to(t, I.shape), (f, a)), shape=(len(f), X.size))

        self.A, self.B, self.C = mat(I), mat(J), mat(self.don, self.cu)
        self.D = (self.A - self.B).T.tocsr()
        self.Dr = self.D[ix, :]
        self.pstart = np.sqrt(np.maximum(0, 1 - X[pick] ** 2 - Y[pick] ** 2))
        self.pstart /= self.weight @ self.pstart
        self.center = (ny // 2) * nx + np.argmin(abs(x))

    def setT(self, theta):
        self.T = theta.copy()
        self.local = oil(self.t0 + theta)[0]
        assert np.isfinite(self.local).all() and self.local.min() > 0
        self.log = np.log(self.local) + 9.67
