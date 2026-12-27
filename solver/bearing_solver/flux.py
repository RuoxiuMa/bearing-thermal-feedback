"""按半膜厚坐标 ζ 从中面到壁面精确积分分段抛物速度。"""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu


def diag(v):
    return sp.diags(v, format="csr")


def scale(v, A):
    return A.multiply(np.asarray(v)[:, None]).tocsr()


def weights(m):
    low = np.arange(m) / m
    high = low + 1 / m
    # 第 l 层的流量对第 j 层压差流系数的权重
    B = np.triu(np.broadcast_to(1.5 * (high**2 - low**2) / m, (m, m)), k=1)
    np.fill_diagonal(B, 1.5 * (high**2 / m - (high**3 - low**3) / 3))
    return B, high**3 - low**3


def split(g, p, B, net=False):
    """p 各行是未乘厚向权重的压差流。各层同号，纵向 g>=0，横向 g=0。
    返回各层净流、回流量和回流量对 (g,p[0],...) 的偏导。"""
    m = len(p)
    F = g[None, :] / m + B @ p
    back = np.zeros_like(F)
    db = np.zeros((m, m + 1, len(g)))
    if net:
        back = np.maximum(-F, 0)
        db[:, 0] = -(F < 0).astype(float) / m
        db[:, 1:] = -B[:, :, None] * (F < 0)[:, None, :]
        return F, back, db
    U = g.copy()
    for l in reversed(range(m)):
        lo = l / m
        hi = (l + 1) / m
        V = U + 1.5 * (hi**2 - lo**2) * p[l]
        # 负速度区从本层内界到速度零点，或覆盖整层。移动零点处的通量为零。
        allneg = (U <= 0) & (V < 0)
        cross = (V < 0) & (U > 0)
        t = np.where(allneg, hi, lo)
        t[cross] = np.sqrt(np.maximum(lo * lo, hi**2 + U[cross] / (1.5 * p[l, cross])))
        span = t - lo
        db[l, 0] = -span
        for j in range(l + 1, m):
            db[l, 1 + j] = -1.5 * span * (2 * j + 1) / m**2
        db[l, 1 + l] = -1.5 * span * (hi**2 - (t * t + t * lo + lo * lo) / 3)
        back[l] = np.where(allneg, -F[l], -span * U + p[l] * db[l, 1 + l])
        U = V
    return F, back, db


class Tangent:
    """完整离散块雅可比，弹性核用全域 FFT，稀疏近场只参与预条件。"""

    def __init__(self, a, wet, F, H):
        self.n = a.n
        self.K = a.K
        self.F = F
        self.H = H
        self.load = a.weight * wet
        self.wet = wet
        self.diag = F.diagonal()
        self.P = None

    def apply(self, v):
        n = self.n
        s = self.F @ np.r_[v[:n], v[n + 1 :]] + self.H @ (v[n] + self.K @ (self.wet * v[:n]))
        return np.r_[s[:n], self.load @ v[:n], s[n:]]

    def prepare(self):
        n = self.n
        self.near = self.K.approx() @ sp.diags(self.wet * 1.0)
        A = self.F + sp.hstack(
            (self.H @ self.near, sp.csr_matrix((self.F.shape[0], self.F.shape[1] - n)))
        )
        h = np.asarray(self.H.sum(axis=1)).ravel()
        B = sp.bmat(
            [
                [A, sp.csc_matrix(h[:, None])],
                [sp.csr_matrix(np.r_[self.load, np.zeros(self.F.shape[1] - n)][None, :]), None],
            ],
            format="csc",
        )
        self.P = splu(B, permc_spec="COLAMD", diag_pivot_thresh=0.01)

    def solve(self, b):
        n = self.n
        if self.P is None:
            self.prepare()
        rhs = np.r_[b[:n], b[n + 1 :], b[n]]
        x0 = self.P.solve(rhs)

        def excess(x):
            temp = self.K @ (self.wet * x) - self.near @ x
            return self.P.solve(np.r_[self.H @ temp, 0.0])

        def mv(x):
            return x + excess(x)[:n]

        self.it = 0

        def step(r):
            self.it += 1

        u, flag = gmres(
            LinearOperator((n, n), matvec=mv, dtype=float),
            x0[:n],
            rtol=1e-9,
            restart=55,
            maxiter=8,
            callback_type="pr_norm",
            callback=step,
        )
        if flag:
            raise ArithmeticError(("GMRES", flag, self.it))
        y = x0 - excess(u)
        return np.r_[y[:n], y[-1], y[n:-1]]
