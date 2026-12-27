"""卷吸质量通量。密度取比压力势割线，膜厚在中心均值基础上按选定格式重构。"""

import numpy as np
from scipy.sparse import diags


def potential(p):
    return (1.7 * p + (0.6 / 2.3e-9) * np.log1p(2.3e-9 * p)) / 2.3


def density(pi, pj):
    # 1/rho_f=(chi_i-chi_j)/(pi-pj)，消去相近压力相减的有效位损失。
    b = 2.3e-9
    y = 1.0 + b * pj
    u = b * (pi - pj) / y
    small = np.abs(u) < 1e-4
    w = np.where(small, 1.0, u)
    f = np.where(small, 1 - u * (0.5 - u * (1 / 3 - u * (0.25 - u / 5))), np.log1p(w) / w)
    fp = np.where(small, -0.5 + u * (2 / 3 - u * (0.75 - u * 0.8)), (1 / (1 + w) - f) / w)
    rho = 2.3 / (1.7 + 0.6 * f / y)
    t = -(0.6 / 2.3) * b * (rho / y) ** 2
    return rho, t * fp, -t * (f + (1 + u) * fp)


def reconstruction(a):
    # QUICK 纵向二次插值，首个入口面用两点平均。仅修正膜厚。
    i, j = a.I, a.J
    from scipy.sparse import csr_matrix

    m = (a.cu != 0) & (i % len(a.x) != 0)
    ids = np.flatnonzero(m)
    prev = csr_matrix((np.ones(len(ids)), (ids, i[ids] - 1)), shape=a.A.shape)
    a.penalty = csr_matrix(a.S.shape)
    if a.kind in ("third", "core", "pressure"):
        ids = np.flatnonzero(m & (j % len(a.x) != len(a.x) - 1))

        def matrix(k):
            return csr_matrix((np.ones(len(ids)), (ids, i[ids] + k)), shape=a.A.shape)

        c = np.ones(len(i))
        if a.kind in ("core", "pressure"):
            X, Y = np.meshgrid(a.x, a.y)
            r2 = (0.5 * (X.ravel()[i] + X.ravel()[j])) ** 2 + Y.ravel()[i] ** 2
            c = np.clip((1 - r2) * a.taper, 0, 1) ** a.order
        delta = matrix(-1) - 3 * matrix(0) + 3 * matrix(1) - matrix(2)
        if a.kind == "pressure":
            # Nyquist 波数 π/dx 处的半空间柔度，m 转 μm。三阶差分抑制奇偶压力模态。
            from .oil import E

            high = 2 * a.P * a.dx * 1.0e6 / (np.pi * E)
            a.penalty = -a.bias * high * diags(c) @ delta
            return 0.5 * a.S
        return 0.5 * a.S - diags(c * a.bias) @ delta
    return 0.5 * a.S - a.bias * (diags(m.astype(float)) @ (a.B - 2 * a.A) + prev)


def transport(a, h, p, rho, theta, jac=False):
    i, j = a.I, a.J
    b = a.blend
    ri, di, dj = density(p[i], p[j])
    mean = a.face_h @ h + a.penalty @ (p / a.P)
    c = a.cu * theta[i]
    flux = c * ((1 - b) * h[i] * rho[i] + b * mean * ri)
    if not jac:
        return flux
    dr = 0.6e-9 / (1 + 1.7e-9 * p[i]) ** 2

    def face(left, right):
        return diags(left) @ a.A + diags(right) @ a.B

    gp = face(c * a.P * ((1 - b) * h[i] * dr + b * mean * di), c * a.P * b * mean * dj)
    gp += diags(c * b * ri) @ a.penalty
    gh = diags(c * (1 - b) * rho[i]) @ a.A + diags(c * b * ri) @ a.face_h
    gs = diags(a.cu * ((1 - b) * h[i] * rho[i] + b * mean * ri)) @ a.A
    return gp, gh, gs
