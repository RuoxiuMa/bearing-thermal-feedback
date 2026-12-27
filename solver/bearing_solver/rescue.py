"""低温备用搜索。只改变试探向量的低温保护，验收仍由原求解器判定。"""

import numpy as np


def reject(b, g, y, n):
    if not np.isfinite(y).all():
        return True
    t = y[n + 1 :]
    if t.min() >= -80.0:
        return False
    # 数值下限只防止过冷试探进入油品函数，并非物性适用范围。另限单步下降。
    return b.t0 + 273.15 + t.min() < 200.0 or np.min(t - g[n + 1 :]) < -80.0


def solve(b, x):
    y, it = _search(b, x, 1.0, b.wall, False, maxiter=22)
    # 独立调用原始方法，要求同一稳态方程在第 0 步已通过，禁止任何额外迭代。
    v, j = b.newton(y, 1.0, b.wall, False, maxiter=1)
    if j != 0 or not np.array_equal(v, y) or getattr(b, "lam", 0.0) != 0.0:
        raise ArithmeticError("原始判据未通过")
    return y, it


def _search(self, x, rate, wall=0.0, verbose=False, maxiter=26):
    n = self.n
    g = x.copy()
    for it in range(maxiter):
        f, z, M = self.system(g, rate, True, wall)
        err = max(abs(f[:n]))
        en = max(abs(f[n + 1 :]))
        if verbose:
            print("N", rate, it, "%.3g %.3g %.7g %.3g" % (err, en, z[1].min(), self.T.max()), flush=True)
        if (
            err < 7e-9
            and en < 1.0e-9
            and abs(f[n]) < 1.0e-10
            and z[8].min() > -1.0e-9
            and z[1].min() > 0.005
        ):
            return g, it
        step = M.solve(-f)
        # 有限供油时再形成前缘的互补变量可能换符号，允许跨过活动集。
        rel = np.r_[np.maximum(1, abs(M.diag[:n])), 1.0, np.maximum(0.001, abs(M.diag[n:]))]
        k = z[5]
        h = z[1]
        rho = z[4]
        stiff = np.asarray(abs(self.div) @ (0.5 * self.diff * (self.S @ k))).ravel()
        comp = rho[self.id] * h[self.id]
        slope = np.maximum(1.0, stiff / comp)
        # 同一质量误差可分别用液相占比和压力描述。过零的试探步转换到对应局部导数尺度。
        rel[:n] = np.maximum(0.1, comp)
        score = np.linalg.norm(f / rel)
        best = None
        for scale in 0.5 ** np.arange(13):
            y = g + scale * step
            gain = np.where(
                (g[:n] <= 0) & (y[:n] > 0), 1.0 / slope, np.where((g[:n] > 0) & (y[:n] < 0), slope, 1.0)
            )
            y[:n] = np.maximum(-0.9999999, gain * y[:n])
            if reject(self, g, y, n) or max(y[n + 1 :]) > 500 or min(y[:n]) < -1.1:
                continue
            a, b = self.system(y, rate, False, wall)
            if b[1].min() < 0.005:
                continue
            s = np.linalg.norm(a / rel)
            if best is None or s < best[0]:
                best = s, y
            if s < score * (1.0 - 0.001 * scale):
                break
        if best is None or best[0] > score * 5:
            break
        g = best[1]
    raise ArithmeticError((rate, it, err, en))
