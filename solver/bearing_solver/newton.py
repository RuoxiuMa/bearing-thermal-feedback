import numpy as np
from scipy import sparse as sp

from .faces import reconstruction
from .reynolds import Point


def diag(x):
    return sp.diags(x, format="csr")


class Combined(Point):
    blend = 1.0
    kind = "core"
    taper = 1.0
    order = 1
    bias = 1.0 / 16

    def initialise(self):
        I, J = self.I, self.J
        inside = self.inside
        self.div = self.Dr.copy()
        num = np.maximum(1, inside[I].astype(float) + inside[J])
        self.alloc = (abs(self.div) @ diag(1.0 / num)).tocsr()
        self.sc = self.U * self.dy * 1e-6
        self.thermalCap = self.cp * self.rho0 * self.sc
        self.S = self.A + self.B
        self.E = self.A - self.B
        self.face_h = reconstruction(self)
        self.A0 = sp.csr_matrix(
            (np.ones(self.n), (np.arange(self.n), self.id)), shape=(self.n, self.L.shape[0])
        )
        return self

    def newton(self, x, rate, wall=0.0, verbose=False, maxiter=26):
        n = self.n
        g = x.copy()
        for it in range(maxiter):
            f, z, M = self.system(g, rate, True, wall)
            err = max(abs(f[:n]))
            en = max(abs(f[n + 1 :]))
            if verbose:
                print(
                    "N",
                    rate,
                    it,
                    "%.3g %.3g %.7g %.3g" % (err, en, z[1].min(), self.T.max()),
                    flush=True,
                )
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
                    (g[:n] <= 0) & (y[:n] > 0),
                    1.0 / slope,
                    np.where((g[:n] > 0) & (y[:n] < 0), slope, 1.0),
                )
                y[:n] = np.maximum(-0.9999999, gain * y[:n])
                if min(y[n + 1 :]) < -80.0 or max(y[n + 1 :]) > 500 or min(y[:n]) < -1.1:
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
