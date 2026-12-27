import numpy as np

from .newton import Combined
from .oil import ALPHA_394, KOIL, LIMIT, TAU0, exponent, oil


class Field(Combined):
    full_domain = True
    slide = 1.0

    def __init__(
        self,
        j,
        state,
        grid=(14, 8),
        tin=93.0,
        walls=(93.0, 93.0),
        alpha=ALPHA_394,
        tau0=TAU0,
        limit=LIMIT,
        ext=(3, 1.5, 1.5),
        model=None,
    ):
        N, U, vx, vy, wx, wy, s, cs = state
        if j not in [0, 1] or not 0 < cs <= 1 or min(N, abs(U), alpha, tau0, limit) <= 0:
            raise ValueError("不支持的接触输入")
        R, C, D = (model["R"], model["C"], model["D"])
        c = cs * (1 - 2 * j)
        self.rx = 1 / (1 / R + c / (C[j] - c * (R + D[j])))
        self.ry = 1 / (1 / R - 1 / (R + D[j]))
        self.t0 = tin
        self.wall = np.mean(walls) - tin
        self.eta0 = oil(tin)[0]
        self.cp = 1763.2 + 2.4171 * tin
        self.rho0 = 1009.0 - 0.7296 * tin
        self.comp = 0.7296 / self.rho0 * (tin + 273.15)
        self.koil = KOIL
        self.Z = exponent(alpha)
        self.coef = tau0, limit, self.Z

        self.mres = grid[0]
        self.limit = np.inf
        super().__init__(N, abs(U), *grid, self.rx, self.ry, ext=ext)
        self.setT(np.zeros(self.geom.size))
        self.inside = np.zeros(self.geom.size, dtype=bool)
        self.inside[self.id] = True
        self.wetarea = self.dx * self.dy
        self.rw = np.sqrt(2 * self.b / (self.U * np.pi * 46 * 7800 * 460))
        self.initialise()
        x, y = np.meshgrid(self.b * self.x * np.sign(U), self.a * self.y)
        self.X, self.Y = x.ravel(), y.ravel()
        self.dh = R - np.sqrt(R * R - self.X**2 - self.Y**2)
        self.vx, self.vy, self.wx, self.wy, self.spin = vx, vy, wx, wy, s
        self.sx = vx + self.dh * wx - self.Y * s
        self.sy = vy + self.dh * wy + self.X * s
        self.v = np.hypot(self.sx, self.sy)
