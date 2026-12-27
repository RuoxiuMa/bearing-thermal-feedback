"""膜厚向分层的质量、焓、压差流耗散与温黏联合求解。"""

from types import SimpleNamespace as NS

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from .faces import potential, transport
from .flux import Tangent, diag, scale, split, weights
from .oil import oil
from .rheology import layers
from .surfaces import Field as ContactGeometry


class Field(ContactGeometry):
    def __init__(
        self,
        *args,
        layers=2,
        feedback=1.0,
        net=False,
        conduct=1.0,
        variable=True,
        shared=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.m = layers
        self.feedback = feedback
        self.net = net
        self.conduct = conduct
        self.slope = 2.4171 if variable else 0.0
        self.shared = shared
        self.Bz, self.wz = weights(layers)
        self.flowfac = self.rho0 * self.sc
        self.ratios = np.where(self.J - self.I == 1, self.dy / self.dx, self.dx / self.dy)
        self.faces = self.inside[self.I] & self.inside[self.J]
        self.Nc = len(self.geom.ravel())
        self.blocklen = self.n * (1 + layers)
        self.traces = []

    def lift(self, x):
        n = self.n
        if len(x) == n + 1 + n * self.m:
            return x.copy()
        t = x[n + 1 :].reshape(-1, n)
        return np.r_[x[: n + 1], np.tile(t.mean(0), self.m)]

    def system(self, x, heat=1.0, jac=False, wall=0.0, capture=False):
        n, m = self.n, self.m
        w = x[:n]
        wet = w > 0
        q = self.L @ w.clip(min=0)
        th = 1 + self.L @ w.clip(max=0)
        h = self.geom.ravel() + x[n] + self.K @ w.clip(min=0)
        p = self.P * q
        rho = 1 + 0.6e-9 * p / (1 + 1.7e-9 * p)
        z = 1 + p / 1.96e8
        T = (self.L @ x[n + 1 :].reshape(m, n).T).T
        self.T = tm = T.mean(axis=0)
        use = np.broadcast_to(tm, T.shape) if self.shared else T
        # 仅消融和线性响应允许指定冻结的流动度参考温度，正常求解采用各层温度。
        viscT = self.feedback * use
        if self.feedback != 1.0 and hasattr(self, "fixed_temperature"):
            viscT = viscT + (1.0 - self.feedback) * self.fixed_temperature
        eta, sens = oil(self.t0 + viscT)
        log = np.log(eta) + 9.67
        k = rho * h**3 * (self.eta0 / eta) * np.exp(-log * (z**self.Z - 1))
        self.log = log.mean(0)
        I, J, i = self.I, self.J, self.id
        d = 0.5 * self.diff * (q[I] - q[J])
        fp = d * (k[:, I] + k[:, J])
        g = transport(self, h, p, rho, th)
        f, neg, db = split(g, fp, self.Bz, self.net)
        F = f.sum(0)
        divf = (self.div @ f.T).T
        mass = divf.sum(0)
        vert = -np.cumsum(divf, 0)[:-1]
        # 油焓均以入口为基准，常压比热与宏观热网同一条直线。
        cap = self.cp + 0.5 * self.slope * T
        enthal = cap * T
        cp = self.cp + self.slope * T
        Hdiff = enthal[:, I] - enthal[:, J]
        adv = self.flowfac * (f * enthal[:, I] + neg * Hdiff)
        # 真实面内 Fourier 热导。外边界绝热，油只按实际流向携带焓进出。
        geo = self.faces * self.ratios * self.koil * 1.0e-6 * self.conduct / (2 * m)
        planar = geo * (h[I] * th[I] + h[J] * th[J])
        lateral = planar * (T[:, I] - T[:, J])
        chi = potential(p)
        dc = chi[I] - chi[J]
        diss = self.sc * self.wz[:, None] * fp * dc
        comp = -self.sc * self.comp * f * dc
        u = T[:, i]
        vz = vert >= 0
        az = self.flowfac * vert * np.where(vz, enthal[:-1, i], enthal[1:, i])
        kz = 4 * self.wetarea * self.koil * 1.0e6 * m / h[i]
        dz = kz * (u[:-1] - u[1:])
        # 对外侧一层用均布发热平板的层平均壁温修正；1 层时恢复 h/(12 k)。
        R = (3 * m - 1) * 1.0e-6 / (24 * m * m * self.koil)
        kw = self.wetarea / (self.rw + h[i] * R)
        exch = kw * (u[-1] - wall)
        self.layerT = T + self.t0
        sh = layers(p, h, self.layerT, self.v, self.coef, jac)
        heatflux = self.wetarea * sh.q[:, i]
        E = (self.div @ (adv + lateral).T).T - heat * (self.alloc @ (diss + comp).T).T - heat * heatflux
        E[:-1] += az + dz
        E[1:] -= az + dz
        E[-1] += exch
        lam = getattr(self, "lam", 0.0)
        if lam:
            E += lam * (x[n + 1 :] - self.ref).reshape(m, n)
        residual = np.r_[mass, self.weight @ w.clip(min=0) - 1, E.ravel()]
        state = (mass, h, F, q, rho, self.wz @ k, z, d, th, np.array([], dtype=int))
        if capture:
            self.parts = NS(
                **{
                    k: v
                    for k, v in locals().items()
                    if k
                    in (
                        "T",
                        "cap",
                        "enthal",
                        "adv",
                        "lateral",
                        "planar",
                        "vert",
                        "az",
                        "dz",
                        "kz",
                        "kw",
                        "heatflux",
                        "exch",
                        "diss",
                        "comp",
                        "E",
                        "f",
                        "fp",
                        "g",
                        "neg",
                        "k",
                        "sh",
                        "divf",
                        "dc",
                    )
                }
            )
        if not jac:
            return residual, state
        # 统一的自由度顺序 w, T_0..T_{m-1}, 全域 h。最后由弹性核将 h 回接到正压自由度。
        N = self.Nc
        cols = self.blocklen + N

        def place(B, r):
            return sp.csr_matrix((B.data, B.indices + r, B.indptr), shape=(B.shape[0], cols))

        Q = place(self.L @ diag(wet * 1.0), 0)
        S = place(self.L @ diag(1.0 - wet), 0)
        H = place(sp.eye(N, format="csr"), self.blocklen)
        A = [place(self.L, n * (l + 1)) for l in range(m)]
        tmop = sum(A) / m
        gp, gh, gs = transport(self, h, p, rho, th, True)
        G = gp @ Q + gs @ S + gh @ H
        dp = self.P * (scale(1.0 / rho[I], self.A) - scale(1.0 / rho[J], self.B)) @ Q
        kp = k * (
            0.6e-9 * self.P / (1 + 1.7e-9 * p) ** 2 / rho
            - log * self.Z * z ** (self.Z - 1) * self.P / 1.96e8
        )
        kt = k * sens * z**self.Z * self.feedback
        ph = []
        for l in range(m):
            dk = scale(kp[l], Q) + scale(3 * k[l] / h, H) + scale(kt[l], tmop if self.shared else A[l])
            ph.append(scale(d, self.S @ dk) + scale(0.5 * self.diff * (k[l, I] + k[l, J]), self.E @ Q))
        hp = self.S @ (scale(th, H) + scale(h, S))

        # 层应力对每一层温度的隐函数偏导进入全部能量行。
        def source_row(l):
            u = scale(sh.dp[l] * self.P, Q) + scale(sh.dh[l], H)
            for j in range(m):
                u += scale(sh.dt[l, j], A[j])
            return (heat * self.wetarea) * u[i]

        DM = sp.csr_matrix((n, cols))
        energies = []
        Zface = None  # Shared derivative across adjacent layers, assigned before l > 0.
        for l in range(m):
            DF = G / m + sum(self.Bz[l, r] * ph[r] for r in range(l, m))
            DB = scale(db[l, 0], G) + sum(scale(db[l, 1 + r], ph[r]) for r in range(l, m))
            DA = self.flowfac * (
                scale(enthal[l, I], DF)
                + scale(Hdiff[l], DB)
                + scale((f[l] + neg[l]) * cp[l, I], self.A @ A[l])
                - scale(neg[l] * cp[l, J], self.B @ A[l])
            )
            DK = scale(planar, self.E @ A[l]) + scale(geo * (T[l, I] - T[l, J]), hp)
            DS = self.sc * (
                scale(dc, self.wz[l] * ph[l] - self.comp * DF)
                + scale(self.wz[l] * fp[l] - self.comp * f[l], dp)
            )
            row = self.div @ (DA + DK) - heat * self.alloc @ DS - source_row(l)
            if lam:
                row += lam * A[l][i]
            DM = DM + self.div @ DF
            if l > 0:
                row -= Zface
            if l + 1 < m:
                up = scale(vz[l] * cp[l, i], A[l][i]) + scale((~vz[l]) * cp[l + 1, i], A[l + 1][i])
                Zface = self.flowfac * (
                    -scale(np.where(vz[l], enthal[l, i], enthal[l + 1, i]), DM) + scale(vert[l], up)
                )
                Zface += scale(kz, A[l][i] - A[l + 1][i]) - scale(dz[l] / h[i], H[i])
                row += Zface
            else:
                row += scale(kw, A[l][i]) - scale(exch * R / (self.rw + h[i] * R), H[i])
            energies.append(row)
        M = sp.vstack([DM, *energies], format="csr")
        return residual, state, Tangent(self, wet, M[:, : self.blocklen], M[:, self.blocklen :])

    def partition(self):
        # 在同一已收敛质量通量和割线热容下重建焓流。区分热源增量与已有壁温差。
        a = self.parts
        n, m, i = self.n, self.m, self.id
        blk = [[None for j in range(m)] for l in range(m)]
        for l in range(m):
            flow = scale(self.flowfac * (a.f[l] + a.neg[l]), self.A) - scale(
                self.flowfac * a.neg[l], self.B
            )
            enthalpy = flow @ diag(a.cap[l])
            blk[l][l] = self.div @ (enthalpy + scale(a.planar, self.E)) @ self.L
        for l, v in enumerate(a.vert):
            L = diag(self.flowfac * np.maximum(0.0, v) * a.cap[l, i] + a.kz)
            R = diag(self.flowfac * np.minimum(0.0, v) * a.cap[l + 1, i] - a.kz)
            blk[l][l] += L
            blk[l][l + 1] = R
            blk[l + 1][l] = -L
            blk[l + 1][l + 1] -= R
        adv = sp.bmat(blk, format="csr")
        kw = np.r_[np.zeros((m - 1) * n), a.kw]
        rhs = np.column_stack(
            (
                a.heatflux.ravel(),
                (self.alloc @ a.diss.T).T.ravel(),
                (self.alloc @ a.comp.T).T.ravel(),
                kw * self.wall,
            )
        )
        temp = spsolve((adv + diag(kw)).tocsc(), rhs)
        carried = (adv @ temp).sum(0)
        wall = kw @ temp
        wall[-1] -= kw.sum() * self.wall
        return carried, wall, np.max(abs(temp.sum(1) - a.T[:, i].ravel()))

    def integrate(self):
        if getattr(self, "lam", 0.0) != 0.0:
            raise ArithmeticError("未撤去伪时间项")
        self.residual, self.z = self.system(self.solution, wall=self.wall, capture=True)
        a = self.parts
        if max(abs(a.E.ravel())) >= 1e-9 or abs(self.residual[self.n]) >= 1e-10:
            raise ArithmeticError(("能量或载荷方程", max(abs(a.E.ravel())), self.residual[self.n]))
        f, h, F, q, rho, k, _, d, th, _ = self.z
        p = q * self.P
        i = self.id
        flow = a.sh
        flow.tx = flow.tau * self.sx / np.maximum(self.v, 1.0e-30)
        flow.ty = flow.tau * self.sy / np.maximum(self.v, 1.0e-30)
        fx, fy = -flow.tx * self.wetarea, -flow.ty * self.wetarea
        M = self.X @ fy - self.Y @ fx
        Tx, Ty = -self.dh @ fy, self.dh @ fx
        pd = -(fx.sum() * self.vx + fy.sum() * self.vy - Tx * self.wy + Ty * self.wx)
        ps = -self.spin * M
        self.forces = np.array([fx.sum(), fy.sum(), M, Tx, Ty])
        sh = flow.heat[i] * self.wetarea
        I, J = self.I, self.J
        chi = p * 1.7 / 2.3 + (0.6 / 2.3) / 2.3e-9 * np.log1p(2.3e-9 * p)
        dc = chi[I] - chi[J]
        fp = d * (k[I] + k[J])
        diss = self.sc * fp * dc
        comp = -self.comp * self.sc * F * dc
        carried, wall, temp_err = self.partition()
        D = diss.sum()
        err = a.divf.copy()
        err[:-1] += a.vert
        err[1:] -= a.vert
        mass_error = np.max(abs(err))
        if min(a.neg.min(), np.min(a.f + a.neg), np.min(diss)) < -1.0e-10 or mass_error >= 1e-8:
            raise ArithmeticError("分层质量或流向错误")
        np.testing.assert_allclose(
            [D, comp.sum(), carried.sum(), wall.sum()],
            [a.diss.sum(), a.comp.sum(), (self.div @ a.adv.T).sum(), a.exch.sum()],
            rtol=1e-8,
            atol=2e-6,
        )
        # 压力形心功与质量离散的一致性。H、R、C 仅作诊断。
        dp = p[J] - p[I]
        fac = self.cu * self.sc
        W = 0.5 * (fac * (h[I] + h[J])) @ dp
        H = (1 - self.blend) * 0.5 * (fac * (h[J] - h[I])) @ dp
        hm = self.face_h @ h + self.penalty @ q
        H += self.blend * (fac * (0.5 * (h[I] + h[J]) - hm)) @ dp
        R = (1 - self.blend) * (fac * h[I]) @ (dp + rho[I] * dc)
        C = (1 - self.blend) * (fac * h[I] * rho[I] * (th[I] - 1)) @ dc + self.blend * (
            fac * hm * (1 - th[I])
        ) @ dp
        Wc = (
            -self.U
            * self.wetarea
            * (p @ np.broadcast_to(self.x * self.b, self.geom.shape).ravel())
            / self.rx
        )
        balance = carried.sum() + wall.sum() - pd - ps - D - comp.sum()
        sl = pd + ps
        metrics = dict(
            Fx_N=fx.sum(),
            Fy_N=fy.sum(),
            M_Nm=M,
            Tx_Nm=Tx,
            Ty_Nm=Ty,
            diff_W=pd,
            spin_W=ps,
            shear_W=sl,
            pressure_W=D,
            compress_W=comp.sum(),
            centroid_W=Wc,
            H_W=H,
            R_W=R,
            C_W=C,
            pwork_err_W=W - H - R - C - D,
            raw_gap_pct=100 * abs(Wc - D) / D,
            centroid_err_W=W - Wc,
            oil_W=carried.sum(),
            walls_W=wall.sum(),
            background_W=carried[-1],
            oil_shear_W=carried[0],
            oil_pressure_W=carried[1],
            oil_share=(carried[0] + carried[1]) / (sl + D),
            p_GPa=max(p) * 1e-9,
            h0_um=h[self.center],
            hmin_um=h.min(),
            peak_C=self.t0 + self.T.max(),
            min_fill=th.min(),
            layers=self.m,
            layer_max_C=self.t0 + a.T.max(),
            layer_mass_err=mass_error,
            layer_energy_W=np.max(abs(a.E)),
            xz_exchange_W=np.sum(abs(a.az)),
            mass_err=max(abs(f)),
            load_err=abs(p.sum() * self.wetarea / self.N - 1),
            thermal_err_K=temp_err,
            energy_err_W=balance,
            work_err_W=sl - sh.sum(),
        )
        if not (
            np.isfinite(list(metrics.values())).all()
            and min(h) > 0
            and th.min() >= -1e-9
            and max(abs(f)) < 1e-8
            and metrics["load_err"] < 1e-9
            and temp_err < 1e-4
            and abs(balance) < 1e-5
            and max(abs(W - Wc), abs(W - D - H - R - C), abs(sl - sh.sum())) < 1e-5
        ):
            raise ArithmeticError(metrics)
        metrics.update(
            velocity_err=a.sh.err,
            layer_work_W=float(abs(a.sh.q.sum(0) - flow.heat).max() * self.wetarea),
            pressure_outside_share=float(sh[p[i] > 137.4e6].sum() / max(sh.sum(), 1e-20)),
            temperature_outside_share=float(
                a.sh.q[p[None, :] * 0 + self.layerT > 450 - 273.15].sum() / max(flow.heat.sum(), 1e-20)
            ),
        )
        self.result = metrics
        return metrics
