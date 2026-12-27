"""八个局部坐标的二维投影。只使用先前积分的时程和直接解。"""

import numpy as np

from .contact import direct
from .kinematics import local
from .rheology import vector
from .window import picks


def powers(u, v):
    return np.stack([u, u * u, v, v * v, u * v, u * u * v, u * v * v, u * u * v * v], axis=-1)


BORDER = np.array([(u, v) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0) if u != 0 or v != 0])

COEFF = np.linalg.inv(powers(*BORDER.T))


def parts(t, p, info, j):
    # 分块还原，避免长轨迹的批量内存峰值
    i = picks(t)[0]
    c = np.array(p["atlas"][j][0][:8])
    step = np.asarray(p["scales"][j])
    for n in range(i, len(t.state), 2048):
        yield (local(t, j, p, info, rows=slice(n, n + 2048)) - c) / step


def observe(t, p, info, j):
    # 先只构造8×8二阶矩。投影跨度和域外比例通过同一批归一化状态计算。
    d = np.concatenate(list(parts(t, p, info, j)))
    radius = abs(d).sum(1).max()
    eig, U = np.linalg.eigh(d.T @ d)
    w = U[:, ::-1][:, :2].T
    for r in w:
        if r[abs(r).argmax()] < 0:
            r *= -1
    span = np.maximum(abs(d @ w.T).max(0), 0.06) * 1.12
    patch = info.get("patch", [[], []])[j]
    if patch and len(patch) == 10:
        proj = abs(d @ np.array(patch[:2]).T)
        over = np.mean(np.any(proj > 1, axis=1))
        peak = float(proj.max())
    else:
        over = peak = 0.0
    return dict(
        radius=float(radius),
        axes=w,
        span=span,
        energy=float(eig[-2:].sum() / eig.sum()),
        sat=float(over),
        peak=peak,
        box=float(np.mean((abs(d) > 1).any(1))),
    )


def enrich(p, info, grid, oil, snap, prior):
    patch = []
    adapt = []
    for j, ref in enumerate(snap.fields):
        q = prior[j]
        active = q["radius"] > 0.42 or q.get("enabled", False)
        note = dict(active=active, new=False, radius=q["radius"], energy=q["energy"])
        if not active:
            patch.append([])
            adapt.append(note)
            continue
        step = np.asarray(p["scales"][j])
        tab = np.asarray(p["atlas"][j])
        c = tab[0, :8]
        np.testing.assert_allclose(c, ref.state, atol=1.0e-9)
        temps = np.r_[info["fluid"]["inlet"][j], info["fluid"]["walls"][j]]
        z = q.get("table")
        if (
            z is None
            or np.max(abs(temps - z["T"])) > 0.5
            or np.max(abs(c - z["c"]) / step) > 0.1
            or q["peak"] > 1.0
        ):
            w = q["axes"]
            span = q["span"].copy()
            for _ in range(18):
                shifts = (BORDER * span) @ w
                nodes = c + shifts * step
                if np.all(
                    (nodes[:, 0] > 0) & (nodes[:, 1] * c[1] > 0) & (nodes[:, 7] > 0) & (nodes[:, 7] < 1)
                ):
                    break
                span *= 0.8
            else:
                raise ArithmeticError("二维节点域")
            scale = np.asarray(info["resolution"][j][:10])
            residual = []
            for state, d in zip(nodes, shifts):
                f = direct(j, state, p, info, grid, oil, ref)
                y = vector(f)[:10] * scale
                r = y - (tab[0, 8:] + d @ (tab[1:9, 8:] - tab[0, 8:]))
                residual.append(r)
            poly = COEFF @ residual
            np.testing.assert_allclose(powers(*BORDER.T) @ poly, residual, atol=1.0e-12)
            z = dict(
                c=c.copy(),
                T=temps,
                patch=[*(w / span[:, None]).tolist(), *poly.tolist()],
                nodes=nodes.tolist(),
                residual=np.asarray(residual).tolist(),
                step=step.tolist(),
                span=span.tolist(),
                energy=q["energy"],
            )
            q.update(table=z, enabled=True)
            note["new"] = True
        note.update(z)
        adapt.append(note)
        patch.append(z["patch"])
    p["patch"] = patch
    info.update(patch=patch, adaptation=adapt)
