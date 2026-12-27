"""用轨迹端点独立还原单球接触输入，SI。"""

from types import SimpleNamespace

import numpy as np

from .model import initial


def local(t, j, p, info, rows=slice(None)):
    origin = initial(p, info, t.correction_um)["origin"][j]
    e = np.array([1.0, 0.0, 0.0])
    b = t.state[rows, :-12].reshape(-1, 9)
    d, V, W = b[:, :3] - origin * e, b[:, 3:6], b[:, 6:]
    norm = lambda x: np.linalg.norm(x, axis=-1)
    dot = lambda x, y: (x * y).sum(-1)
    r = norm(d - d[:, :1] * e)
    u = (d - d[:, :1] * e) / r[:, None]
    di = p["C"][j] * u - d
    dist = norm(di)
    n = di / dist[:, None]
    cs = abs(dot(u, n))
    ep = np.cross(e, u)
    eq = np.cross(n, ep)
    stiff = np.interp(cs * 1024, np.arange(1025), p["hertz"][j][::3])
    rt = np.sqrt(np.maximum(0, dist - p["D"][j]))
    Q = np.maximum(0, stiff * rt**3 - p["damp"] * np.sqrt(1.5 * p["mb"] * stiff * rt) * dot(V, n))
    R = p["R"]
    ring = e * (1 - j) * p["wi"]
    rv = np.cross(ring, d - R * n)
    vw = V - R * np.cross(W, n)
    dv, dw = vw - rv, W - ring
    U = 0.5 * dot(vw + rv, ep) + (R * (p["C"][j] / r - 1) / dist - 1) * dot(V, ep)
    return np.column_stack([Q, U, dot(dv, ep), dot(dv, eq), dot(dw, eq), -dot(dw, ep), dot(dw, n), cs])


def seed(v):
    return list(v[:2] * 1e-6) + list(v[2:6])


def contact_states(v, p, info):
    z, r, u, w, wr, wp = seed(v)
    t = SimpleNamespace(state=np.array([[z, r, 0, 0, 0, u, w, wr, wp] + [0] * 12]), correction_um=v[-1])
    return np.array([local(t, j, p, info)[0] for j in range(2)])
