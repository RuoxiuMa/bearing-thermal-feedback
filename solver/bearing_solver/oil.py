import numpy as np

E = 211e9 / (1 - 0.30**2)  # TEHL 模量，2 E*

KOIL = 0.1426

ALPHA_394 = 1.0396e-8

TAU0 = 8.0e6

LIMIT = 0.045


def oil(t):
    TK = np.asarray(t) + 273.15
    rho = 1009.0 - 0.7296 * t
    u = 10.0 ** (9.102 - 3.586 * np.log10(TK))
    v = 10.0**u
    return (v - 0.7) * 1.0e-6 * rho, 0.7296 / rho + np.log(10) * 3.586 * u / TK * v / (v - 0.7)


def exponent(alpha=ALPHA_394):
    return alpha * 1.96e8 / (np.log(oil(394.0 - 273.15)[0]) + 9.67)


def viscosity(p, t, z):
    return np.exp((np.log(oil(t)[0]) + 9.67) * (1 + p / 1.96e8) ** z - 9.67)


def stress(p, h, t, v, coef):
    tau0, limit, z = coef
    cap = limit * p
    return cap * np.tanh(tau0 * np.arcsinh(viscosity(p, t, z) * v / h / tau0) / np.maximum(cap, 1e-12))
