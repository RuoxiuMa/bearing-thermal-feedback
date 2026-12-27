import numpy as np


def enthalpy(t):
    return t * (1763.2 + 1.20855 * t)


def temperature(e):
    return 2 * e / (1763.2 + np.sqrt(1763.2**2 + 4 * 1.20855 * e))
