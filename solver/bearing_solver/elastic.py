"""零填充卷积精确作用于全矩形域。局部稀疏近似只用于线性预处理。"""

import numpy as np
from scipy import sparse as sp
from scipy.fft import irfft2, next_fast_len, rfft2


class Compliance:
    def __init__(self, ker, ids):
        self.ids = ids
        self.shape = ny, nx = ker.shape
        sy, sx = self.size = next_fast_len(2 * ny), next_fast_len(2 * nx)

        def ix(n, m):
            k = np.arange(m)
            return np.minimum(n - 1, np.minimum(k, m - k))

        self.hat = rfft2(ker[np.ix_(ix(ny, sy), ix(nx, sx))])
        self.ker = ker

    def __matmul__(self, x):
        z = np.zeros(self.shape)
        z.ravel()[self.ids] = x
        return irfft2(self.hat * rfft2(z, self.size), self.size)[
            : self.shape[0], : self.shape[1]
        ].ravel()

    def approx(self, n=3):
        ny, nx = self.shape
        eye = sp.eye(ny * nx, format="csr")[:, self.ids]
        j = np.arange(-n, n + 1)
        coef = self.ker[0, abs(j)] - self.ker[0, n + 1]
        return sp.kron(sp.eye(ny), sp.diags(coef, j, shape=(nx, nx)), format="csr") @ eye
