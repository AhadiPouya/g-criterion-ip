"""Exact quantities on [M]^d by enumeration: posterior variance, G, IMSE, packing
and covering radius. Kernel exp(-theta * Hamming), tau2 = 1."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def all_points(d, M):
    idx = np.arange(M ** d)
    powers = M ** np.arange(d - 1, -1, -1)
    return ((idx[:, None] // powers[None, :]) % M).astype(np.int8)


def hamming(A, B):
    """Hamming distances between rows of A and rows of B (int16)."""
    A = np.asarray(A); B = np.asarray(B)
    H = np.zeros((A.shape[0], B.shape[0]), dtype=np.int16)
    for j in range(A.shape[1]):
        H += A[:, j, None] != B[None, :, j]
    return H


def post_var(X, D, theta, s2, chunk=100000):
    """Posterior variance at every row of X, float64."""
    D = np.asarray(D)
    e = np.exp(-theta * np.arange(D.shape[1] + 1))
    A = e[hamming(D, D)] + s2 * np.eye(len(D))
    c = cho_factor(A, lower=True)
    out = np.empty(len(X))
    for s in range(0, len(X), chunk):
        K = e[hamming(X[s:s + chunk], D)]
        V = cho_solve(c, K.T)
        out[s:s + chunk] = 1.0 - np.einsum("ij,ji->i", K, V)
    return out


def G_and_imse(X, D, theta, s2):
    v = post_var(X, D, theta, s2)
    return float(v.max()), float(v.mean())


def packing_radius(D):
    H = hamming(D, D).astype(int)
    np.fill_diagonal(H, 10 ** 6)
    return int(H.min())


def covering_radius(X, D, chunk=200000):
    r = 0
    for s in range(0, len(X), chunk):
        r = max(r, int(hamming(X[s:s + chunk], D).min(axis=1).max()))
    return r
