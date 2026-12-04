"""Differential reference for latent_em.metta: the same EM in numpy, run longer and from more starts."""
import itertools, sys
import numpy as np

def table(kind):
    T = np.zeros((4, 4, 4))
    if kind == "triangle":
        for i, j, l in itertools.product((0, 1), repeat=3):
            T[2 * i + j, 2 * j + l, 2 * l + i] = 0.125
    else:
        T[0, 0, 0] = T[1, 1, 1] = 0.5
    return T

def best_kl(T, k, iters, restarts, rng):
    best = np.inf
    sup = T > 0
    for _ in range(restarts):
        w = np.full(k, 1.0 / k)
        A, B, C = (rng.uniform(0.05, 1.0, (k, 4)) for _ in range(3))
        A /= A.sum(1, keepdims=True); B /= B.sum(1, keepdims=True); C /= C.sum(1, keepdims=True)
        for _ in range(iters):
            J = w[:, None, None, None] * A[:, :, None, None] * B[:, None, :, None] * C[:, None, None, :]
            M = J.sum(0)
            R = np.where(M > 0, J / np.where(M > 0, M, 1), 0) * T
            w = R.sum((1, 2, 3))
            mass = np.maximum(w, 1e-300)[:, None]
            A, B, C = R.sum((2, 3)) / mass, R.sum((1, 3)) / mass, R.sum((1, 2)) / mass
        M = (w[:, None, None, None] * A[:, :, None, None] * B[:, None, :, None] * C[:, None, None, :]).sum(0)
        best = min(best, float((T[sup] * np.log2(T[sup] / np.maximum(M[sup], 1e-300))).sum()))
    return best

rng = np.random.default_rng(20261202)
iters, restarts = int(sys.argv[1]), int(sys.argv[2])
for kind, ks in (("triangle", range(1, 10)), ("shared-bit", range(1, 4))):
    print(kind, [(k, round(best_kl(table(kind), k, iters, restarts, rng), 6)) for k in ks])
