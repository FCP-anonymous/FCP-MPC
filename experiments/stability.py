"""Measures of how well a basis fitted on one set of residual fields carries over to another set (used by the early-to-late tests)."""
import numpy as np

ALPHA = 0.10
KEYS = ("capture", "affinity", "angle", "eps_up", "eps_code", "eps_abs", "mean_shift")


def pca(X, p):
    """Exact PCA through the Gram matrix (n << D). Returns mean (D,), basis (p, D), explained-variance ratio."""
    m = X.mean(axis=0); Xc = (X - m).astype(np.float64)
    w, U = np.linalg.eigh(Xc @ Xc.T); w, U = np.clip(w[::-1], 0, None), U[:, ::-1]
    return m.astype(np.float64), (U[:, :p].T @ Xc) / np.sqrt(w[:p])[:, None], float(w[:p].sum() / w.sum())


def compare(A, B, p=5):
    """Basis of A applied to B: captured variance relative to B's own basis, principal angles, ratio of the projection slacks, mean shift."""
    mA, PA, _ = pca(A, p); mB, PB, evB = pca(B, p)
    cos = np.clip(np.linalg.svd(PA @ PB.T, compute_uv=False), 0.0, 1.0)
    Bc = B.astype(np.float64) - mB; ev_cross = float(np.sum((Bc @ PA.T) ** 2) / np.sum(Bc ** 2))

    def eps(X):
        Xc = X.astype(np.float64) - mA; r = Xc - (Xc @ PA.T) @ PA; q = 1 - ALPHA / 2          # projection residual under A's mean and basis
        return [float(np.quantile(np.max(np.maximum(r, 0), axis=1), q)), float(np.quantile(np.max(np.maximum(-r, 0), axis=1), q)),
                float(np.quantile(np.max(np.abs(r), axis=1), q))]
    eA, eB = eps(A), eps(B)
    return dict(capture=ev_cross / evB, ev_cross=ev_cross, ev_own=evB, cos=cos.tolist(), affinity=float(np.sqrt(np.mean(cos ** 2))),
                angle=float(np.degrees(np.arccos(cos.min()))), eps_up=eB[0] / eA[0], eps_code=eB[1] / eA[1], eps_abs=eB[2] / eA[2],
                eps_up_m=eB[0], eps_code_m=eB[1], eps_abs_m=eB[2], mean_shift=float(np.linalg.norm(mA - mB) / np.linalg.norm(B.std(axis=0))))


def block_halves(n, block, rng):
    """Random split into two halves by contiguous blocks (reference without temporal drift)."""
    starts = np.arange(0, n, block); pick = rng.permutation(starts.size) < starts.size // 2; inA = np.zeros(n, bool)
    for s, a in zip(starts, pick):
        inA[s:s + block] = a
    return inA
