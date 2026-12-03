from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import numpy as np
from joblib import Parallel, delayed
from numpy.linalg import slogdet
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from scipy.optimize import brentq

# NOTE (hardware port): this file is the paper's canonical FCP core
# (cp/functional_cp.py of the simulation code). The envelope is the EXACT Eq.(19)
# support function over the union of GMM ellipsoids (support_envelope_flat /
# envelope_width). Two extras beyond the paper file are appended for the
# hardware codebase: the conformal_{upper,lower}_quantile helpers (imported by
# fcp/tools/calibrate_hw_cp.py) and the module-level envelope_width() used by
# the controller and the AFCP module.


# ==============================================================================
# 0) Config / parameter containers
# ==============================================================================

@dataclass
class CPConfig:
    """
    Configuration for functional CP with PCA+GMM using the EXACT max-score
    decomposition (Lei-Rinaldo-Wasserman Eq. (8)-(9)). The Eq. (7)
    delta-refinement is not used (Eq. (9) is already exact for the
    max-component score; cf. LRW Remark 3.2).

    Notes
    -----
    - alpha_total is the overall miscoverage budget. If split_alpha=True,
      we use Bonferroni: alpha_eps = alpha_total/2, alpha_gmm = alpha_total/2
      to keep the final guarantee interpretation cleaner.
    """
    p_base: int = 3
    K: int = 4
    alpha_total: float = 0.05
    test_size: float = 0.30
    random_state: int = 0
    n_jobs: int = 1
    backend: str = "loky"

    # If True, split the budget by Bonferroni: alpha_gmm = alpha_eps =
    # alpha_total/2 (combined band covers at 1-alpha, but conservative). If
    # False, each of the two conformal steps uses the full alpha (tighter;
    # combined worst-case union is 1-2*alpha, with the empirical combined
    # coverage validated to track 1-alpha).
    split_alpha: bool = False

    # Conformalize the projection-residual slack epsilon (= Quantile_{1-alpha}
    # of the sup-norm truncation ||S - Pi_p S||) so the envelope covers the FULL
    # field, not just its projection. Kept True: epsilon is the term that makes
    # the full-field guarantee rigorous; it is data-determined (~1.0 here) and
    # cannot be shrunk by fiat without breaking validity. Set False to drop it
    # -> only the projected field is covered (LRW Prop 3.1), tighter but a
    # weaker (projection-only) claim.
    proj_residual: bool = True

    # numerical stability
    cov_jitter: float = 1e-8

    # Optional explicit train/calibration masks over the N samples
    # (e.g. a time-block split). None = the random
    # train_test_split above (byte-identical). Given, they replace that split
    # for the GMM / lambda / epsilon; the PCA still sees all N samples.
    train_mask: Optional[np.ndarray] = None
    cal_mask: Optional[np.ndarray] = None

    # Guards on the fit (2026-11-14). All default off = byte-identical. Every one is decided
    # from the training split only and applied BEFORE lambda is calibrated,
    # so split-conformal validity is unchanged (Lemma "training-side
    # modifications"):
    #  * min_component_count: drop GMM components with pi_k * n_train below
    #    it, renormalise the weights (low-count components = needle ellipsoids);
    #  * cov_floor_kappa: scale-aware eigenvalue floor Sigma_k >= kappa * G,
    #    G = covariance of the training coefficients (generalized eigenvalues
    #    of (Sigma_k, G) raised to kappa);
    #  * gmm_n_init: EM restarts, best training likelihood kept (sklearn n_init).
    min_component_count: Optional[float] = None
    cov_floor_kappa: Optional[float] = None
    gmm_n_init: int = 1


@dataclass
class CPStepParameters:
    """
    Offline parameter set Theta_i for the parametric functional upper envelope
    U_i(x) (cf. Eq. (24) and the paragraph "Offline parameterization").

    We cache the full offline parameter set
        Theta_i = ( phi_i, eps_i, { mu_{k,i}, Sigma_{k,i}, r_{k,i} }_{k=1}^K ),

    where:
    - phi_i      : projection basis (defining the operator Pi_{p_i}),
                   represented in discretized form by `phi_basis`
                   (e.g., PCA components learned from residuals at step i);
    - eps_i      : projection/reconstruction slack satisfying
                   || S_{t+i|t} - Pi_{p_i} S_{t+i|t} ||_inf <= eps_i;
    - mu_{k,i}   : mean vector of the k-th Gaussian component in coeff space;
    - Sigma_{k,i}: covariance matrix of the k-th Gaussian component;
    - r_{k,i}    : calibrated ellipsoidal radius associated with component k.

    These parameters jointly define the conformal upper envelope
        U_i(x) = eps_i + max_k { mu_{k,i}^T phi_i(x)
                                 + r_{k,i} ( phi_i(x)^T Sigma_{k,i} phi_i(x) )^{1/2} }.
    """

    # horizon index i (time-to-go)
    t_idx: int

    # discretized projection basis phi_i:
    # shape (p_i, D), where each row corresponds to a basis function phi_{i,j}
    phi_basis: np.ndarray

    # PCA mean vector used for coefficient projection, shape (D,)
    mean: np.ndarray

    # projection slack eps_i (L_infty reconstruction error bound)
    epsilon: float

    # Upper-quantile coefficient vector (length = p_eff) -- LEGACY box surrogate,
    # retained only for backward compatibility; the envelope is the support
    # function below.
    coeff_upper: np.ndarray

    # effective projection dimension p_i
    p_eff: int

    # --- LRW support-function parameters (the actual envelope) ---
    means: Optional[np.ndarray] = None     # (K, p_eff)          GMM means mu_k
    sigmas: Optional[np.ndarray] = None    # (K, p_eff, p_eff)   covariances (+jitter)
    radii: Optional[np.ndarray] = None     # (K,)                radii r_{k,i}(lambda)
    weights: Optional[np.ndarray] = None   # (K,)                mixture weights pi_k
    log_norm: Optional[np.ndarray] = None  # (K,)                log norm const of N(mu_k,Sigma_k)
    lam: float = 0.0                        # conformal density level lambda_i


# ==============================================================================
# Conformal finite-sample quantile helpers.
# Not used by the paper fit above (which uses np.quantile), but imported by
# fcp/tools/calibrate_hw_cp.py -- kept here so that legacy path still resolves.
# ==============================================================================

def conformal_upper_quantile(vals: np.ndarray, alpha: float, what: str = "") -> float:
    """
    Quantile_{1-alpha}({vals} U {+inf}) via order statistics:
    the ceil((n+1)(1-alpha))-th smallest value.

    If ceil((n+1)(1-alpha)) > n the exact split-CP bound is +inf; a warning is
    raised and max(vals) is returned instead (only valid at level 1/(n+1)),
    so the pipeline keeps running on thin calibration sets.
    """
    v = np.sort(np.asarray(vals, dtype=np.float64).reshape(-1))
    n = v.size
    if n == 0:
        raise ValueError(f"Empty calibration set for {what or 'upper quantile'}.")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        warnings.warn(
            f"[conformal_upper_quantile:{what}] n_cal={n} is too small for "
            f"alpha={alpha:.4f} (need n >= {int(math.ceil(1.0 / alpha)) - 1}); "
            "falling back to max(vals), which is only valid at level 1/(n+1)."
        )
        return float(v[-1])
    return float(v[k - 1])


def conformal_lower_quantile(vals: np.ndarray, alpha: float, what: str = "") -> float:
    """
    Quantile_{alpha}({vals} U {-inf}) via order statistics: with
    m = ceil(alpha*(n+1)), the m-th smallest of the augmented set is -inf for
    m == 1 and vals_(m-1) otherwise.

    For m == 1 the exact split-CP threshold is -inf (cover everything); a
    warning is raised and min(vals) is returned instead.
    """
    v = np.sort(np.asarray(vals, dtype=np.float64).reshape(-1))
    n = v.size
    if n == 0:
        raise ValueError(f"Empty calibration set for {what or 'lower quantile'}.")
    m = int(math.ceil(alpha * (n + 1)))
    if m <= 1:
        warnings.warn(
            f"[conformal_lower_quantile:{what}] n_cal={n} is too small for "
            f"alpha={alpha:.4f} (need n >= {int(math.ceil(2.0 / alpha)) - 1}); "
            "falling back to min(vals), which is only valid at level 2/(n+1)."
        )
        return float(v[0])
    return float(v[m - 2])


# ==============================================================================
# 1) UNUSED: LRW Eq. (7) delta-refinement (QCQP-based eta(c) and delta_ks).
#    Kept for reference only -- the envelope uses the EXACT Eq. (9) max-score
#    decomposition below, so these are never called (cf. LRW Remark 3.2).
# ==============================================================================

def _log_norm_const(Sigma: np.ndarray, p: int) -> float:
    sign, logdet = slogdet(Sigma)
    if sign <= 0:
        raise ValueError("Covariance not PD (slogdet sign<=0).")
    return 0.5 * (p * np.log(2.0 * np.pi) + logdet)

def _gauss_pdf(x: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> float:
    # stable log form
    p = mu.shape[0]
    diff = x - mu
    sol = np.linalg.solve(Sigma, diff)
    quad = float(diff.T @ sol)
    return float(np.exp(-0.5 * quad - _log_norm_const(Sigma, p)))

def _R2_from_c(c: float, Sigma_s: np.ndarray, p: int) -> float:
    """
    phi_s(x) >= c  <=>  (x-mu_s)^T Sigma_s^{-1} (x-mu_s) <= R^2(c)
    R^2(c) = -2 log( c (2pi)^(p/2) |Sigma_s|^(1/2) ).
    """
    if c <= 0:
        return np.inf
    logZs = _log_norm_const(Sigma_s, p)
    val = -2.0 * (np.log(c) + logZs)
    # if c is larger than peak density, val<0; treat as infeasible => R2=0
    return float(max(0.0, val))

def _qcqp_min_mahalanobis(
    mu_k: np.ndarray,
    Sigma_k: np.ndarray,
    mu_s: np.ndarray,
    Sigma_s: np.ndarray,
    R2: float,
) -> Tuple[np.ndarray, float]:
    """
    Solve QCQP:
        minimize   (x-mu_k)^T Sigma_k^{-1} (x-mu_k)
        subject to (x-mu_s)^T Sigma_s^{-1} (x-mu_s) <= R2

    Use KKT with 1D Lagrange multiplier lam:
        x(lam) = (A + lam B)^{-1}(A mu_k + lam B mu_s)
        A = Sigma_k^{-1}, B = Sigma_s^{-1}

    Returns: (x_star, dmin2)
    """
    p = mu_k.shape[0]

    # Precompute A and B once for this pair (p is small)
    A = np.linalg.solve(Sigma_k, np.eye(p))
    B = np.linalg.solve(Sigma_s, np.eye(p))

    # feasibility of x=mu_k
    diff0 = mu_k - mu_s
    g0 = float(diff0.T @ B @ diff0)
    if g0 <= R2 + 1e-12:
        return mu_k.copy(), 0.0

    def x_of_lam(lam: float) -> np.ndarray:
        M = A + lam * B
        rhs = A @ mu_k + lam * (B @ mu_s)
        return np.linalg.solve(M, rhs)

    def g(lam: float) -> float:
        x = x_of_lam(lam)
        d = x - mu_s
        return float(d.T @ B @ d - R2)

    # bracket lam: g(0)>0, g(inf)-> -R2 < 0
    lo, hi = 0.0, 1.0
    ghi = g(hi)
    it = 0
    while ghi > 0.0 and it < 60:
        hi *= 2.0
        ghi = g(hi)
        it += 1
    if ghi > 0.0:
        # fallback: conservative (rare)
        x = mu_s.copy()
        d = x - mu_k
        dmin2 = float(d.T @ A @ d)
        return x, dmin2

    lam_star = brentq(g, lo, hi, maxiter=200)
    x_star = x_of_lam(lam_star)
    dk = x_star - mu_k
    dmin2 = float(dk.T @ A @ dk)
    return x_star, dmin2

def _eta_of_c_QCQP(
    c: float,
    mu_k: np.ndarray,
    Sigma_k: np.ndarray,
    mu_s: np.ndarray,
    Sigma_s: np.ndarray,
) -> float:
    """
    eta(c) = sup_x phi_k(x) s.t. phi_s(x) >= c.

    Convert constraint to ellipsoid via R^2(c), then solve QCQP.
    """
    p = mu_k.shape[0]
    # infeasible if c > peak_s
    peak_s = _gauss_pdf(mu_s, mu_s, Sigma_s)
    if c <= 0:
        return _gauss_pdf(mu_k, mu_k, Sigma_k)
    if c > peak_s:
        return 0.0

    R2 = _R2_from_c(c, Sigma_s, p)
    if not np.isfinite(R2):
        return _gauss_pdf(mu_k, mu_k, Sigma_k)

    x_star, dmin2 = _qcqp_min_mahalanobis(mu_k, Sigma_k, mu_s, Sigma_s, R2)
    # phi_k(x_star)
    logphi = -0.5 * dmin2 - _log_norm_const(Sigma_k, p)
    return float(np.exp(logphi))

def _delta_ks_LRW(
    pi_k: float, mu_k: np.ndarray, Sigma_k: np.ndarray,
    pi_s: float, mu_s: np.ndarray, Sigma_s: np.ndarray,
    eta_cache: Optional[Dict[Tuple[int, int, float], float]] = None,
    cache_key: Optional[Tuple[int, int]] = None,
) -> float:
    """
    delta_ks = sup_x min(pi_k phi_k(x), pi_s phi_s(x)).

    Trivial case:
      if pi_s phi_s(mu_s) <= pi_k phi_k(mu_s),
      then delta_ks = pi_s phi_s(mu_s).

    Otherwise solve for c* in (0, peak_s] such that
      pi_k * eta(c*) = pi_s * c*
    and delta_ks = pi_s * c*.
    """
    peak_s = _gauss_pdf(mu_s, mu_s, Sigma_s)
    val_at_mu_s = pi_s * peak_s
    other_at_mu_s = pi_k * _gauss_pdf(mu_s, mu_k, Sigma_k)

    if val_at_mu_s <= other_at_mu_s:
        return float(val_at_mu_s)

    def eta(c: float) -> float:
        if eta_cache is None or cache_key is None:
            return _eta_of_c_QCQP(c, mu_k, Sigma_k, mu_s, Sigma_s)
        # quantize c a bit to make cache effective but safe
        cq = float(np.float64(c))
        key = (cache_key[0], cache_key[1], cq)
        if key in eta_cache:
            return eta_cache[key]
        v = _eta_of_c_QCQP(cq, mu_k, Sigma_k, mu_s, Sigma_s)
        eta_cache[key] = v
        return v

    def h(c: float) -> float:
        return pi_k * eta(c) - pi_s * c

    # bracket root on (0, peak_s]
    c_hi = peak_s
    c_lo = peak_s * 1e-12
    f_lo = h(c_lo)
    f_hi = h(c_hi)

    # should be f_lo>0, f_hi<0 in non-trivial case; handle corner numerics
    if f_lo < 0:
        return float(val_at_mu_s)
    if f_hi > 0:
        # rare numerical; fall back conservatively
        return float(val_at_mu_s)

    c_star = brentq(h, c_lo, c_hi, maxiter=200)
    return float(pi_s * c_star)

def compute_deltas_LRW_QCQP(
    pis: np.ndarray,
    mus: np.ndarray,
    sigmas: np.ndarray,
    jitter: float = 1e-8,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Compute delta_k = sum_{s!=k} delta_{ks} using LRW QCQP refinement.
    delta_k depends only on mixture parameters, not on lambda.
    """
    pis = np.asarray(pis, dtype=float)
    mus = np.asarray(mus, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    K = int(len(pis))
    p = int(mus.shape[1])

    # stabilize covariances
    sig = sigmas.copy()
    for k in range(K):
        sig[k] = sig[k] + jitter * np.eye(p)

    deltas = np.zeros(K, dtype=np.float64)
    eta_cache: Optional[Dict[Tuple[int, int, float], float]] = {} if use_cache else None

    for k in range(K):
        for s in range(K):
            if s == k:
                continue
            deltas[k] += _delta_ks_LRW(
                float(pis[k]), mus[k], sig[k],
                float(pis[s]), mus[s], sig[s],
                eta_cache=eta_cache,
                cache_key=(k, s) if use_cache else None,
            )
    return deltas.astype(np.float32)


def _weighted_log_prob(X: np.ndarray, weights: np.ndarray, means: np.ndarray,
                       sigmas: np.ndarray) -> np.ndarray:
    """log(pi_k N(x; mu_k, Sigma_k)) for every row of X and component k (N, K)."""
    X = np.asarray(X, dtype=np.float64)
    N, p = X.shape
    out = np.empty((N, len(weights)), dtype=np.float64)
    for k in range(len(weights)):
        L = np.linalg.cholesky(np.asarray(sigmas[k], dtype=np.float64))
        z = np.linalg.solve(L, (X - means[k]).T)            # (p, N)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        out[:, k] = (math.log(max(float(weights[k]), 1e-300))
                     - 0.5 * (p * math.log(2.0 * math.pi) + logdet)
                     - 0.5 * np.sum(z * z, axis=0))
    return out


def _guard_mixture(weights, means, sigmas, Xi_train, min_count, kappa):
    """Issue-1 guards on a fitted mixture, from the training split only
    (CPConfig.min_component_count / cov_floor_kappa)."""
    weights = np.asarray(weights, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if min_count is not None:
        keep = weights * len(Xi_train) >= float(min_count)
        if not keep.any():
            keep[int(np.argmax(weights))] = True
        weights = weights[keep] / weights[keep].sum()
        means, sigmas = means[keep], sigmas[keep]
    if kappa is not None:
        p = Xi_train.shape[1]
        G = np.atleast_2d(np.cov(Xi_train, rowvar=False)) + 1e-12 * np.eye(p)
        L = np.linalg.cholesky(G)
        Li = np.linalg.inv(L)
        out = np.empty_like(sigmas)
        for k in range(len(sigmas)):
            W = Li @ sigmas[k] @ Li.T
            w, V = np.linalg.eigh(0.5 * (W + W.T))
            out[k] = L @ (V * np.maximum(w, float(kappa))) @ V.T @ L.T
            out[k] = 0.5 * (out[k] + out[k].T)
        sigmas = out
    return weights, means, sigmas


# ==============================================================================
# 2) Main class: PCA + GMM + exact Eq.(9) radii + functional support-function envelope
# ==============================================================================

class PCAGMMResidualCP:
    def __init__(self, cfg: CPConfig):
        self.cfg = cfg
        self._residuals: Optional[np.ndarray] = None
        self._HWD: Optional[Tuple[Optional[int], Optional[int], Optional[int]]] = None
        self._N: Optional[int] = None
        self._T_res: Optional[int] = None
        self._grid_shape: Optional[Tuple[int, ...]] = None


    def fit(self, residuals: np.ndarray) -> None:
        if residuals.ndim not in (3, 4, 5):
            raise ValueError("residuals must have ndim 3, 4, or 5.")
        self._residuals = residuals.astype(np.float32)

        if residuals.ndim == 5:
            N, T_res, nz, ny, nx = residuals.shape
            self._grid_shape = (int(nz), int(ny), int(nx))
        elif residuals.ndim == 4:
            N, T_res, H, W = residuals.shape
            self._grid_shape = (int(H), int(W))
        else:
            N, T_res, D = residuals.shape
            self._grid_shape = (int(D),)

        self._N = int(N)
        self._T_res = int(T_res)

    # ---------- core extraction ----------

    def _fit_gmm_exact(self, Xi_train: np.ndarray, K_val: int) -> GaussianMixture:
        return GaussianMixture(
            n_components=K_val,
            covariance_type="full",
            random_state=self.cfg.random_state,
            n_init=int(self.cfg.gmm_n_init),
        ).fit(Xi_train)

    def _fit_gmm_robust(self, Xi_train: np.ndarray) -> Tuple[GaussianMixture, int, bool]:
        K_init = int(min(self.cfg.K, len(Xi_train)))
        if K_init < 1:
            raise ValueError("Need at least one training sample to fit GMM.")

        try:
            return self._fit_gmm_exact(Xi_train, K_init), K_init, False
        except (ValueError, np.linalg.LinAlgError) as err:
            last_err = err

        Xi64 = np.asarray(Xi_train, dtype=np.float64)
        unique_count = int(np.unique(Xi64, axis=0).shape[0])
        K_max = max(1, min(K_init, unique_count if unique_count > 0 else 1))
        reg_base = max(float(self.cfg.cov_jitter), 1e-6)
        reg_candidates = tuple(sorted({reg_base, 1e-5, 1e-4, 1e-3}))

        for K_val in range(K_max, 0, -1):
            for reg_covar in reg_candidates:
                try:
                    gmm = GaussianMixture(
                        n_components=K_val,
                        covariance_type="full",
                        random_state=self.cfg.random_state,
                        reg_covar=reg_covar,
                        n_init=int(self.cfg.gmm_n_init),
                    ).fit(Xi64)
                    return gmm, K_val, True
                except (ValueError, np.linalg.LinAlgError) as err:
                    last_err = err

        raise last_err

    def _extract_params_for_idx(self, t_idx: int) -> CPStepParameters:
        self._assert_fitted()
        N, Yw, grid_shape, D = self._get_flat_view(t_idx)
        p_eff = int(min(self.cfg.p_base, N, D))

        # Bonferroni split: half the budget to the coefficient-region (GMM) band
        # and half to the projection-residual slack, so the combined band covers
        # at 1-alpha.
        if self.cfg.split_alpha:
            alpha_eps = self.cfg.alpha_total / 2.0
            alpha_gmm = self.cfg.alpha_total / 2.0
        else:
            alpha_eps = self.cfg.alpha_total
            alpha_gmm = self.cfg.alpha_total

        # 1) PCA projection
        pca = PCA(n_components=p_eff, svd_solver="randomized", random_state=self.cfg.random_state)
        scores = pca.fit_transform(Yw)             # (N, p_eff)
        phi_basis = pca.components_                # (p_eff, D)
        mean_vec = pca.mean_.astype(np.float32)

        # 2) reconstruction slack epsilon (L_infty across coordinates)
        Y_recon = pca.inverse_transform(scores)
        recon_errors = np.max(np.maximum(Y_recon - Yw, 0), axis=1)
        if self.cfg.cal_mask is not None:
            tm = np.asarray(self.cfg.train_mask, dtype=bool)
            cm = np.asarray(self.cfg.cal_mask, dtype=bool)
            if tm.shape != (N,) or cm.shape != (N,) or np.any(tm & cm):
                raise ValueError('train_mask/cal_mask must be disjoint (N,) bool masks')
            Xi_train, Xi_cal, err_cal = scores[tm], scores[cm], recon_errors[cm]
        else:
            Xi_train, Xi_cal, _, err_cal = train_test_split(
                scores, recon_errors,
                test_size=self.cfg.test_size,
                random_state=self.cfg.random_state
            )
        # Projection-residual slack epsilon: conformal sup-norm quantile of the
        # truncation, kept (proj_residual=True) so the envelope covers the full
        # field. With proj_residual=False it is dropped -> LRW projection band.
        epsilon = float(np.quantile(err_cal, 1.0 - alpha_eps)) if self.cfg.proj_residual else 0.0

        # 3) Fit GMM and choose lambda (density superlevel) via calibration.
        gmm, K_val, used_fallback = self._fit_gmm_robust(Xi_train)

        Xi_cal_eval = Xi_cal
        if used_fallback and Xi_cal_eval.dtype != gmm.means_.dtype:
            Xi_cal_eval = Xi_cal_eval.astype(gmm.means_.dtype, copy=False)

        weights = gmm.weights_
        means = gmm.means_
        sigmas = gmm.covariances_ + self.cfg.cov_jitter * np.eye(p_eff)
        if self.cfg.min_component_count is None and self.cfg.cov_floor_kappa is None:
            weighted_log_probs = gmm._estimate_weighted_log_prob(Xi_cal_eval)  # (N_cal, K)
        else:
            weights, means, sigmas = _guard_mixture(
                weights, means, sigmas, np.asarray(Xi_train, dtype=np.float64),
                self.cfg.min_component_count, self.cfg.cov_floor_kappa)
            K_val = len(weights)
            weighted_log_probs = _weighted_log_prob(
                np.asarray(Xi_cal, dtype=np.float64), weights, means, sigmas)
        max_log_weighted_probs = np.max(weighted_log_probs, axis=1)        # (N_cal,)

        lam = float(np.exp(np.quantile(max_log_weighted_probs, alpha_gmm)))

        rks = np.zeros(K_val, dtype=np.float32)
        log_norms = np.zeros(K_val, dtype=np.float64)
        for k in range(K_val):
            pi_k = float(weights[k])
            threshold_k = lam / max(pi_k, 1e-12)

            Sigma_k = sigmas[k]
            logZk = _log_norm_const(Sigma_k, p_eff)
            log_norms[k] = logZk

            val_log = math.log(max(threshold_k, 1e-300)) + logZk
            rk_sq = max(0.0, -2.0 * val_log)
            rks[k] = float(math.sqrt(rk_sq))

        # Legacy per-coordinate box vector (kept for backward compatibility only;
        # the envelope used everywhere is now the support function of
        # {mu_k, Sigma_k, r_k}).
        diag_std = np.sqrt(np.clip(np.diagonal(sigmas, axis1=1, axis2=2), 0.0, None))
        coeff_upper = np.max(
            means + rks[:, None] * diag_std,
            axis=0,
        ).astype(np.float32)

        return CPStepParameters(
            t_idx=t_idx,
            phi_basis=phi_basis.astype(np.float32),
            mean=mean_vec,
            epsilon=float(epsilon),
            coeff_upper=coeff_upper,
            p_eff=p_eff,
            means=np.asarray(means).astype(np.float32),
            sigmas=sigmas.astype(np.float32),
            radii=rks.astype(np.float32),
            weights=np.asarray(weights).astype(np.float32),
            log_norm=log_norms.astype(np.float32),
            lam=float(lam),
        )

    @staticmethod
    def support_envelope_flat(p: CPStepParameters) -> np.ndarray:
        """LRW support-function envelope on the (flattened) grid:
            U(x) = mean(x) + max_k { mu_k^T phi(x)
                                     + r_k (phi(x)^T Sigma_k phi(x))^{1/2} } + eps.
        Falls back to the legacy box form only if support-function params are
        absent. Returns a flat (D,) vector."""
        phi = np.asarray(p.phi_basis, dtype=np.float64)             # (pe, D)
        mean_vec = np.asarray(p.mean, dtype=np.float64).reshape(-1)  # (D,)
        eps = float(p.epsilon)
        if p.means is None or p.sigmas is None or p.radii is None:
            coeff = np.asarray(p.coeff_upper, dtype=np.float64).reshape(-1)
            return (mean_vec + phi.T @ coeff + eps).astype(np.float32)
        means = np.asarray(p.means, dtype=np.float64)              # (K, pe)
        sigmas = np.asarray(p.sigmas, dtype=np.float64)            # (K, pe, pe)
        radii = np.asarray(p.radii, dtype=np.float64)              # (K,)
        lin = means @ phi                                          # (K, D)
        M = np.einsum("kpq,qd->kpd", sigmas, phi)                  # (K, pe, D)
        quad = np.clip(np.einsum("pd,kpd->kd", phi, M), 0.0, None)  # (K, D)
        U_kd = lin + radii[:, None] * np.sqrt(quad)               # (K, D)
        return (mean_vec + U_kd.max(axis=0) + eps).astype(np.float32)

    def _compute_upper_for_idx(self, t_idx: int) -> np.ndarray:
        p = self._extract_params_for_idx(t_idx)
        grid_shape = self._extract_shapes()
        return self._unflatten(self.support_envelope_flat(p), grid_shape)

    # ---------- public APIs ----------

    def get_online_parameters_all(self) -> List[CPStepParameters]:
        self._assert_fitted()
        assert self._T_res is not None
        return Parallel(n_jobs=self.cfg.n_jobs, backend=self.cfg.backend)(
            delayed(self._extract_params_for_idx)(t) for t in range(self._T_res)
        )

    def precompute_all(self) -> np.ndarray:
        self._assert_fitted()
        assert self._T_res is not None
        results = Parallel(n_jobs=self.cfg.n_jobs, backend=self.cfg.backend)(
            delayed(self._compute_upper_for_idx)(t) for t in range(self._T_res)
        )
        return np.asarray(results, dtype=np.float32)

    # ---------- helpers ----------

    def _extract_shapes(self) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        if self._grid_shape is None:
            return tuple()
        return self._grid_shape

    def _get_flat_view(self, t_idx: int) -> Tuple[int, np.ndarray, Tuple[int, ...], int]:
        if self._residuals is None:
            raise RuntimeError("Call fit() before accessing data.")
        if self._N is None or self._T_res is None:
            raise RuntimeError("Invalid internal state.")
        if not (0 <= t_idx < self._T_res):
            raise IndexError(f"t_idx={t_idx} out of range [0, {self._T_res - 1}].")

        res = self._residuals
        N = self._N

        if res.ndim == 5:
            _, _, nz, ny, nx = res.shape
            D = int(nz * ny * nx)
            Yw = res[:, t_idx].reshape(N, D)
            return N, Yw, (int(nz), int(ny), int(nx)), D

        if res.ndim == 4:
            _, _, H, W = res.shape
            D = int(H * W)
            Yw = res[:, t_idx].reshape(N, D)
            return N, Yw, (int(H), int(W)), D

        # res.ndim == 3
        D = int(res.shape[2])
        Yw = res[:, t_idx]
        return N, Yw, (int(D),), D

    def _unflatten(self, vec: np.ndarray, grid_shape: Tuple[int, ...]) -> np.ndarray:
        if len(grid_shape) == 1:
            return vec
        # 2D: (H,W)
        if len(grid_shape) == 2:
            H, W = grid_shape
            return vec.reshape(H, W)
        # 3D: (nz,ny,nx)
        if len(grid_shape) == 3:
            nz, ny, nx = grid_shape
            return vec.reshape(nz, ny, nx)
        raise ValueError(f"Unsupported grid_shape: {grid_shape}")

    def _assert_fitted(self) -> None:
        if self._residuals is None or self._N is None or self._T_res is None:
            raise RuntimeError("PCAGMMResidualCP is not fitted. Call fit(residuals) first.")

    def precompute_all_from_params(self, params_list: List[CPStepParameters]) -> np.ndarray:
        self._assert_fitted()
        grid_shape = self._extract_shapes()

        def one(p: CPStepParameters) -> np.ndarray:
            return self._unflatten(self.support_envelope_flat(p), grid_shape)

        results = Parallel(n_jobs=self.cfg.n_jobs, backend=self.cfg.backend)(
            delayed(one)(p) for p in params_list
        )
        return np.asarray(results, dtype=np.float32)


# ==============================================================================
# 2b) Module-level envelope WIDTH (hardware controller / AFCP helper).
# ==============================================================================

def envelope_width(p: "CPStepParameters", phi_cols: Optional[np.ndarray] = None) -> np.ndarray:
    """Offline envelope WIDTH  W_i(x) = U_i(x) - mean_i(x)  at query cells.

    Exact paper Eq.(19) support function when the GMM component params are
    present (identical to ``support_envelope_flat`` minus the mean field):

        W_i(x) = eps_i + max_k [ mu_k^T phi(x) + r_k sqrt(phi(x)^T Sigma_k phi(x)) ].

    Falls back to the box-corner surrogate  phi(x)^T coeff_upper + eps  when the
    GMM params are absent (caches built before the exact-envelope change).

    phi_cols : (p_eff, M) basis evaluations at M cells; default ``p.phi_basis``
               (all D cells). Returns W of shape (M,), float32.
    """
    phi = np.asarray(p.phi_basis if phi_cols is None else phi_cols, dtype=np.float64)
    eps = float(p.epsilon)
    means = getattr(p, "means", None)
    sigmas = getattr(p, "sigmas", None)
    radii = getattr(p, "radii", None)
    if means is None or sigmas is None or radii is None:
        coeff = np.asarray(p.coeff_upper, dtype=np.float64).reshape(-1)
        return (phi.T @ coeff + eps).astype(np.float32)
    means = np.asarray(means, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    lin = means @ phi                                             # (K, M)
    M = np.einsum("kpq,qm->kpm", sigmas, phi)                     # (K, pe, M)
    quad = np.clip(np.einsum("pm,kpm->km", phi, M), 0.0, None)    # (K, M)
    W = eps + np.max(lin + radii[:, None] * np.sqrt(quad), axis=0)
    return W.astype(np.float32)


# ==============================================================================
# 3) Functional interface
# ==============================================================================

def compute_cp_upper_envelopes(
    residuals_train: np.ndarray,
    p_base: int,
    K: int,
    alpha: float,
    test_size: float,
    random_state: int,
    n_jobs: int,
    backend: str,
    *,
    cov_jitter: float = 1e-8,
) -> np.ndarray:
    """
    residuals_train: (N,T,H,W) or (N,T,D)
    returns: (T,H,W) or (T,D)
    """
    cfg = CPConfig(
        p_base=p_base,
        K=K,
        alpha_total=alpha,
        test_size=test_size,
        random_state=random_state,
        n_jobs=n_jobs,
        backend=backend,
        cov_jitter=cov_jitter,
    )
    model = PCAGMMResidualCP(cfg)
    model.fit(residuals_train)

    params = model.get_online_parameters_all()

    g_upper = model.precompute_all_from_params(params)
    return g_upper

def get_envelopes_function(
    residuals_train: np.ndarray,
    p_base: int,
    K: int,
    alpha: float,
    test_size: float,
    random_state: int,
    n_jobs: int,
    backend: str,
    *,
    cov_jitter: float = 1e-8,
    train_mask: Optional[np.ndarray] = None,
    cal_mask: Optional[np.ndarray] = None,
    min_component_count: Optional[float] = None,
    cov_floor_kappa: Optional[float] = None,
    gmm_n_init: int = 1,
) -> List[CPStepParameters]:
    """
    residuals_train: (N,T,H,W) or (N,T,D)
    train_mask / cal_mask: optional explicit split (e.g. a time-block split);
    None = random train_test_split (unchanged).
    returns: List[CPStepParameters]  (one per horizon index t_idx)
    """
    cfg = CPConfig(
        p_base=p_base,
        K=K,
        alpha_total=alpha,
        test_size=test_size,
        random_state=random_state,
        n_jobs=n_jobs,
        backend=backend,
        cov_jitter=cov_jitter,
        train_mask=train_mask,
        cal_mask=cal_mask,
        min_component_count=min_component_count,
        cov_floor_kappa=cov_floor_kappa,
        gmm_n_init=gmm_n_init,
    )
    model = PCAGMMResidualCP(cfg)
    model.fit(residuals_train)
    return model.get_online_parameters_all()

def get_envelopes_value_and_function(
    residuals_train: np.ndarray,
    p_base: int,
    K: int,
    alpha: float,
    test_size: float,
    random_state: int,
    n_jobs: int,
    backend: str,
    *,
    cov_jitter: float = 1e-8,
) -> Tuple[np.ndarray, List[CPStepParameters]]:
    cfg = CPConfig(
        p_base=p_base,
        K=K,
        alpha_total=alpha,
        test_size=test_size,
        random_state=random_state,
        n_jobs=n_jobs,
        backend=backend,
        cov_jitter=cov_jitter,
    )
    model = PCAGMMResidualCP(cfg)
    model.fit(residuals_train)

    params = model.get_online_parameters_all()

    g_upper = model.precompute_all_from_params(params)

    return g_upper, params
