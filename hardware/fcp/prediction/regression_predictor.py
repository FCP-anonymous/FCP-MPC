"""Lightweight learned pedestrian predictor (ego-frame regression), numpy only.

Drop-in alternative to :class:`fcp.prediction.linear_predictor.LinearPredictor`
with the same call interface::

    predictor = RegressionPredictor()                  # default weights file
    pred = predictor(tracking_result)                  # {id: (H, 2) future xy}

Model:

* history of the last ``k`` positions (``k = min(len(track), k_max)``),
  translated so the current position is the origin and rotated so the
  end-to-end history displacement points along +x (translation- and
  rotation-normalised "ego" frame; mirror-symmetric by training-time
  augmentation),
* a fixed feature map of that normalised history (``lin`` raw coordinates,
  ``poly2`` + pairwise products, ``rff`` + random Fourier features, ``kin``
  + speed / turn-rate products),
* one ridge (or tiny MLP) map per history length ``k`` from features to the
  ``H`` future displacements in the same frame, rotated/translated back.

``k = 1`` (a track seen once) predicts the constant position, like the
deployed predictor's short-history fallback.  Unlike ``LinearPredictor`` (which
needs ``history_len + 2 = 10`` positions before it extrapolates), tracks with
2..9 positions get a real forecast from their own per-``k`` model.

Inference is a few small matrix products for all agents at once, batched per
history length; no torch, deterministic.  Weights live in a small ``.npz``
under ``fcp/prediction/weights/`` written by
``python -m fcp.tools.train_regression_predictor``.

The deployed pipeline does NOT use this module (add-only).  If it is ever
wired in, the CP cache must be rebuilt with the same predictor, because the
cache calibrates the residual of whatever predictor produced it.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'weights', 'regression_predictor.npz')

_EPS_HEADING = 1e-3   # [m] below this end-to-end displacement, keep identity rotation


# ---------------------------------------------------------------------------
# Ego-frame normalisation and features (shared by training and inference)
# ---------------------------------------------------------------------------

def ego_frame(hist: np.ndarray):
    """hist (N, k, 2) world positions, oldest first, last = current.

    Returns ``(z, origin, R)``: ``z`` (N, 2(k-1)) the earlier positions in the
    ego frame (current position dropped: it is the origin), ``origin`` (N, 2)
    and ``R`` (N, 2, 2) with ``ego = (world - origin) @ R`` and
    ``world = origin + ego @ R^T``.
    """
    hist = np.asarray(hist, dtype=np.float64)
    origin = hist[:, -1, :]
    d = origin - hist[:, 0, :]
    n = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
    ok = n > _EPS_HEADING
    nn = np.where(ok, n, 1.0)
    c = np.where(ok, d[:, 0] / nn, 1.0)
    s = np.where(ok, d[:, 1] / nn, 0.0)
    R = np.empty((hist.shape[0], 2, 2))
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    dx = hist[:, :-1, 0] - origin[:, 0:1]
    dy = hist[:, :-1, 1] - origin[:, 1:2]
    rel = np.empty((hist.shape[0], hist.shape[1] - 1, 2))
    rel[:, :, 0] = dx * c[:, None] + dy * s[:, None]      # (d @ R)[0]
    rel[:, :, 1] = -dx * s[:, None] + dy * c[:, None]     # (d @ R)[1]
    return rel.reshape(hist.shape[0], -1), origin, R


def to_world(y_ego: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """y_ego (N, H*2) ego-frame displacements -> (N, H, 2) world positions."""
    N = y_ego.shape[0]
    y = y_ego.reshape(N, -1, 2)
    c = R[:, 0, 0][:, None]
    s = R[:, 1, 0][:, None]
    out = np.empty_like(y)
    out[:, :, 0] = origin[:, 0:1] + y[:, :, 0] * c - y[:, :, 1] * s
    out[:, :, 1] = origin[:, 1:2] + y[:, :, 0] * s + y[:, :, 1] * c
    return out


def to_ego(fut: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """fut (N, H, 2) world positions -> (N, H*2) ego-frame displacements."""
    e = np.einsum('nhj,nji->nhi', fut - origin[:, None, :], R)
    return e.reshape(fut.shape[0], -1)


def _kin_features(z: np.ndarray, dt: float) -> np.ndarray:
    """Speed / turn-rate products of the ego history (k >= 3)."""
    N = z.shape[0]
    p = np.concatenate([z.reshape(N, -1, 2), np.zeros((N, 1, 2))], axis=1)  # (N,k,2)
    v = np.diff(p, axis=1) / dt                                            # (N,k-1,2)
    m = v.shape[1]
    half = max(1, m // 2)
    v1 = v[:, :half].mean(axis=1)
    v2 = v[:, -half:].mean(axis=1)
    spd = np.linalg.norm(v.mean(axis=1), axis=1)
    th1 = np.arctan2(v1[:, 1], v1[:, 0])
    th2 = np.arctan2(v2[:, 1], v2[:, 0])
    dth = np.angle(np.exp(1j * (th2 - th1)))                 # wrapped
    lag = max(1, m - half) * dt
    w = dth / lag
    a = (np.linalg.norm(v2, axis=1) - np.linalg.norm(v1, axis=1)) / lag
    return np.stack([spd, w, spd * w, spd * w * w, w * w, spd * spd, a, spd * a,
                     np.sin(dth) * spd, (1 - np.cos(dth)) * spd], axis=1)


def features(z: np.ndarray, spec: Dict, extra: Optional[Dict] = None) -> np.ndarray:
    """Feature map named by ``spec['kind']`` (+ standardisation stats/RFF
    params in ``extra``).  ``z`` is the ego history from :func:`ego_frame`."""
    kind = spec['kind']
    if kind in ('lin', 'mlp'):
        return z
    if kind == 'poly2':
        iu = np.triu_indices(z.shape[1])
        zs = z / spec.get('poly_scale', 1.0)
        return np.concatenate([z, (zs[:, :, None] * zs[:, None, :])[:, iu[0], iu[1]]], axis=1)
    if kind == 'rff':
        zs = (z - extra['z_mu']) / extra['z_sd']
        D = extra['rff_W'].shape[1]
        return np.concatenate([z, np.sqrt(2.0 / D) * np.cos(zs @ extra['rff_W'] + extra['rff_b'])],
                              axis=1)
    if kind == 'kin':
        return np.concatenate([z, _kin_features(z, spec['dt'])], axis=1)
    raise ValueError('unknown feature kind %r' % kind)


# ---------------------------------------------------------------------------
# Per-history-length model
# ---------------------------------------------------------------------------

class KModel:
    """One fitted map for a fixed history length ``k`` (features -> 2H)."""

    def __init__(self, spec: Dict, arrays: Dict[str, np.ndarray]):
        self.spec = spec
        self.a = arrays

    def predict_ego(self, z: np.ndarray) -> np.ndarray:
        a = self.a
        if self.spec['kind'] == 'mlp':
            h = (z - a['x_mu']) / a['x_sd']
            n_layers = int(self.spec['n_layers'])
            for i in range(n_layers):
                h = h @ a['W%d' % i] + a['b%d' % i]
                if i < n_layers - 1:
                    h = np.maximum(h, 0.0)
            return h * a['y_sd'] + a['y_mu']
        X = features(z, self.spec, a)
        return ((X - a['x_mu']) / a['x_sd']) @ a['W'] + a['b']


def save_models(path: str, models: Dict[int, KModel], meta: Dict) -> None:
    flat = {}
    specs = {}
    for k, m in models.items():
        specs[str(k)] = m.spec
        for name, arr in m.a.items():
            flat['k%d__%s' % (k, name)] = np.asarray(arr, dtype=np.float64)
    meta = dict(meta)
    meta['specs'] = specs
    flat['__meta__'] = np.frombuffer(json.dumps(meta).encode('utf-8'), dtype=np.uint8)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **flat)
    os.replace(tmp, path)


def load_models(path: str):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f['__meta__']).decode('utf-8'))
        arrays: Dict[int, Dict[str, np.ndarray]] = {}
        for key in f.files:
            if key == '__meta__':
                continue
            kk, name = key.split('__', 1)
            arrays.setdefault(int(kk[1:]), {})[name] = f[key]
    models = {int(k): KModel(spec, arrays[int(k)]) for k, spec in meta['specs'].items()}
    return models, meta


# ---------------------------------------------------------------------------
# Predictor (same interface as LinearPredictor)
# ---------------------------------------------------------------------------

class RegressionPredictor:
    """``__call__(tracking_result) -> {id: (prediction_len, 2)}``.

    ``tracking_result`` maps object id -> (T, 2+) array of past positions
    (oldest first, last = current), exactly what ``LinearPredictor`` takes.
    """

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS,
                 prediction_len: Optional[int] = None, dt: Optional[float] = None):
        self.models, self.meta = load_models(weights_path)
        self.k_max = int(self.meta['k_max'])
        H = int(self.meta['horizon'])
        if prediction_len is not None and int(prediction_len) > H:
            raise ValueError('weights predict %d steps, %d requested' % (H, prediction_len))
        if dt is not None and abs(float(dt) - float(self.meta['dt'])) > 1e-9:
            raise ValueError('weights trained at dt=%.3f, runner dt=%.3f'
                             % (self.meta['dt'], dt))
        self._prediction_len = int(prediction_len or H)

    def predict_batch(self, hist: np.ndarray) -> np.ndarray:
        """hist (N, k, 2) with a common k -> (N, H, 2)."""
        k = hist.shape[1]
        H = self._prediction_len
        if k <= 1 or k not in self.models:
            return np.repeat(hist[:, -1:, :], H, axis=1)
        z, origin, R = ego_frame(hist)
        y = self.models[k].predict_ego(z)
        return to_world(y, origin, R)[:, :H, :]

    def __call__(self, tracking_result):
        out = {}
        groups: Dict[int, list] = {}
        for obj_id, t in tracking_result.items():
            t = np.asarray(t, dtype=np.float64)[:, :2]
            if t.shape[0] == 0:
                continue
            k = min(t.shape[0], self.k_max)
            groups.setdefault(k, []).append((obj_id, t[-k:]))
        for k, items in groups.items():
            pred = self.predict_batch(np.stack([h for _, h in items], axis=0))
            for (obj_id, _), p in zip(items, pred):
                out[obj_id] = p
        return out
