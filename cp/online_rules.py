"""Online rules for the scalar radius multiplier c_t of the adaptive variants (the closed-loop runs use "aci").
Each rule keeps one scalar per horizon index, is fed err = 1[a > c] and the required multiplier a, and returns c via value().
    aci        c += gamma (err - alpha)                               Gibbs & Candes 2021
    ogd-decay  c += gamma t^(-1/2-eps) (err - alpha)                  Angelopoulos, Barber & Bates 2024
    sf-ogd     c += gamma (err - alpha) / sqrt(sum (err - alpha)^2)   Bhatnagar et al. 2023
    pid        quantile scorecaster + P term + saturating integrator  Angelopoulos, Candes & Tibshirani 2023
    dtaci      exponentially weighted ACI experts                     Gibbs & Candes 2024
    window     (1 - alpha) quantile of the last W values of a         sliding-window split conformal
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


class _Rule:
    def __init__(self, alpha: float, c0: float = 1.0, lim: Tuple[float, float] = (0.2, 5.0)):
        self.alpha, self.c, self.lim = float(alpha), float(c0), (float(lim[0]), float(lim[1]))

    def value(self) -> float:
        return self.c

    def _clip(self, c: float) -> float:
        return float(np.clip(c, self.lim[0], self.lim[1]))

    def update(self, err: float, a: float) -> None:      # pragma: no cover
        raise NotImplementedError


class ACI(_Rule):
    def __init__(self, alpha, gamma=0.05, **kw):
        super().__init__(alpha, **kw)
        self.gamma = float(gamma)

    def update(self, err, a):
        self.c = self._clip(self.c + self.gamma * (err - self.alpha))


class DecayOGD(_Rule):
    def __init__(self, alpha, gamma=0.5, eps=0.1, **kw):
        super().__init__(alpha, **kw)
        self.gamma, self.eps, self.t = float(gamma), float(eps), 0

    def update(self, err, a):
        self.t += 1
        self.c = self._clip(self.c + self.gamma * self.t ** (-0.5 - self.eps) * (err - self.alpha))


class ScaleFreeOGD(_Rule):
    def __init__(self, alpha, gamma=0.5, **kw):
        super().__init__(alpha, **kw)
        self.gamma, self.g2 = float(gamma), 0.0

    def update(self, err, a):
        g = err - self.alpha
        self.g2 += g * g
        self.c = self._clip(self.c + self.gamma * g / np.sqrt(self.g2))


class PID(_Rule):
    """c_{t+1} = qhat_{t+1} + Kp (err_t - alpha) + Ki tan(I_t log t / (t Csat)),  I_t = sum_{s<=t}(err_s - alpha),
    qhat = running (1-alpha)-quantile of the last W required multipliers (scorecaster)."""

    def __init__(self, alpha, kp=0.1, ki=0.1, csat=2.0, window=60, **kw):
        super().__init__(alpha, **kw)
        self.kp, self.ki, self.csat, self.W = float(kp), float(ki), float(csat), int(window)
        self.c0, self.I, self.t, self.hist = self.c, 0.0, 0, []

    def update(self, err, a):
        self.t += 1
        e = err - self.alpha
        self.I += e
        self.hist = (self.hist + [float(min(a, self.lim[1]))])[-self.W:]
        t = max(self.t, 2)
        integ = self.ki * np.tan(np.clip(self.I * np.log(t) / (t * self.csat), -1.5, 1.5))
        base = float(np.quantile(self.hist, 1 - self.alpha)) if len(self.hist) >= 10 else self.c0
        self.c = self._clip(base + self.kp * e + integ)


class DtACI(_Rule):
    def __init__(self, alpha, gammas: Sequence[float] = (0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512),
                 interval=500, **kw):
        super().__init__(alpha, **kw)
        self.ex = [ACI(alpha, g, c0=self.c, lim=self.lim) for g in gammas]
        K = len(self.ex)
        self.w = np.ones(K) / K
        self.sigma = 1.0 / (2 * interval)
        self.eta = 2.0 * np.sqrt(3.0 / interval * np.log(K * interval))

    def value(self):
        return self._clip(float(np.dot(self.w, [e.value() for e in self.ex])))

    def update(self, err, a):
        a = float(min(a, self.lim[1]))
        cs = np.array([e.value() for e in self.ex])
        diff = a - cs
        loss = np.where(diff >= 0, (1 - self.alpha) * diff, -self.alpha * diff)      # pinball loss of each expert
        wb = self.w * np.exp(-self.eta * loss)
        wb /= wb.sum()
        self.w = (1 - self.sigma) * wb + self.sigma / len(wb)
        for e, c in zip(self.ex, cs):
            e.update(1.0 if a > c else 0.0, a)


class SlidingWindow(_Rule):
    """Split conformal on a sliding calibration window: c = the ceil((n+1)(1-alpha))-th smallest of the last
    n <= W required multipliers (the offline value c0 is kept until `min_n` values have matured)."""

    def __init__(self, alpha, window=40, min_n=10, **kw):
        super().__init__(alpha, **kw)
        self.W, self.min_n, self.buf = int(window), int(min_n), []

    def update(self, err, a):
        self.buf = (self.buf + [float(min(a, self.lim[1]))])[-self.W:]
        n = len(self.buf)
        if n < self.min_n:
            return
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        self.c = self._clip(np.sort(self.buf)[k - 1] if k <= n else self.lim[1])


RULE_NAMES = ("aci", "ogd-decay", "sf-ogd", "pid", "dtaci", "window")


def make_rule(name: str, alpha: float, lim: Tuple[float, float] = (0.2, 5.0), c0: float = 1.0,
              gamma: Optional[float] = None, window: Optional[int] = None) -> _Rule:
    """`gamma` / `window` override the rule's default step size / window length when given."""
    name = str(name).lower()
    kw = dict(c0=c0, lim=lim)
    g = {} if gamma is None else {"gamma": float(gamma)}
    w = {} if window is None else {"window": int(window)}
    if name == "aci":
        return ACI(alpha, **g, **kw)
    if name == "ogd-decay":
        return DecayOGD(alpha, **g, **kw)
    if name == "sf-ogd":
        return ScaleFreeOGD(alpha, **g, **kw)
    if name == "pid":
        return PID(alpha, **w, **kw)
    if name == "dtaci":
        return DtACI(alpha, **kw)
    if name == "window":
        return SlidingWindow(alpha, **w, **kw)
    raise ValueError(f"unknown online rule '{name}'; available: {RULE_NAMES}")
