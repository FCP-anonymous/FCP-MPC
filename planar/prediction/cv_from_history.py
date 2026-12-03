#!/usr/bin/env python3
"""Constant-velocity (CV) predictions for the ETH-UCY pipeline, built from the SAME pkl files
that carry the Trajectron++ predictions (predictions/{dataset}.pkl).

For every scene and every agent that has a Trajectron++ prediction, the CV forecast repeats the
last observed velocity (difference of the last two history points, dt = one frame):

    y_{t+h|t} = y_t + h * (y_t - y_{t-1}),   h = 1..H  (H = Trajectron++ horizon, 12)

The agent set, scene ids, `history` and `future` are copied unchanged, so a CV run differs from
the main run ONLY in the predictor (same calibration split, same evaluation windows, same MPC).

Usage:
    python prediction/cv_from_history.py                # writes predictions/cv/{eth,hotel,univ,zara1,zara2}.pkl
    python prediction/cv_from_history.py --datasets eth  # subset
"""
from __future__ import annotations
import os, argparse, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(os.path.dirname(HERE), "predictions")
OUT_DIR = os.path.join(PRED_DIR, "cv")
DATASETS = ["eth", "hotel", "univ", "zara1", "zara2"]


def cv_predictions_from_pkl(d: dict) -> dict:
    """Return a new dict {prediction, history, future} with CV predictions in place of Trajectron++."""
    pred_tpp, hist = d["prediction"], d["history"]
    out = {}
    n_agents = n_zero_vel = 0
    for sid, scene in pred_tpp.items():
        h_scene = hist.get(sid, {})
        p = {}
        for pid, tr in scene.items():
            H = int(np.asarray(tr).shape[0])
            a = np.asarray(h_scene.get(pid, []), dtype=np.float64)
            if a.ndim != 2 or a.shape[0] < 1:
                continue
            if a.shape[0] >= 2:
                v = a[-1] - a[-2]
            else:
                v = np.zeros(2); n_zero_vel += 1
            p[pid] = np.stack([a[-1] + (h + 1) * v for h in range(H)]).astype(np.float32)
            n_agents += 1
        out[sid] = p
    return {"prediction": out, "history": d["history"], "future": d["future"],
            "_meta": {"predictor": "constant-velocity (last two history points)", "n_agent_steps": n_agents,
                      "n_zero_velocity_fallback": n_zero_vel}}


def load_or_build(dataset: str) -> dict:
    path = os.path.join(OUT_DIR, f"{dataset}.pkl")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(os.path.join(PRED_DIR, f"{dataset}.pkl"), "rb") as f:
        d = pickle.load(f)
    cv = cv_predictions_from_pkl(d)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cv, f)
    return cv


def ade_by_horizon(d: dict, hs=(1, 4, 8, 12)) -> dict:
    """Mean displacement error of `prediction` vs `future` at the given horizon steps."""
    errs = {h: [] for h in hs}
    for sid, scene in d["prediction"].items():
        f_scene = d["future"].get(sid, {})
        for pid, tr in scene.items():
            if pid not in f_scene:
                continue
            p = np.asarray(tr, np.float64); f = np.asarray(f_scene[pid], np.float64)
            n = min(p.shape[0], f.shape[0])
            for h in hs:
                if h <= n:
                    errs[h].append(float(np.linalg.norm(p[h - 1] - f[h - 1])))
    return {h: (float(np.mean(v)) if v else float("nan")) for h, v in errs.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    for ds in args.datasets:
        with open(os.path.join(PRED_DIR, f"{ds}.pkl"), "rb") as f:
            tpp = pickle.load(f)
        cv = load_or_build(ds)
        a_t, a_c = ade_by_horizon(tpp), ade_by_horizon(cv)
        print(f"[{ds}] CV pkl -> {os.path.join(OUT_DIR, ds + '.pkl')}  agents={cv['_meta']['n_agent_steps']}  "
              f"ADE(m) T++ h1/4/8/12 = {a_t[1]:.2f}/{a_t[4]:.2f}/{a_t[8]:.2f}/{a_t[12]:.2f} | "
              f"CV = {a_c[1]:.2f}/{a_c[4]:.2f}/{a_c[8]:.2f}/{a_c[12]:.2f}")
