#!/usr/bin/env python3
"""Plug an external trajectory predictor into the ETH-UCY pipeline (AgentFormer and MoFlow forecasts of the predictor comparison).

The pipeline consumes one pkl per scene: {prediction, history, future}, each {frame: {agent id: (T, 2)}}.
This tool keeps the agent set, frames, `history` and `future` of the Trajectron++ pkl and replaces
only `prediction`, so a run with `runner_2d.py --predictor NAME` differs from the main run in the
predictor alone (same evaluation windows, same calibration split, same MPC).

Three steps, model-agnostic:

  1. export   python prediction/external_predictor.py export --out DIR
              -> DIR/<dataset>_requests.npz with, for every (frame, agent) with a Trajectron++ forecast:
                   frame (n,), pid (n,), hist (n, 8, 2) observed positions at t-7..t (NaN-padded at the front
                   when the track is shorter), hist_len (n,), dt = 0.4 s, horizon = 12.
                 Rows that share `frame` are the agents present in the scene at that frame.

  2. predict  (in the predictor's own environment) read the requests, write DIR/<dataset>_pred.npz with
                   frame (m,), pid (m,), pred (m, 12, 2)  or  (m, K, 12, 2) for K samples [, prob (m, K)].
              Positions are in the same world frame as `hist`. Rows may be a subset of the requests.

  3. import   python prediction/external_predictor.py import --name NAME --pred DIR
              -> predictions/NAME/<dataset>.pkl  (+ accuracy report against Trajectron++)

FCP conformalizes ONE forecast per agent, so K samples are reduced with --reduce:
  first (default; the wrapper is expected to put the most likely sample first), ml (argmax of `prob`),
  mean, medoid (the sample closest to all others).
Agents without an external forecast (history shorter than --min-hist, or missing rows) get --fallback:
  cv (default; constant velocity from the last two observations), tpp (keep the Trajectron++ forecast), drop.
The fallback share is printed and stored in the pkl's `_meta`; report it with the results.

`selftest` pushes a constant-velocity "model" through export -> predict -> import and checks that the result
equals prediction/cv_from_history.py.
"""
from __future__ import annotations
import os, argparse, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(os.path.dirname(HERE), "predictions")
DATASETS = ["eth", "hotel", "univ", "zara1", "zara2"]
OBS_LEN, HORIZON, DT = 8, 12, 0.4


def load_reference(dataset: str) -> dict:
    with open(os.path.join(PRED_DIR, f"{dataset}.pkl"), "rb") as f:
        return pickle.load(f)


def build_requests(d: dict) -> dict:
    frames, pids, hists, lens = [], [], [], []
    for fr in sorted(d["prediction"].keys()):
        h_scene = d["history"].get(fr, {})
        for pid in d["prediction"][fr].keys():
            a = np.asarray(h_scene.get(pid, np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)[-OBS_LEN:]
            h = np.full((OBS_LEN, 2), np.nan, dtype=np.float64)
            if a.shape[0] > 0:
                h[-a.shape[0]:] = a
            frames.append(int(fr)); pids.append(int(pid)); hists.append(h); lens.append(int(a.shape[0]))
    return dict(frame=np.asarray(frames, np.int64), pid=np.asarray(pids, np.int64),
                hist=np.stack(hists), hist_len=np.asarray(lens, np.int64),
                dt=np.float32(DT), horizon=np.int64(HORIZON))


def cv_from_requests(req: dict) -> dict:
    """Stand-in 'model' for the selftest and a template for a real wrapper: one forecast per request row."""
    ok = req["hist_len"] >= 2
    h = req["hist"][ok].astype(np.float64)
    v = h[:, -1] - h[:, -2]
    pred = np.stack([h[:, -1] + (k + 1) * v for k in range(HORIZON)], axis=1).astype(np.float32)
    return dict(frame=req["frame"][ok], pid=req["pid"][ok], pred=pred)


def reduce_samples(pred: np.ndarray, prob, how: str) -> np.ndarray:
    if pred.ndim == 3:
        return pred
    if pred.ndim != 4:
        raise ValueError(f"pred must be (m, {HORIZON}, 2) or (m, K, {HORIZON}, 2), got {pred.shape}")
    if how == "first":
        return pred[:, 0]
    if how == "mean":
        return pred.mean(axis=1)
    if how == "ml":
        if prob is None:
            raise ValueError("--reduce ml needs a `prob` array in the prediction file")
        return pred[np.arange(pred.shape[0]), np.argmax(prob, axis=1)]
    if how == "medoid":
        flat = pred.reshape(pred.shape[0], pred.shape[1], -1)
        dist = np.linalg.norm(flat[:, :, None, :] - flat[:, None, :, :], axis=-1).sum(axis=2)   # (m, K)
        return pred[np.arange(pred.shape[0]), np.argmin(dist, axis=1)]
    raise ValueError(f"unknown --reduce {how}")


def build_pkl(d: dict, ext: dict, *, name: str, reduce: str = "first", fallback: str = "cv", min_hist: int = OBS_LEN) -> dict:
    single = reduce_samples(np.asarray(ext["pred"], np.float32), ext.get("prob"), reduce)
    if single.shape[1:] != (HORIZON, 2):
        raise ValueError(f"forecasts must have {HORIZON} steps of (x, y), got {single.shape[1:]}")
    table = {(int(f), int(p)): tr for f, p, tr in zip(ext["frame"], ext["pid"], single) if np.all(np.isfinite(tr))}
    out, n_ext, n_fb, n_drop = {}, 0, 0, 0
    for fr, scene in d["prediction"].items():
        h_scene, p = d["history"].get(fr, {}), {}
        for pid, tpp in scene.items():
            a = np.asarray(h_scene.get(pid, np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
            tr = table.get((int(fr), int(pid))) if a.shape[0] >= min_hist else None
            if tr is not None:
                p[pid] = np.asarray(tr, np.float32); n_ext += 1
            elif fallback == "tpp":
                p[pid] = np.asarray(tpp, np.float32); n_fb += 1
            elif fallback == "cv" and a.shape[0] >= 1:
                v = a[-1] - a[-2] if a.shape[0] >= 2 else np.zeros(2)
                p[pid] = np.stack([a[-1] + (k + 1) * v for k in range(HORIZON)]).astype(np.float32); n_fb += 1
            else:
                n_drop += 1
        out[fr] = p
    n = n_ext + n_fb + n_drop
    meta = dict(predictor=name, reduce=reduce, fallback=fallback, min_hist=int(min_hist), n_agent_steps=n,
                n_external=n_ext, n_fallback=n_fb, n_dropped=n_drop, frac_external=n_ext / max(n, 1))
    return {"prediction": out, "history": d["history"], "future": d["future"], "_meta": meta}


def ade_by_horizon(d: dict, hs=(1, 4, 8, 12)) -> dict:
    errs = {h: [] for h in hs}
    for fr, scene in d["prediction"].items():
        f_scene = d["future"].get(fr, {})
        for pid, tr in scene.items():
            if pid not in f_scene:
                continue
            p, f = np.asarray(tr, np.float64), np.asarray(f_scene[pid], np.float64)
            n = min(p.shape[0], f.shape[0])
            for h in hs:
                if h <= n:
                    errs[h].append(float(np.linalg.norm(p[h - 1] - f[h - 1])))
    return {h: (float(np.mean(v)) if v else float("nan")) for h, v in errs.items()}


def cmd_export(args):
    os.makedirs(args.out, exist_ok=True)
    for ds in args.datasets:
        req = build_requests(load_reference(ds))
        path = os.path.join(args.out, f"{ds}_requests.npz")
        np.savez_compressed(path, **req)
        full = int(np.sum(req["hist_len"] >= OBS_LEN))
        print(f"[{ds}] {req['frame'].size} requests over {np.unique(req['frame']).size} frames -> {path}  "
              f"(full {OBS_LEN}-step history: {full} = {full / req['frame'].size:.1%})")


def cmd_import(args):
    out_dir = os.path.join(PRED_DIR, args.name)
    os.makedirs(out_dir, exist_ok=True)
    for ds in args.datasets:
        src = os.path.join(args.pred, f"{ds}_pred.npz")
        if not os.path.isfile(src):
            print(f"[{ds}] {src} not found, skipped"); continue
        ext = dict(np.load(src))
        ref = load_reference(ds)
        new = build_pkl(ref, ext, name=args.name, reduce=args.reduce, fallback=args.fallback, min_hist=args.min_hist)
        with open(os.path.join(out_dir, f"{ds}.pkl"), "wb") as f:
            pickle.dump(new, f)
        m, a_t, a_n = new["_meta"], ade_by_horizon(ref), ade_by_horizon(new)
        print(f"[{ds}] -> {os.path.join(out_dir, ds + '.pkl')}  external {m['n_external']} ({m['frac_external']:.1%}), "
              f"fallback[{args.fallback}] {m['n_fallback']}, dropped {m['n_dropped']} | displacement error (m) at "
              f"h=1/4/8/12: T++ {a_t[1]:.2f}/{a_t[4]:.2f}/{a_t[8]:.2f}/{a_t[12]:.2f}  "
              f"{args.name} {a_n[1]:.2f}/{a_n[4]:.2f}/{a_n[8]:.2f}/{a_n[12]:.2f}")


def cmd_selftest(args):
    from prediction.cv_from_history import cv_predictions_from_pkl
    for ds in args.datasets:
        ref = load_reference(ds)
        new = build_pkl(ref, cv_from_requests(build_requests(ref)), name="selftest", fallback="cv", min_hist=2)
        want = cv_predictions_from_pkl(ref)["prediction"]
        same = all(set(want[fr]) == set(new["prediction"][fr]) and
                   all(np.array_equal(want[fr][pid], new["prediction"][fr][pid]) for pid in want[fr]) for fr in want)
        print(f"[{ds}] export -> predict -> import equals cv_from_history: {same}  "
              f"(external {new['_meta']['n_external']}, fallback {new['_meta']['n_fallback']})")
        assert same


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--out", required=True)
    i = sub.add_parser("import")
    i.add_argument("--name", required=True, help="predictor name; use it as runner_2d.py --predictor NAME")
    i.add_argument("--pred", required=True, help="directory with <dataset>_pred.npz")
    i.add_argument("--reduce", choices=["first", "ml", "mean", "medoid"], default="first")
    i.add_argument("--fallback", choices=["cv", "tpp", "drop"], default="cv")
    i.add_argument("--min-hist", dest="min_hist", type=int, default=OBS_LEN)
    t = sub.add_parser("selftest")
    for p in (e, i, t):
        p.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    if args.cmd == "import" and args.name in ("tpp", "cv"):
        raise SystemExit("'tpp' and 'cv' are reserved predictor names")
    {"export": cmd_export, "import": cmd_import, "selftest": cmd_selftest}[args.cmd](args)
