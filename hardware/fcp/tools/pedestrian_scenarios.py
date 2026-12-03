"""Accumulate pedestrian prediction/future scenarios across sessions, then build
a CP cache from the pool.  Made for a SPARSE-traffic site (a hallway where
people pass only occasionally) on a disk-limited robot:

  * a raw ``data.pkl`` is large and mostly empty corridor time,
  * but the only thing the CP cache needs is the (prediction, realized-future)
    pairs of the pedestrians that DID pass -- a few 2D trajectories each.

So instead of keeping every full log around, after each session you EXTRACT
just the pedestrian scenarios into a tiny pkl, delete the bulky log, and keep
appending to the pool.  When enough has accumulated you BUILD the cache from
all the scenario files at once.  Calibration is pedestrian-only by
construction (no empty-frame zero padding), which is what a sparse site needs
(see ``collect_hw_cp_cache --pedestrian-only``).

ROS-free (reads ``data.pkl`` via the stub loader).

    # after a session that went well: pull the scenarios out, log can go, and
    # record it in a manifest of good sessions:
    python -m fcp.tools.pedestrian_scenarios extract \
        --logs outputs/<ts>/data.pkl --horizon 12 \
        --out fcp/ped_scenarios/scen_<ts>.pkl \
        --append-to fcp/ped_scenarios/good_sessions.txt

    # when enough has piled up: build from every session listed in the manifest
    python -m fcp.tools.pedestrian_scenarios build \
        --manifest fcp/ped_scenarios/good_sessions.txt --horizon 12 \
        --static-map maps/hallway.pkl --out-cache fcp/cp_cache/hallway.pkl

The manifest is a plain txt, one path per line (``#`` comments and blank lines
ignored) -- hand-edit it to drop a session that turned out bad.  ``build`` also
takes ``--scenarios <glob>`` and/or raw ``--logs`` directly, and any mix of the
three is pooled together.
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
from datetime import datetime

import numpy as np

from fcp.prediction.factory import PREDICTORS, log_predictor, resolve_log_predictor
from fcp.cp.functional_cp import get_envelopes_function, envelope_width
from fcp.tools.calibrate_hw_cp import (
    _compute_residuals_from_dataset,
    _gather_dataset_from_logs,
)
from fcp.tools.static_map import load_static_map_any
from fcp.utils import build_grid

SCENARIO_KIND = "fcp_pedestrian_scenarios_v1"


def extract_scenarios(log_paths, horizon):
    """Gather dynamic (pedestrian) prediction/future pairs from raw logs.

    Returns the same ``{'prediction', 'future'}`` dataset that the cache
    builder consumes, restricted to tracks labelled 'dynamic'.
    """
    return _gather_dataset_from_logs(log_paths, horizon, keep_types={"dynamic"})


def save_scenarios(dataset, horizon, out_path, source=None, predictor="linear"):
    n = len(dataset["prediction"])
    payload = {
        "kind": SCENARIO_KIND,
        "horizon": int(horizon),
        # predictor that produced the stored predictions (2026-11-14; older
        # scenario files lack the key = linear)
        "predictor": str(predictor),
        "n_scenarios": int(n),
        "prediction": dataset["prediction"],
        "future": dataset["future"],
        "source": list(source or []),
    }
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, out_path)
    return n


def _append_manifest(manifest_path, scenario_path, n_scenarios):
    """Append a scenario path to a good-sessions manifest (create if missing).

    The path is written first so ``read_manifest`` can parse it; a trailing
    ``#`` comment records the scenario count for the human reading the file.
    """
    d = os.path.dirname(manifest_path)
    if d:
        os.makedirs(d, exist_ok=True)
    existing = set()
    if os.path.exists(manifest_path):
        existing = set(read_manifest(manifest_path))
    if scenario_path in existing:
        print("(already in manifest %s)" % manifest_path)
        return
    with open(manifest_path, "a") as f:
        f.write("%s  # %d scenarios\n" % (scenario_path, n_scenarios))
    print("Recorded in manifest -> %s" % manifest_path)


def read_manifest(path):
    """Paths listed in a manifest txt (one per line; strip ``#`` comments and
    blank lines)."""
    out = []
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if line:
                out.append(line)
    return out


def _peek_is_scenario(path):
    """True if ``path`` is a pedestrian-scenario pkl (vs a raw data.pkl log)."""
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return isinstance(obj, dict) and obj.get("kind") == SCENARIO_KIND
    except Exception:
        return False


def load_scenarios(path, horizon):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict) or obj.get("kind") != SCENARIO_KIND:
        raise ValueError("%s is not a pedestrian-scenario file." % path)
    if int(obj["horizon"]) != int(horizon):
        raise ValueError(
            "%s was extracted at horizon %d but you asked for %d -- horizons "
            "must match to pool." % (path, obj["horizon"], horizon)
        )
    return obj


def merge_scenarios(datasets):
    """Concatenate several ``{'prediction','future'}`` dicts, re-indexing the
    scenario ids so they stay unique across sessions."""
    merged = {"prediction": {}, "future": {}}
    k = 0
    for d in datasets:
        pred, fut = d["prediction"], d["future"]
        for sid in sorted(pred.keys()):
            if sid not in fut:
                continue
            merged["prediction"][k] = pred[sid]
            merged["future"][k] = fut[sid]
            k += 1
    return merged, k


def build_cache_from_dataset(dataset, horizon, grid_H, grid_W, map_size,
                             grid_box, world_center_xy, alpha, p_base, k_mix,
                             test_size, cov_jitter, random_state,
                             max_calibration_samples, static_map_path, out_cache,
                             predictor="linear"):
    """Pedestrian-only CP fit from a merged scenario dataset -> cp_cache pkl."""
    pts = [np.asarray(t, np.float32)[:, :2]
           for scene in dataset["prediction"].values() for t in scene.values()]
    pts += [np.asarray(t, np.float32)[:, :2]
            for scene in dataset["future"].values() for t in scene.values()]
    if not pts:
        raise SystemExit("No pedestrian scenarios to build from.")
    stacked = np.concatenate(pts, axis=0)
    xmin, xmax = float(stacked[:, 0].min()), float(stacked[:, 0].max())
    ymin, ymax = float(stacked[:, 1].min()), float(stacked[:, 1].max())
    if grid_box is None:
        grid_box = float(max(map_size, xmax - xmin, ymax - ymin))
    if world_center_xy is None:
        world_center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5], np.float32)
    else:
        world_center = np.asarray(world_center_xy, np.float32)

    _, _, Xg, Yg = build_grid(grid_box, grid_H, grid_W)
    residuals = _compute_residuals_from_dataset(
        dataset, Xg=Xg, Yg=Yg, world_center=world_center, horizon=horizon)

    cap = int(max_calibration_samples)
    if 0 < cap < residuals.shape[0]:
        rng = np.random.default_rng(int(random_state))
        keep = np.sort(rng.choice(residuals.shape[0], size=cap, replace=False))
        print("Using %d/%d scenarios for the fit (cap)." % (cap, residuals.shape[0]))
        residuals = residuals[keep]
    if residuals.shape[0] == 1:
        residuals = np.concatenate([residuals, residuals.copy()], axis=0)

    print("Fitting functional CP on %d pedestrian scenarios (pedestrian-only, "
          "no zero padding)..." % residuals.shape[0])
    cp_params = get_envelopes_function(
        residuals, p_base=p_base, K=k_mix, alpha=alpha, test_size=test_size,
        random_state=random_state, n_jobs=-1, backend="loky", cov_jitter=cov_jitter)

    cache = {
        "cp_params": cp_params,
        "g_upper_grid": None,
        "grid_box": float(grid_box),
        "grid_H": int(grid_H),
        "grid_W": int(grid_W),
        "world_center": np.asarray(world_center, np.float32),
        "calibration_source": "dynamic_sdf_pedestrian_only",
        "n_scenarios": int(len(dataset["prediction"])),
        # runners refuse a cache of another predictor (2026-11-14)
        "predictor": str(predictor),
    }
    if static_map_path:
        sm = load_static_map_any(static_map_path)
        if sm is None:
            raise SystemExit("--static-map %s is not a usable static map." % static_map_path)
        cache["static_map"] = sm
        print("Embedded static map: %s" % static_map_path)

    out_dir = os.path.dirname(out_cache)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_cache, "wb") as f:
        pickle.dump(cache, f)
    print("Saved CP cache -> %s" % out_cache)

    # envelope sanity: should GROW with horizon (a washed-out envelope shrinks).
    # Use the EXACT Eq.(19) envelope the controller now deploys (mean + width).
    def U(p):
        return np.asarray(p.mean, np.float32) + envelope_width(p)
    med = [float(np.median(U(cp_params[t]))) for t in range(horizon)]
    print("envelope median U_t: t0 %.3f  t%d %.3f  (%s)"
          % (med[0], horizon - 1, med[-1],
             "grows with horizon -- healthy" if med[-1] > med[0]
             else "WARNING: shrinks -- too few scenarios, collect more"))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="pull pedestrian scenarios out of raw logs")
    ex.add_argument("--logs", nargs="+", required=True)
    ex.add_argument("--horizon", "--prediction-len", dest="horizon", type=int, default=12)
    ex.add_argument("--out", default=None,
                    help="Output scenario pkl (default: fcp/ped_scenarios/scen_<ts>.pkl).")
    ex.add_argument("--predictor", choices=PREDICTORS, default=None,
                    help="Expected predictor of the logged predictions (default: "
                         "read predictor.txt / experiment.txt beside each log; "
                         "neither = linear). A mismatch is an error.")
    ex.add_argument("--append-to", default=None,
                    help="Also record the saved scenario path in this good-"
                         "sessions manifest txt (create if missing), for a later "
                         "`build --manifest`.")

    bd = sub.add_parser("build", help="build a CP cache from accumulated scenarios")
    bd.add_argument("--manifest", default=None,
                    help="Txt listing scenario pkls and/or logs, one per line "
                         "(# comments and blank lines ignored). Curate good "
                         "sessions here and build from all of them.")
    bd.add_argument("--scenarios", nargs="*", default=None,
                    help="Extracted scenario pkls (globs ok). Pool of the sparse site.")
    bd.add_argument("--logs", nargs="*", default=None,
                    help="Raw logs to extract-and-merge on the fly too (optional).")
    bd.add_argument("--horizon", "--prediction-len", dest="horizon", type=int, default=12)
    bd.add_argument("--cp-grid-H", type=int, default=128)
    bd.add_argument("--cp-grid-W", type=int, default=128)
    bd.add_argument("--map_size", type=float, default=30.0)
    bd.add_argument("--grid-box", type=float, default=None)
    bd.add_argument("--world-center-x", type=float, default=None)
    bd.add_argument("--world-center-y", type=float, default=None)
    bd.add_argument("--alpha", type=float, default=0.1)
    bd.add_argument("--p-base", type=int, default=6)
    bd.add_argument("--k-mix", type=int, default=7)
    bd.add_argument("--test-size", type=float, default=0.3)
    bd.add_argument("--cov-jitter", type=float, default=1e-6)
    bd.add_argument("--random-state", type=int, default=0)
    bd.add_argument("--max-calibration-samples", type=int, default=400)
    bd.add_argument("--static-map", default=None)
    bd.add_argument("--out-cache", default=None)
    bd.add_argument("--predictor", choices=PREDICTORS, default=None,
                    help="Require every pooled source to come from this predictor "
                         "(default: infer; a mixed pool is always an error).")
    args = ap.parse_args()

    if args.cmd == "extract":
        logs = []
        for p in args.logs:
            logs.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
        pred = resolve_log_predictor(logs, args.predictor)
        ds = extract_scenarios(logs, args.horizon)
        out = args.out
        if out is None:
            stamp = os.path.basename(os.path.dirname(os.path.abspath(logs[0]))) or "scen"
            out = os.path.join("fcp", "ped_scenarios", "scen_%s.pkl" % stamp)
        n = save_scenarios(ds, args.horizon, out, source=logs, predictor=pred)
        print("Extracted %d pedestrian scenarios from %d log(s) -> %s  (predictor %s)"
              % (n, len(logs), out, pred))
        if args.append_to:
            _append_manifest(args.append_to, out, n)
        print("The raw log(s) can now be deleted; the scenarios are preserved here.")
        return

    # build -- pool candidates from --manifest, --scenarios and raw --logs.
    def _expand(p):
        return sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]

    candidates = []                       # scenario pkls OR logs (auto-detected)
    if args.manifest:
        for p in read_manifest(args.manifest):
            candidates.extend(_expand(p))
    for p in (args.scenarios or []):
        candidates.extend(_expand(p))
    raw_logs = []
    for p in (args.logs or []):           # explicit logs are always logs
        raw_logs.extend(_expand(p))

    datasets = []
    source_pred = {}                      # source -> predictor of its predictions
    for path in candidates:
        if _peek_is_scenario(path):
            obj = load_scenarios(path, args.horizon)
            datasets.append(obj)
            source_pred[path] = obj.get("predictor", "linear")
            print("  %s: %d scenarios (predictor %s)"
                  % (path, obj["n_scenarios"], source_pred[path]))
        else:                             # a raw data.pkl log listed in the manifest
            raw_logs.append(path)
    if raw_logs:
        for p in raw_logs:
            source_pred[p] = log_predictor(p)
        d = extract_scenarios(raw_logs, args.horizon)
        datasets.append(d)
        print("  (%d raw log(s)): %d scenarios" % (len(raw_logs), len(d["prediction"])))
    if not datasets:
        raise SystemExit("Provide --manifest, --scenarios and/or --logs to build from.")
    # A cache calibrates ONE predictor (2026-11-14): refuse a mixed pool.
    kinds = set(source_pred.values())
    if len(kinds) > 1 or (args.predictor is not None and kinds != {args.predictor}):
        raise SystemExit(
            "Sources come from predictor(s) %s%s; a CP cache calibrates the predictor "
            "that produced the stored predictions, so pool one predictor only. Per "
            "source: %s" % (sorted(kinds),
                            "" if args.predictor is None else
                            " but --predictor %s was given" % args.predictor,
                            ", ".join("%s=%s" % kv for kv in source_pred.items())))
    predictor = kinds.pop()
    print("Predictor of the pooled predictions: %s" % predictor)

    merged, n = merge_scenarios(datasets)
    print("Pooled %d pedestrian scenarios from %d source(s)." % (n, len(datasets)))
    if n < 30:
        print("WARNING: only %d scenarios -- the envelope will be noisy/over-"
              "conservative. Keep accumulating sessions for a stable fit." % n)

    out_cache = args.out_cache
    if out_cache is None:
        stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        out_cache = os.path.join(
            "fcp", "cp_cache",
            "hw_H%d_G%dx%d_a%.3f_p%d_k%d_pedonly_%s.pkl"
            % (args.horizon, args.cp_grid_H, args.cp_grid_W, args.alpha,
               args.p_base, args.k_mix, stamp))

    wc = None
    if args.world_center_x is not None and args.world_center_y is not None:
        wc = (args.world_center_x, args.world_center_y)
    build_cache_from_dataset(
        merged, horizon=args.horizon, grid_H=args.cp_grid_H, grid_W=args.cp_grid_W,
        map_size=args.map_size, grid_box=args.grid_box, world_center_xy=wc,
        alpha=args.alpha, p_base=args.p_base, k_mix=args.k_mix,
        test_size=args.test_size, cov_jitter=args.cov_jitter,
        random_state=args.random_state,
        max_calibration_samples=args.max_calibration_samples,
        static_map_path=args.static_map, out_cache=out_cache,
        predictor=predictor)


if __name__ == "__main__":
    main()
