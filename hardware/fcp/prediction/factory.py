"""Predictor selection for the runners (2026-11-10, ``--predictor``).

``linear`` is the deployed ``LinearPredictor`` exactly as every runner built
it before (default; bit-identical).  ``mlp`` is the ``RegressionPredictor``
trained on pedestrian tracks recorded at the experiment site (``fcp/prediction/weights/
regression_predictor.npz``).  A CP cache calibrates
the residual of ONE predictor: deploy ``mlp`` only with a cache built with
``mlp`` (``build_cp_cache_from_traj --predictor mlp``, or hardware logs
collected with ``collect_hw_cp_cache --predictor mlp``).
"""

import os

PREDICTORS = ('linear', 'mlp')


def make_predictor(name, prediction_len, dt):
    if name == 'linear':
        from fcp.prediction.linear_predictor import LinearPredictor
        return LinearPredictor(prediction_len=prediction_len, history_len=8,
                               smoothing_factor=0.75, dt=dt)
    if name == 'mlp':
        from fcp.prediction.regression_predictor import RegressionPredictor
        return RegressionPredictor(prediction_len=prediction_len, dt=dt)
    raise ValueError('unknown predictor %r (choose from %s)' % (name, PREDICTORS))


def describe(name):
    if name == 'linear':
        return 'linear (LinearPredictor, history 8)'
    from fcp.prediction.regression_predictor import DEFAULT_WEIGHTS
    return 'mlp (RegressionPredictor, %s)' % DEFAULT_WEIGHTS


def add_predictor_arg(parser):
    parser.add_argument('--predictor', choices=PREDICTORS, default='linear',
                        help="Pedestrian trajectory predictor: 'linear' = the "
                             "deployed LinearPredictor (default), 'mlp' = the "
                             "learned RegressionPredictor (numpy MLP, "
                             "fcp/prediction/weights/regression_predictor.npz). "
                             "The CP cache must be built with the same predictor.")


def add_predictor_mismatch_arg(parser):
    """CP runners only (run_fcp_mpc, run_fcp_mpc_soft)."""
    parser.add_argument('--allow-predictor-mismatch', action='store_true',
                        help="Run even if the CP cache was calibrated for a "
                             "different predictor (only a warning). Without it "
                             "a mismatch is an error: the envelope would not "
                             "cover the running predictor's residual.")


# --- which predictor produced a log (2026-11-14; ROS-free, shared by
# collect_hw_cp_cache and pedestrian_scenarios) ---

def log_predictor(log_path):
    """Predictor that produced a log's stored predictions.

    ``predictor.txt`` (collect_hw_cp_cache, 2026-11-14) or the ``Predictor:``
    line of ``experiment.txt`` (run_fcp_mpc / run_sqp_mpc since 2026-11-10)
    next to the log; neither -> 'linear' (every older log used the
    LinearPredictor).
    """
    d = os.path.dirname(os.path.abspath(log_path))
    side = os.path.join(d, 'predictor.txt')
    if os.path.isfile(side):
        with open(side) as f:
            return f.read().strip() or 'linear'
    exp = os.path.join(d, 'experiment.txt')
    if os.path.isfile(exp):
        with open(exp, errors='replace') as f:
            for line in f:
                if line.startswith('Predictor:'):
                    return line.split(':', 1)[1].strip().split()[0]
    return 'linear'


def resolve_log_predictor(log_paths, requested):
    """The single predictor all logs were produced with; raise if the logs
    disagree with each other or with ``requested`` (``--predictor``; None =
    take whatever the logs say)."""
    found = {p: log_predictor(p) for p in log_paths}
    kinds = set(found.values())
    if requested is None and len(kinds) == 1:
        return kinds.pop()
    if len(kinds) > 1 or (kinds and requested not in kinds):
        raise ValueError(
            'Logged predictions come from predictor(s) %s but --predictor %s was '
            'given (None = infer); a CP cache calibrates the predictor that produced the logged '
            'predictions. Per log: %s'
            % (sorted(kinds), requested,
               ', '.join('%s=%s' % (k, v) for k, v in found.items())))
    return requested
