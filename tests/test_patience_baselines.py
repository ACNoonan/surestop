"""The rules in reproduce/patience_baselines.py do what their docstrings say."""

import json
import sys
from pathlib import Path

import numpy as np

REPRO = Path(__file__).resolve().parent.parent / "reproduce"
sys.path.insert(0, str(REPRO))
from patience_baselines import (ALPHA, MIN_PEEK, metrics, patience_stops,  # noqa: E402
                                surestop_stops, tune_patience)
from surestop import KillRule  # noqa: E402


def curves():
    pool = json.loads((REPRO / "cc03c_pool.json").read_text())
    return np.array([r["val_ce"] for r in pool["runs"]], dtype=float)


def test_surestop_stops_is_the_package_rule():
    Y = curves()
    cal, test = Y[:200], Y[200:]
    T = Y.shape[1]
    for q in (0.2, 0.8):
        tau = float(np.quantile(Y[:, -1], q))
        for guarantee in ("joint", "conditional"):
            rule = KillRule(alpha=ALPHA, guarantee=guarantee, good_threshold=tau, min_peek=MIN_PEEK).fit(cal)
            want = np.array([T - 1 if (k := rule.kill_step(y)) is None else k for y in test])
            got = surestop_stops(cal, test, tau, guarantee)
            assert np.array_equal(got, want)
            assert (got < T - 1).any(), "the comparison is empty if nothing is killed"


def test_patience_stops_on_known_curves():
    T = 12
    falling = np.linspace(1.0, 0.0, T)                      # improves at every evaluation
    flat_after_3 = np.r_[1.0, 0.8, 0.6, np.full(T - 3, 0.6)]  # last improvement at index 2
    Y = np.vstack([falling, flat_after_3])
    assert patience_stops(Y, 3).tolist() == [T - 1, 5]      # index 2 + 3
    assert patience_stops(Y, 5).tolist() == [T - 1, 7]
    assert patience_stops(Y, 20).tolist() == [T - 1, T - 1]


def test_metrics_separates_stopped_from_missed():
    T = 10
    passes_early = np.r_[1.0, 0.1, np.full(T - 2, 0.1)]     # meets tau = 0.2 at index 1, then flat
    passes_late = np.r_[np.full(T - 1, 1.0), 0.1]           # meets tau only at the last evaluation
    Y = np.vstack([passes_early, passes_late])
    m = metrics(Y, np.array([4, 4]), tau=0.2)
    assert m["good_stopped"] == 1.0   # both good runs were stopped early
    assert m["good_missed"] == 0.5    # only the late one was stopped before meeting the bar
    assert abs(m["saved"] - 0.5) < 1e-12


def test_tuned_patience_keeps_its_budget_on_the_runs_it_was_tuned_on():
    Y = curves()
    tau = float(np.quantile(Y[:, -1], 0.8))
    p = tune_patience(Y, tau)
    assert metrics(Y, patience_stops(Y, p), tau)["good_missed"] <= ALPHA
    assert metrics(Y, patience_stops(Y, 1), tau)["good_missed"] > ALPHA, "patience 1 must break the budget here"
