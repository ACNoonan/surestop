"""The bound, a negative control that proves the bound check can fail, and the rule's edges."""

import math
import warnings

import numpy as np
import pytest

from surestop import KillRule, NotEnoughCalibration, calibration_size

T = 30


def synth(n, rng):
    """Exchangeable learning curves: a final value, plus a decaying offset and noise that shrink with step."""
    finals = rng.normal(2.17, 0.013, n)
    t = np.arange(T)
    offset = rng.uniform(0.05, 0.3, n)[:, None] * np.exp(-t / 6.0)
    noise = rng.normal(0, 1, (n, T)) * 0.012 * np.exp(-t / 10.0)
    Y = finals[:, None] + offset + noise
    Y[:, -1] = finals
    return Y


def mean_joint_rate(alpha_fit, reps=400, n_cal=200, n_test=200, seed=0, **kw):
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(reps):
        cal, test = synth(n_cal, rng), synth(n_test, rng)
        rule = KillRule(alpha=alpha_fit, good_threshold=2.159, **kw).fit(cal)
        rates.append(rule.evaluate(test)["joint_false_kill_rate"])
    rates = np.array(rates)
    return rates.mean(), rates.std(ddof=1) / math.sqrt(reps)


def test_joint_false_kill_rate_is_bounded():
    mean, se = mean_joint_rate(0.05)
    assert mean <= 0.05 + 3 * se, (mean, se)


def test_negative_control_the_bound_check_can_fail():
    # A rule that leaks 2x its budget: certify at 0.10, hold the result to 0.05. The assertion
    # the real test makes must fail here. (At 0.25 the synthetic pool has too few good runs for a
    # finite threshold, so the rule kills everything — too easy a control to prove anything.)
    mean, se = mean_joint_rate(0.10, reps=400)
    assert not (mean <= 0.05 + 3 * se), (mean, se)


def test_the_rule_actually_saves_compute():
    rng = np.random.default_rng(1)
    rule = KillRule(alpha=0.05, good_threshold=2.159).fit(synth(300, rng))
    assert rule.evaluate(synth(300, rng))["savings"] > 0.2


def test_min_peek_blocks_earlier_kills():
    rng = np.random.default_rng(2)
    rule = KillRule(alpha=0.05, good_threshold=2.159, min_peek=12).fit(synth(300, rng))
    steps = [rule.kill_step(c) for c in synth(300, rng)]
    assert all(s is None or s >= 12 for s in steps)
    assert any(s is not None for s in steps)


def test_should_kill_agrees_with_kill_step():
    rng = np.random.default_rng(3)
    rule = KillRule(alpha=0.05, good_threshold=2.159, min_peek=4).fit(synth(300, rng))
    for c in synth(50, rng):
        first = next((t for t in range(T) if rule.should_kill(c[: t + 1])), None)
        assert first == rule.kill_step(c)


def test_hold_until_resolved_moves_the_first_peek_later():
    rng = np.random.default_rng(4)
    cal = synth(300, rng)
    held = KillRule(alpha=0.05, good_threshold=2.159, hold_until_resolved=0.9).fit(cal)
    assert held.first_peek_ > 0
    assert held.resolution_[held.first_peek_] >= 0.9


def test_too_few_calibration_runs_raises():
    with pytest.raises(NotEnoughCalibration):
        KillRule(alpha=0.05).fit(synth(18, np.random.default_rng(5)))


def test_maximize_mirrors_minimize():
    rng = np.random.default_rng(6)
    cal, test = synth(200, rng), synth(100, rng)
    lo = KillRule(alpha=0.05, good_threshold=2.159).fit(cal)
    hi = KillRule(alpha=0.05, good_threshold=-2.159, maximize=True).fit(-cal)
    assert [lo.kill_step(c) for c in test] == [hi.kill_step(-c) for c in test]


# ── guarantee="conditional": the share of good runs killed ──────────────────────────────────────
def mean_conditional_rate(alpha_fit, reps=400, n_cal=300, n_test=300, seed=10):
    """Pooled share of good test runs killed, with a standard error over repetitions."""
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(reps):
        cal, test = synth(n_cal, rng), synth(n_test, rng)
        rule = KillRule(alpha=alpha_fit, guarantee="conditional", good_threshold=2.159).fit(cal)
        rates.append(rule.evaluate(test)["conditional_false_kill_rate"])
    rates = np.array([r for r in rates if r is not None])
    return rates.mean(), rates.std(ddof=1) / math.sqrt(len(rates))


def test_conditional_false_kill_rate_is_bounded():
    mean, se = mean_conditional_rate(0.05)
    assert mean <= 0.05 + 3 * se, (mean, se)
    assert mean > 0.02, mean  # the budget is spent, so the rule is not vacuously safe


def test_conditional_negative_control_the_bound_check_can_fail():
    mean, se = mean_conditional_rate(0.10)
    assert not (mean <= 0.05 + 3 * se), (mean, se)


def test_joint_rule_does_not_bound_the_conditional_rate():
    # The reason the conditional mode exists: the joint rule at the same alpha kills several
    # times alpha of the good runs.
    rng = np.random.default_rng(11)
    cal, test = synth(2000, rng), synth(4000, rng)
    joint = KillRule(alpha=0.05, good_threshold=2.159).fit(cal).evaluate(test)
    cond = KillRule(alpha=0.05, guarantee="conditional", good_threshold=2.159).fit(cal).evaluate(test)
    assert joint["conditional_false_kill_rate"] > 0.15
    assert cond["conditional_false_kill_rate"] < 0.08
    assert cond["savings"] < joint["savings"]


def test_conditional_needs_enough_good_runs():
    cal = synth(200, np.random.default_rng(12))
    tau = np.sort(cal[:, -1])[17]  # exactly 18 good runs; alpha = 0.05 needs 19
    with pytest.raises(NotEnoughCalibration, match="good calibration runs"):
        KillRule(alpha=0.05, guarantee="conditional", good_threshold=tau).fit(cal)
    KillRule(alpha=0.05, guarantee="conditional", good_threshold=np.sort(cal[:, -1])[18]).fit(cal)


def test_unknown_guarantee_raises():
    with pytest.raises(ValueError):
        KillRule(guarantee="marginal").fit(synth(100, np.random.default_rng(13)))


# ── calibration_size ──────────────────────────────────────────────────────────
def fit_failure_rate(n, good_fraction, guarantee, reps=1000, seed=20):
    """Share of calibration sets of size n on which fit() raises, or warns that it kills every run."""
    from scipy.stats import norm
    tau = 2.17 + 0.013 * norm.ppf(good_fraction)  # synth() finals are N(2.17, 0.013)
    rng, failed = np.random.default_rng(seed), 0
    for _ in range(reps):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                KillRule(alpha=0.05, guarantee=guarantee, good_threshold=tau).fit(synth(n, rng))
        except (NotEnoughCalibration, RuntimeWarning):
            failed += 1
    return failed / reps, math.sqrt(0.05 * 0.95 / reps)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1, 0.2, 0.3])
def test_calibration_size_floor_is_where_fit_stops_raising(alpha):
    n = calibration_size(alpha)
    rng = np.random.default_rng(14)
    with pytest.raises(NotEnoughCalibration):
        KillRule(alpha=alpha, good_quantile=0.5).fit(synth(n - 1, rng))
    KillRule(alpha=alpha, good_quantile=0.5).fit(synth(n, rng))


def test_calibration_size_conditional_gives_enough_good_runs():
    n = calibration_size(0.05, good_fraction=1 / 6, guarantee="conditional")
    rate, se = fit_failure_rate(n, 1 / 6, "conditional")
    assert rate <= 0.05 + 3 * se, (n, rate)


def test_calibration_size_negative_control_a_smaller_set_fails_the_same_check():
    # The size that gives 19 good runs only half the time must fail the check above.
    n = calibration_size(0.05, good_fraction=1 / 6, guarantee="conditional", confidence=0.5)
    rate, se = fit_failure_rate(n, 1 / 6, "conditional")
    assert not (rate <= 0.05 + 3 * se), (n, rate)


def test_calibration_size_conditional_is_minimal():
    from scipy.stats import binom
    n = calibration_size(0.05, good_fraction=0.25, guarantee="conditional")
    assert binom.sf(18, n, 0.25) >= 0.95 > binom.sf(18, n - 1, 0.25)


def test_calibration_size_joint_gives_a_finite_threshold():
    n = calibration_size(0.05, good_fraction=0.08)
    assert n > calibration_size(0.05)
    rate, se = fit_failure_rate(n, 0.08, "joint")
    assert rate <= 0.05 + 3 * se, (n, rate)
    rate, _ = fit_failure_rate(calibration_size(0.05), 0.08, "joint")
    assert rate > 0.15, rate


def test_calibration_size_rejects_what_it_cannot_answer():
    with pytest.raises(ValueError, match="kill every run"):
        calibration_size(0.05, good_fraction=0.05)
    with pytest.raises(ValueError, match="good_fraction"):
        calibration_size(0.05, guarantee="conditional")
    with pytest.raises(ValueError):
        calibration_size(0.05, guarantee="marginal")
