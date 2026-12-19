# Stopping bad training runs early, with a bound on stopping good ones

Most of a hyperparameter sweep's compute goes to runs that were never going to win. Early stopping
saves that compute. Every pruner in common use (median, percentile, successive halving,
Hyperband) is a heuristic, and none of them says how often it kills a run that would have ended
well. If you care about that number, you have to measure it yourself.

We built a rule that states it up front. You pick α, and the rule guarantees that the expected
fraction of runs that were good *and* got killed stays at or below α. We tested it on 400 real
fine-tuning runs under a pre-registered protocol. It kept the bound and saved about half the
evaluation compute. It also exposed a flaw in how it decides. A small change looked like a fix on
the same data, and a later comparison against the heuristic pruners left that fix in doubt. The
same comparison showed where the rule is worth its cost and where it isn't. A second
pre-registered comparison, on LCBench, showed that plain patience stopping saves far more
compute there.

## The rule

A run is *good* if its final validation loss ends at or below a threshold τ. At every evaluation,
a predictor forecasts the final loss from the curve so far. In the version we recommend, the
forecast is simply the latest observed value.

To calibrate, take n runs that have already finished. For each good one, record the worst moment
of its trajectory: the largest gap between forecast and τ at any evaluation. Runs that are not good
contribute nothing. Set λ to the ⌈(1−α)(n+1)⌉-th smallest of these scores. A new run is killed at
the first evaluation where its forecast exceeds τ + λ.

This is conformal risk control applied to the loss "good and killed". Taking the worst moment
across all evaluations means one threshold covers every look at a run, so no correction for
multiple looks is needed. The guarantee requires the calibration runs and the new runs to be
exchangeable. Random sampling gives that; adaptive samplers such as TPE do not.

## What we measured

The experiment, CC-03c, was pre-registered before any run finished:

- **Runs:** 400 LoRA runs of Qwen2.5-0.5B on dolly-15k, 750 steps each, validation loss measured
  50 times per run.
- **Configs:** drawn at random from a frozen hyperparameter prior (`hyperparameter-prior.md`).
- **τ:** pinned from an earlier pool before the first run landed.
- **Splits:** two, one random and one past-to-future by night, each about half calibration and
  half test.

The pre-registered predictor was a power law fitted to each curve. Its result:

| | false kills | joint rate (95% CI) | eval compute saved |
|---|---|---|---|
| random split | 13 of 200 | 6.5% (3.5–10.9%) | 52.2% |
| past-to-future split | 11 of 203 | 5.4% (2.7–9.5%) | 52.8% |

Both intervals contain the 5% target. The gate we used could have failed: a rule that kills every
run immediately was scored the same way, and it failed on both splits. The earlier version of this
experiment could not make that claim. Its split drew too few good runs for any breach to be
possible.

## What went wrong

**Every kill fired at the 3rd of 50 evaluations.** The early ranking of runs doesn't match the
final ranking well. On the calibration runs, raw losses only correlate at 0.90 with the final
ranking from evaluation 18. So the rule was mostly acting on noise that happens to be cheap to
act on. It stayed within budget because the bound held.

- **A third of good runs still died.** The bound covers the joint rate, and good runs were only
  about a sixth of all runs, so a 5% joint budget allows about a third of them to be killed. Most
  of those were borderline; the single best run survived on both splits.
- **The fitted curve made things worse.** The power-law predictor ranked runs less well than the
  latest observed value at every early evaluation. We therefore do not ship it.

## The predictor we ship, on the same splits

The package's default predictor is the latest observed value. It was scored on the same two
splits as an ungated reference row when the experiment closed, and this is what the reproduction
script checks:

| | false kills | joint rate | eval compute saved |
|---|---|---|---|
| random split | 18 of 200 | 9.0% | 78.0% |
| past-to-future split | 7 of 203 | 3.4% | 75.4% |

The random split is a breach. Over 2000 random resplits of the same 400 runs, the same rule
averages a 5.0% joint rate and lands on a breach 8.5% of the time, so the 18 sits in that
distribution's tail rather than showing a leak. A correct rule at this sample size breaches on
about 7% of splits.

## A possible fix, with mixed evidence

Holding kills until evaluation 18 and forecasting from the latest value, on the same 400 runs:

- **Savings:** 57.5% on the random split and 55.9% on the past-to-future split, with the same
  false-kill counts as above.
- **Over 2000 resplits:** joint rate 5.0%, savings 60%, and the best test run killed 13.6% of the
  time, against 24.8% without the hold.

These runs had already been seen, so that result is a hypothesis, and a later look at the same
pool cuts against it. In the whole-sweep comparison below, the held rule killed the pool's single
best run 58.6% of the time, against 1.0% without the hold. That run ranks 69th of 400 at
evaluation 18 and reaches 1st only at the end. A held rule ignores the noisy early evaluations,
so its threshold for the later ones is tighter, and a late bloomer crosses it. The share of the
five best runs killed still favours the hold slightly, 13.5% against 16.9%. The package leaves
the hold off by default.

## Against the heuristic pruners

This comparison is exploratory: it was run after the experiment closed, on the same 400 curves,
and was not pre-registered. `reproduce/baselines_cc03c.py` produces it.

All 400 runs arrive in a random order and each pruner decides from the first run. SureStop pays
for its calibration runs in full. Median and ASHA are Optuna's `MedianPruner` and
`SuccessiveHalvingPruner`, re-implemented in numpy and checked against Optuna's own stopping
points. The table averages 500 orders at α = 0.05.

| pruner | compute saved | good runs killed | top-5 runs killed | regret (nats) |
|---|---|---|---|---|
| SureStop joint, 60 calibration | 62.9% | 26.6% | 16.9% | 0.0000 |
| SureStop joint, 60 calibration, hold 18 | 46.7% | 25.9% | 13.5% | 0.0001 |
| SureStop conditional, 200 calibration | 28.8% | 1.7% | 0.0% | 0.0000 |
| Median, 5 startup, warmup 18 | 58.0% | 62.6% | 41.4% | 0.0002 |
| Median, 5 startup, no warmup | 91.8% | 83.6% | 86.3% | 0.0006 |
| ASHA, η = 3, rungs 2/6/18 | 87.8% | 79.4% | 83.0% | 0.0005 |

"Good runs killed" is a share of all 65 good runs in the pool. "Regret" is the best surviving
final loss minus the pool's best.

The rule does what it claims: it kills a quarter of the good runs where the heuristics kill 63%
to 84%. In this pool that buys a sweep almost nothing. Final losses span 2.1575 to 2.2170 with a
standard deviation of 0.013 nats, so the good runs are close to interchangeable, and ASHA ends
0.0005 nats from the best run while saving 88% of the compute. A sweep needs one winner. The
bound protects every good run, which is a different job.

That points the rule away from sweeps and toward fleets of runs where each good one matters:
per-customer fine-tunes, small models retrained on a schedule, large seed studies. Those repeat
one process, so the runs are exchangeable, and they come with an acceptance bar to use as τ.

## Against patience stopping

A fleet would have most of its runs passing. ASHA ignores the bar and stops most good runs, so
it is no rival there. Patience stopping and a loss threshold set by hand are. We pre-registered
a comparison on LCBench (35 tabular tasks, 2,000 random configs each, 50 epochs) as the
secondary claim of experiment CC-07 and ran it once. `reproduce/patience_baselines.py`
re-implements that replay with the package's rule; its SureStop rows differ from the registered
run by at most 0.1 point. Earlier versions of the conformal rule and of both thresholds had been
run on LCBench before; patience had not.

Each of 200 resplits per task draws a fold that pins the bar, a calibration fold and a test
fold. With the bar set so that 80% of runs pass, at α = 0.05:

| rule | evaluations skipped | good runs stopped before meeting the bar |
|---|---|---|
| SureStop conditional | 10.8% | 3.6% |
| tuned patience | 65.5% | 3.9% |
| tuned single-check threshold | 15.9% | 4.7% |
| naive per-evaluation threshold | 25.4% | 8.2% |

The claim was that no simple rule given the same calibration runs would stay within a 6% miss
budget and skip a point more than SureStop. It failed. Tuned patience skips 54.75 points more
(95% interval 49.5 to 60.0 over tasks) and is ahead on every task. Most LCBench runs stop
improving well before the last epoch, and a run that is going nowhere stops improving too, so
patience shortens the good runs and catches the bad ones: it skips 63.9% of the bad runs'
evaluations against SureStop's 39.5%. The single-check threshold also beat SureStop, by 5.1
points (3.9 to 6.2), within the budget and with no stated error rate.

On our own 400 curves the picture differs. Those runs follow a decaying schedule and their loss
keeps falling until near the end, so patience fires late and skips little. At the same bar the
two are about level (SureStop 18.0%, tuned patience 15.6%), and with 20% of runs passing
SureStop is far ahead (52.2% against 8.1%). That comparison is exploratory, because the arms and
bars were chosen on that pool. That the difference between the pools is whether runs stop
improving early is our reading of two pools, not a tested claim.

So on LCBench the rule was not the way to save compute. What it does that patience cannot is
judge a run against a bar and bound in advance how often that judgment stops a run that would
have passed. The naive threshold row is the cost of judging against a bar without calibration:
15.9% of good runs stopped early, 8.2% before they met the bar, against a 5% target.

Three limits. A run stopped after meeting the bar counts as delivered, and the accuracy it gives
up was not measured. The 35 tasks share one set of configs, so the interval understates the
uncertainty. And a loose bar on a sweep is not a fleet: no production fleet has been measured.

## The conditional guarantee

The joint bound let a third of the good runs die, and a reader who sees "5%" expects 5% of good
runs. Version 0.3 adds `guarantee="conditional"`, which bounds that share directly. It ranks the
scores of the m good calibration runs alone and sets λ to the ⌈(1−α)(m+1)⌉-th smallest. A new
good run is exchangeable with those m, so it scores above the k-th smallest of them with
probability 1 − k/(m+1), which is at most α. This is the one-class calibration Xie et al. use.

It needs at least ⌈1/α⌉ − 1 good calibration runs: 19 at α = 0.05, which at this pool's good
fraction is 114 runs on average and 156 to be 95% sure of having them (`calibration_size`). In
the table above it calibrates on 200. On the 200 runs it then
judges, it skips about 58% of the evaluations and kills about 3% of the good runs. Like the
comparison, this was measured after the pool closed.

## What this does not claim

- **The approach is established.** Calibrating a stop threshold on a predictor with a conformal
  guarantee is an established pattern. Xie et al. (arXiv:2602.13935) use the same device, a
  threshold on the maximum of a running score calibrated on one class only, to stop LLM
  reasoning traces, with a bound on the probability that any single trace stops falsely. Related
  work does the same for mixed-integer solvers and LLM agent episodes. As far as our search found,
  nobody has applied it to pruning training runs, and no major tuning library ships a pruner with a
  stated error guarantee. `prior-art.md` has the sweep.
- **Two settings, both sweeps.** One fine-tuning setup (one model, one dataset, one horizon)
  and LCBench's tabular tasks. Other models could have more spread between runs, or less.
- **Not the most compute saved.** ASHA saved more in a sweep and patience stopping saved far
  more on LCBench.
- **False alarms.** Even with a correct rule, a breach test on 200 runs flags about 7% of random
  splits. A single breach is weak evidence on its own.

## Try it

`surestop` wraps the rule as a numpy class and an Optuna pruner. The pruner runs the
first trials unpruned to calibrate, then freezes. `reproduce/reproduce_cc03c.py` checks that the
package reproduces the last-value rows above exactly, on both pre-registered splits, from the
curves in `reproduce/cc03c_pool.json`.

```python
study = optuna.create_study(sampler=optuna.samplers.RandomSampler(),
                            pruner=ConformalPruner(n_calibration=60, alpha=0.05))
```

The pruner is also in the OptunaHub registry, where
`optunahub.load_module(package="pruners/conformal")` loads it without installing surestop.
