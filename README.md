# SureStop

**An early warning that a training run will miss its bar, with a bound on how often it warns
about a run that would have passed.** You say what "ended well" means and pick α. SureStop flags
or stops a run as soon as it looks unlikely to get there. The rule bounds either the fraction of
all runs that were good and got stopped, or the chance that a good run gets stopped.

Every pruner in common use (median, percentile, successive halving, Hyperband) is a heuristic,
and none says how often it kills a run that would have finished well. This one does, under a
condition you can check: the runs you calibrate on and the runs you judge must come from the same
random process.

It was measured on 400 real LoRA fine-tuning runs under a pre-registered protocol, and compared
with patience stopping on LCBench's 35 tasks under a second one. It is not the way to save the
most compute: ASHA saved more in a sweep, and patience stopping saved far more on LCBench
([against patience stopping](#against-patience-stopping)). The 400 curves are in this repository
and LCBench is one download away. Three scripts reproduce every number quoted here, and CI runs
all of them except the half that needs the download.

## When to use it, and when not

**Use it when runs have a fixed length and are judged against a bar.** It flags, early, some of
the runs that will miss, and under `guarantee="conditional"` it bounds how often it flags a run
that would have passed:

- per-customer fine-tunes, where a stopped good run is a missed delivery;
- small models retrained on a schedule, such as one forecaster per store or one adapter per
  market;
- collecting every good run instead of the best one, for an ensemble, a model soup or a pool of
  teachers;
- pass-rate studies over hundreds of seeds, where the question is what share of runs reach a
  bar. Under the joint guarantee the measured share is low by at most α in expectation.

The first two also meet the rule's requirements without effort. They repeat one process, so the
runs are exchangeable, they come with an acceptance bar, which is the threshold the rule needs,
and they run often enough to calibrate. When customers or stores differ in loss scale, measure
each run against its own baseline so that one bar fits all of them.

**On LCBench, patience stopping saved far more compute.** In a pre-registered replay with the
bar set so that 80% of runs pass, patience stopping tuned on the same finished runs skipped 65.5%
of the evaluations and SureStop 10.8%, at a similar rate of stopping good runs too soon (3.9% and
3.6%). Most LCBench runs stop improving well before the last epoch, and a run that is going
nowhere stops improving too, so patience shortens the good runs and catches the bad ones. On our
own 400 fine-tuning runs, whose loss keeps falling until near the end, patience skipped little.
So SureStop probably has the most to offer where runs keep improving to a fixed end, which is a
reading of two pools and not a tested claim
([against patience stopping](#against-patience-stopping)).

**It is too small a tool for a handful of seeds.** A paper with 5 to 20 seed replicates is below
the calibration floor ([how many runs](#how-many-calibration-runs)), and killing seeds censors
the mean it reports.

No production fleet has been measured. Both measurements below are hyperparameter sweeps, and
the "80% of runs pass" bar is a loose bar on a sweep.

**For finding one winner, ASHA is the better tool.** A sweep needs one winner and
can afford to lose most of its good runs. On the 400 measured runs, successive halving killed 79%
of the good runs, saved 88% of the compute, and still ended within 0.0005 nats of the best run.
SureStop killed far fewer good runs and saved less
([the comparison](#against-the-heuristic-pruners)). If that trade doesn't matter to you, use
ASHA.

## Install

```
pip install surestop            # numpy + scipy
pip install "surestop[optuna]"  # adds the Optuna pruner
```

## Use

Plain numpy, on any training loop:

```python
from surestop import KillRule

# completed_curves: array of shape (runs, evaluations), lower is better
rule = KillRule(alpha=0.05, good_threshold=2.16).fit(completed_curves)

rule.should_kill(curve_so_far)     # True -> stop this run now
rule.kill_step(full_curve)         # where it would have fired, or None
rule.evaluate(held_out_curves)     # false kills, joint rate, savings
```

With Optuna, the first `n_calibration` trials run unpruned to calibrate, then the rule freezes:

```python
import optuna
from surestop import ConformalPruner

study = optuna.create_study(sampler=optuna.samplers.RandomSampler(),
                            pruner=ConformalPruner(n_calibration=60, alpha=0.05))
```

Pass `maximize=True` (or a `direction="maximize"` study) when higher is better.

Both classes take `guarantee="conditional"` to bound the chance that a good run is killed. The
default, `guarantee="joint"`, bounds the fraction of all runs that are good and killed.
[Two guarantees](#two-guarantees) explains the difference. The conditional guarantee is new in
0.3.0.

### How many calibration runs

`calibration_size` answers that before you spend the runs. New in 0.4.0.

```python
from surestop import calibration_size

calibration_size(alpha=0.05)                                    # 19, the hard floor
calibration_size(alpha=0.05, good_fraction=1/6,
                 guarantee="conditional")                       # 156
```

The conditional rule needs 19 *good* calibration runs at α = 0.05. When a sixth of runs are
good, 114 runs give 19 good ones on average, and it takes 156 to have them with 95% probability
(`confidence=0.95`, the default). Under the joint guarantee, passing `good_fraction` gives the
size at which the threshold is finite, so the rule does not kill every run: 36 runs when 8% of
runs are good. It sizes the calibration set for the rule to exist, and says nothing about how
much compute the rule then saves.

### As an alarm

`should_kill` does not have to kill anything. On a scheduled retrain, treat `True` as "this run
is unlikely to meet its bar" and page someone at that evaluation instead of at the end. The same
bound then reads as a false-alarm rate: under `guarantee="conditional"`, a retrain that would
have met the bar raises the alarm with probability at most α.

The bound covers runs drawn from the process you calibrated on. A retrain that fails because the
data pipeline broke is not one of those, which is the case you want flagged, but the bound says
nothing about how early the alarm fires for it. Recalibrate when the process changes. This use
has not been measured.

### From OptunaHub

The same pruner is in the OptunaHub registry as
[`pruners/conformal`](https://github.com/optuna/optunahub-registry/tree/main/package/pruners/conformal),
so an Optuna user can load it without installing surestop:

```python
import optunahub

module = optunahub.load_module(package="pruners/conformal")
pruner = module.ConformalPruner(n_calibration=60, alpha=0.05)
```

The registry entry is currently the 0.3.0 pruner, with both guarantees
([registry PR #456](https://github.com/optuna/optunahub-registry/pull/456), merged 2026-12-02);
`optunahub/` in this repo is synced to 0.4.0 (`calibration_size`) in
[registry PR #466](https://github.com/optuna/optunahub-registry/pull/466).

## The rule

A run is *good* if its final value ends at or below a threshold τ. At every evaluation, a
predictor forecasts the final value from the curve so far. The default predictor is the latest
observed value.

To calibrate, take n runs that have already finished. For each good one, record its worst moment:
the largest gap between forecast and τ at any evaluation. Runs that are not good contribute
nothing. Set λ to the ⌈(1−α)(n+1)⌉-th smallest of these scores. A new run is killed at the first
evaluation where its forecast exceeds τ + λ.

This is conformal risk control on the loss "good and killed". Taking the worst moment across all
evaluations means one threshold covers every look at a run, so there is no correction for
multiple looks. The guarantee needs the calibration runs and the new runs to be exchangeable.
Random sampling gives that. Adaptive samplers such as TPE do not.

### Two guarantees

**Joint (default).** The rule above. Of all the runs you judge, the expected fraction that are
good and killed is at most α. When good runs are rare this allows a large share of them to die.
In the measurement below good runs were a sixth of all runs, so a 5% joint budget let about a
third of the good runs be killed.

**Conditional (`guarantee="conditional"`).** A good run is killed with probability at most α.
The rule ranks the scores of the m good calibration runs alone and sets λ to the
⌈(1−α)(m+1)⌉-th smallest. A new good run is exchangeable with those m, so its score is equally
likely to fall in any of the m+1 positions among them, and it lands above the k-th smallest with
probability 1 − k/(m+1), which that choice of k keeps at or below α.

The conditional rule costs more in two ways. It needs at least ⌈1/α⌉ − 1 good calibration runs,
which is 19 at α = 0.05. When a sixth of runs are good that is 114 calibration runs on average,
and 156 to be 95% sure of having them ([how many runs](#how-many-calibration-runs)). It also
saves less compute, because a threshold that spares 95% of good runs sits higher than one that
spares two thirds of them.

## What was measured

Experiment CC-03c, pre-registered before any run finished:

- **Runs:** 400 LoRA fine-tunes of Qwen2.5-0.5B on dolly-15k, 750 steps each, validation loss
  measured 50 times per run.
- **Configs:** i.i.d. draws from a frozen hyperparameter prior (`docs/hyperparameter-prior.md`).
- **τ:** pinned from an earlier pool before the first run landed.
- **Splits:** two, one random and one past-to-future by night, each about half calibration and
  half test.

The pre-registered rule used a fitted power-law predictor. On both splits it kept the bound and
saved about half the evaluation compute:

| split | false kills | joint rate (95% CI) | eval compute saved |
|---|---|---|---|
| random | 13 of 200 | 6.5% (3.5–10.9%) | 52.2% |
| past-to-future | 11 of 203 | 5.4% (2.7–9.5%) | 52.8% |

A rule that kills every run immediately was scored by the same gate and failed on both splits.

**The flaw that run found:** every kill fired at the 3rd of 50 evaluations. Early rankings only
match final rankings from about evaluation 18. The rule stayed within budget because the bound
held. The fitted power law ranked runs worse than the latest observed value at every early
evaluation.

**What this package ships instead,** and what the reproduction script checks:

| predictor | hold until | random split | past-to-future split | 2000 resplits |
|---|---|---|---|---|
| last value | none | 18 of 200 (9.0%), 78% saved | 7 of 203 (3.4%), 75% saved | joint 5.0%, breach 8.5% |
| last value | eval 18 | 18 of 200 (9.0%), 57% saved | 7 of 203 (3.4%), 56% saved | joint 5.0%, breach 8.6% |

The random split's 18 of 200 is a breach. It sits at the 95th percentile of that rule's own
resplit distribution, whose mean is 5.0%, so it reads as a split tail rather than a leak. A
correct rule at this sample size lands on a breach in about 7% of splits.

The held version was chosen *after* seeing these 400 runs, so its numbers are a hypothesis, and
the evidence on whether it protects the best runs is mixed. Over the 2000 resplits it killed the
best test run 13.6% of the time, against 24.8% without the hold. In the whole-sweep comparison
below it killed the pool's single best run 58.6% of the time, against 1.0% without the hold. That
run ranks 69th of 400 at evaluation 18 and reaches 1st only at the end, and a held rule sets a
tighter threshold for the later evaluations. The hold is off by default.

Full account: `docs/writeup.md`. Run the check yourself:

```
python reproduce/reproduce_cc03c.py
```

## Against the heuristic pruners

This comparison is exploratory. It was run after the experiment closed, on the same 400 curves,
and was not pre-registered.

All 400 runs arrive in a random order and each pruner decides from the first run. SureStop pays
for its calibration runs in full. Median and ASHA are Optuna's `MedianPruner` and
`SuccessiveHalvingPruner`, and a test replays runs through Optuna itself to check that the
stopping points agree exactly. The table averages 500 orders, at α = 0.05.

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

- **SureStop keeps the good runs and the heuristics don't.** It kills about a quarter of them
  under the joint guarantee and under 2% under the conditional one. The heuristics kill 63% to
  84%.
- **Against median pruning with warmup, SureStop wins on both columns.** The joint rule saves more
  compute (62.9% against 58.0%) and kills fewer than half as many good runs (26.6% against
  62.6%). Against ASHA it is a trade: ASHA saves about 25 points more compute and kills three
  times as many good runs.
- **Against ASHA, SureStop costs less in total once a killed good run costs about 3 full runs.**
  The break-even is ASHA's extra compute saved, in full runs, divided by the extra good runs it
  kills: (0.878 − 0.629) × 400 / ((0.794 − 0.266) × 65) = 99.6 / 34.3 = 2.9 for the joint rule,
  and 4.7 for the conditional one. A missed delivery or a lost member of an ensemble plausibly costs
  that much. A sweep trial you can rerun does not, so a sweep should use ASHA. The script prints
  the break-even for every arm against ASHA and against median pruning with warmup.
- **In this pool that protection changes the sweep's result by almost nothing.** Final losses
  span 2.1575 to 2.2170, with a standard deviation of 0.013 nats, and the worst regret in the
  table is 0.0006 nats. The good runs are close to interchangeable, so losing most of them costs
  a sweep nothing it can measure.
- **The conditional rule's saving is all in the second half.** Its first 200 runs calibrate and
  run in full. On the 200 it judges, it skips about 58% of the evaluations and kills about 3% of
  the good runs. A fleet that calibrates once and then runs for months would keep that rate
  for as long as its runs stay exchangeable with the calibration runs. No fleet has been measured.

Run it yourself:

```
python reproduce/baselines_cc03c.py --check
```

## Against patience stopping

When most runs pass their bar, ASHA is no rival: it ignores the bar and stops most of the good
runs. The rules someone would actually reach for are patience stopping and a loss threshold set
by hand. This comparison gives every rule the same finished runs to learn from and scores it on
runs it has not seen.

Each resplit draws three disjoint folds from a pool: one pins the bar τ, one calibrates, one
scores. The bar is set so that 80% of runs pass (a loose bar, as a fleet would have) or 20% (a
sweep). Tuned patience is the patience, from 1 to 25 evaluations, that skips the most on the
calibration fold while stopping at most α of its good runs before they meet the bar. The tuned
single-check threshold checks once, at the 95th percentile of the good calibration runs, at the
evaluation where that skips the most; nothing checks its miss rate.

**On LCBench, pre-registered at the 80% bar.** 35 tabular tasks, 2,000 random configs each, 50
epochs of validation error (Zimmer, Lindauer & Hutter 2021), 200 resplits per task (10 for ASHA
and median), α = 0.05. This was the secondary claim of experiment CC-07. Its bar, arms and pass
criterion were fixed before these arms ran on LCBench. Earlier versions of the conformal rule
and of both thresholds had been run on LCBench, with a different predictor and a stricter bar.
Patience had not. With 80% of runs passing:

| rule | evaluations skipped | good runs stopped early | good runs stopped before meeting the bar |
|---|---|---|---|
| SureStop conditional | 10.8% | 4.2% | 3.6% |
| SureStop joint | 12.7% | 5.4% | 4.6% |
| tuned patience | 65.5% | 96.0% | 3.9% |
| patience 5 | 56.6% | 93.1% | 2.6% |
| tuned single-check threshold | 15.9% | 5.5% | 4.7% |
| naive per-evaluation threshold | 25.4% | 15.9% | 8.2% |
| median, 5 startup, warmup 18 | 51.5% | 77.0% | 5.2% |
| ASHA, η = 3, rungs 2/6/18 | 87.3% | 93.9% | 33.7% |

The last two columns are shares of the good runs. A patience rule stops nearly every good run
early, almost always after its best value has met the bar, so the last column is the harm.

- **Tuned patience skips six times what SureStop does.** The gap is 54.75 points of
  evaluations, with a 95% interval of 49.5 to 60.0 from a bootstrap over tasks, and patience is
  ahead on all 35 tasks (by 11.8 to 90.8 points). The pre-registered claim was that no simple
  rule would stay within a 6% miss budget and beat SureStop by a point. It failed.
- **Patience also catches the bad runs.** It skips 63.9% of the evaluations of runs that miss
  the bar, against SureStop's 39.5%.
- **A carefully placed single check also beat SureStop.** It skips 15.9% against 10.8%, a gap
  of 5.1 points (95% interval 3.9 to 6.2, ahead on 33 of 35 tasks), and stays within the miss
  budget here. It comes with no stated error rate: on the 400 curves below it stopped 6.2% and
  9.3% of good runs too soon.
- **Median pruning with a warmup also stayed within the budget** (5.2%) and skipped 51.5%.
- **The careless threshold breaks the budget.** The same percentile at every epoch stops 15.9%
  of good runs early, 8.2% before they meet the bar, against a 5% target. That is the cost of
  looking 47 times without accounting for it, which SureStop's calibration does.
- **At the 20% bar the two are not separated.** Tuned patience skips 45.3% and SureStop
  conditional 35.4%, a gap of 9.8 points with an interval of −0.7 to 20.8, and patience is
  ahead on 18 of 35 tasks. The single check skips 52.4% there and stops 7.2% of good runs
  early. This bar was not part of the pre-registered claim.

**On the 400 LoRA curves, exploratory.** The arms and the bars were chosen on this pool, so
this describes it and proves nothing. These runs follow a decaying schedule and their loss keeps
falling until near the end, so patience fires late and skips little:

| rule | skipped, 20% pass | skipped, 80% pass | good runs stopped before meeting the bar, 80% pass |
|---|---|---|---|
| SureStop conditional | 52.2% | 18.0% | 4.7% |
| tuned patience | 8.1% | 15.6% | 4.3% |
| tuned single-check threshold | 66.1% | 21.1% | 6.2% |

At the 80% bar the two are about level here, and at the 20% bar SureStop is far ahead. What
separates the two pools is probably whether runs stop improving before the end. That is a
reading of two pools, not a tested claim.

What this leaves out:

- The count treats a run stopped after meeting the bar as delivered. This script does not
  measure the accuracy such a run gives up by not running to the end.
- Running both rules together was not tested here. Their error rates would add.
- The 35 tasks share one set of 2,000 configs, so the interval over tasks understates the
  uncertainty.
- A bar that 80% of a sweep passes is not a fleet. A fleet's runs differ by data and seed, a
  sweep's by config.

Run it yourself. The 400-curve part needs nothing but this repository. The LCBench curves are
not redistributed here, because their figshare record carries no licence, so `--fetch`
downloads them (339 MB) and builds a local cache:

```
python reproduce/patience_baselines.py --check
python reproduce/patience_baselines.py --lcbench --fetch --check
```

## What the bound does not cover

- **It needs exchangeable runs.** With a random or quasi-random sampler the bound holds. With
  TPE, Gaussian-process or CMA-ES samplers it does not. The Optuna pruner warns once and carries
  on, but do not rely on the bound there.
- **The default bounds the joint rate, and the share of good runs killed can be much larger.**
  When good runs are rare, a large share of them can still die: about a third in the measurement
  above, mostly borderline ones. Use `guarantee="conditional"` if that matters.
- **It does not make a sweep find a better winner.** See
  [the comparison](#against-the-heuristic-pruners).
- **An estimated τ gives a measured bound rather than a proven one.** `good_quantile` estimates τ from the
  calibration runs. Simulations put the realized rate at 0.88 to 0.97 times α. Pass a real
  `good_threshold` when you have one.
- **α = 0.05 needs at least 19 calibration runs** under the joint guarantee and 19 *good*
  calibration runs under the conditional one. The certified threshold gets loose with few good
  runs. Sweeps of a few dozen trials are too small for this.
- **It does not save the most compute.** ASHA saved more in a sweep, and patience stopping
  saved far more on LCBench.
- **It does not find every run that will miss.** The bound is on flagging a run that would have
  passed. Nothing bounds how many failing runs it flags, or how early.
- **Two settings so far, both sweeps.** One fine-tuning setup (one model, one dataset, one
  horizon) and LCBench's tabular tasks. No production fleet.

## Layout

| path | what |
|---|---|
| `src/surestop/` | `KillRule` (numpy/scipy) and `ConformalPruner` (Optuna) |
| `tests/` | both bounds hold on synthetic exchangeable runs, the same assertions fail on a rule that leaks 2× its budget, the baseline pruners match Optuna's, and the patience comparison uses the package's rule |
| `reproduce/` | the 400 curves, the pre-registered splits and targets, and three scripts with their committed output: the reproduction, the comparison against median and ASHA, and the comparison against patience stopping (which downloads LCBench) |
| `docs/` | the write-up, the prior-art sweep, and the frozen hyperparameter prior the curves were drawn from |
| `optunahub/` | the source of the OptunaHub registry entry `pruners/conformal` (synced to 0.4.0, proposed in registry PR #466) |

## Related work

Calibrating a stop threshold on a predictor with a conformal guarantee is an established pattern. Xie et al.
(arXiv:2602.13935) use the same device, a threshold on the maximum of a running score calibrated
on one class only, to stop LLM reasoning traces. Related work does the same for mixed-integer
solvers and LLM agent episodes. As far as a search found, nobody has applied it to pruning
training runs, and no major tuning library ships a pruner with a stated error guarantee.
`docs/prior-art.md` has the sweep.

## Citing

Concept DOI: [10.5281/zenodo.22726440](https://doi.org/10.5281/zenodo.22726440), which always resolves
to the newest version. `CITATION.cff` has the full entry. The curves are a measurement, released
under the same MIT licence as the code.
