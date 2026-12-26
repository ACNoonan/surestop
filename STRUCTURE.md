# Structure — surestop

**Kind: artifact (public package and measurement).** The research work that produced it lives in a
private repository. This repository holds what a reader can install, run, and check.

## The one rule

> **Everything here must run for a stranger, from a clean checkout, and show the recorded numbers
> are the package's numbers.**

`reproduce/reproduce_cc03c.py` is that check. Its committed output,
`reproduce_cc03c_RESULTS.txt`, is what a reader diffs their run against. If the two disagree, the
package has drifted from what was measured. `reproduce/baselines_cc03c.py` is the same check for
the comparison against median pruning and ASHA, which is exploratory.
`reproduce/patience_baselines.py` is the same check for the comparison against patience stopping.
Its LCBench half needs a 339 MB download, because the LCBench figshare record carries no licence
and the curves are not redistributed here. CI runs the half that uses the 400 curves; run the
LCBench half by hand with `--lcbench --fetch --check` before quoting its table.

## Map

```
README.md                 what this is, how to use it, what was measured, what the bound omits
STRUCTURE.md              this file
LICENSE                   MIT
pyproject.toml            builds surestop from src/
src/surestop/
  core.py                 KillRule: fit on completed curves, decide on partial ones; joint or
                          conditional guarantee
                          calibration_size: how many calibration runs either guarantee needs
  optuna_pruner.py        ConformalPruner: shadow mode for n_calibration trials, then frozen
tests/
  test_core.py            both bounds hold on exchangeable synthetic runs; a 2× leak fails the same checks
  test_optuna_pruner.py   shadow mode, pruning after, the adaptive-sampler warning
  test_baselines.py       the numpy median and ASHA rules stop where Optuna's pruners stop
  test_patience_baselines.py   the patience comparison's SureStop arm is KillRule, stop for stop;
                          patience and its miss count behave as described on known curves
reproduce/
  cc03c_pool.json         400 curves × 50 evaluations, with each run's sampled config
  cc03c_targets.json      alpha, tau, both pre-registered splits, and every number recorded at close
  SHA256SUMS              SHA-256 digests for the shipped pool, targets, and committed result tables
  reproduce.sh            verifies SHA256SUMS and runs reproduce_cc03c.py + both CI baseline checks
  negative_control.sh     copies reproduce/ to a temp dir, tampers with pool/targets/results, and
                          asserts checksum verification and recomputation both exit non-zero
  reproduce_cc03c.py      re-runs the shipped rule on the splits and compares
  reproduce_cc03c_RESULTS.txt   committed output
  baselines_cc03c.py      whole-sweep comparison: SureStop against median pruning and ASHA,
                          with the break-even cost of a killed good run
  baselines_cc03c_RESULTS.txt   committed output
  patience_baselines.py   SureStop against patience stopping and hand-set thresholds, at a sweep
                          bar and a fleet bar: on the 400 curves (exploratory) and on LCBench
                          (pre-registered as CC-07); --fetch downloads LCBench into reproduce/data/
  patience_baselines_cc03c_RESULTS.txt     committed output, checked by CI
  patience_baselines_lcbench_RESULTS.txt   committed output, checked by hand (needs the download)
  data/                   the local LCBench cache, gitignored
docs/
  writeup.md              the measurement, what went wrong, the comparisons with the heuristics and with
                          patience stopping, and both guarantees
  prior-art.md            the sweep that found the mechanism taken and the application open
  hyperparameter-prior.md the frozen prior every curve was drawn from
optunahub/package/pruners/conformal/
                          the registry entry, self-contained. Merged into optuna/optunahub-registry as
                          pruners/conformal (PR #417, 2026-10-07; 0.3.0 in PR #456, 2026-12-02). This
                          copy is synced to 0.4.0 (adds calibration_size and patience-comparison note),
                          proposed in registry PR #466
.github/workflows/test.yml   tests plus the reproduction and both comparisons (the 400-curve half
                          of the patience one), on three Python versions
```
