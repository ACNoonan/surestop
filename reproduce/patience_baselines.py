"""SureStop against patience stopping and hand-set thresholds, at a sweep bar and a fleet bar.

Two pools, two standings:

- **LCBench** (`--lcbench`): 35 tabular tasks x 2,000 random configs x 50 epochs of validation
  error (Zimmer, Lindauer & Hutter 2021). The fleet-bar comparison was the secondary claim of
  experiment CC-07, pre-registered and run once on 2026-12-18. This script re-implements that
  replay with the package's `KillRule`; the registered run used its own arithmetic for the same
  rule, and the SureStop rows differ from it by at most 0.1 point. The curves are not in this
  repository, because their figshare record carries no licence. `--fetch` downloads them
  (339 MB) and builds a local cache.
- **The 400 CC-03c curves** (default): the pool in this directory. EXPLORATORY. The arms and
  the two bars were chosen while looking at these numbers, so they describe this pool only.

**The replay.** Each resplit draws three disjoint folds from one pool of finished runs: a tau
fold that pins the bar, a calibration fold every rule may learn from, and a test fold every rule
is scored on. tau is the 20th percentile of the tau fold's final values (the sweep bar: a fifth
of runs are good) or the 80th (the fleet bar: four fifths are good). A run is good if its final
value is at or below tau.

**The arms.**
- SureStop: `surestop.KillRule`, alpha = 0.05, first kill at the 3rd evaluation, joint and
  conditional guarantee.
- patience 5: stop when the best value has not improved for 5 evaluations.
- tuned patience: the patience p in 1..25 that skips the most evaluations on the calibration
  runs while stopping at most alpha of the good ones before they meet the bar.
- tuned single-check threshold: one check at one evaluation, at the 95th percentile of the good
  calibration runs there; the evaluation is the one that skips the most on calibration. Nothing
  checks its miss rate.
- naive per-evaluation threshold: that 95th percentile at every evaluation from the 3rd, kill on
  the first exceedance, with no correction for looking many times.
- ASHA and median: `baselines_cc03c.py`'s rules, run over the calibration runs and then the test
  runs as one stream, on the first resplits only (they do not use tau).

**The columns.**
- saved: evaluations skipped, as a share of all test evaluations.
- bad saved: the same share among the runs that are not good.
- good stopped: share of good runs stopped early.
- good missed: share of good runs stopped before their best value so far reached tau. A
  patience rule stops most good runs after they have met the bar, which does no harm by this
  measure; "good missed" is the harm.

Run:  python reproduce/patience_baselines.py                    the 400 CC-03c curves
      python reproduce/patience_baselines.py --lcbench --fetch  download LCBench, then replay it
      python reproduce/patience_baselines.py --lcbench          replay from the local cache
      add --check to compare with the committed output
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from baselines_cc03c import asha_stops, median_stops  # noqa: E402
from surestop import KillRule  # noqa: E402
from surestop.core import NotEnoughCalibration  # noqa: E402

ALPHA = 0.05
MIN_PEEK = 2
BARS = {"sweep": 0.20, "fleet": 0.80}

LCBENCH_URL = "https://ndownloader.figshare.com/files/21188598"
LCBENCH_MD5 = "26c8493006358a15ce12041c0bfc12a2"
CACHE = HERE / "data" / "lcbench_val_error.npz"


# ── the rules ─────────────────────────────────────────────────────────────────
def surestop_stops(cal: np.ndarray, test: np.ndarray, tau: float, guarantee: str) -> np.ndarray:
    """Index of each test run's last evaluation under the package's rule. `fire` is the
    expression `KillRule.evaluate` uses; a test checks it against `KillRule.kill_step`."""
    T = test.shape[1]
    try:
        rule = KillRule(alpha=ALPHA, guarantee=guarantee, good_threshold=tau, min_peek=MIN_PEEK).fit(cal)
    except NotEnoughCalibration:
        return np.full(len(test), T - 1)
    lo = rule.first_peek_
    fire = test[:, lo: T - 1] - rule.lambda_ > rule.tau_
    return np.where(fire.any(axis=1), lo + fire.argmax(axis=1), T - 1)


def patience_stops(curves: np.ndarray, p: int) -> np.ndarray:
    """Stop at the first evaluation t whose running best last improved p or more evaluations ago."""
    n, T = curves.shape
    best = np.minimum.accumulate(curves, axis=1)
    improved = np.ones((n, T), bool)
    improved[:, 1:] = best[:, 1:] < best[:, :-1]
    last_best = np.maximum.accumulate(np.where(improved, np.arange(T), 0), axis=1)
    fire = (np.arange(T) - last_best >= p)[:, : T - 1]
    return np.where(fire.any(axis=1), fire.argmax(axis=1), T - 1)


def metrics(curves: np.ndarray, stop: np.ndarray, tau: float) -> dict[str, float]:
    n, T = curves.shape
    good = curves[:, -1] <= tau
    stopped = stop < T - 1
    best_at_stop = np.minimum.accumulate(curves, axis=1)[np.arange(n), stop]
    ng, nb = max(int(good.sum()), 1), max(int((~good).sum()), 1)
    return {
        "saved": float(1 - (stop + 1).sum() / (n * T)),
        "bad_saved": float(1 - (stop[~good] + 1).sum() / (nb * T)),
        "good_stopped": float((stopped & good).sum() / ng),
        "good_missed": float((stopped & good & (best_at_stop > tau)).sum() / ng),
    }


def tune_patience(cal: np.ndarray, tau: float) -> int:
    best_p, best_saved = 25, -1.0
    for p in range(1, 26):
        m = metrics(cal, patience_stops(cal, p), tau)
        if m["good_missed"] <= ALPHA and m["saved"] > best_saved:
            best_p, best_saved = p, m["saved"]
    return best_p


def naive_stops(cal: np.ndarray, test: np.ndarray, tau: float) -> np.ndarray:
    T = cal.shape[1]
    G = cal[cal[:, -1] <= tau]
    if len(G) == 0:
        return np.full(len(test), T - 1)
    fire = (test > np.quantile(G, 1 - ALPHA, axis=0))[:, MIN_PEEK: T - 1]
    return np.where(fire.any(axis=1), MIN_PEEK + fire.argmax(axis=1), T - 1)


def single_check_stops(cal: np.ndarray, test: np.ndarray, tau: float) -> np.ndarray:
    T = cal.shape[1]
    G = cal[cal[:, -1] <= tau]
    if len(G) == 0:
        return np.full(len(test), T - 1)
    thr = np.quantile(G, 1 - ALPHA, axis=0)
    k = int(((cal > thr) * (T - 1 - np.arange(T))).sum(axis=0)[: T - 1].argmax())
    return np.where(test[:, k] > thr[k], k, T - 1)


def stream_stops(cal: np.ndarray, test: np.ndarray, order: np.ndarray) -> dict[str, np.ndarray]:
    Y = np.concatenate([cal, test])
    o = np.concatenate([np.arange(len(cal)), len(cal) + order])
    return {
        "ASHA, eta 3, rungs 2/6/18": asha_stops(Y, o)[len(cal):],
        "median, 5 startup, warmup 18": median_stops(Y, o, 5, 17)[len(cal):],
        "median, 5 startup, no warmup": median_stops(Y, o, 5, 0)[len(cal):],
    }


# ── the replay ────────────────────────────────────────────────────────────────
def replay(Y: np.ndarray, n_tau: int, n_cal: int, n_test: int, r: int, r_stream: int,
           seed: int) -> dict[str, dict[str, dict[str, float]]]:
    """bar -> arm -> metric, each the mean over resplits."""
    rng = np.random.default_rng(seed)
    acc: dict[str, dict[str, list[dict[str, float]]]] = {b: {} for b in BARS}
    for b in range(r):
        p = rng.permutation(len(Y))
        f_tau, cal = Y[p[:n_tau], -1], Y[p[n_tau: n_tau + n_cal]]
        test = Y[p[n_tau + n_cal: n_tau + n_cal + n_test]]
        stream = stream_stops(cal, test, rng.permutation(len(test))) if b < r_stream else {}
        for bar, q in BARS.items():
            tau = float(np.quantile(f_tau, q))
            arms = {
                "SureStop conditional": surestop_stops(cal, test, tau, "conditional"),
                "SureStop joint": surestop_stops(cal, test, tau, "joint"),
                "patience 5": patience_stops(test, 5),
                "tuned patience": patience_stops(test, tune_patience(cal, tau)),
                "tuned single-check threshold": single_check_stops(cal, test, tau),
                "naive per-evaluation threshold": naive_stops(cal, test, tau),
                **stream,
            }
            for name, stop in arms.items():
                acc[bar].setdefault(name, []).append(metrics(test, stop, tau))
    return {bar: {a: {k: float(np.mean([m[k] for m in ms])) for k in ms[0]} for a, ms in arms.items()}
            for bar, arms in acc.items()}


def render(res: dict[str, dict[str, float]]) -> list[str]:
    out = [f"{'arm':34s} {'saved':>7s} {'bad saved':>10s} {'good stopped':>13s} {'good missed':>12s}"]
    for name, m in res.items():
        out.append(f"{name:34s} {100 * m['saved']:6.1f}% {100 * m['bad_saved']:9.1f}% "
                   f"{100 * m['good_stopped']:12.1f}% {100 * m['good_missed']:11.1f}%")
    return out


def cc03c_text() -> str:
    Y = np.array([r["val_ce"] for r in json.loads((HERE / "cc03c_pool.json").read_text())["runs"]], dtype=float)
    res = replay(Y, n_tau=100, n_cal=150, n_test=150, r=400, r_stream=40, seed=1807)
    out = [f"pool {Y.shape[0]} CC-03c runs x {Y.shape[1]} evaluations · alpha {ALPHA} · 400 resplits "
           "(tau fold 100, calibration 150, test 150) · 40 for ASHA and median"]
    for bar, q in BARS.items():
        out += ["", f"{bar} bar: {q:.0%} of runs good"] + render(res[bar])
    out += ["", "EXPLORATORY: the arms and the bars were chosen on this pool."]
    return "\n".join(out) + "\n"


def lcbench_text() -> str:
    if not CACHE.exists():
        sys.exit(f"{CACHE} not found. Run with --lcbench --fetch to download LCBench and build it.")
    z = np.load(CACHE, allow_pickle=False)
    err, tasks = z["val_error"].astype(np.float64), [str(d) for d in z["datasets"]]
    assert err.shape == (35, 2000, 50) and np.isfinite(err).all(), err.shape
    per_task = [replay(err[ti], n_tau=300, n_cal=500, n_test=1200, r=200, r_stream=10,
                       seed=2026121807 + ti) for ti in range(len(tasks))]
    out = [f"pool LCBench, {len(tasks)} tasks x {err.shape[1]} configs x {err.shape[2]} epochs · alpha {ALPHA} · "
           "200 resplits per task (tau fold 300, calibration 500, test 1200) · 10 for ASHA and median",
           "each number is the mean over the 35 tasks of the per-task mean over resplits"]
    for bar, q in BARS.items():
        mean = {a: {k: float(np.mean([t[bar][a][k] for t in per_task])) for k in per_task[0][bar][a]}
                for a in per_task[0][bar]}
        out += ["", f"{bar} bar: {q:.0%} of runs good"] + render(mean)
        out += ["", "saved, minus SureStop conditional's (points; bootstrap over tasks, 95%):"]
        for rival in ("tuned patience", "tuned single-check threshold"):
            d = np.array([t[bar][rival]["saved"] - t[bar]["SureStop conditional"]["saved"] for t in per_task])
            boot = d[np.random.default_rng(7).integers(0, len(d), (10_000, len(d)))].mean(axis=1)
            out.append(f"  {rival:30s} {100 * d.mean():+6.2f} [{100 * np.percentile(boot, 2.5):+.1f}, "
                       f"{100 * np.percentile(boot, 97.5):+.1f}] · ahead on {int((d > 0).sum())} of {len(d)} tasks "
                       f"· per task {100 * d.min():+.1f} to {100 * d.max():+.1f}")
    out += ["", "CC-07 pre-registered the fleet-bar comparison and ran it once, on 2026-12-18. This script",
            "re-implements that replay with the package's KillRule, so its SureStop rows differ from the",
            "registered run by at most 0.1 point. The sweep-bar rows were not part of the registered claim.",
            "The 35 tasks share one set of 2,000 configs, so the intervals understate the uncertainty."]
    return "\n".join(out) + "\n"


# ── LCBench: download and cache ───────────────────────────────────────────────
def build_cache(zip_path: Path | None) -> None:
    """Download data_2k_lw.zip from figshare (or read `zip_path`), check its md5, and write the
    validation-error curves for epochs 1..50 to a local cache. Parsing the JSON takes
    about 10 seconds and 4 GB of memory."""
    CACHE.parent.mkdir(exist_ok=True)
    if zip_path is None:
        zip_path = CACHE.parent / "data_2k_lw.zip"
        if not zip_path.exists():
            print(f"downloading {LCBENCH_URL} (339 MB) ...", flush=True)
            req = urllib.request.Request(LCBENCH_URL, headers={"User-Agent": "surestop-reproduce"})
            with urllib.request.urlopen(req) as r, open(zip_path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
    md5 = hashlib.md5()
    with open(zip_path, "rb") as f:
        while chunk := f.read(1 << 20):
            md5.update(chunk)
    if md5.hexdigest() != LCBENCH_MD5:
        sys.exit(f"{zip_path} has md5 {md5.hexdigest()}, expected {LCBENCH_MD5}")
    print("md5 ok; parsing ...", flush=True)
    with zipfile.ZipFile(zip_path) as zf, zf.open("data_2k_lw.json") as f:
        raw = json.load(f)
    tasks = sorted(raw)
    # 52 logged entries per curve: a pre-training evaluation, then one per epoch, then one
    # extra entry that equals the 50th epoch's in 87% of curves. It is dropped: epochs 1..50
    # are entries 1..50.
    acc = np.array([[raw[d][str(j)]["log"]["Train/val_accuracy"][1:51] for j in range(2000)] for d in tasks])
    assert acc.shape == (35, 2000, 50) and np.isfinite(acc).all() and acc.max() > 1.5, acc.shape
    np.savez_compressed(CACHE, val_error=(1.0 - acc / 100.0).astype(np.float32), datasets=np.array(tasks))
    print(f"wrote {CACHE}")


def main() -> int:
    args = sys.argv[1:]
    lcbench = "--lcbench" in args
    if "--fetch" in args or "--zip" in args:
        build_cache(Path(args[args.index("--zip") + 1]) if "--zip" in args else None)
    text = lcbench_text() if lcbench else cc03c_text()
    print(text, end="")
    if "--check" in args:
        name = f"patience_baselines_{'lcbench' if lcbench else 'cc03c'}_RESULTS.txt"
        if text != (HERE / name).read_text():
            print(f"\nDOES NOT MATCH {name} — do not quote that table")
            return 1
        print(f"\nMATCHES {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
