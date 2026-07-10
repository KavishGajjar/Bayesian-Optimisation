#!/usr/bin/env python3
"""
diagnose_full.py  --  thorough LIVE diagnosis to design the final algorithm honestly
====================================================================================
Answers three questions with fresh live data (no old data used):

  (1) SHAPE + OPTIMUM of each variable  -> dense BENCH scans at a good baseline.
  (2) IS BENCH A FAITHFUL PROXY FOR PILOT?  -> 12 diverse recipes measured on BOTH
      scales; a pilot-vs-bench scatter + Spearman rank correlation. Spearman ~ 1
      means "best on bench = best on pilot" (order-preserving) -> we may optimize
      on cheap bench and confirm on pilot. Below ~0.9 => bench misleads on some
      variables and those must be optimized on pilot directly.
  (3) PILOT YIELD at the bench-chosen optimum -> the combined-best confirmation.

Cost ~45k EUR (mostly the paired bench+pilot points in step 2). Every experiment
is logged to live_data.csv; figures go to ./figures/.

    python diagnose_full.py                 # uses config.json / env credentials
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

import main as bo

def lhs(n, rng, d=5):
    """Latin-Hypercube in [0,1]^d (own helper; independent of main.py)."""
    n = max(int(n), 1)
    try:
        from scipy.stats import qmc
        return qmc.LatinHypercube(d=d, seed=int(rng.integers(2**31 - 1))).random(n)
    except Exception:
        return rng.random((n, d))

KEYS = bo.KEYS
COST = bo.COST
LOW, HIGH = bo.LOW, bo.HIGH
BOUNDS = {k: (float(LOW[i]), float(HIGH[i])) for i, k in enumerate(KEYS)}
FIG_DIR = "figures"
LOG = "live_data.csv"

# good baseline (near-optimal, taken from the clean sensitivity sweeps)
BASE = {"T": 37.0, "pH": 8.0, "F1": 1.5, "F2": 0.4, "F3": 2.0}
# per-variable bench scan density (sharp/interior variables get more points)
NPTS = {"T": 9, "pH": 9, "F1": 7, "F2": 9, "F3": 7}
N_PAIR = 12            # diverse recipes for the faithfulness test
# region for the faithfulness recipes: broad but centred on the good region
PAIR_LOW  = {"T": 30, "pH": 6.0, "F1": 0.3, "F2": 0.1, "F3": 0.8}
PAIR_HIGH = {"T": 45, "pH": 9.5, "F1": 2.0, "F2": 1.2, "F3": 2.0}


def _load_config():
    for p in ("config.json", "credentials.json"):
        if os.path.exists(p):
            try:
                return json.load(open(p))
            except Exception:
                pass
    return {}
_CFG = _load_config()


def _log(scale, rec, Y, tag):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["scale"] + list(KEYS) + ["Y", "cost_eur", "tag"])
        w.writerow([scale] + [rec[k] for k in KEYS] + [Y, COST[scale], tag])


def run(client, scale, rec, tag, verbose=True):
    r = client.run(scale, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])
    y = float(r["Y"]); _log(scale, rec, y, tag)
    if verbose:
        print(f"    {scale:5s} {tag:16s} " +
              " ".join(f"{k}={rec[k]:.2f}" for k in KEYS) + f"  Y={y:7.3f}", flush=True)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=os.environ.get("MLME_USER", _CFG.get("user", "")))
    ap.add_argument("--password", default=os.environ.get("MLME_PASSWORD", _CFG.get("password", "")))
    ap.add_argument("--n-pair", type=int, default=N_PAIR)
    ap.add_argument("--skip-shapes", action="store_true",
                    help="skip Step 1 bench shape scans (if already run)")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    est = sum(NPTS.values()) * COST["bench"] + args.n_pair * (COST["bench"] + COST["pilot"]) + 2 * COST["pilot"]
    print("="*70)
    print("THOROUGH DIAGNOSTIC (live). Steps: (1) bench shapes, (2) bench-vs-pilot")
    print("faithfulness, (3) pilot confirm.")
    print(f"Rough cost: ~{est:.0f} EUR. Logged to {LOG}.")
    print("="*70)
    if not args.yes and input("Proceed and spend live budget? [y/N] ").strip().lower() != "y":
        print("Aborted."); return
    if bo.BioreactorClient is None:
        sys.exit("ERROR: no BioreactorClient available.")
    client = bo.BioreactorClient(); client.login(args.user, args.password)
    _run(client, args.n_pair, skip_shapes=args.skip_shapes)


def _run(client, n_pair, skip_shapes=False):
    os.makedirs(FIG_DIR, exist_ok=True)

    # ---- STEP 1: dense BENCH scans (shape + optimum of each variable) -------
    bench_argmax = {}
    if skip_shapes:
        print("\n=== STEP 1 skipped (--skip-shapes); using BASE as the recipe ===")
        bench_argmax = dict(BASE)
    else:
        print("\n=== STEP 1: dense BENCH scans at good baseline ===")
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        for j, v in enumerate(KEYS):
            grid = np.linspace(*BOUNDS[v], NPTS[v]); ys = []
            for g in grid:
                rec = dict(BASE); rec[v] = float(g)
                ys.append(run(client, "bench", rec, f"shape_{v}={g:.2f}"))
            ys = np.array(ys); bench_argmax[v] = float(grid[int(np.argmax(ys))])
            axes[j].plot(grid, ys, "-o", color="tab:orange")
            axes[j].axvline(bench_argmax[v], ls="--", color="k", alpha=0.5)
            axes[j].set_title(f"{v}  (bench best={bench_argmax[v]:.2f})")
            axes[j].set_xlabel(v); axes[j].grid(alpha=0.3)
        axes[0].set_ylabel("bench Y")
        fig.suptitle("Step 1: bench response + optimum per variable (at good baseline)")
        fig.tight_layout(); _save(fig, "fig_diag_shapes.png")
        print("  bench optima: " + "  ".join(f"{k}={bench_argmax[k]:.2f}" for k in KEYS))

    # ---- STEP 2: faithfulness -- paired bench & pilot on diverse recipes ----
    print(f"\n=== STEP 2: faithfulness test ({n_pair} recipes on BOTH scales) ===")
    rng = np.random.default_rng(0)
    lo = np.array([PAIR_LOW[k] for k in KEYS]); hi = np.array([PAIR_HIGH[k] for k in KEYS])
    recipes = lo + lhs(n_pair, rng, d=5) * (hi - lo)
    bvals, pvals = [], []
    for i in range(n_pair):
        rec = {k: float(recipes[i][j]) for j, k in enumerate(KEYS)}
        b = run(client, "bench", rec, f"pair{i}_bench")
        p = run(client, "pilot", rec, f"pair{i}_pilot")
        bvals.append(b); pvals.append(p)
    bvals, pvals = np.array(bvals), np.array(pvals)
    rho, _ = spearmanr(bvals, pvals)
    r, _ = pearsonr(bvals, pvals)
    ratio = bvals / np.maximum(pvals, 1e-6)
    print(f"\n  Spearman rank corr (order preservation) = {rho:.3f}")
    print(f"  Pearson  corr (linearity)               = {r:.3f}")
    print(f"  bench/pilot ratio: mean {ratio.mean():.2f}  range {ratio.min():.2f}-{ratio.max():.2f}")
    verdict = ("bench is ORDER-PRESERVING -> optimise on bench, confirm on pilot"
               if rho > 0.9 else
               "bench MISLEADS on some recipes -> optimise critical vars on pilot")
    print(f"  VERDICT: {verdict}")
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(bvals, pvals, s=40, color="tab:purple")
    ax.set_xlabel("bench Y"); ax.set_ylabel("pilot Y")
    ax.set_title(f"Step 2: pilot vs bench (Spearman={rho:.2f}, Pearson={r:.2f})")
    ax.grid(alpha=0.3); _save(fig, "fig_diag_faithfulness.png")

    # ---- STEP 3: confirm the bench-chosen optimum on PILOT ------------------
    print("\n=== STEP 3: pilot yield at the bench-chosen optimum ===")
    best = {k: bench_argmax[k] for k in KEYS}
    yb = run(client, "bench", best, "best_bench")
    yp = run(client, "pilot", best, "best_pilot")
    print(f"  bench optimum recipe: " + "  ".join(f"{k}={best[k]:.2f}" for k in KEYS))
    print(f"  bench Y={yb:.3f}   pilot Y={yp:.3f}")

    # ---- summary -----------------------------------------------------------
    print("\n" + "="*70 + "\nSUMMARY (paste this back)\n" + "="*70)
    print("  per-variable bench optimum:")
    for k in KEYS:
        print(f"     {k:3s} -> {bench_argmax[k]:.2f}")
    print(f"  faithfulness: Spearman={rho:.3f}  Pearson={r:.3f}  "
          f"ratio~{ratio.mean():.2f}")
    print(f"  pilot Y at bench optimum = {yp:.3f}")
    print(f"  figures: fig_diag_shapes.png, fig_diag_faithfulness.png")


def _save(fig, name):
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"      saved {p}")


if __name__ == "__main__":
    main()