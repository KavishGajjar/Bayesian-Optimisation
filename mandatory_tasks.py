#!/usr/bin/env python3
"""
mandatory_tasks.py  --  MLME SS26 bioreactor: mandatory Tasks 1-5, FULLY LIVE
=============================================================================
Every experiment is a live call to the simulator API. Nothing is read from or
written to any live_data.csv; all data is kept in memory for the run. Figures are
written to ./figures/. A cost estimate is printed and confirmed before spending.

Tasks
  1  connect + exploratory experiments + Y vs each variable per scale
  2  quantify per-scale noise (repeats) and bias (matched bench vs pilot)
  3  a Bayesian-Optimization loop that selects, each iteration, recipe AND scale
  4  run the loop over seeds; report best pilot Y, total cost, per-iteration trajectory
  5  compare the loop against a non-adaptive LHS baseline at equal budget

    python mandatory_tasks.py --tasks 1 2 3 4 5
    python mandatory_tasks.py --tasks 1 2            # exploration + noise/bias only
    python mandatory_tasks.py --tasks 4 5 --seeds 3  # the BO runs (each ~15k/seed)

Credentials: env MLME_USER / MLME_PASSWORD, or config.json, or --user/--password.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, spearmanr, pearsonr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

# ------------------------------------------------------------------ config --
KEYS = ("T", "pH", "F1", "F2", "F3")
COST = {"micro": 10.0, "bench": 500.0, "pilot": 2000.0}
LOW  = np.array([20.0, 3.0, 0.0, 0.0, 0.0])
HIGH = np.array([60.0, 9.5, 2.0, 2.0, 2.0])
BOUNDS = {k: (float(LOW[i]), float(HIGH[i])) for i, k in enumerate(KEYS)}
SCALES = ("micro", "bench", "pilot")
FIG_DIR = "figures"
BASELINE = {"T": 37.0, "pH": 8.0, "F1": 1.5, "F2": 0.4, "F3": 2.0}
FELIX_Y, FELIX_COST = 14.0, 15000.0
RHO_EQUIV = 2.2   # measured bench/pilot ratio, for pilot-equivalent trajectories


def to_unit(x): return (np.asarray(x, float) - LOW) / (HIGH - LOW)
def from_unit(u): return LOW + np.asarray(u, float) * (HIGH - LOW)
def rec_of(u): return {k: float(from_unit(u)[i]) for i, k in enumerate(KEYS)}

def lhs(n, rng, d=5):
    n = max(int(n), 1)
    try:
        from scipy.stats import qmc
        return qmc.LatinHypercube(d=d, seed=int(rng.integers(2**31 - 1))).random(n)
    except Exception:
        return rng.random((n, d))


class BudgetOut(Exception):
    pass


def query(client, scale, u):
    """One live experiment (in memory only). Returns Y."""
    r = rec_of(u)
    try:
        res = client.run(scale, r["T"], r["pH"], r["F1"], r["F2"], r["F3"])
    except RuntimeError as e:
        raise BudgetOut(str(e))
    return float(res["Y"])


# =========================================================== GP + acquisition
def _gp(seed):
    k = (ConstantKernel(1.0, (1e-2, 1e4))
         * Matern(length_scale=[0.3]*5, length_scale_bounds=(1e-2, 1e1), nu=2.5)
         + WhiteKernel(0.1, (1e-4, 5.0)))
    return GaussianProcessRegressor(kernel=k, normalize_y=True, alpha=1e-6,
                                    n_restarts_optimizer=1, random_state=seed)

def fit_gp(X, Y, seed, alpha=None):
    import warnings
    g = _gp(seed)
    if alpha is not None:
        g.alpha = np.asarray(alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(np.asarray(X), np.asarray(Y))
    return g

def acq(U, gp, ybest, kind="ei", xi=0.01, kappa=2.0):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, sd = gp.predict(np.atleast_2d(U), return_std=True)
    sd = np.maximum(sd, 1e-9)
    if kind == "ucb":
        return mu + kappa * sd
    imp = mu - ybest - xi
    Z = imp / sd
    return imp * norm.cdf(Z) + sd * norm.pdf(Z)

def propose(gp, ybest, rng, kind="ei", n=4000):
    C = lhs(n, rng, 5)
    return C[int(np.argmax(acq(C, gp, ybest, kind)))]


# ===================================== TASK 3: multi-fidelity BO loop (live) ==
def mf_bo(client, seed, budget=FELIX_COST, kind="ei", n_init=6, verbose=False):
    """Selects, each iteration, the next recipe (by maximizing the acquisition on a
    GP) AND the next scale. Bench observations are folded into one pilot-scale GP
    via a learned linear map (pilot ~ bench/rho), justified by the measured
    order-preserving bench<->pilot relationship. The loop explores cheaply on
    bench and escalates to a pilot confirmation of the current best recipe. Only
    pilot observations count towards the reported best. Returns
    (best_pilot, total_cost, trajectory)."""
    rng = np.random.default_rng(seed)
    Xu, Yeq, Al = [], [], []
    total, best_pilot, rho = 0.0, -np.inf, 2.3
    bench_seen, pilot_seen = [], []
    best_bench, best_bench_x, since_confirm = -np.inf, None, 0
    best_equiv = 0.0
    traj = []

    def add(scale, u, y):
        nonlocal total, best_pilot, rho, best_equiv
        total += COST[scale]
        if scale == "pilot":
            pilot_seen.append(y); Xu.append(u); Yeq.append(y); Al.append(1e-6)
            best_pilot = max(best_pilot, y); best_equiv = max(best_equiv, y)
        else:
            bench_seen.append(y); Xu.append(u); Yeq.append(y / rho); Al.append(0.2)
            best_equiv = max(best_equiv, y / RHO_EQUIV)
        if bench_seen and pilot_seen:
            rho = float(np.median(bench_seen) / max(np.median(pilot_seen), 1e-6))
        traj.append((total, best_equiv, scale))

    for u in lhs(n_init, rng, 5):
        if total + COST["bench"] > budget - COST["pilot"]:
            break
        y = query(client, "bench", u); add("bench", u, y)
        if y > best_bench:
            best_bench, best_bench_x = y, u

    while total + COST["pilot"] <= budget:
        gp = fit_gp(Xu, Yeq, seed, alpha=Al)
        ref = best_pilot if np.isfinite(best_pilot) else max(Yeq)
        x = propose(gp, ref, rng, kind)
        if total + COST["bench"] <= budget - COST["pilot"]:
            y = query(client, "bench", x); add("bench", x, y)
            if y > best_bench:
                best_bench, best_bench_x = y, x
            since_confirm += 1
            if since_confirm >= 6 and best_bench_x is not None \
               and total + 2 * COST["pilot"] <= budget:
                add("pilot", best_bench_x, query(client, "pilot", best_bench_x))
                since_confirm = 0
        else:
            add("pilot", best_bench_x, query(client, "pilot", best_bench_x))
        if verbose:
            print(f"    cost={total:6.0f} scale={traj[-1][2]:5s} bestY={best_pilot:6.2f}")

    if total + COST["pilot"] <= budget and best_bench_x is not None:
        add("pilot", best_bench_x, query(client, "pilot", best_bench_x))
    return (best_pilot if np.isfinite(best_pilot) else float("nan")), total, traj


def lhs_baseline(client, seed, budget=FELIX_COST):
    rng = np.random.default_rng(seed); n = int(budget // COST["pilot"])
    ys, cc, bb, best = [], [], [], -np.inf
    total = 0.0
    for u in lhs(n, rng, 5):
        y = query(client, "pilot", u); total += COST["pilot"]
        best = max(best, y); cc.append(total); bb.append(best)
    return (best if np.isfinite(best) else float("nan")), total, list(zip(cc, bb))


# ================================================================ TASK 1 =====
def task1(client, design, n_lhs, n_sw, n_sw_pilot, verbose=True):
    print("\n" + "="*70 + "\nTASK 1  exploration: Y vs each variable per scale (LIVE)\n" + "="*70)
    rows = []
    if design == "sweep":
        for s in SCALES:
            npts = n_sw_pilot if s == "pilot" else n_sw
            for k in KEYS:
                for v in np.linspace(BOUNDS[k][0], BOUNDS[k][1], npts):
                    rec = dict(BASELINE); rec[k] = float(v)
                    y = client.run(s, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])["Y"]
                    rows.append({"scale": s, **rec, "Y": float(y), "var": k})
        _plot_sweeps(rows)
    else:
        rng = np.random.default_rng(0)
        U = lhs(n_lhs, rng, 5)
        for i, u in enumerate(U):
            rec = rec_of(u)
            for s in SCALES:
                y = client.run(s, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])["Y"]
                rows.append({"scale": s, **rec, "Y": float(y), "id": i})
        _plot_scatter(rows)
    print(f"  Task 1: {len(rows)} live experiments.")
    return rows


def _plot_sweeps(rows):
    colors = {"micro": "tab:blue", "bench": "tab:orange", "pilot": "tab:green"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for j, k in enumerate(KEYS):
        for s in SCALES:
            pts = sorted((r[k], r["Y"]) for r in rows if r["scale"] == s and r.get("var") == k)
            if pts:
                xs, ys = zip(*pts); axes[j].plot(xs, ys, "-o", ms=4, color=colors[s], label=s)
        axes[j].set_title(k); axes[j].set_xlabel(k); axes[j].grid(alpha=0.3)
        if j == 0: axes[j].set_ylabel("Y (g/L)"); axes[j].legend(fontsize=8)
    fig.suptitle("Task 1: Y vs each variable, per scale (one-at-a-time sweep)")
    fig.tight_layout(); _save(fig, "fig_task1_exploration.png")


def _plot_scatter(rows):
    colors = {"micro": "tab:blue", "bench": "tab:orange", "pilot": "tab:green"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for j, k in enumerate(KEYS):
        for s in SCALES:
            xs = [r[k] for r in rows if r["scale"] == s]; ys = [r["Y"] for r in rows if r["scale"] == s]
            if xs: axes[j].scatter(xs, ys, s=18, color=colors[s], label=s, alpha=0.75)
        axes[j].set_title(k); axes[j].set_xlabel(k); axes[j].grid(alpha=0.3)
        if j == 0: axes[j].set_ylabel("Y (g/L)"); axes[j].legend(fontsize=8)
    fig.suptitle("Task 1: Y vs each variable, per scale (shared LHS)")
    fig.tight_layout(); _save(fig, "fig_task1_exploration.png")


# ================================================================ TASK 2 =====
def task2(client, rows1, n_rep, verbose=True):
    print("\n" + "="*70 + "\nTASK 2  per-scale noise and bias (LIVE)\n" + "="*70)
    rng = np.random.default_rng(1)
    reps = lhs(n_rep, rng, 5)
    print("\n  (a) measurement noise (std over 3 repeats of the same recipe):")
    for s in SCALES:
        stds = []
        for u in reps:
            rec = rec_of(u)
            ys = [client.run(s, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])["Y"]
                  for _ in range(3)]
            stds.append(np.std(ys))
        print(f"      {s:6s}: noise std ~ {np.mean(stds):.3f}")

    # bias: characterize EACH cheap scale (micro and bench) against pilot, on the
    # same recipes (reuse the Task-1 LHS design run on all three scales).
    print("\n  (b) bias: each cheap scale vs pilot on matched recipes")
    ids = sorted({r.get("id") for r in rows1 if "id" in r})

    def matched(scale):
        xs, ps = [], []
        for i in ids:
            c = [r["Y"] for r in rows1 if r.get("id") == i and r["scale"] == scale]
            p = [r["Y"] for r in rows1 if r.get("id") == i and r["scale"] == "pilot"]
            if c and p:
                xs.append(c[0]); ps.append(p[0])
        return np.array(xs), np.array(ps)

    stats = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, scale in zip(axes, ("micro", "bench")):
        cs, ps = matched(scale)
        if len(cs) >= 3:
            pr = float(pearsonr(cs, ps)[0]); rho = float(spearmanr(cs, ps)[0])
            ratio = float(np.median(cs) / max(np.median(ps), 1e-9))
            stats[scale] = (pr, rho, ratio)
            print(f"      {scale:6s} vs pilot: Pearson={pr:.3f}  Spearman(rank)={rho:.3f}  "
                  f"median ratio={ratio:.2f}")
            hi = float(max(cs.max(), ps.max())) * 1.08 + 1e-6
            ax.scatter(cs, ps, s=30, color="tab:purple", alpha=0.8)
            ax.plot([0, hi], [0, hi], ls=":", color="gray", lw=1)   # y=x reference
            ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal", "box")
            ax.set_xlabel(f"{scale} Y"); ax.set_ylabel("pilot Y")
            ax.set_title(f"{scale} vs pilot (Pearson={pr:.2f}, Spearman={rho:.2f})")
            ax.grid(alpha=0.3)
        else:
            ax.set_visible(False)
            print(f"      {scale:6s}: not enough matched recipes")
    fig.suptitle("Task 2(b): cheap-scale bias relative to pilot")
    fig.tight_layout(); _save(fig, "fig_task2_bias.png")

    if "bench" in stats and stats["bench"][1] > 0.9:
        print("      => BENCH preserves pilot ordering (rank ~1): search on bench, confirm on pilot.")
    if "micro" in stats and stats["micro"][1] < 0.6:
        print("      => MICRO does not track pilot (low rank corr): it is not used by the loop.")


# ================================================================ TASK 3 =====
def task3():
    print("\n" + "="*70 + "\nTASK 3  BO loop selecting recipe AND scale\n" + "="*70)
    print("  Implemented above as mf_bo(). Each iteration it (1) proposes a recipe by")
    print("  maximizing the acquisition on a GP, and (2) chooses the SCALE cost-awarely:")
    print("  it explores on cheap bench (which Task 2 showed ranks recipes like pilot),")
    print("  and escalates to a pilot confirmation of the current best. Micro is unused.")


# ================================================================ TASK 4 =====
def _interp(tr, grid):
    """Best pilot-equivalent yield so far, sampled on a common cost grid (step)."""
    costs = np.array([c for c, *_ in tr]); vals = np.array([v for _, v, *_ in tr])
    out = np.zeros(len(grid))
    for i, g in enumerate(grid):
        m = costs <= g
        out[i] = vals[m].max() if m.any() else 0.0
    return out


METHODS = ["LHS baseline", "Standard 5D BO", "Coordinate BO (main.py)"]
MCOLOR = {"LHS baseline": "tab:gray", "Standard 5D BO": "tab:blue",
          "Coordinate BO (main.py)": "tab:green"}


def _run_all_methods(client, seeds, kind):
    """Run all three methods over seeds. Returns (curves, finals) dicts.
    curves[m] = list of per-seed trajectories on the shared grid; finals[m] = best pilot Y."""
    import main as comp
    grid = np.linspace(COST["bench"], FELIX_COST, 40)
    curves = {m: [] for m in METHODS}; finals = {m: [] for m in METHODS}
    for s in range(seeds):
        print(f"  --- seed {s} ---")
        by, _, tr = lhs_baseline(client, s)
        curves["LHS baseline"].append(_interp(tr, grid)); finals["LHS baseline"].append(by)
        by2, _, tr2 = mf_bo(client, s, kind=kind)
        curves["Standard 5D BO"].append(_interp(tr2, grid)); finals["Standard 5D BO"].append(by2)
        r = comp.run_campaign(client, s, FELIX_COST, verbose=False)
        tr_c = r.get("trajectory")
        if not tr_c:   # older main.py without trajectory: reconstruct a simple one
            tr_c = [(COST["bench"], 0.0), (r["total_cost"], r["best_pilot_Y"])]
        curves["Coordinate BO (main.py)"].append(_interp(tr_c, grid))
        finals["Coordinate BO (main.py)"].append(r["best_pilot_Y"])
        print(f"    LHS={by:.2f}   standard-BO={by2:.2f}   coordinate-BO={r['best_pilot_Y']:.2f}")
    return grid, curves, finals


def task4(client, seeds, kind="ei"):
    print("\n" + "="*70 + f"\nTASK 4  run the methods over {seeds} seeds (LIVE)\n" + "="*70)
    grid, curves, finals = _run_all_methods(client, seeds, kind)
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in METHODS:
        C = np.array(curves[m]); mean = C.mean(0); sd = C.std(0)
        ax.plot(grid, mean, color=MCOLOR[m], lw=2.2, label=m)
        ax.fill_between(grid, np.maximum(mean - sd, 0), mean + sd, color=MCOLOR[m], alpha=0.18)
    ax.axhline(FELIX_Y, ls="--", color="red", lw=1.5, label="Felix (14)")
    ax.set_xlabel("cumulative cost (EUR)")
    ax.set_ylabel("best pilot-equivalent yield (g/L)")
    ax.set_title("Task 4: best yield vs cost (mean \u00b1 std over seeds)")
    ax.set_xlim(0, FELIX_COST); ax.set_ylim(bottom=0)
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    _save(fig, "fig_task4_trajectory.png")
    print()
    for m in METHODS:
        f = np.array(finals[m])
        print(f"  {m:26s}: mean best pilot Y = {f.mean():6.2f} (std {f.std():.2f})")
    print(f"  {'Felix baseline':26s}: {FELIX_Y:6.2f}  @ {FELIX_COST:.0f} EUR")
    return finals


# ================================================================ TASK 5 =====
def task5(client, seeds, finals):
    print("\n" + "="*70 + f"\nTASK 5  methods at equal budget, {seeds} seeds (LIVE)\n" + "="*70)
    if finals is None:
        _, _, finals = _run_all_methods(client, seeds, "ei")
    data = [np.array(finals[m]) for m in METHODS]
    for m, d in zip(METHODS, data):
        print(f"  {m:26s}: mean {d.mean():6.2f} (std {d.std():.2f}, min {d.min():.2f})")
    top = max(22.0, max(d.max() for d in data) + 2)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(data, labels=["LHS\nbaseline", "Standard\n5D BO", "Coordinate\nBO (main.py)"])
    ax.axhline(FELIX_Y, ls="--", color="red", lw=1.5, label="Felix (14)")
    ax.set_ylabel("best pilot Y (g/L)")
    ax.set_title("Task 5: adaptive vs non-adaptive at equal budget (15000 EUR)")
    ax.set_ylim(0, top); ax.legend(); ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig_task5_baseline.png")


# ---------------------------------------------------------------- shared -----
def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, name); fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"      saved {p}")

def _config():
    for p in ("config.json", "credentials.json"):
        if os.path.exists(p):
            try: return json.load(open(p))
            except Exception: pass
    return {}
CFG = _config()

def make_client(user, password):
    try:
        from _helper import BioreactorClient
    except Exception:
        from helper import BioreactorClient
    c = BioreactorClient(); c.login(user, password); return c

def estimate(tasks, design, n_lhs, n_sw, n_sw_pilot, n_rep, seeds):
    e = 0.0
    if 1 in tasks:
        e += (len(KEYS)*(n_sw*COST["micro"]+n_sw*COST["bench"]+n_sw_pilot*COST["pilot"])
              if design == "sweep" else n_lhs*sum(COST.values()))
    if 2 in tasks: e += n_rep*3*sum(COST.values())
    if (4 in tasks) or (5 in tasks):
        e += seeds * (FELIX_COST + FELIX_COST + 7 * COST["pilot"])  # coord + std-BO + LHS
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--design", choices=["lhs", "sweep"], default="lhs")
    ap.add_argument("--n-lhs", type=int, default=10)
    ap.add_argument("--n-sw", type=int, default=6)
    ap.add_argument("--n-sw-pilot", type=int, default=5)
    ap.add_argument("--n-rep", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--acq", choices=["ei", "ucb"], default="ei")
    ap.add_argument("--user", default=os.environ.get("MLME_USER", CFG.get("user", "")))
    ap.add_argument("--password", default=os.environ.get("MLME_PASSWORD", CFG.get("password", "")))
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    tasks = set(args.tasks)

    est = estimate(tasks, args.design, args.n_lhs, args.n_sw, args.n_sw_pilot, args.n_rep, args.seeds)
    print("="*70)
    print(f"Running tasks {sorted(tasks)} LIVE. Rough cost ~{est:.0f} EUR.")
    print("No live_data.csv is read or written; all data is kept in memory.")
    print("="*70)
    if not args.yes and input("Proceed and spend live budget? [y/N] ").strip().lower() != "y":
        print("Aborted."); return

    try:
        client = make_client(args.user, args.password)
    except Exception as e:
        sys.exit(f"ERROR: could not create/login client ({e}).")

    rows1 = []
    try:
        if 1 in tasks: rows1 = task1(client, args.design, args.n_lhs, args.n_sw, args.n_sw_pilot)
        if 2 in tasks: task2(client, rows1, args.n_rep)
        if 3 in tasks: task3()
        finals = None
        if 4 in tasks: finals = task4(client, args.seeds, args.acq)
        if 5 in tasks: task5(client, args.seeds, finals)
    except BudgetOut:
        print("\n[stopped early: group budget exhausted.]")
    print("\nDone. Figures in ./figures/")


if __name__ == "__main__":
    main()