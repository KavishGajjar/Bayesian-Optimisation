#!/usr/bin/env python3
"""
mandatory_tasks_live.py  --  MLME SS26 bioreactor: mandatory Tasks 1-5, ONLINE
==============================================================================
Every experiment here is a LIVE call to the simulator API. It costs real group
budget (micro 10, bench 500, pilot 2000 EUR). The script:
  * prints a COST ESTIMATE and asks you to confirm before spending anything,
  * logs every experiment to live_data.csv (so you never have to re-run),
  * saves all figures to ./figures/,
  * stops cleanly and still plots what it has if the budget runs out.

This file is SELF-CONTAINED: it defines its own helpers and only imports the
final competition algorithm (run_campaign) from main.py for Task 4.

Recommended first run (cheapest, gives the exploration graphs to look at):
    python mandatory_tasks_live.py --tasks 1 2
Then, once you've seen the structure and checked remaining budget:
    python mandatory_tasks_live.py --tasks 4      # runs the competition campaign live
    python mandatory_tasks_live.py --tasks 5      # runs the LHS baseline live

Credentials: env MLME_USER / MLME_PASSWORD, or config.json, or --user/--password.

TASKS
  1  connect + exploratory experiments + visualise Y vs each variable per scale
  2  quantify per-scale noise (repeats) and bias (matched bench-vs-pilot)
  3  BO loop selecting recipe AND scale        (algorithm lives in main.py)
  4  run the campaign over seeds; best pilot Y, cost, per-seed results
  5  compare the campaign vs a non-adaptive LHS baseline at equal budget
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------- self-contained config + helpers (do NOT depend on main internals) --
KEYS = ("T", "pH", "F1", "F2", "F3")
COST = {"micro": 10.0, "bench": 500.0, "pilot": 2000.0}
LOW  = np.array([20.0, 3.0, 0.0, 0.0, 0.0])
HIGH = np.array([60.0, 9.5, 2.0, 2.0, 2.0])
BOUNDS = {k: (float(LOW[i]), float(HIGH[i])) for i, k in enumerate(KEYS)}
SCALES = ("micro", "bench", "pilot")
FIG_DIR = "figures"
LOG = "live_data.csv"
BASELINE = {"T": 37.0, "pH": 8.0, "F1": 1.5, "F2": 0.4, "F3": 2.0}   # good hold-point
FELIX_Y, FELIX_COST = 14.0, 15000.0


def lhs(n, rng, d=5):
    """Latin-Hypercube design in [0,1]^d (own helper; robust across scipy versions)."""
    n = max(int(n), 1)
    try:
        from scipy.stats import qmc
        return qmc.LatinHypercube(d=d, seed=int(rng.integers(2**31 - 1))).random(n)
    except Exception:
        return rng.random((n, d))


# ---------------------------------------------------------------- logging ---
def _log_row(row):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["scale"] + list(KEYS) + ["Y", "cost_eur", "tag"])
        w.writerow([row["scale"]] + [row[k] for k in KEYS] +
                   [row["Y"], row["cost"], row["tag"]])


class BudgetOut(Exception):
    pass


def run_jobs(client, jobs, cap=None):
    """jobs: list of (scale, recipe_dict, tag). Returns collected rows; logs each."""
    rows, spent = [], 0.0
    for i, (scale, rec, tag) in enumerate(jobs, 1):
        if cap is not None and spent + COST[scale] > cap:
            print(f"    [local cost cap {cap:.0f} reached; stopping early]")
            break
        try:
            r = client.run(scale, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])
        except RuntimeError as e:
            print(f"    [API stopped: {e}]")
            raise BudgetOut(str(e))
        row = {"scale": scale, **{k: float(rec[k]) for k in KEYS},
               "Y": float(r["Y"]), "cost": float(r.get("cost_eur", COST[scale])), "tag": tag}
        rows.append(row); spent += row["cost"]; _log_row(row)
        print(f"    [{i:3d}/{len(jobs)}] {scale:5s} {tag:14s} Y={row['Y']:7.3f} "
              f"(+{row['cost']:.0f}, total {spent:.0f})", flush=True)
    return rows, spent


# ------------------------------------------------------------ estimates -----
def estimate(tasks, design, n_lhs, n_sw, n_sw_pilot, n_rep, seeds):
    est = 0.0
    if 1 in tasks:
        if design == "sweep":
            est += len(KEYS) * (n_sw*COST["micro"] + n_sw*COST["bench"] + n_sw_pilot*COST["pilot"])
        else:
            est += n_lhs * sum(COST.values())
    if 2 in tasks:
        est += n_rep * (3*COST["micro"] + 3*COST["bench"] + 3*COST["pilot"])
    if 4 in tasks:
        est += len(seeds) * FELIX_COST
    if 5 in tasks:
        est += len(seeds) * FELIX_COST
    return est


# ================================================================ TASK 1 ====
def task1(client, design, n_lhs, n_sw, n_sw_pilot, cap):
    print("\n" + "="*70 + "\nTASK 1  exploratory experiments + Y-vs-variable per scale\n" + "="*70)
    if design == "sweep":
        jobs = []
        for s in SCALES:
            npts = n_sw_pilot if s == "pilot" else n_sw
            for k in KEYS:
                for v in np.linspace(BOUNDS[k][0], BOUNDS[k][1], npts):
                    rec = dict(BASELINE); rec[k] = float(v)
                    jobs.append((s, rec, k))
        rows, spent = run_jobs(client, jobs, cap)
        _plot_sweeps(rows, "fig_task1_exploration.png")
    else:
        rng = np.random.default_rng(0)
        recipes = LOW + lhs(n_lhs, rng, d=5) * (HIGH - LOW)
        jobs = [(s, {k: float(recipes[i][j]) for j, k in enumerate(KEYS)}, f"lhs{i}")
                for i in range(n_lhs) for s in SCALES]
        rows, spent = run_jobs(client, jobs, cap)
        _plot_per_variable(rows, "fig_task1_exploration.png",
                           "Task 1: Y vs each recipe variable, per scale (shared LHS)")
    print(f"  Task 1 spent {spent:.0f} EUR on {len(rows)} experiments.")
    return rows


def _plot_sweeps(rows, fname):
    colors = {"micro": "tab:blue", "bench": "tab:orange", "pilot": "tab:green"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for j, k in enumerate(KEYS):
        ax = axes[j]
        for s in SCALES:
            pts = sorted((r[k], r["Y"]) for r in rows if r["scale"] == s and r["tag"] == k)
            if pts:
                xs, ys = zip(*pts); ax.plot(xs, ys, "-o", ms=4, color=colors[s], label=s)
        ax.set_title(k); ax.set_xlabel(k); ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("Y (g/L)"); ax.legend(fontsize=8)
    fig.suptitle("Task 1: Y vs each recipe variable, per scale (one-at-a-time sweep)")
    fig.tight_layout(); _save(fig, fname)


def _plot_per_variable(rows, fname, title):
    colors = {"micro": "tab:blue", "bench": "tab:orange", "pilot": "tab:green"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for j, k in enumerate(KEYS):
        ax = axes[j]
        for s in SCALES:
            xs = [r[k] for r in rows if r["scale"] == s]
            ys = [r["Y"] for r in rows if r["scale"] == s]
            if xs:
                ax.scatter(xs, ys, s=18, color=colors[s], label=s, alpha=0.75)
        ax.set_title(k); ax.set_xlabel(k); ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("Y (g/L)"); ax.legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(); _save(fig, fname)


# ================================================================ TASK 2 ====
def task2(client, rows_task1, n_rep, cap):
    print("\n" + "="*70 + "\nTASK 2  per-scale noise and bias\n" + "="*70)
    rng = np.random.default_rng(1)
    rep_recipes = LOW + lhs(n_rep, rng, d=5) * (HIGH - LOW)
    jobs = []
    for i in range(n_rep):
        rec = {k: float(rep_recipes[i][j]) for j, k in enumerate(KEYS)}
        for s in SCALES:
            for rp in range(3):
                jobs.append((s, rec, f"rep{i}_{rp}"))
    rows, spent = run_jobs(client, jobs, cap)
    print("\n  (a) measurement noise (std over 3 repeats of the same recipe):")
    for s in SCALES:
        stds = []
        for i in range(n_rep):
            ys = [r["Y"] for r in rows if r["scale"] == s and r["tag"].startswith(f"rep{i}_")]
            if len(ys) > 1:
                stds.append(np.std(ys))
        if stds:
            print(f"      {s:6s}: noise std ~ {np.mean(stds):.3f}")

    if rows_task1:
        recs = sorted({r["tag"] for r in rows_task1})
        pb, pp = [], []
        for t in recs:
            b = [r["Y"] for r in rows_task1 if r["tag"] == t and r["scale"] == "bench"]
            p = [r["Y"] for r in rows_task1 if r["tag"] == t and r["scale"] == "pilot"]
            if b and p:
                pb.append(b[0]); pp.append(p[0])
        if len(pb) >= 3:
            corr = float(np.corrcoef(pb, pp)[0, 1])
            try:
                from scipy.stats import spearmanr
                rho = float(spearmanr(pb, pp)[0])
            except Exception:
                rho = float("nan")
            print(f"\n  (b) bias: Pearson corr(bench,pilot) over matched recipes = {corr:.3f}"
                  f"   Spearman(rank) = {rho:.3f}")
            print("      (rank ~1 => bench preserves ordering => 'best on bench = best on pilot')")
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(pb, pp, s=30, color="tab:purple")
            ax.set_xlabel("bench Y (same recipe)"); ax.set_ylabel("pilot Y (same recipe)")
            ax.set_title(f"Task 2: bench vs pilot at matched recipes "
                         f"(Pearson={corr:.2f}, Spearman={rho:.2f})")
            ax.grid(alpha=0.3); _save(fig, "fig_task2_bench_vs_pilot.png")
    print(f"\n  Task 2 spent {spent:.0f} EUR on {len(rows)} experiments.")


# ================================================================ TASK 3 ====
def task3():
    print("\n" + "="*70 + "\nTASK 3  BO loop selecting recipe AND scale\n" + "="*70)
    print("  The loop is implemented in main.py (run_campaign). It selects both the")
    print("  next recipe and the next SCALE using the structure MEASURED in Tasks 1-2:")
    print()
    print("   - SCALE choice: it SEARCHES on cheap BENCH (500 EUR). Task 2 showed bench")
    print("     preserves the ranking of recipes (Spearman ~0.99 with pilot), so")
    print("     'best on bench = best on pilot'. It then CONFIRMS the winner once on")
    print("     PILOT (2000 EUR) -- the reported yield. MICRO is never used (flat).")
    print()
    print("   - RECIPE choice: each variable is scanned with density matched to its")
    print("     measured shape (Task 1):")
    print("       T, pH  : sharp peaks           -> coarse scan + fine scan + GP refine")
    print("       F1     : saturating (plateau)  -> 2-point scan")
    print("       F3     : monotone (boundary)   -> 2-point scan")
    print("       F2     : interior peak + cliff -> dense scan (avoids the cliff)")
    print()
    print("   - Why 1-D scans, not joint 5-D BO: T and pH are razor-sharp; joint BO")
    print("     misses sharp peaks on a small budget. A 1-D scan + GP refine pins them.")
    print()
    print("  Run the scored campaign with:  python main.py")


# ================================================================ TASK 4 ====
def task4(client, seeds):
    print("\n" + "="*70 + "\nTASK 4  competition campaign over seeds (LIVE)\n" + "="*70)
    import main as algo                          # the final algorithm lives here
    fig, ax = plt.subplots(figsize=(7, 5)); ys, cs = [], []
    for s in seeds:
        print(f"  --- seed {s} ---")
        try:
            r = algo.run_campaign(client, s, FELIX_COST, verbose=True)
        except algo.BudgetExhausted as e:
            print(f"    [budget out: {e}]"); break
        ys.append(r["best_pilot_Y"]); cs.append(r["total_cost"])
        print(f"    -> best pilot Y={r['best_pilot_Y']:.2f}  cost={r['total_cost']:.0f}")
        ax.scatter([s], [r["best_pilot_Y"]], color="tab:green", zorder=3)
    if ys:
        ax.axhline(FELIX_Y, ls="--", color="red", label="Felix 14")
        ax.set_xlabel("seed"); ax.set_ylabel("best pilot Y")
        ax.set_title("Task 4: best pilot Y per seed (live)"); ax.legend(); ax.grid(alpha=0.3)
        _save(fig, "fig_task4_results.png")
        print(f"\n  mean best pilot Y = {np.mean(ys):.2f} (std {np.std(ys):.2f}) | "
              f"mean cost {np.mean(cs):.0f} | Felix {FELIX_Y} @ {FELIX_COST:.0f}")
    return ys


# ================================================================ TASK 5 ====
def task5(client, seeds, bo_ys):
    print("\n" + "="*70 + "\nTASK 5  non-adaptive LHS baseline at equal budget (LIVE)\n" + "="*70)
    n_pilot = int(FELIX_COST // COST["pilot"])
    base = []
    for s in seeds:
        print(f"  --- baseline seed {s} ({n_pilot} pilot LHS runs) ---")
        rng = np.random.default_rng(s)
        recipes = LOW + lhs(n_pilot, rng, d=5) * (HIGH - LOW)
        jobs = [("pilot", {k: float(recipes[i][j]) for j, k in enumerate(KEYS)}, f"base{s}_{i}")
                for i in range(n_pilot)]
        try:
            rows, _ = run_jobs(client, jobs)
        except BudgetOut:
            break
        base.append(max(r["Y"] for r in rows) if rows else np.nan)
    if base:
        print(f"\n  LHS baseline: mean {np.nanmean(base):.2f} (std {np.nanstd(base):.2f})")
        if bo_ys:
            print(f"  our campaign: mean {np.mean(bo_ys):.2f} (std {np.std(bo_ys):.2f})")
        fig, ax = plt.subplots(figsize=(6, 5))
        data = [base] + ([bo_ys] if bo_ys else [])
        ax.boxplot(data, labels=["LHS baseline"] + (["our campaign"] if bo_ys else []))
        ax.axhline(FELIX_Y, ls="--", color="red", label="Felix 14")
        ax.set_ylabel("best pilot Y"); ax.set_title("Task 5: campaign vs baseline (live)")
        ax.legend(); ax.grid(alpha=0.3); _save(fig, "fig_task5_baseline.png")


# ------------------------------------------------------------- plotting -----
def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, name); fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"      saved {p}")


# ------------------------------------------------------------------ main -----
def _config():
    for p in ("config.json", "credentials.json"):
        if os.path.exists(p):
            try:
                return json.load(open(p))
            except Exception:
                pass
    return {}
CFG = _config()


def _make_client(user, password):
    """Import the API client from _helper.py / helper.py and log in."""
    try:
        from _helper import BioreactorClient
    except Exception:
        from helper import BioreactorClient
    c = BioreactorClient(); c.login(user, password); return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--design", choices=["lhs", "sweep"], default="lhs")
    ap.add_argument("--n-lhs", type=int, default=10)
    ap.add_argument("--n-sw", type=int, default=6)
    ap.add_argument("--n-sw-pilot", type=int, default=5)
    ap.add_argument("--n-rep", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--cost-cap", type=float, default=None)
    ap.add_argument("--user", default=os.environ.get("MLME_USER", CFG.get("user", "")))
    ap.add_argument("--password", default=os.environ.get("MLME_PASSWORD", CFG.get("password", "")))
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    tasks = set(args.tasks)

    est = estimate(tasks, args.design, args.n_lhs, args.n_sw, args.n_sw_pilot, args.n_rep, args.seeds)
    print("="*70)
    print(f"About to run tasks {sorted(tasks)} LIVE against the simulator.")
    print(f"Rough cost estimate: ~{est:.0f} EUR "
          f"(micro {COST['micro']:.0f} / bench {COST['bench']:.0f} / pilot {COST['pilot']:.0f}).")
    print("Every experiment is logged to live_data.csv.")
    print("="*70)
    if not args.yes:
        if input("Proceed and spend live budget? [y/N] ").strip().lower() != "y":
            print("Aborted. Nothing spent."); return

    try:
        client = _make_client(args.user, args.password)
    except Exception as e:
        sys.exit(f"ERROR: could not create/login client ({e}). "
                 f"Check _helper.py / helper.py and credentials.")

    rows1, bo_ys = [], []
    try:
        if 1 in tasks:
            rows1 = task1(client, args.design, args.n_lhs, args.n_sw, args.n_sw_pilot, args.cost_cap)
        if 2 in tasks:
            task2(client, rows1, args.n_rep, args.cost_cap)
        if 3 in tasks:
            task3()
        if 4 in tasks:
            bo_ys = task4(client, args.seeds)
        if 5 in tasks:
            task5(client, args.seeds, bo_ys)
    except BudgetOut:
        print("\n[stopped early: group budget exhausted. Partial results saved.]")

    print("\nDone. Figures in ./figures/ , raw experiments in live_data.csv")


if __name__ == "__main__":
    main()