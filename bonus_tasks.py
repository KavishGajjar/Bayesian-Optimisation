#!/usr/bin/env python3
"""
bonus_tasks.py  --  MLME SS26 bioreactor: additional (bonus) tasks
==================================================================
Every experiment is a live API call. No live_data.csv is read or written. Where a
task needs a reusable model of the landscape (surrogate comparison, sensitivity),
a fresh batch is fetched LIVE into memory and modelled there -- never from disk.

Shared infrastructure (client, GP, acquisition, the multi-fidelity BO loop, LHS)
is imported from mandatory_tasks.py so there is a single source of truth.

  i    acquisition functions: Expected Improvement vs UCB          (live campaigns)
  ii   surrogate model classes: GP vs Random Forest vs per-scale   (live in-memory batch)
  iii  multi-scale vs pilot-only BO at equal cost                  (live campaigns)
  iv   per-iteration scale-selection pattern                       (live campaign)
  v    global sensitivity analysis (Sobol indices)                 (live in-memory batch)

    python bonus_tasks.py --bonus i ii iii iv v
    python bonus_tasks.py --bonus i iii --seeds 3
    python bonus_tasks.py --bonus ii v --batch 40    # surrogate/sensitivity only

Credentials: env MLME_USER / MLME_PASSWORD, or config.json, or --user/--password.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

import mandatory_tasks as MT          # shared: client, mf_bo, GP, acq, lhs, config

KEYS, COST, LOW, HIGH = MT.KEYS, MT.COST, MT.LOW, MT.HIGH
FIG_DIR, FELIX_Y, FELIX_COST = MT.FIG_DIR, MT.FELIX_Y, MT.FELIX_COST
from_unit, lhs, query = MT.from_unit, MT.lhs, MT.query


# ------------------------------------------------------- pilot-only BO loop --
def pilot_only_bo(client, seed, budget=FELIX_COST, kind="ei", n_init=2):
    """Single-fidelity BO: every experiment is on the (expensive) pilot scale."""
    rng = np.random.default_rng(seed); Xu, Y = [], []; total = 0.0
    for u in lhs(n_init, rng, 5):
        if total + COST["pilot"] > budget:
            break
        Xu.append(u); Y.append(query(client, "pilot", u)); total += COST["pilot"]
    while total + COST["pilot"] <= budget and len(Y) >= 2:
        gp = MT.fit_gp(Xu, Y, seed)
        x = MT.propose(gp, max(Y), rng, kind)
        Xu.append(x); Y.append(query(client, "pilot", x)); total += COST["pilot"]
    return (max(Y) if Y else float("nan")), total


# ---------------------------------- fetch a live batch into memory (no disk) --
def fetch_batch(client, n_pilot, n_bench, seed=0):
    """Run a fresh LHS design LIVE and keep it in memory only (never written to
    disk). Returns dict of per-scale (X, Y) arrays for surrogate modelling."""
    rng = np.random.default_rng(seed)
    out = {"pilot": ([], []), "bench": ([], [])}
    for scale, n in (("pilot", n_pilot), ("bench", n_bench)):
        for u in lhs(n, rng, 5):
            x = from_unit(u)
            y = query(client, scale, u)
            out[scale][0].append(list(x)); out[scale][1].append(y)
    return {s: (np.array(xy[0]), np.array(xy[1])) for s, xy in out.items()}


# ================================================================ BONUS i ====
def _summary(name, arr):
    arr = np.asarray(arr, float)
    print(f"  {name}: mean {arr.mean():.2f}  median {np.median(arr):.2f}  "
          f"std {arr.std():.2f}  min {arr.min():.2f}  max {arr.max():.2f}")
    return arr


def _separated(a, b):
    """Plain, assumption-light check of whether two small samples actually differ:
    compares medians and reports whether the inter-quartile boxes overlap. Returns
    a short honest verdict string (no significance claim from tiny n)."""
    a, b = np.sort(a), np.sort(b)
    qa = np.percentile(a, [25, 75]); qb = np.percentile(b, [25, 75])
    overlap = not (qa[1] < qb[0] or qb[1] < qa[0])
    hi, lo = (a, b) if np.median(a) >= np.median(b) else (b, a)
    if overlap:
        return ("distributions OVERLAP (IQR boxes intersect) -> difference is within "
                "run-to-run noise at this seed count; no method dominates")
    return ("distributions are SEPARATED (IQR boxes do not intersect) -> the higher "
            "method is consistently better, not just on a lucky seed")


def bonus_i(client, seeds):
    print("\n" + "="*70 + "\nBONUS i  acquisition functions: EI vs UCB (LIVE)\n" + "="*70)
    res = {}
    for kind in ("ei", "ucb"):
        ys = []
        for s in range(seeds):
            by, _, _ = MT.mf_bo(client, s, kind=kind); ys.append(by)
            print(f"    {kind.upper():4s} seed {s}: best pilot Y={by:.2f}")
        res[kind] = _summary(kind.upper(), ys)
    print("  verdict: " + _separated(res["ei"], res["ucb"]))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([res["ei"], res["ucb"]], labels=["EI", "UCB"], showmeans=True)
    ax.axhline(FELIX_Y, ls="--", color="red", label="Felix 14")
    ax.set_ylabel("best pilot Y")
    ax.set_title("Bonus i: EI vs UCB (orange=median, green=mean)")
    ax.legend(); ax.grid(alpha=0.3); _save(fig, "fig_bonus_acquisition.png")


# ================================================================ BONUS ii ===
def bonus_ii(client, batch):
    print("\n" + "="*70 + "\nBONUS ii  surrogate model classes (LIVE in-memory batch)\n" + "="*70)
    data = fetch_batch(client, n_pilot=batch, n_bench=batch, seed=11)
    Xp, Yp = data["pilot"]; Xb, Yb = data["bench"]
    res = {}
    res["GP(pilot)"] = float(np.mean(cross_val_score(_gp(), Xp, Yp, cv=3, scoring="r2")))
    res["RandomForest"] = float(np.mean(cross_val_score(
        RandomForestRegressor(n_estimators=300, random_state=0), Xp, Yp, cv=3, scoring="r2")))
    res["GP(bench)"] = float(np.mean(cross_val_score(_gp(), Xb, Yb, cv=3, scoring="r2")))
    for k, v in res.items():
        print(f"    {k:14s} CV R2 = {v:.3f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(res.keys()), list(res.values()), color="tab:purple")
    ax.set_ylabel("cross-validated R2"); ax.set_title("Bonus ii: surrogate model classes")
    ax.grid(alpha=0.3, axis="y"); _save(fig, "fig_bonus_surrogates.png")
    return data


# =============================================================== BONUS iii ===
def bonus_iii(client, seeds):
    print("\n" + "="*70 + "\nBONUS iii  multi-scale vs pilot-only BO at equal cost (LIVE)\n" + "="*70)
    mf, po = [], []
    for s in range(seeds):
        m, _, _ = MT.mf_bo(client, s); mf.append(m)
        p, _ = pilot_only_bo(client, s); po.append(p)
        print(f"    seed {s}: multi-scale={m:.2f}  pilot-only={p:.2f}")
    mf = _summary("multi-scale BO", mf); po = _summary("pilot-only  BO", po)
    # judge on the MEDIAN (robust to the one-lucky-seed effect), and report overlap
    better = "multi-scale" if np.median(mf) > np.median(po) else "pilot-only"
    print(f"  by median, {better} BO reaches higher yields at equal cost.")
    print("  verdict: " + _separated(mf, po))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([po, mf], labels=["pilot-only BO", "multi-scale BO"], showmeans=True)
    ax.axhline(FELIX_Y, ls="--", color="red", label="Felix 14")
    ax.set_ylabel("best pilot Y (equal cost)")
    ax.set_title("Bonus iii: cheap scale vs pilot-only (orange=median, green=mean)")
    ax.legend(); ax.grid(alpha=0.3); _save(fig, "fig_bonus_multiscale.png")


# =============================================================== BONUS iv ====
def bonus_iv(client, seeds):
    print("\n" + "="*70 + "\nBONUS iv  per-iteration scale-selection pattern (LIVE)\n" + "="*70)
    best_tr, best_p = None, -1
    for s in range(max(seeds, 1)):
        _, _, tr = MT.mf_bo(client, s)
        npil = sum(1 for t in tr if t[2] == "pilot")
        if npil > best_p:
            best_p, best_tr = npil, tr
    scales = [t[2] for t in best_tr]
    ymap = {"micro": 0, "bench": 1, "pilot": 2}
    ys = [ymap[x] for x in scales]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.step(range(1, len(ys)+1), ys, where="mid", color="tab:orange")
    ax.scatter(range(1, len(ys)+1), ys, s=20, color="tab:orange")
    ax.set_yticks([1, 2]); ax.set_yticklabels(["bench", "pilot"])
    ax.set_xlabel("iteration"); ax.set_title("Bonus iv: scale chosen per iteration")
    ax.grid(alpha=0.3); _save(fig, "fig_bonus_scale_selection.png")
    print(f"  bench queries={scales.count('bench')}, pilot queries={scales.count('pilot')}")
    print("  what drives transitions: cost. Cheap bench is used to explore; the")
    print("  expensive pilot is spent only to confirm a promising incumbent.")


# =============================================================== BONUS v =====
def bonus_v(client, batch, data=None):
    print("\n" + "="*70 + "\nBONUS v  global sensitivity (Sobol indices), LIVE in-memory batch\n" + "="*70)
    if data is None:
        data = fetch_batch(client, n_pilot=batch, n_bench=0, seed=21)
    Xp, Yp = data["pilot"]
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=1,
                               random_state=0, n_jobs=-1).fit(Xp, Yp)
    def predict(U): return rf.predict(from_unit(U))
    rng = np.random.default_rng(0); N, d = 4096, 5
    A, B = rng.random((N, d)), rng.random((N, d))
    yA, yB = predict(A), predict(B)
    varY = np.var(np.concatenate([yA, yB])) + 1e-12
    S1, ST = [], []
    for i in range(d):
        AB = A.copy(); AB[:, i] = B[:, i]; yAB = predict(AB)
        S1.append(np.mean(yB * (yAB - yA)) / varY)
        ST.append(0.5 * np.mean((yA - yAB) ** 2) / varY)
    S1, ST = np.clip(S1, 0, None), np.clip(ST, 0, None)
    for i, k in enumerate(KEYS):
        print(f"    {k:3s}: first-order S1={S1[i]:.2f}  total ST={ST[i]:.2f}")
    print(f"  interaction (sum ST - sum S1) = {np.sum(ST) - np.sum(S1):.2f}")
    fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(5); w = 0.38
    ax.bar(x - w/2, S1, w, label="first-order S1", color="tab:blue")
    ax.bar(x + w/2, ST, w, label="total ST", color="tab:orange")
    ax.set_xticks(x); ax.set_xticklabels(KEYS); ax.set_ylabel("Sobol index")
    ax.set_title("Bonus v: global sensitivity of pilot yield"); ax.legend()
    ax.grid(alpha=0.3, axis="y"); _save(fig, "fig_bonus_sensitivity.png")


# ---------------------------------------------------------------- shared -----
def _gp():
    k = (ConstantKernel(1.0, (1e-2, 1e4))
         * Matern(length_scale=[0.3]*5, length_scale_bounds=(1e-2, 1e1), nu=2.5)
         + WhiteKernel(0.1, (1e-4, 5.0)))
    return GaussianProcessRegressor(kernel=k, normalize_y=True, alpha=1e-6,
                                    n_restarts_optimizer=0, random_state=0)

def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, name); fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print(f"      saved {p}")


def estimate(bonus, seeds, batch):
    e = 0.0
    if "i"   in bonus: e += 2 * seeds * FELIX_COST
    if "iii" in bonus: e += 2 * seeds * FELIX_COST
    if "iv"  in bonus: e += seeds * FELIX_COST
    if "ii"  in bonus: e += batch * (COST["pilot"] + COST["bench"])
    if "v"   in bonus: e += batch * COST["pilot"]
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonus", nargs="+", default=["i", "ii", "iii", "iv", "v"],
                    choices=["i", "ii", "iii", "iv", "v"])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--user", default=os.environ.get("MLME_USER", MT.CFG.get("user", "")))
    ap.add_argument("--password", default=os.environ.get("MLME_PASSWORD", MT.CFG.get("password", "")))
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    bonus = set(args.bonus)

    est = estimate(bonus, args.seeds, args.batch)
    print("="*70)
    print(f"Running bonus tasks {sorted(bonus)} LIVE. Rough cost ~{est:.0f} EUR.")
    print("No live_data.csv is used; surrogate tasks fetch a live batch into memory.")
    print("="*70)
    if not args.yes and input("Proceed and spend live budget? [y/N] ").strip().lower() != "y":
        print("Aborted."); return

    try:
        client = MT.make_client(args.user, args.password)
    except Exception as e:
        sys.exit(f"ERROR: could not create/login client ({e}).")

    data = None
    try:
        if "i"   in bonus: bonus_i(client, args.seeds)
        if "ii"  in bonus: data = bonus_ii(client, args.batch)
        if "iii" in bonus: bonus_iii(client, args.seeds)
        if "iv"  in bonus: bonus_iv(client, args.seeds)
        if "v"   in bonus: bonus_v(client, args.batch, data)
    except MT.BudgetOut:
        print("\n[stopped early: group budget exhausted.]")
    print("\nDone. Figures in ./figures/")


if __name__ == "__main__":
    main()