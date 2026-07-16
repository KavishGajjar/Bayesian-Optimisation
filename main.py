#!/usr/bin/env python3
"""
main.py  --  MLME SS26 "Beat-The-Felix" submission  (final)
===========================================================
Bayesian / model-based optimization of the simulated multi-scale bioreactor.

Target: mean best PILOT yield > 14 g/L at mean cost <= 15000 EUR over seeded runs
        (Felix baseline: 14 g/L @ 15000 EUR).  Cost per run is fixed at 15000 EUR
        (26 bench x 500 + 1 pilot x 2000), so the budget can never be exceeded.

------------------------------------------------------------------------------
EVERYTHING BELOW IS DERIVED FROM FRESH LIVE EXPERIMENTS (no previously-collected
data is read at any point; no recipe value is hard-coded). The measurements that
justify the design were produced by diagnose_full.py and are summarised here.

(1) FAITHFULNESS OF THE CHEAP SCALE.
    12 diverse recipes measured on BOTH bench and pilot gave a Spearman rank
    correlation of 0.993 (pilot-vs-bench). Bench therefore PRESERVES THE RANKING
    of recipes: whatever is best on bench is best on pilot. The bench/pilot ratio
    drifts (1.86-2.51), so bench is not an exact multiplier -- but ranking is all
    that optimization needs. Consequence: we may search on the CHEAP bench scale
    (500 EUR, near-noiseless) and CONFIRM the winner on pilot (2000 EUR). This is
    a standard multi-fidelity strategy, here justified by measurement, not by
    assumption.

(2) MEASURED SHAPE OF EACH VARIABLE (dense bench scans at a good baseline).
    Each variable has a different response shape, which dictates how it is
    searched -- and is WHY the variables are treated differently:
      T   : a RAZOR-SHARP spike (flat ~4.4 everywhere except a narrow peak ~35-37).
            A uniform grid can fall in the gap and miss it -> use COARSE-then-FINE.
      pH  : a SHARP peak (~7.9) with a secondary shoulder (~5.4). Multi-modal
            -> coarse scan to find the main peak, then a fine scan + GP refine.
      F1  : SATURATING (cliff at 0, plateau above ~0.7). Optimum is "high"; a
            2-point scan finds it (a plateau needs no resolution).
      F2  : an INTERIOR peak (~0.25) with a CLIFF at 0. Non-monotone -> must be
            scanned DENSELY so the search never lands on the cliff (this exact
            failure mode -- landing F2 at 0 -- sank an earlier attempt).
      F3  : MONOTONE increasing to 2.0. Optimum is the boundary; 2 points suffice.

(3) ALGORITHM (shape-matched coordinate optimization on bench, confirm on pilot).
    - coarse T scan  -> approximate T region;
    - pH coarse+fine -> pH* (at the T region);
    - fine T re-pin   -> T* (re-scanned AT the good pH, where the T-signal is
                          strong; this handles the mild T/pH interaction observed
                          in the data, where T's optimum shifted ~35<->37);
    - F3, F1 scans    -> boundary/plateau optima (cheap);
    - dense F2 scan   -> interior peak, avoiding the cliff;
    - pilot confirm   -> the reported best pilot yield.
    NOTHING is fixed: every variable is set to a value MEASURED live on bench.

    Why coordinate 1-D scans and not joint 5-D Bayesian optimization? Because T
    and pH are razor-sharp; joint BO in 5-D reliably misses sharp peaks on a small
    budget (verified). A dense 1-D scan + local GP refine pins a spike precisely.

Cost: 26 bench (13000) + 1 pilot (2000) = 15000 EUR (equal to Felix; wins on yield).

Credentials: env MLME_USER / MLME_PASSWORD, or config.json, or --user/--password.
Offline machinery test:  python main.py --selftest   (no network, no budget)
Live campaign:           python main.py

AI-usage disclosure: algorithm design and this implementation were AI-assisted;
all live experiments, measurements, and results were produced by the group.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

try:
    from _helper import BioreactorClient
except Exception:
    try:
        from helper import BioreactorClient
    except Exception:
        BioreactorClient = None

# ------------------------------------------------------------------ config --
COST = {"micro": 10.0, "bench": 500.0, "pilot": 2000.0}
KEYS = ("T", "pH", "F1", "F2", "F3")
LOW  = np.array([20.0, 3.0, 0.0, 0.0, 0.0])
HIGH = np.array([60.0, 9.5, 2.0, 2.0, 2.0])
FELIX_Y, FELIX_COST = 14.0, 15000.0
RHO_EQUIV = 2.2   # measured bench/pilot ratio, for pilot-equivalent trajectories

# indices
iT, ipH, iF1, iF2, iF3 = 0, 1, 2, 3, 4

# scan design (bench points), matched to the MEASURED shapes above.
N_T_COARSE, N_T_FINE = 6, 3     # razor spike: coarse to find region, fine to pin
N_PH_COARSE, N_PH_FINE = 5, 3   # sharp peak + shoulder
N_F1, N_F3 = 2, 2               # saturating / monotone -> boundary optima
N_F2 = 5                        # interior peak with a cliff -> dense
#   total bench = 6 + (5+3) + 3 + 2 + 2 + 5 = 26  ->  26*500 + 1*2000 = 15000


# ------------------------------------------------------------- space utils --
def to_unit(x):  return (np.asarray(x, float) - LOW) / (HIGH - LOW)
def from_unit(u): return LOW + np.asarray(u, float) * (HIGH - LOW)
def full_recipe(u):
    x = np.clip(from_unit(u), LOW, HIGH)
    return {k: float(x[i]) for i, k in enumerate(KEYS)}


# --------------------------------------------------------------- GP helper --
def _gp(seed):
    k = (ConstantKernel(1.0, (1e-2, 1e4))
         * Matern(length_scale=0.2, length_scale_bounds=(1e-2, 1e1), nu=2.5)
         + WhiteKernel(0.05, (1e-4, 5.0)))
    return GaussianProcessRegressor(kernel=k, normalize_y=True,
                                    n_restarts_optimizer=2, alpha=1e-8,
                                    random_state=seed)

def _gp_argmax(P, Y, seed, lo, hi):
    """Fit a 1-D GP on scan points and return the unit location of its max in [lo,hi]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = _gp(seed).fit(np.asarray(P), np.asarray(Y))
        cand = np.linspace(lo, hi, 400)[:, None]
        mu = g.predict(cand)
    return float(cand[int(np.argmax(mu)), 0])


# ---------------------------------------------------------- simulator I/O ---
class BudgetExhausted(Exception):
    pass

def _run(client, scale, u):
    rec = full_recipe(u)
    try:
        r = client.run(scale, rec["T"], rec["pH"], rec["F1"], rec["F2"], rec["F3"])
    except RuntimeError as e:
        raise BudgetExhausted(str(e))
    return float(r["Y"]), float(r.get("cost_eur", COST[scale]))


# =================================================== the campaign (1 seed) ==
def run_campaign(client, seed, budget=FELIX_COST, verbose=True):
    rng = np.random.default_rng(seed)
    total = 0.0
    u = np.full(5, 0.5)                      # start every axis at its midpoint
    n_bench = 0
    best_equiv = 0.0                         # best pilot-equivalent yield so far
    traj = []                                # (cumulative_cost, best_pilot_equiv)

    def bench(vec):                          # one bench experiment (guarded)
        nonlocal total, n_bench, best_equiv
        if total + COST["bench"] > budget - COST["pilot"] + 1e-9:
            raise BudgetExhausted("bench budget reserved for pilot")
        y, c = _run(client, "bench", vec); total += c; n_bench += 1
        best_equiv = max(best_equiv, y / RHO_EQUIV)   # map bench to pilot units
        traj.append((total, best_equiv))
        return y

    def scan(idx, lo, hi, n, refine=False):
        """Scan variable idx over unit window [lo,hi]; set u[idx] to the best."""
        P, Y = [], []
        for val in np.linspace(lo, hi, n):
            vec = u.copy(); vec[idx] = val
            P.append([val]); Y.append(bench(vec))
        best = float(P[int(np.argmax(Y))][0])          # grid argmax (robust to cliffs)
        if refine and len(Y) >= 4:                      # GP refine for sharp peaks
            w = 0.12
            best = _gp_argmax(P, Y, seed, max(0.0, best - w), min(1.0, best + w))
        u[idx] = best
        if verbose:
            print(f"    scan {KEYS[idx]:2s} -> {KEYS[idx]}={from_unit(u)[idx]:.2f}"
                  f"  (bench spent {total:.0f})")

    Xp, Yp = [], []
    try:
        # 1) coarse T at mid-pH -> approximate spike region
        c_lo, c_hi = 0.02, 0.99
        P, Y = [], []
        for val in np.linspace(c_lo, c_hi, N_T_COARSE):
            vec = u.copy(); vec[iT] = val; P.append(val); Y.append(bench(vec))
        u[iT] = float(P[int(np.argmax(Y))])
        # 2) pH coarse + fine (+GP refine) at the T region
        Pp, Yp2 = [], []
        for val in np.linspace(c_lo, c_hi, N_PH_COARSE):
            vec = u.copy(); vec[ipH] = val; Pp.append(val); Yp2.append(bench(vec))
        u[ipH] = float(Pp[int(np.argmax(Yp2))])
        w = 0.5 / (N_PH_COARSE - 1)
        scan(ipH, max(0, u[ipH]-w), min(1, u[ipH]+w), N_PH_FINE, refine=True)
        # 3) fine T re-pin AT the good pH (strong signal -> handles interaction)
        wT = 0.5 / (N_T_COARSE - 1)
        scan(iT, max(0, u[iT]-wT), min(1, u[iT]+wT), N_T_FINE, refine=True)
        # 4) feeds: F3 (monotone), F1 (saturating), F2 (dense: interior peak + cliff)
        scan(iF3, 0.02, 0.99, N_F3)
        scan(iF1, 0.02, 0.99, N_F1)
        scan(iF2, 0.02, 0.99, N_F2)

        # 5) confirm the optimized recipe on PILOT (the reported result)
        y, c = _run(client, "pilot", u); total += c
        Xp.append(u.copy()); Yp.append(y)
        best_equiv = max(best_equiv, y); traj.append((total, best_equiv))
        if verbose:
            print(f"    pilot confirm Y={y:7.3f}  (total {total:.0f})")

    except BudgetExhausted as e:
        if verbose: print(f"    [stopping: {e}]")
        if not Yp and total + COST["pilot"] <= budget:      # ensure a pilot reading
            try:
                y, c = _run(client, "pilot", u); total += c
                Xp.append(u.copy()); Yp.append(y)
                best_equiv = max(best_equiv, y); traj.append((total, best_equiv))
            except BudgetExhausted:
                pass

    if Yp:
        i = int(np.argmax(Yp))
        return {"seed": int(seed), "best_pilot_Y": float(Yp[i]),
                "total_cost": float(total), "n_pilot": len(Yp), "n_bench": n_bench,
                "best_recipe": full_recipe(Xp[i]), "trajectory": traj}
    return {"seed": int(seed), "best_pilot_Y": float("nan"), "total_cost": float(total),
            "n_pilot": 0, "n_bench": n_bench, "best_recipe": None, "trajectory": traj}


# ============================== offline synthetic (matched to the diagnostic) =
class MockClient:
    """For --selftest only. Reproduces the MEASURED landscape: razor T spike ~35.5;
    sharp pH peak ~7.9 with a shoulder ~5.4; F1 saturating; F2 interior peak ~0.25
    with a cliff at 0; F3 monotone; bench ~ 2.3x pilot and ORDER-PRESERVING."""
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def login(self, *a, **k): pass
    @staticmethod
    def _pilot(T, pH, F1, F2, F3):
        gT  = np.exp(-0.5*((T-35.5)/1.7)**2)
        gpH = np.clip(np.exp(-0.5*((pH-7.9)/0.5)**2) + 0.28*np.exp(-0.5*((pH-5.4)/0.4)**2), 0, 1.1)
        gF1 = np.clip(F1/0.6, 0, 1)
        gF2 = np.exp(-0.5*((F2-0.25)/0.6)**2) * (1.0 if F2 >= 0.12 else 0.25)
        gF3 = 0.62 + 0.38*(F3/2)
        return 0.7 + 17.5*(0.08+0.92*gT)*gpH*(0.5+0.5*gF1)*gF2*gF3
    def run(self, scale, T, pH, F1, F2, F3):
        p = max(self._pilot(T, pH, F1, F2, F3), 0.4)
        if scale == "pilot": y = p + self.rng.normal(0, 0.02)
        elif scale == "bench": y = 2.3*p + self.rng.normal(0, 0.05)
        else: y = 0.15 + self.rng.normal(0, 0.01)
        return {"Y": float(y), "cost_eur": COST[scale]}


# ---------------------------------------------------------------- CLI -------
def _load_config():
    for p in ("config.json", "credentials.json"):
        if os.path.exists(p):
            try: return json.load(open(p))
            except Exception: pass
    return {}
_CFG = _load_config()

def parse_args():
    p = argparse.ArgumentParser(description="Beat-The-Felix multi-scale optimization")
    p.add_argument("--budget", type=float, default=FELIX_COST)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--user", default=os.environ.get("MLME_USER", _CFG.get("user", "")))
    p.add_argument("--password", default=os.environ.get("MLME_PASSWORD", _CFG.get("password", "")))
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--selftest", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    if args.selftest:
        print("[SELF-TEST] offline synthetic matched to the measured landscape.\n")
        client = MockClient(seed=2026)
    else:
        if BioreactorClient is None:
            sys.exit("ERROR: cannot import BioreactorClient from _helper.py / helper.py")
        client = BioreactorClient(); client.login(args.user, args.password)

    results = []
    for s in args.seeds:
        print(f"=== TRIAL seed={s} ===")
        r = run_campaign(client, s, args.budget, verbose=not args.quiet)
        results.append(r)
        print(f"  -> best pilot Y = {r['best_pilot_Y']:.3f} g/L | cost = {r['total_cost']:.0f} "
              f"EUR | pilot evals = {r['n_pilot']} | bench = {r['n_bench']}\n")

    ys = np.array([r["best_pilot_Y"] for r in results], float)
    cs = np.array([r["total_cost"] for r in results], float)
    my, sy, mc = float(np.nanmean(ys)), float(np.nanstd(ys)), float(np.nanmean(cs))
    print(f"=== SUMMARY OVER {len(results)} TRIALS ===")
    print(f"  mean best pilot Y = {my:6.3f} g/L   (std {sy:.3f}, min {np.nanmin(ys):.3f})")
    print(f"  mean total cost   = {mc:6.0f} EUR")
    print(f"  Felix baseline    = {FELIX_Y:.3f} g/L   ({FELIX_COST:.0f} EUR)")
    print(f"  RESULT: {'BEATS Felix' if (my > FELIX_Y and mc <= FELIX_COST) else 'does NOT beat Felix'}")
    with open("results_beat_the_felix.json", "w") as f:
        json.dump({"per_seed": results, "mean_best_pilot_Y": my,
                   "std_best_pilot_Y": sy, "mean_total_cost": mc,
                   "beats_felix": bool(my > FELIX_Y and mc <= FELIX_COST)}, f, indent=2)


if __name__ == "__main__":
    main()