# Beat-The-Felix — MLME SS26

Bayesian optimisation of the multi-scale bioreactor simulator.

## Files

- `main.py` — the competition campaign. Runs the optimisation for each seed and
  prints the best pilot yield, total cost, and number of pilot evaluations.
- `mandatory_tasks_live.py` — the mandatory tasks 1–5 (exploration, noise and
  bias, the optimisation loop, multi-seed results, and the baseline comparison).
- `diagnose_full.py` — the measurement study the strategy is based on (bench
  response shapes, and the bench-vs-pilot faithfulness check).
- `_helper.py` — the API client (provided with the assignment).
- `config.json` — group credentials (not part of the submission).

## Requirements

Python 3.10+ with numpy, scipy, scikit-learn and matplotlib:

    pip install numpy scipy scikit-learn matplotlib

Credentials go in a `config.json` next to the scripts:

    {"user": "group01", "password": "your_password"}

or as environment variables `MLME_USER` and `MLME_PASSWORD`.

## Running

Competition campaign:

    python main.py

To check it works without spending any budget:

    python main.py --selftest

Mandatory tasks (each one spends live budget; the script prints a cost estimate
and asks for confirmation first):

    python mandatory_tasks_live.py --tasks 1 2      # exploration + noise/bias
    python mandatory_tasks_live.py --tasks 4        # campaign over seeds
    python mandatory_tasks_live.py --tasks 5        # LHS baseline

Figures are written to `figures/` and every experiment is logged to
`live_data.csv`.

## Method in short

We measured that the cheap bench scale ranks recipes almost identically to pilot
(Spearman rank correlation ~0.99), so the search is done on bench and only the
final recipe is confirmed on pilot. Each variable is scanned on its own with a
resolution matched to its shape. One run uses 26 bench and 1 pilot experiment
(15000 EUR).

## Algorithm

1. Start every variable at the middle of its range.
2. Coarse scan T on bench (6 points) to find the region of its peak.
3. Scan pH on bench: coarse (5 points), then a fine scan (3 points) around the
   best value, and fit a small Gaussian process to locate the top.
4. Re-scan T finely (3 points + GP), now that pH is set to a good value.
5. Scan the feeds: F3 and F1 with 2 points each (they saturate / rise to the
   edge), and F2 with 5 points (its best value sits in the middle of the range).
6. Run the resulting recipe once on pilot and report that yield.

All scans are on bench because it is cheap and ranks recipes the same as pilot.
T and pH need the coarse-then-fine treatment because their peaks are narrow; F2
needs more points because both extremes are bad.