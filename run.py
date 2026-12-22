"""python run.py --seeds 200     writes results/results.json"""
import argparse
import json

from tradebreak.backtest import POLICIES, mean_ci, monte_carlo
from tradebreak.policy import Costs


def table(seeds, costs=Costs()):
    mc = monte_carlo(seeds, costs=costs)
    rows = {}
    for p in POLICIES:
        cost, half = mean_ci(mc[p][:, 0])
        rows[p] = {"cost_per_ticket": round(cost, 3), "ci95": round(half, 3), "missed_break_pct": round(100 * mc[p][:, 1].mean(), 3),
                   "false_return_pct": round(100 * mc[p][:, 2].mean(), 2), "human_review_pct": round(100 * mc[p][:, 3].mean(), 2)}
    diffs = {}
    for other in ("rules_careful_read", "ev_frozen"):
        d, h = mean_ci(mc["ev_walk_forward"][:, 0] - mc[other][:, 0])      # paired: same simulated history
        diffs[f"ev_walk_forward_minus_{other}"] = {"mean": round(d, 3), "ci95": round(h, 3)}
    return rows, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--sensitivity-seeds", type=int, default=40)
    a = ap.parse_args()
    rows, diffs = table(a.seeds)
    sens = {}
    for miss in (100, 400, 1600):
        for reread in (0.5, 2, 8):
            r, _ = table(a.sensitivity_seeds, Costs(missed_break=miss, reread=reread))
            sens[f"missed_break={miss}, reread={reread}"] = {p: r[p]["cost_per_ticket"] for p in POLICIES}
    json.dump({"seeds": a.seeds, "policies": rows, "paired_differences": diffs, "sensitivity": sens}, open("results/results.json", "w"), indent=1)
    print(json.dumps({"policies": rows, "paired": diffs, "sensitivity": sens}, indent=1))


if __name__ == "__main__":
    main()
