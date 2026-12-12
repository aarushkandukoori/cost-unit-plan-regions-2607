"""Entry point for a toy illustration on synthetic data.

Maps which synthetic plan a linear, optimizer style cost model picks over a
2-D slice of two cost units. Measures the exact size of each plan's region
and counts how many distinct candidate plans uniform random sampling of the
cost units finds as the number of samples grows.

Inspired by Wu et al., Query Performance Tuning with Optimal Exploration of
Optimizer Cost Model Parameter Space (arXiv:2610.02607). All settings (80
plans, ranges, seeds, sample counts) belong to this toy.

All computation uses the Python standard library only, so the numbers do not
depend on numpy being installed. The figure uses matplotlib when available
and otherwise a small built-in PNG writer (src/mini_png.py).
Run from the repo root:  python3 src/run_demo.py
"""
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_space as ps  # noqa: E402
from figure import draw_figure  # noqa: E402

N_PLANS = 80
N_SEEDS = 30
N_MAX = 10000
OUT_DIR = os.path.join(os.path.dirname(HERE), "results")


def first_seen(cand_coef, n_max, seed):
    """For one random search run, the sample index at which each candidate first appears.

    Candidates never proposed get inf. A candidate is found within N samples
    exactly when its first index is below N. Only candidates are compared:
    non-candidates have zero-area regions, so they are never the unique
    cheapest plan at a random point.
    """
    rng = random.Random(seed)
    k_n = len(cand_coef)
    first = [math.inf] * k_n
    left = k_n
    for i in range(n_max):
        x = rng.random()
        y = rng.random()
        best_k, best_v = 0, math.inf
        for k in range(k_n):
            a, b, c = cand_coef[k]
            v = a + b * x + c * y
            if v < best_v:
                best_k, best_v = k, v
        if first[best_k] == math.inf:
            first[best_k] = i
            left -= 1
            if left == 0:
                break
    return first


def main():
    """Build the toy plan space, compute metrics, write JSON and figure."""
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Synthetic plans and their exact regions in the cost unit slice.
    plans = ps.make_plans(N_PLANS, seed=0)
    coef = ps.linear_coeffs(plans)
    polys, areas = ps.plan_regions(coef)
    cand = [p for p in range(N_PLANS) if areas[p] > ps.MIN_AREA]
    cand_areas = [areas[p] for p in cand]

    # 2. Synthetic execution times, default plan, fastest candidate.
    times = ps.true_time(plans, seed=1)
    fastest_all = min(range(N_PLANS), key=lambda p: times[p])
    fastest_cand = min(cand, key=lambda p: times[p])
    dflt = ps.to_unit(*ps.DEFAULT_XY)
    default_plan = ps.best_plan(coef, dflt[0], dflt[1])
    speedup = times[default_plan] / times[fastest_cand]

    # Samples needed for a 95 percent chance to land in the fastest region.
    a_best = float(areas[fastest_cand])
    if a_best >= 1.0:
        n95 = 1
    else:
        n95 = int(math.ceil(math.log(0.05) / math.log1p(-a_best)))

    # 3. Discovery of candidate plans by uniform random sampling.
    def expected_found(n):
        """Exact expectation: each candidate is found with prob 1-(1-area)^n."""
        return sum(1.0 - (1.0 - a) ** n for a in cand_areas)

    cand_coef = [coef[p] for p in cand]
    firsts = [first_seen(cand_coef, N_MAX, s)
              for s in range(100, 100 + N_SEEDS)]

    def empirical_found(n):
        """Mean number of distinct plans proposed within n samples."""
        total = sum(sum(1 for f in run if f < n) for run in firsts)
        return total / len(firsts)

    ns = sorted({int(round(10 ** (k / 10.0))) for k in range(41)})
    exp_curve = [expected_found(n) for n in ns]
    emp_curve = [empirical_found(n) for n in ns]

    results = {
        "n_plans": N_PLANS,
        "n_candidates": len(cand),
        "min_region_frac": float(min(cand_areas)),
        "median_region_frac": float(statistics.median(cand_areas)),
        "fastest_region_frac": a_best,
        "fastest_is_candidate": int(fastest_all in cand),
        "speedup_vs_default": round(speedup, 4),
        "n95_fastest": n95,
        "exp_found_n100": round(expected_found(100), 3),
        "emp_found_n100": round(empirical_found(100), 3),
        "exp_found_n1000": round(expected_found(1000), 3),
        "emp_found_n1000": round(empirical_found(1000), 3),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # 4. Figure: region map (left) and discovery curve (right).
    order = sorted(cand, key=lambda p: (-areas[p], p))
    fig_data = {
        "polys": polys,
        "order": order,
        "fastest": fastest_cand,
        "default_unit": dflt,
        "ns": ns,
        "exp_curve": exp_curve,
        "emp_curve": emp_curve,
        "n_cand": len(cand),
        "n_seeds": N_SEEDS,
    }
    renderer = draw_figure(fig_data, os.path.join(OUT_DIR, "figure.png"))

    # 5. Plain-text summary.
    print("Toy illustration on synthetic data")
    print(f"plans: {N_PLANS}, candidates with a nonzero region: {len(cand)}")
    print(f"area check (should be about 1): {sum(areas):.6f}")
    print(f"smallest / median region share: {min(cand_areas):.2e} / "
          f"{statistics.median(cand_areas):.2e}")
    print(f"fastest candidate region share: {a_best:.2e}, "
          f"speedup over default plan: {speedup:.2f}x")
    print(f"fastest plan overall is a candidate: {bool(results['fastest_is_candidate'])}")
    print(f"samples for 95% chance to hit fastest region: {n95}")
    print(f"found at N=100: expected {results['exp_found_n100']}, "
          f"empirical {results['emp_found_n100']}")
    print(f"found at N=1000: expected {results['exp_found_n1000']}, "
          f"empirical {results['emp_found_n1000']}")
    print(f"figure drawn with: {renderer}")
    print(f"wrote {OUT_DIR}/results.json and {OUT_DIR}/figure.png")


if __name__ == "__main__":
    main()
