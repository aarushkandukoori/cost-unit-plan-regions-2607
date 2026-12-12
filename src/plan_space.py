"""Toy plan space over two optimizer cost units (synthetic data only).

This is a toy illustration on synthetic data. Each synthetic "plan" is a
vector of resource counts: sequential pages, random pages, tuples and
operator calls. Its estimated cost is linear in the cost units, as in an
analytical cost model. Two cost units are varied, the others are held fixed.

Inspired by Wu et al., Query Performance Tuning with Optimal Exploration of
Optimizer Cost Model Parameter Space (arXiv:2610.02607). Every number here
(ranges, plan counts, noise levels, hidden true unit costs) is a choice of
this toy and is not taken from the paper.

Pure standard library (no numpy), so it runs on any Python 3 interpreter.
"""
import math
import random

# Toy ranges for the two tuned cost units.
X_RANGE = (1.0, 10.0)      # random_page_cost
Y_RANGE = (0.001, 0.1)     # cpu_tuple_cost
# Cost units held fixed in this toy.
SEQ_PAGE_COST = 1.0
CPU_OPERATOR_COST = 0.0025
# Toy "default" setting of the two tuned units.
DEFAULT_XY = (4.0, 0.01)
# Hidden toy unit costs that drive synthetic execution time.
TRUE_UNITS = (1.0, 1.6, 0.03, 0.004)  # seq, rand, tup, op
# Regions smaller than this (in unit square area) are treated as empty.
MIN_AREA = 1e-12


def make_plans(n_plans=80, seed=0):
    """Return a list of n_plans tuples of synthetic counts (seq, rand, tup, op).

    u controls how index heavy a plan is (fewer sequential pages, more random
    pages). v controls how early filtering is pushed (fewer tuples, more
    random pages and operator calls). Lognormal noise breaks exact ties.
    """
    rng = random.Random(seed)
    u = [rng.random() for _ in range(n_plans)]
    v = [rng.random() for _ in range(n_plans)]
    plans = []
    for ui, vi in zip(u, v):
        seq = 2.0e4 * (1.0 - ui) ** 1.5 + 50.0
        rand = 4.0e3 * ui ** 2 * (0.5 + vi) + 10.0
        tup = 1.0e6 * (1.0 - 0.8 * ui) * (1.2 - 0.9 * vi) + 1.0e3
        op = 2.0e6 * (0.3 + vi) * (1.0 - 0.5 * ui)
        plans.append([seq, rand, tup, op])
    for row in plans:
        for j in range(4):
            row[j] *= rng.lognormvariate(0.0, 0.15)
    return [tuple(row) for row in plans]


def to_unit(x, y):
    """Map real cost unit values (x, y) to the unit square."""
    return ((x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]),
            (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]))


def from_unit(ux, uy):
    """Map a unit square point back to real cost unit values."""
    return (X_RANGE[0] + ux * (X_RANGE[1] - X_RANGE[0]),
            Y_RANGE[0] + uy * (Y_RANGE[1] - Y_RANGE[0]))


def linear_coeffs(plans):
    """Write each plan's estimated cost as a + b*X + c*Y on the unit square.

    Returns a list of (a, b, c) tuples, one per plan.
    """
    x0, x1 = X_RANGE
    y0, y1 = Y_RANGE
    out = []
    for seq, rand, tup, op in plans:
        a = seq * SEQ_PAGE_COST + op * CPU_OPERATOR_COST + rand * x0 + tup * y0
        b = rand * (x1 - x0)
        c = tup * (y1 - y0)
        out.append((a, b, c))
    return out


def best_plan(coef, x, y, idx=None):
    """Index of the cheapest plan at unit square point (x, y).

    idx optionally restricts the search to a subset of plan indices.
    """
    if idx is None:
        idx = range(len(coef))
    best, best_cost = -1, math.inf
    for p in idx:
        a, b, c = coef[p]
        v = a + b * x + c * y
        if v < best_cost:
            best, best_cost = p, v
    return best


def clip_halfplane(poly, a, b, c):
    """Keep the part of a convex polygon where a + b*X + c*Y <= 0.

    Standard Sutherland-Hodgman clipping against one half plane.
    """
    out = []
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        fp = a + b * p[0] + c * p[1]
        fq = a + b * q[0] + c * q[1]
        if fp <= 0.0:
            out.append(p)
        if (fp < 0.0 < fq) or (fq < 0.0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def polygon_area(poly):
    """Shoelace area of a polygon given as a list of (x, y) points."""
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * abs(s)


def plan_regions(coef):
    """Exact region of the unit square where each plan is cheapest.

    Since every cost is linear in (X, Y), plan p is cheapest where
    cost_p - cost_q <= 0 for all q. That set is a convex polygon, found by
    clipping the unit square with one half plane per competing plan.
    Returns (list of polygons, list of areas). Areas sum to about 1.
    """
    n = len(coef)
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    polys = []
    areas = []
    for p in range(n):
        poly = list(square)
        ap, bp, cp = coef[p]
        for q in range(n):
            if q == p:
                continue
            aq, bq, cq = coef[q]
            poly = clip_halfplane(poly, ap - aq, bp - bq, cp - cq)
            if len(poly) < 3:
                poly = []
                break
        polys.append(poly)
        areas.append(polygon_area(poly))
    return polys, areas


def true_time(plans, seed=1):
    """Synthetic execution time for each plan.

    Uses hidden toy unit costs that differ from the default setting, times a
    per-plan lognormal factor that stands in for estimation errors.
    """
    rng = random.Random(seed)
    times = []
    for plan in plans:
        err = rng.lognormvariate(0.0, 0.4)
        base = sum(cnt * unit for cnt, unit in zip(plan, TRUE_UNITS))
        times.append(base * err)
    return times
