"""Figure for the toy plan space demo (synthetic data).

Uses matplotlib when it can be imported. Otherwise falls back to a small
standard library PNG writer (mini_png.py) that draws the same two panels.
The figure never affects results.json.
"""
import math

import plan_space as ps
from mini_png import Canvas

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)


def draw_figure(d, path):
    """Draw the figure to path. Returns the name of the renderer used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        _draw_png(d, path)
        return "built-in PNG writer (matplotlib not installed)"
    _draw_matplotlib(d, path)
    return "matplotlib"


def _draw_matplotlib(d, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Polygon
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6), dpi=120)
    order = d["order"]
    for rank, p in enumerate(order):
        verts = [ps.from_unit(x, y) for x, y in d["polys"][p]]
        if p == d["fastest"]:
            patch = Polygon(verts, closed=True, facecolor="white",
                            edgecolor="black", hatch="///", lw=0.8)
        else:
            g = 0.45 + 0.5 * rank / max(1, len(order) - 1)
            patch = Polygon(verts, closed=True, facecolor=str(round(g, 3)),
                            edgecolor="black", lw=0.6)
        ax1.add_patch(patch)
    ax1.plot(*ps.DEFAULT_XY, marker="x", color="black", ms=9, mew=2, ls="none")
    ax1.set_xlim(*ps.X_RANGE)
    ax1.set_ylim(*ps.Y_RANGE)
    ax1.set_xlabel("random_page_cost")
    ax1.set_ylabel("cpu_tuple_cost")
    ax1.set_title("Cheapest plan per setting", fontsize=9)
    handles = [Patch(facecolor="white", edgecolor="black", hatch="///",
                     label="fastest candidate"),
               Line2D([], [], marker="x", color="black", ls="none",
                      mew=2, label="default setting")]
    ax1.legend(handles=handles, fontsize=7, loc="upper right")

    ax2.semilogx(d["ns"], d["exp_curve"], "-", color="black",
                 label="expected (exact areas)")
    ax2.semilogx(d["ns"], d["emp_curve"], "o", mfc="white", mec="black", ms=4,
                 label=f"random sampling, mean of {d['n_seeds']} seeds")
    ax2.axhline(d["n_cand"], ls="--", color="gray", label="all candidates")
    ax2.set_xlabel("random samples N")
    ax2.set_ylabel("distinct candidate plans found")
    ax2.set_title("Discovery by uniform sampling", fontsize=9)
    ax2.legend(fontsize=7, loc="lower right")

    fig.suptitle("Toy cost unit plan space (synthetic data)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _hatch(x, y):
    return BLACK if (x + y) % 10 < 2 else WHITE


def _draw_png(d, path):
    cv = Canvas(1400, 800)
    cv.text_centered(700, 18, "Toy cost unit plan space (synthetic data)", 3)

    # ---- Left panel: region map in unit coordinates. ----
    L, R, T, B = 130, 650, 100, 620

    def m1(ux, uy):
        return (L + ux * (R - L), B - uy * (B - T))

    order = d["order"]
    for rank, p in enumerate(order):
        pts = [m1(x, y) for x, y in d["polys"][p]]
        if p == d["fastest"]:
            cv.fill_polygon(pts, _hatch)
        else:
            g = int(round(255 * (0.45 + 0.5 * rank / max(1, len(order) - 1))))
            cv.fill_polygon(pts, (g, g, g))
    for p in order:
        pts = [m1(x, y) for x, y in d["polys"][p]]
        cv.polyline(pts + [pts[0]], BLACK, 1)

    cx, cy = m1(*d["default_unit"])
    cv.line(cx - 7, cy - 7, cx + 7, cy + 7, BLACK, 3)
    cv.line(cx - 7, cy + 7, cx + 7, cy - 7, BLACK, 3)
    cv.rect_outline(L, T, R, B, BLACK, 2)

    x0, x1 = ps.X_RANGE
    for xv in (1, 4, 7, 10):
        px = L + (xv - x0) / (x1 - x0) * (R - L)
        cv.line(px, B, px, B + 6, BLACK, 1)
        cv.text_centered(px, B + 12, str(xv), 2)
    y0, y1 = ps.Y_RANGE
    for yv, lab in ((0.001, "0.001"), (0.05, "0.05"), (0.1, "0.1")):
        py = B - (yv - y0) / (y1 - y0) * (B - T)
        cv.line(L - 6, py, L, py, BLACK, 1)
        cv.text_right(L - 10, py - 7, lab, 2)
    cv.text_centered((L + R) / 2, B + 40, "random_page_cost", 2)
    lab = "cpu_tuple_cost"
    cv.text_vertical(30, (T + B) / 2 + cv.text_width(lab, 2) / 2, lab, 2)
    cv.text_centered((L + R) / 2, T - 30, "Cheapest plan per setting", 2)

    ly = B + 75
    cv.fill_polygon([(L, ly), (L + 18, ly), (L + 18, ly + 18), (L, ly + 18)], _hatch)
    cv.rect_outline(L, ly, L + 18, ly + 18, BLACK, 1)
    cv.text(L + 30, ly + 2, "fastest candidate (hatched)", 2)
    ly += 32
    cv.line(L + 2, ly + 2, L + 16, ly + 16, BLACK, 3)
    cv.line(L + 2, ly + 16, L + 16, ly + 2, BLACK, 3)
    cv.text(L + 30, ly + 2, "default setting", 2)

    # ---- Right panel: discovery curve, log x axis. ----
    L2, R2 = 840, 1360
    n_cand = d["n_cand"]
    ymax = int(math.ceil(n_cand * 1.1)) + 1

    def m2(n, v):
        return (L2 + math.log10(n) / 4.0 * (R2 - L2), B - v / ymax * (B - T))

    py = m2(1, n_cand)[1]
    x = L2
    while x < R2:
        cv.line(x, py, min(x + 9, R2), py, GRAY, 2)
        x += 16
    cv.polyline([m2(n, v) for n, v in zip(d["ns"], d["exp_curve"])], BLACK, 2)
    for n, v in zip(d["ns"], d["emp_curve"]):
        px, py = m2(n, v)
        cv.disc(px, py, 5, BLACK)
        cv.disc(px, py, 3, WHITE)
    cv.rect_outline(L2, T, R2, B, BLACK, 2)

    for e in range(5):
        px = m2(10 ** e, 0)[0]
        cv.line(px, B, px, B + 6, BLACK, 1)
        cv.text_centered(px, B + 12, str(10 ** e), 2)
    step = max(1, int(math.ceil(ymax / 6.0)))
    for v in range(0, ymax + 1, step):
        py = m2(1, v)[1]
        cv.line(L2 - 6, py, L2, py, BLACK, 1)
        cv.text_right(L2 - 10, py - 7, str(v), 2)
    cv.text_centered((L2 + R2) / 2, B + 40, "random samples N", 2)
    lab = "distinct candidate plans found"
    cv.text_vertical(L2 - 60, (T + B) / 2 + cv.text_width(lab, 2) / 2, lab, 2)
    cv.text_centered((L2 + R2) / 2, T - 30, "Discovery by uniform sampling", 2)

    ly = B + 75
    cv.line(L2, ly + 8, L2 + 28, ly + 8, BLACK, 2)
    cv.text(L2 + 40, ly + 2, "expected (exact areas)", 2)
    ly += 25
    cv.disc(L2 + 14, ly + 8, 5, BLACK)
    cv.disc(L2 + 14, ly + 8, 3, WHITE)
    cv.text(L2 + 40, ly + 2, f"random sampling, mean of {d['n_seeds']} seeds", 2)
    ly += 25
    cv.line(L2, ly + 8, L2 + 9, ly + 8, GRAY, 2)
    cv.line(L2 + 16, ly + 8, L2 + 25, ly + 8, GRAY, 2)
    cv.text(L2 + 40, ly + 2, "all candidates", 2)

    cv.save(path)
