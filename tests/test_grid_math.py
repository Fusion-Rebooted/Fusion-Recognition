# Run from the repo root:  python -m pytest tests
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grid_math import phase_cost, fit_width, area_pitch

def rects(pitch, widths):
    """one-row bricks of the given widths in studs, as [mask] like the solver's info items (cell = pitch x 1.2 pitch)."""
    out = []
    for w in widths:
        m = np.zeros((200, int(w * pitch) + 40), np.uint8); m[10:10 + int(round(1.2 * pitch)), 10:10 + int(w * pitch)] = 1; out.append([m])
    return out

def test_phase_cost_exact_multiples():
    c, off = phase_cost([3, 13, 23, 43], 10); assert c < 1e-6 and abs(off - 3) < 1e-6

def test_area_pitch_finds_the_scale():
    p, c = area_pitch(rects(40, (1, 2, 3, 4, 5, 6, 8, 2, 4, 1)), [44.0]); assert p is not None and abs(p - 40) < 0.8, (p, c)

def test_area_pitch_needs_eight_outlines():
    assert area_pitch(rects(40, (1, 2, 3, 4, 6, 8)), [44.0]) == (None, None)

def test_area_pitch_stays_in_its_window():
    # all areas are also whole cells (doubled) at pitch 40 / sqrt 2 = 28.3: a reference there must give an answer near 28.3, never 40, which is outside +-15% of it
    p, c = area_pitch(rects(40, (1, 2, 3, 4, 5, 6, 8, 2, 4, 1)), [28.3]); assert p is not None and abs(p - 28.3) / 28.3 <= 0.15, (p, c)

def test_fit_width_recovers_pitch_and_margin():
    pairs = [(40 * s + 5, s) for s in (1, 2, 3, 4, 6, 8, 2, 4)]; s, c, n, n0 = fit_width(pairs); assert abs(s - 40) < 1e-6 and abs(c - 5) < 1e-6 and n == n0 == 8

def test_fit_width_refuses_one_size_or_few_pairs():
    assert fit_width([(85, 2)] * 6) is None and fit_width([(45, 1), (85, 2), (125, 3)]) is None

def trapezoids(vp, n=14):
    """n tall quads whose left/right edges point at vp (a vertical vanishing point below them): the picture of a flat wall seen from above."""
    vx, vy = vp; polys = []
    for k in range(n):
        x0 = 40 + 30 * k; w = 20; pts = []
        for x, y in ((x0, 100), (x0 + w, 100), (x0 + w, 300), (x0, 300)):   # points of the wall plane, moved along the line to vp
            t = (y - 100) / (vy - 100) * 0.0; pts.append((x, y))
        # build edges by projecting: x(y) = vx + (x0 - vx) * (vy - y) / (vy - 100)
        f = lambda x, y: (vx + (x - vx) * (vy - y) / (vy - 100), y)
        polys.append(np.array([f(x0, 100), f(x0 + w, 100), f(x0 + w, 300), f(x0, 300)], float))
    return polys

def test_vertical_vp_recovered_and_rectified():
    from grid_math import vertical_vp, rectify_polys
    P = trapezoids((400.0, 900.0)); vp = vertical_vp(P); assert vp is not None and abs(vp[0] - 400) < 15 and abs(vp[1] - 900) < 60, vp
    R = rectify_polys(P, vp, 100.0); w = [p[:, 0].max() - p[:, 0].min() for p in R]; assert max(w) - min(w) < 1.0, w   # all the same width after the correction

def test_vertical_vp_none_for_parallel_edges():
    from grid_math import vertical_vp
    P = [np.array([[10 + 30 * k, 0], [30 + 30 * k, 0], [30 + 30 * k, 100], [10 + 30 * k, 100]], float) for k in range(14)]; assert vertical_vp(P) is None

def test_unrectify_is_the_inverse():
    from grid_math import rectify_polys, unrectify_points
    P = [np.array([[10.0, 50], [300, 80], [280, 400], [30, 380]])]; vp = (150.0, 1500.0); R = rectify_polys(P, vp, 200.0)[0]; assert np.allclose(unrectify_points(R, vp, 200.0), P[0], atol=1e-6)

def test_scale_vp_recovers_row_and_survives_outliers():
    from grid_math import scale_vp
    rng = np.random.default_rng(1); ys = np.linspace(100, 500, 30); r = 40 * (1500 - ys) / (1500 - 300) + rng.normal(0, 0.4, 30); r[[3, 11, 20, 25]] *= 2.0   # four pieces named with the wrong size
    vy = scale_vp(ys, r); assert vy is not None and abs(vy - 1500) < 150, vy
    assert scale_vp(ys[:5], r[:5]) is None

def test_row_bounds_and_rows_spanned():
    from grid_math import row_bounds, rows_spanned
    ys = [(0, 40), (0, 40), (40, 80), (41, 80), (80, 120), (80, 122), (0, 120), (200, 203)]   # three rows, one 3-row piece, one stray pair of edges
    b = row_bounds(ys, 40); assert len(b) == 5 and abs(b[1] - 40.5) < 1.5 and abs(b[2] - 80.5) < 1.5, b   # 0, 40, 80, 120 and the stray top/bottom pair at 200-203 (two members: kept)
    assert rows_spanned(0, 120, [0, 40, 80, 120], 40) == 3 and rows_spanned(0, 40, [0, 40, 80, 120], 40) == 1
    assert len(row_bounds([], 40)) == 0

def test_stitch_joins_a_tall_brick_across_strips():
    from grid_math import stitch
    it = [dict(strip=0, box=(100, 0, 180, 40), up=True, down=False), dict(strip=1, box=(101, 40, 181, 80), up=True, down=True), dict(strip=2, box=(99, 80, 179, 120), up=False, down=True),
          dict(strip=1, box=(300, 40, 340, 80), up=False, down=False), dict(strip=1, box=(200, 40, 260, 80), up=True, down=True)]   # the last one has other columns: must not join
    g = sorted(sorted(x) for x in stitch(it)); assert g == [[0, 1, 2], [3], [4]], g
