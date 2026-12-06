# Pure grid maths of the tower solver (no models, no photos): used by notebooks/tower_to_ldr.ipynb and tested by tests/test_grid_math.py.
import cv2, numpy as np

def phase_cost(vals, step):
    """(cost, offset): the offset in [0, step) that puts the values closest to whole steps, and the summed distance left, in steps (a grid line through the outline edges)."""
    ph = np.linspace(0, step, 60, endpoint=False); c = np.abs(((np.asarray(vals, float)[:, None] - ph[None]) / step + .5) % 1 - .5).sum(0); k = int(c.argmin()); return float(c[k]), float(ph[k])

def fit_phase(vals, step): return phase_cost(vals, step)[1]

def fit_width(pairs):
    """pairs = [(outline width px, studs)] of the named pieces -> (pitch, margin, inliers, pairs given) from width = pitch * studs + margin, trimming outliers twice; None when there are too few or all the same size.
    The margin is how much wider an outline is than its studs (about 12% of a pitch on the grey towers); a plain median of width / studs would absorb it into the pitch."""
    P = np.array(pairs, float); n0 = len(P)
    if n0 < 4 or len(set(P[:, 1])) < 2: return None
    for _ in range(2):
        s, c = np.polyfit(P[:, 1], P[:, 0], 1); keep = np.abs(P[:, 0] - (s * P[:, 1] + c)) < 0.3 * abs(s)
        if keep.sum() >= 4 and len(set(P[keep, 1])) >= 2: P = P[keep]
    s, c = np.polyfit(P[:, 1], P[:, 0], 1); return (float(s), float(c), len(P), n0) if s > 0 else None

def row_pitch(gray, tower, rolls=np.linspace(-5, 5, 21), rows=(28, 96)):
    """pitch from the HORIZONTAL SEAMS alone, no namer: the seams between rows repeat every row height (= 1.2 pitch), so the vertical edge strength summed along each pixel row of the tower is a spike train.
    For every roll angle the picture is rotated, the profile is made, and its autocorrelation is searched for the row height in `rows` px (the smallest lag within 85% of the best, so two rows are not picked for one).
    -> (pitch, roll in degrees, score) of the roll with the sharpest repeat; score = mean autocorrelation at 1, 2 and 3 times that lag (higher = clearer). gray: a picture, 2D or H x W x channels; tower: 0/1 mask of the tower (its own outline edges are cut off)."""
    h, w = gray.shape[:2]; best = None; ker = np.ones((9, 9), np.uint8); prof = []
    for a in rolls:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0); g = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE); m = cv2.erode(cv2.warpAffine(tower.astype(np.uint8), M, (w, h)), ker)
        g = g.astype(np.float32); g = g[..., None] if g.ndim == 2 else g   # one channel or several (Lab): the edge strength is the sum over channels
        e = sum(np.abs(cv2.Sobel(np.ascontiguousarray(g[..., c]), cv2.CV_32F, 0, 1, ksize=3)) for c in range(g.shape[2])) * m; n = m.sum(1)
        p = np.where(n > 0.3 * n.max(), e.sum(1) / np.maximum(n, 1), 0.0); ys = np.where(n > 0.3 * n.max())[0]
        if len(ys) < 3 * rows[0]: continue
        p = p[ys[0]:ys[-1] + 1]; p = p - cv2.blur(p.reshape(-1, 1), (1, 151)).ravel(); p = np.interp(np.arange(0, len(p) - 1, 0.25), np.arange(len(p)), p)   # detrended, 4x finer
        prof.append((float(np.var(p)), float(a), p))
    if not prof: return None
    _, a, p = max(prof, key=lambda t: t[0])   # the roll at which the seams line up best is the one with the spikiest profile (largest variance), chosen BEFORE the period, so a long period cannot pull the roll
    v = max(np.mean(p * p), 1e-9); lags = np.arange(int(rows[0] * 4), int(rows[1] * 4) + 1)
    ac = lambda k: np.dot(p[:-k], p[k:]) / (len(p) - k) / v if 0 < k < len(p) - 4 * rows[0] else np.nan
    comb = np.array([np.nanmean([ac(int(round(m * k))) for m in (1, 2, 3)]) for k in lags])   # a real row height repeats at 1, 2 and 3 times its length: the mean over the three
    ok = np.where(comb >= 0.85 * np.nanmax(comb))[0]; k = int(ok[0])   # the smallest lag that is nearly as good as the best (T and 2T tie on a spike train: take T)
    return float(lags[k] / 4 / 1.2), a, float(comb[k])

def area_pitch(info, refs, mar=0.0):
    """pitch from AREAS, no namer needed -> (pitch, cost) or (None, None). A one-row brick that is w studs wide covers w cells (a cell = pitch x 1.2 pitch pixels), so every outline's area / cell area is near a whole number;
    the pitch is the one where the areas are closest to whole numbers. The cost is the mean distance to a whole number of the best 75% of outlines (0 = all on the lattice; the higher, the less it can be trusted).
    On the 5 real towers its answer was off by -25% to +19% and the cost did not tell right from wrong, so the solver only reports it (see USE_AREA_START in the notebook).
    Reasoning behind the choices: (1) SCALE AMBIGUITY: if all areas are whole cells at pitch q they are also whole at q/sqrt2 (doubled) and at q*sqrt2 (halved, when all are even), so area alone cannot fix the scale: each reference pitch
    (width fit, plain ratio, edges) is searched only within +-15%, and among fits within 0.003 of the best cost the one nearest the median reference wins. (2) ONE OUTLINE SET: the outlines used (those of at least 0.75 cell at the MEDIAN reference)
    are chosen once, so costs at different pitches and different references are comparable. (3) MARGIN: a real outline is `mar` pixels too big all round, so each area is corrected by -perimeter*mar/2 + mar^2 first.
    (4) STUDS: an exposed stud adds up to 10% to a brick's area (measured from the LDraw silhouettes), so the distance is to a whole number OR to 1.1 x a whole number.
    (5) ROBUST: slopes, arches and merged outlines are off the lattice, so only the best 75% count. (6) CHANCE: it needs 8 outlines, since fewer pass by luck too easily (the number of tries that pass was not measured).
    For a rectangle area = width x height, so this is no new measurement beyond the widths, only a roll-proof one. info = list of [mask, ...] (only the mask is used)."""
    if not refs: return None, None
    A = []
    for m, *_ in info:
        per = sum(cv2.arcLength(c, True) for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]); A.append(max(int(m.sum()) - per * mar / 2 + mar ** 2, 0.0))
    A = np.array(A); mid = float(np.median(refs)); S = A[A / (1.2 * mid * mid) >= 0.75]
    if len(S) < 8: return None, None
    cand = []
    for ref in refs:
        for q in np.linspace(0.85 * ref, 1.15 * ref, 61):
            a = S / (1.2 * q * q); d = np.sort(np.minimum(np.abs(a - np.round(a)), np.abs(a - 1.1 * np.round(a / 1.1))))[:int(np.ceil(0.75 * len(S)))]; cand.append((float(q), float(d.mean())))
    c0 = min(c for _, c in cand); return min((t for t in cand if t[1] <= c0 + 0.003), key=lambda t: abs(t[0] - mid))

def vertical_vp(polys, rng=None, min_len=25):
    """vertical vanishing point (x, y) in px, or None when the near-vertical outline edges are parallel (within RANSAC noise) or too few.
    Standard single-view method (vanishing point from grouped line segments, then a homography that sends it to infinity: see the facade-rectification papers, e.g. arxiv 1912.01892): the edges of the outlines that are within 15 degrees of vertical are lines;
    RANSAC picks the intersection that most lines pass within 1.5 degrees of, then it is refined by least squares on those lines. polys: list of (n, 2) outline points."""
    rng = rng or np.random.default_rng(0); L = []
    for p in polys:
        for a, b in zip(p, np.roll(p, -1, 0)):
            d = b - a; n = float(np.hypot(*d))
            if n > min_len and abs(d[0]) < 0.27 * n: L.append(((a + b) / 2, d / n * np.sign(d[1] or 1)))
    if len(L) < 10: return None
    M = np.array([m for m, _ in L]); D = np.array([d for _, d in L]); lines = np.c_[D[:, 1], -D[:, 0], -(D[:, 1] * M[:, 0] - D[:, 0] * M[:, 1])]
    def inl(v):
        dv = v[:2] / v[2] - M if abs(v[2]) > 1e-9 else np.tile([0, 1.0], (len(M), 1)); dv = dv / np.linalg.norm(dv, axis=1, keepdims=True)
        return np.abs(dv[:, 0] * D[:, 1] - dv[:, 1] * D[:, 0]) < np.sin(np.radians(1.5))
    best = None
    for _ in range(2000):
        i, j = rng.choice(len(L), 2, replace=False); v = np.cross(lines[i], lines[j])
        if np.linalg.norm(v) < 1e-9: continue
        k = int(inl(v).sum())
        if best is None or k > best[0]: best = (k, v)
    s = inl(best[1])
    if s.sum() < 8: return None
    v = np.linalg.svd(lines[s])[2][-1]
    return None if abs(v[2]) < 1e-9 * np.linalg.norm(v[:2]) else (float(v[0] / v[2]), float(v[1] / v[2]))

def rectify_polys(polys, vp, y_ref):
    """homography that sends the vertical vanishing point vp to infinity (vertical lines become parallel), scale 1 on the row y_ref: with u = x - vx, v = y - y_ref, V = vy - y_ref, (u, v) -> (u, v) / (1 - v / V).
    Rows below y_ref (further from the camera when the vp is below) are stretched, so one pitch and one row height fit the whole tower. Returns new polygons; the points must stay above the vp (v < V)."""
    vx, vy = vp; V = vy - y_ref; out = []
    for p in polys:
        u, v = p[:, 0] - vx, p[:, 1] - y_ref; w = 1 - v / V; out.append(np.c_[vx + u / w, y_ref + v / w])
    return out

def unrectify_points(pts, vp, y_ref):
    """inverse of rectify_polys for an (n, 2) array of points: (u', v') -> (u', v') / (1 + v' / V), so a grid drawn in the rectified frame can be put back on the photo."""
    vx, vy = vp; V = vy - y_ref; u, v = pts[:, 0] - vx, pts[:, 1] - y_ref; w = 1 / (1 + v / V); return np.c_[vx + u * w, y_ref + v * w]

def scale_vp(ys, ratios, keep=0.8, rounds=3):
    """vertical vanishing point row (y, px) from how the pixels-per-stud change down the picture, or None. A flat wall seen from above has scale proportional to (vy - y): the width / studs of each named outline is a LINEAR function of its row,
    ratio = a + b y, so vy = -a / b. Fit by trimmed least squares (the worst 20% dropped, `rounds` times: the namer gives some pieces the wrong size). The same linear-scale-versus-row model, fitted by least squares, is used to find how object size changes across a
    picture in 'People as Scene Probes' (arXiv 2007.09209). ys: row of each outline's centre; ratios: its width in px / its stud count. Needs 6 or more."""
    x, y = np.asarray(ys, float), np.asarray(ratios, float)
    if len(x) < 6: return None
    for _ in range(rounds):
        b, a = np.polyfit(x, y, 1); r = np.abs(y - (a + b * x)); k = r <= np.percentile(r, 100 * keep)
        if k.sum() >= 5: x, y = x[k], y[k]
    b, a = np.polyfit(x, y, 1); return None if abs(b) < 1e-12 else float(-a / b)

def row_bounds(ys, rowh, gap=0.15, support=2):
    """row boundaries (y, px, ascending) from the tops and bottoms of outlines: sort every top and bottom, start a new cluster when the next value is more than gap x rowh further, and keep the clusters with at least `support` members (one edge alone could be a stray).
    On the 5 real towers the clusters from the cutter's outlines hit the hand-label boundaries within 0.2 row in 8 of 8, 9 of 9, 10 of 12, 8 of 8 and 13 of 17 cases. ys: list of (top, bottom) per outline."""
    v = np.sort(np.array([b for t in ys for b in t], float))
    if len(v) == 0: return np.array([])
    cl = [[v[0]]]
    for x in v[1:]: cl[-1].append(x) if x - cl[-1][-1] < gap * rowh else cl.append([x])
    return np.array([np.mean(c) for c in cl if len(c) >= support])

def rows_spanned(top, bottom, bounds, rowh, inset=0.25):
    """how many rows an outline covers: the boundaries strictly inside it (at least inset x rowh from its top and bottom, so its own edges do not count) plus one."""
    b = np.asarray(bounds, float); return int(((b > top + inset * rowh) & (b < bottom - inset * rowh)).sum()) + 1

def stitch(items, min_iou=0.8):
    """join the pieces of one tall brick that the row strips saw separately. items: dicts with strip (int, bottom strip = 0, counting up), box (x0, y0, x1, y1), up / down (True when the outline touches the strip's top / bottom edge, i.e. it continues).
    Item a joins item b when a.up, b.down, b is in the next strip up, and their x-ranges overlap with IoU >= min_iou (the same brick has the same columns in every strip). -> list of groups of item indices (a lone item is a group of one)."""
    par = list(range(len(items)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    def xiou(a, b): o = min(a[2], b[2]) - max(a[0], b[0]); return max(o, 0) / max(max(a[2], b[2]) - min(a[0], b[0]), 1e-9)
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if a['up'] and b['down'] and b['strip'] == a['strip'] + 1 and xiou(a['box'], b['box']) >= min_iou: par[find(j)] = find(i)
    g = {}
    for i in range(len(items)): g.setdefault(find(i), []).append(i)
    return list(g.values())
