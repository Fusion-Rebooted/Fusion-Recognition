# Shared code for the tower notebooks (tower_separation, tower_recognition, tower_facade): photo -> tower mask -> one region per brick -> names.
# Replaces the cells that used to be copied between notebooks/pipeline.ipynb cells. Run notebooks from the repo root (they chdir there and put '.' on sys.path).
# Everything expensive is cached: the foreground on disk (output/cache/), separation + edges + seams in memory per kernel. Cached arrays must not be modified by callers.
import glob, gc, hashlib, os
import cv2, numpy as np, matplotlib.pyplot as plt

K3 = np.ones((3, 3), np.uint8)
MODEL = 'models/birefnet_lite.onnx'   # you download this (onnx-community/BiRefNet_lite-ONNX), then onnxruntime is used; otherwise GrabCut inside RECT
CACHE = 'output/cache'
RECT = {'default': (0.25, 0.04, 0.68, 0.64),   # fractions of width/height that may hold the tower; ENDS ABOVE THE BASE PLATE (its print would split into fake bricks)
        'image.png': [(0.32, 0.02, 0.68, 0.45), (0.23, 0.42, 0.78, 0.88)],   # level close-up: roof on top, wide body below
        'image copy 3.png': (0.25, 0.0, 0.66, 0.64)}   # chimney tip reaches the top edge
MIN_AREA = 300    # px at 1000 px wide: smaller pieces are fragments (stud, glare) and are merged into the neighbour they touch most
MIN_PIECE = 400   # smaller pieces are not named
HOLE = 1500       # px: holes in the tower mask smaller than this are filled (window bars)
MIN_SIM = 0.85    # below this a piece is 'unknown'. shortcut: display cutoff, not calibrated on real wall crops (lego_lookup's own cutoff 0.977 would make every tower piece unknown)
FLOOR, UNK = 6.0, 4.0   # colour model: Lab spread floor, and the Mahalanobis distance above which a colour is 'unknown'. shortcut: guesses, not calibrated


# ---- photos, hashing, caches ----
def photos():
    """Tower photos in real/ (loose*.png is a table photo of loose pieces, not a tower)."""
    return sorted(f for f in glob.glob('real/*.[jJpP][pPnN]*[gG]') if not os.path.basename(f).startswith('loose'))

def load_photo(f):
    """-> (file name, name without spaces/extension, RGB image 1000 px wide)."""
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); base = os.path.basename(f)
    return base, os.path.splitext(base)[0].replace(' ', '_'), cv2.resize(im, (1000, int(1000 * im.shape[0] / im.shape[1])))

def _hash(*parts):
    h = hashlib.md5()
    for p in parts: h.update(p.tobytes() if isinstance(p, np.ndarray) else str(p).encode())
    return h.hexdigest()

_MEMO = {}
def _memo(tag, im, fg, fn):
    k = (tag, _hash(im, fg if fg is not None else ''))
    if k not in _MEMO:
        if len(_MEMO) >= 64: _MEMO.pop(next(iter(_MEMO)))   # oldest first: every entry is a full-size array, so a loop over many photos must not keep them all
        _MEMO[k] = fn()
    return _MEMO[k]


# ---- foreground ----
_SESS, _TRIED = None, False
def _session():
    global _SESS, _TRIED
    if _TRIED: return _SESS
    _TRIED = True
    try:
        try: import torch   # imported first so that onnxruntime-gpu can reuse the CUDA and cuDNN libraries that torch already brought (no separate install)
        except ImportError: pass
        import onnxruntime as ort
        try: ort.preload_dlls(directory='')   # onnxruntime-gpu 1.21+: load the CUDA / cuDNN libraries from the nvidia packages in site-packages before the session asks for them
        except Exception: pass   # the CPU package has no such function
        if os.path.exists(MODEL):
            so = ort.SessionOptions(); so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False; so.intra_op_num_threads = min(8, os.cpu_count() or 4)   # the arena flags above are the memory fix; the threads were 4 (of 16 cores), now up to 8
            gpu = 'CUDAExecutionProvider' in ort.get_available_providers()   # only with onnxruntime-gpu installed (uninstall plain onnxruntime first); else the CPU as before
            _SESS = ort.InferenceSession(MODEL, so, providers=(['CUDAExecutionProvider'] if gpu else []) + ['CPUExecutionProvider']); print('foreground: BiRefNet on', _SESS.get_providers()[0])
        else: print(f'foreground: GrabCut rectangles ({MODEL} not found, cwd {os.getcwd()})')
    except ImportError: print('foreground: GrabCut rectangles (onnxruntime is not installed in this kernel)')
    if _SESS: print('foreground: BiRefNet-lite')
    return _SESS

def rect_mask(shape, rects):
    m = np.zeros(shape[:2], np.uint8); h, w = shape[:2]
    for x0, y0, x1, y1 in (rects if isinstance(rects[0], (tuple, list)) else [rects]): m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    return m

def tidy(fg):
    """Biggest blob only, small holes filled."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1: fg = (lbl == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cs, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c, hh in zip(cs, hier[0]):
        if hh[3] >= 0 and cv2.contourArea(c) < HOLE: cv2.drawContours(fg, [c], -1, 1, -1)
    return fg

def foreground_rect(im, rects):
    h, w = im.shape[:2]; gc_ = rect_mask(im.shape, rects); gc_ = np.where(gc_ > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    cv2.grabCut(im[..., ::-1].copy(), gc_, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    return tidy(((gc_ == cv2.GC_FGD) | (gc_ == cv2.GC_PR_FGD)).astype(np.uint8))

def foreground(im, base):
    """Tower mask (uint8 0/1) for photo `base`: BiRefNet-lite cut by RECT, else GrabCut in RECT. Cached on disk, so the model runs once per photo, ever."""
    rects = RECT.get(base, RECT['default']); sess = _session(); f = f'{CACHE}/fg_{_hash(im, rects, bool(sess), os.path.getmtime(MODEL) if sess else 0)}.npy'   # the model file's date is in the key: a replaced model must not load the old model's masks
    if os.path.exists(f): return np.load(f)
    if sess is None: fg = foreground_rect(im, rects)
    else:
        h, w = im.shape[:2]; x = (cv2.resize(im, (1024, 1024)).astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        logit = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[-1][0, 0]
        fg = tidy((cv2.resize(1 / (1 + np.exp(-logit)), (w, h)) > 0.5).astype(np.uint8) * rect_mask(im.shape, rects)); del x, logit
    os.makedirs(CACHE, exist_ok=True); np.save(f, fg); gc.collect(); return fg


# ---- separation: edges -> seeds -> watershed (-> optional colour cut / region merge) ----
def edge_map(im, canny=(30, 90), ab=(10, 30), dark=14):
    """Seams from 3 cues: Canny on L, Canny on Lab a and b (same lightness, different colour), black-hat on L (thin dark seam shadow). Bilateral first."""
    def run():
        lab = cv2.cvtColor(cv2.bilateralFilter(im, 7, 25, 7), cv2.COLOR_RGB2LAB)
        e = cv2.Canny(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.2), *canny)
        for c in (1, 2): e |= cv2.Canny(cv2.GaussianBlur(lab[..., c], (0, 0), 1.2), *ab)
        return e | ((cv2.morphologyEx(lab[..., 0], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > dark).astype(np.uint8) * 255)
    return _memo('edge', im, None, run)

def seam_lines(im, fg, tol=6, min_len=20, votes=20):
    """Straight axis-aligned Hough segments inside the tower -> (vertical mask, horizontal mask), uint8 0/255."""
    def run():
        e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 1.0), 15, 45)
        ls = cv2.HoughLinesP(e, 1, np.pi / 360, votes, minLineLength=min_len, maxLineGap=6)
        v, hz = np.zeros(fg.shape, np.uint8), np.zeros(fg.shape, np.uint8)
        for x1, y1, x2, y2 in ([] if ls is None else ls.reshape(-1, 4)):
            a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            if min(a, 180 - a) < tol: cv2.line(hz, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
            elif abs(a - 90) < tol: cv2.line(v, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
        inside = cv2.erode(fg, K3, iterations=3) * 255; return v & inside, hz & inside
    return _memo('seam', im, fg, run)

def color_cut(im, fg, K=8):
    """k-means on the tower's Lab colours; the borders between colour clusters are seams (dark green | black | grey have weak edges but different colours)."""
    lab = cv2.cvtColor(cv2.bilateralFilter(im, 9, 40, 9), cv2.COLOR_RGB2LAB).astype(np.float32); w = np.array([0.6, 1, 1], np.float32); pts = lab[fg > 0]
    if len(pts) < K * 50: return np.zeros(fg.shape, np.uint8)
    sub = (pts[np.random.default_rng(0).choice(len(pts), min(20000, len(pts)), replace=False)] * w).astype(np.float32)
    _, _, centers = cv2.kmeans(sub, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    lbl = ((lab.reshape(-1, 1, 3) * w - centers[None]) ** 2).sum(2).argmin(1).reshape(fg.shape).astype(np.uint8)
    return (cv2.morphologyEx(cv2.medianBlur(lbl, 5), cv2.MORPH_GRADIENT, K3) > 0).astype(np.uint8) * 255

def _union(n):
    parent = np.arange(n)
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    return parent, find

def _renumber(out, lab):
    u, inv = np.unique(out, return_inverse=True); return (inv.reshape(lab.shape) + (0 if u[0] == 0 else 1)).astype(np.int32)

def _mean_lab(lab, im):
    lm = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); n = int(lab.max()) + 1; cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float32)
    return n, np.stack([np.bincount(lab.ravel(), weights=lm[..., c].ravel(), minlength=n) / np.maximum(cnt, 1) for c in range(3)], 1)

def merge_regions(lab, im, edges, dE=12, thr=0.3):
    """Merge neighbouring regions whose mean Lab colours are within dE and whose shared border has under `thr` edge pixels (over-splitting by shading, glare, print)."""
    n, mean = _mean_lab(lab, im); e = edges > 0; keys, eds = [], []
    for A, B, E in ((lab[:, :-1], lab[:, 1:], e[:, :-1] | e[:, 1:]), (lab[:-1], lab[1:], e[:-1] | e[1:])):
        m = (A != B) & (A > 0) & (B > 0); keys.append(np.minimum(A[m], B[m]).astype(np.int64) * n + np.maximum(A[m], B[m])); eds.append(E[m])
    if sum(len(k) for k in keys) == 0: return lab
    uk, inv = np.unique(np.concatenate(keys), return_inverse=True); tot = np.bincount(inv); es = np.bincount(inv, weights=np.concatenate(eds)); parent, find = _union(n)
    for k, t, s in zip(uk, tot, es):
        a, b = divmod(int(k), n)
        if s / t < thr and np.linalg.norm(mean[a] - mean[b]) < dE: parent[find(a)] = find(b)
    return _renumber(np.array([find(i) for i in range(n)])[lab], lab)

def separate(im, fg, seam=True, color=False, merge=False, erode=2, min_seed=40):
    """Split the tower mask into bricks: mask minus edges = one seed per face, watershed grows seeds back. -> int labels (0 = background). Cached; do not modify.
    seam = straight Hough seams, color = k-means colour borders, merge = merge similar-colour neighbours with a weak edge between them."""
    def run():
        e = edge_map(im)
        if seam: v, hz = seam_lines(im, fg); e = e | v | hz
        if color: e = e | color_cut(im, fg)
        edges = cv2.dilate(e, K3); core = cv2.erode(((fg > 0) & (edges == 0)).astype(np.uint8), K3, iterations=erode)
        n, seeds = cv2.connectedComponents(core); area = np.bincount(seeds.ravel(), minlength=n)
        markers = np.zeros(fg.shape, np.int32); markers[cv2.erode((fg == 0).astype(np.uint8), K3, iterations=2) > 0] = 1; k = 2
        for i in range(1, n):
            if area[i] >= min_seed: markers[seeds == i] = k; k += 1
        cv2.watershed(im[..., ::-1].copy(), markers); out = np.where((markers >= 2) & (fg > 0), markers - 1, 0).astype(np.int32)
        return merge_regions(out, im, edges) if merge else out
    return _memo(('sep', seam, color, merge, erode, min_seed), im, fg, run)

def cleanup(lab, min_area=MIN_AREA):
    """Merge fragments smaller than min_area into the neighbour they share the longest border with, renumber 1..K. Returns a new array."""
    lab = lab.copy()
    for i, _ in sorted(enumerate(np.bincount(lab.ravel())), key=lambda t: t[1]):   # smallest first (by the starting areas)
        a = int((lab == i).sum())   # recounted: an earlier merge may have made this piece bigger
        if i == 0 or a == 0 or a >= min_area: continue
        m = lab == i; nb = lab[(cv2.dilate(m.astype(np.uint8), K3, iterations=2) > 0) & ~m]; nb = nb[(nb > 0) & (nb != i)]
        lab[m] = np.bincount(nb).argmax() if len(nb) else 0
    return _renumber(lab, lab)


# ---- drawing ----
def colorize(lab, seed=0):
    lut = np.random.default_rng(seed).integers(40, 255, (int(lab.max()) + 1, 3)); lut[0] = 0; return lut[lab].astype(np.uint8)

def outline(im, lab):
    over = im.copy(); over[cv2.morphologyEx(lab.astype(np.float32), cv2.MORPH_GRADIENT, K3) > 0] = (255, 0, 0); return over

def tint(im, masks, seed=0):
    over = im.copy(); rng = np.random.default_rng(seed)
    for m in masks: over[m] = (0.55 * over[m] + 0.45 * rng.integers(40, 255, 3)).astype(np.uint8)
    return over

def zoom(fg):
    ys, xs = np.where(fg); return max(ys.min() - 10, 0), ys.max() + 10, max(xs.min() - 10, 0), xs.max() + 10

def piece_masks(lab):
    """[(id, mask)] for pieces of at least MIN_PIECE px."""
    return [(i, lab == i) for i in range(1, int(lab.max()) + 1) if (lab == i).sum() >= MIN_PIECE]

def centers(masks):
    return [tuple(np.where(m)[::-1][k].mean() for k in (0, 1)) for m in masks]   # (x, y) of each mask

def figure(path, title, over, fg, ctrs, lines, colors=None, head=''):
    """Zoomed photo with numbered circles + a text list on the right (one line per piece, optional colour per line). Saved to `path`, then closed."""
    y0, y1, x0, x1 = zoom(fg); fig, (ax, tx) = plt.subplots(1, 2, figsize=(22, 14), gridspec_kw={'width_ratios': [3, 1.3]}); ax.imshow(over[y0:y1, x0:x1]); ax.axis('off'); tx.axis('off')
    for n, (cx, cy) in enumerate(ctrs, 1): ax.text(cx - x0, cy - y0, str(n), color='white', fontsize=16, fontweight='bold', ha='center', va='center', bbox=dict(boxstyle='circle,pad=0.25', fc='black', ec='white'))
    for n, t in enumerate(lines, 1): tx.text(0, 1 - n * 0.9 / max(len(lines), 1), f'{n:>2}  {t}', fontsize=13, family='monospace', va='top', color=(colors or ['black'] * len(lines))[n - 1], transform=tx.transAxes)
    ax.set_title(title); tx.set_title(head); plt.tight_layout(); fig.savefig(path, dpi=80, bbox_inches='tight'); plt.close(fig); return path

def show(path, width=1100):
    """Show a saved figure in the notebook as a small JPEG (the full PNG stays in output/), so the .ipynb stays small."""
    from IPython.display import Image, display
    im = cv2.imread(path); s = width / im.shape[1]; display(Image(data=cv2.imencode('.jpg', cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), format='jpeg'))


# ---- naming: shape from the gallery lookup, colour from a Gaussian per colour ----
_M = {}
WALL = 'data/gallery_wall.npz'   # shape-only gallery: real singles with the table greyed + digital-tower wall faces (built in notebooks/balanced_data.ipynb)
def models():
    """(embedder, shape gallery), loaded once. The shape gallery is data/gallery_wall.npz when it exists, else the old table-photo gallery."""
    if not _M:
        import lego_lookup as L; _M['emb'] = L.load_embedder(); _M['gal'] = L.load_gallery(WALL if os.path.exists(WALL) else L.GALLERY)
    return _M['emb'], _M['gal']

def colour_gallery():
    """Colours always come from the table-photo gallery (the wall gallery carries no colour labels)."""
    if 'cgal' not in _M:
        import lego_lookup as L; _M['cgal'] = L.load_gallery()
    return _M['cgal']

def part_dims():
    """{part: (width in studs along the wall, height in brick rows)} read from the part name ('Brick 1 x 4' -> 4, 1; 'Window 1 x 4 x 3' -> 4, 3). A towers wall is one stud thick,
    so the width is the longer side. shortcut: a part with no 'N x M' in its name is left out; tiles and plates count as one row; arch heights are read from the name only."""
    import csv, re; out = {}
    for r in csv.DictReader(open('data/element_map.csv', encoding='utf-8')):
        m = re.search(r'(\d+) x (\d+)(?: x (\d+))?', r['part_name'])
        if m: out[r['part_num']] = (max(int(m[1]), int(m[2])), int(m[3]) if m[3] else 1)
    return out

def piece_sizes(masks, g):
    """(width in studs, height in rows) of every mask, from the facade grid `g` = measure_pitch(...)."""
    out = []
    for m in masks: ys, xs = np.where(m); out.append(((xs.max() - xs.min() + 1) / g['pitch'], (ys.max() - ys.min() + 1) / g['rowh']))
    return out

def colour_names():
    import csv   # bricklink names ("Light Bluish Gray", "Tan"): the ones in data/element_map.csv and labeling/tower_classes.txt, not the old lego_name ("Medium Stone Grey")
    return {r['lego_id']: r['bricklink_name'] for r in csv.DictReader(open('data/lego_colors.csv', encoding='utf-8'))}

def cutout(im, m):
    """224x224 crop of one piece: its mask kept, everything else grey (127)."""
    import lego_lookup as L
    ys, xs = np.where(m); bx = (xs.min(), ys.min(), xs.max(), ys.max()); mm = L.crop_box(m.astype(np.uint8) * 255, *bx) > 127
    return np.where(mm[..., None], L.crop_box(im, *bx), 127).astype(np.uint8)

def recognize_masks(im, masks, min_sim=MIN_SIM, sizes=None, bonus=0.02, balance=False):
    """Open-set naming of every mask -> [(part or 'unknown', similarity, nearest colour id, colour dist)]. No inventory cap: new pieces stay addable.
    Shape = best similarity per part in the shape gallery. `sizes` (from piece_sizes) adds `bonus` for each of width and height that matches the part's size
    (a nudge between near-identical shapes, never a filter). Colour = core mode + Gaussian per colour, with the white balance."""
    import lego_lookup as L
    emb, gal = models(); parts = np.array(sorted({p for p in gal['shape'] if p}))
    S = L.embed(emb, [cutout(im, m) for m in masks]) @ gal['vec'].T; best = np.stack([S[:, gal['shape'] == p].max(1) for p in parts], 1); score = best.copy()
    if sizes is not None:
        dims = part_dims(); sw, sh = np.array([round(w) for w, _ in sizes]), np.array([round(h) for _, h in sizes])
        for j, p in enumerate(parts):
            if p in dims: score[:, j] += bonus * ((sw == dims[p][0]) + (sh == dims[p][1]))
    top = score.argmax(1); cal = colour_model(); cores = [core_colour(im, m) for m in masks]; out = []
    shift = white_shift(cores, cal)[0] if balance else np.zeros(3)   # off by default: on image copy 3 it shifted b by +6 from 4 'white' pieces and turned Light Bluish Gray into Pearl Gold (colour 3/9 -> 1/9)
    for i, c in enumerate(cores):
        _, d, near = gauss_colour(c + shift, cal); s = float(best[i, top[i]]); out.append((str(parts[top[i]]) if s >= min_sim else 'unknown', s, near, d))
    return out

def name_lines(res, cname):
    """Text + colour per recognition result (grey unknown, green >= 0.93, orange 0.85-0.93, red < 0.85)."""
    lines = [f'unknown  |  best sim {s:.2f}' if sh == 'unknown' else f'{sh}  |  {cname.get(c, c)}  |  {s:.2f}' for sh, s, c, _ in res]
    return lines, ['gray' if sh == 'unknown' else 'green' if s >= .93 else 'darkorange' if s >= .85 else 'red' for sh, s, _, _ in res]

def repeats(res):
    """Same part + colour named more than once: usually one brick split in pieces, or no wall-face views in the gallery."""
    from collections import Counter
    return {k: v for k, v in Counter((str(r[0]), str(r[2])) for r in res if r[0] != 'unknown').items() if v > 1}

def colour_model(gal=None):
    """One Gaussian per gallery colour: {colour id: (mean Lab, inverse covariance + FLOOR^2)}."""
    gal = gal if gal is not None else colour_gallery(); sel = gal['color'] != ''; cal = {}
    for c in np.unique(gal['color'][sel]):
        x = gal['lab'][gal['color'] == c]; cal[c] = (x.mean(0), np.linalg.inv(np.cov(x.T) + FLOOR ** 2 * np.eye(3)) if len(x) > 3 else np.eye(3) / FLOOR ** 2)
    assert all(gauss_colour(mu, cal)[0] == c for c, (mu, _) in cal.items()), 'colour model: a colour does not match its own mean'
    return cal

def core_colour(im, mask, bin_=6):
    """Mode of the Lab pixels in the eroded mask (most common colour bin, then its median): shadow, glare and a neighbour's edge are minorities."""
    m = cv2.erode(mask.astype(np.uint8), K3, iterations=3) > 0
    if m.sum() < 60: m = mask > 0
    lm = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[m].astype(np.float32); k = (lm // bin_).astype(np.int32); key = k[:, 0] * 10000 + k[:, 1] * 100 + k[:, 2]
    u, inv = np.unique(key, return_inverse=True); return np.median(lm[inv == np.bincount(inv).argmax()], 0)

def gauss_colour(lab3, cal, unk=UNK):
    """-> (colour id or 'unknown', Mahalanobis distance, nearest colour id)."""
    d = {c: float(np.sqrt((lab3 - mu) @ P @ (lab3 - mu))) for c, (mu, P) in cal.items()}; c = min(d, key=d.get)
    return (c if d[c] <= unk else 'unknown'), d[c], c

def white_shift(cores, cal, white='1', tol=10, cap=6):
    """Lamp colour cast: pieces that are clearly White (light, a/b within `tol` of the gallery's White) show it. -> (a,b shift to add to every piece, how many white pieces it used).
    Strict on purpose: a loose test lets bright Tan count as White and pulls other Tan pieces to White. Needs 2+ white pieces, else no shift."""
    shift = np.zeros(3)
    if white not in cal: return shift, 0
    W = cal[white][0]; wp = [c for c in cores if c[0] > 65 and gauss_colour(c, cal)[2] == white and np.linalg.norm(c[1:] - W[1:]) < tol]
    if len(wp) >= 2: shift[1:] = np.clip(W[1:] - np.median(wp, 0)[1:], -cap, cap)
    return shift, len(wp)


# ---- facade grid: a tower is a flat wall, widths are whole studs ----
def facade_profiles(im, fg):
    """(vertical-edge strength per column, horizontal-edge strength per row) inside the tower."""
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.bilateralFilter(im, 7, 25, 7), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2)
    gx, gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)); m = cv2.erode(fg, K3, iterations=3) > 0
    return np.where(m & (gx > 2 * gy), gx, 0).sum(0), np.where(m & (gy > 2 * gx), gy, 0).sum(1)

def period(p, lo, hi):
    """Smallest lag in [lo, hi] whose autocorrelation is within 15% of the best (overlap-normalised; the smallest, so 2x / 3x multiples lose)."""
    p = p - p.mean(); n = len(p); ac = np.correlate(p, p, 'full')[n - 1:] / (n - np.arange(n)); lags = np.arange(int(lo), min(int(hi), n - 1) + 1)
    return float(lags[np.argmax(ac[lags] >= 0.85 * ac[lags].max())]) if len(lags) else None

def measure_pitch(im, fg, base=None, override=None):
    """Stud pitch (px per stud) and brick-row height from the wall itself (the base plate lies flat, the wall stands up, so the plate cannot give it).
    The search floor is tower width / 16 (a tower is at most 16 studs wide). `override` = {photo name: pitch}. -> dict or None."""
    vx, hy = facade_profiles(im, fg); xs, ys = np.where(fg.any(0))[0], np.where(fg.any(1))[0]; x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pitch = (override or {}).get(base) or period(vx[x0:x1], max(15, (x1 - x0) / 16), min(70, (x1 - x0) / 4))
    if not pitch: return None
    rowh = period(hy[y0:y1], 0.6 * pitch, 1.5 * pitch) or pitch
    ph = max(range(int(pitch)), key=lambda q: vx[np.clip((x0 + q + np.arange(0, x1 - x0, pitch)).astype(int), 0, len(vx) - 1)].mean())   # phase of the best comb
    return dict(pitch=pitch, rowh=rowh, gx0=x0 + ph, vx=vx, box=(x0, x1, y0, y1))

def _borders(lab, n):
    """For vertical and for horizontal neighbours: {pair key: (border pixels, mean x)}, one pass with np.unique (no per-pair rescans)."""
    out = []
    for A, B in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])):
        m = (A != B) & (A > 0) & (B > 0); yy, xx = np.where(m); a, b = A[m].astype(np.int64), B[m].astype(np.int64)
        uk, inv = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True); cnt = np.bincount(inv)
        out.append(dict(zip(uk.tolist(), zip(cnt.tolist(), (np.bincount(inv, weights=xx) / np.maximum(cnt, 1) + .5).tolist()))))
    return out

def grid_merge(lab, im, gx0, pitch, tol=0.2, dE=25, min_border=15):
    """Merge neighbours that share a mostly-vertical border more than `tol` studs off the stud grid, when their mean colours are within dE (a brick cut in two by glare or print)."""
    n, mean = _mean_lab(lab, im); V, H = _borders(lab, n); parent, find = _union(n)
    for k, (vc, mx) in V.items():
        a, b = divmod(k, n); d = abs(((mx - gx0) / pitch + .5) % 1 - .5)   # distance to the nearest stud line, in studs
        if vc >= min_border and vc > 2 * H.get(k, (0, 0))[0] and d > tol and np.linalg.norm(mean[a] - mean[b]) < dE: parent[find(a)] = find(b)
    return _renumber(np.array([find(i) for i in range(n)])[lab], lab)
