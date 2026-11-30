# Photo of a flat tower -> named pieces -> LDraw bricks on a stud grid -> .ldr file + turntable GIF. Used by notebooks/tower_3d.ipynb.
# Pieces: the one-class digital cutter finds them, the digital namer names them where their masks overlap, the shape gallery names the rest
# (see notebooks/digital_namer.ipynb section 5). Placement: x from the facade grid (tower_pipeline.measure_pitch), height from the bottom edge.
import os, csv, functools
import cv2, numpy as np
from ultralytics import YOLO
import ldraw_render as R
import colour_fix as CF
from tower_pipeline import *

NAMER, CUTTER, MAX_FRAC = 'runs/segment/runs/digital_namer_v2/weights/best.pt', 'runs/segment/runs/digital_cutter/weights/best.pt', 0.2
LD = {r['bricklink_name']: int(r['ldraw_code']) for r in csv.DictReader(open('data/lego_colors.csv', encoding='utf-8'))}   # colour name -> LDraw colour code

ALLOWED = {}   # part -> the colours it comes in, in this set (data/element_map.csv)
for _r in csv.DictReader(open('data/element_map.csv', encoding='utf-8')): ALLOWED.setdefault(_r['part_num'], set()).add(_r['color'])

@functools.lru_cache(None)
def _model(path): return YOLO(path)

def _grow(fg, masks):
    """The tower mask (BiRefNet) can drop the lower part of a tower (it stopped at the window on image copy 4). Add every piece mask that touches the tower mask, again and again."""
    g = fg > 0; left = list(range(len(masks)))
    for _ in range(8):
        near = cv2.dilate(g.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0; new = [i for i in left if (masks[i] & near).any()]
        if not new: break
        for i in new: g = g | masks[i]
        left = [i for i in left if i not in new]
    return g

def _pieces(path, im, fg, grow=False):
    """-> (masks, class names, confidences, the tower mask used). grow=True: the tower mask is first grown by the pieces that touch it."""
    m = _model(path); r = m.predict(im[..., ::-1], imgsz=1024, conf=0.25, iou=0.5, agnostic_nms=True, retina_masks=True, verbose=False)[0]
    if r.masks is None: return [], [], [], fg > 0
    raw = r.masks.data.cpu().numpy() > 0.5; g = _grow(fg, raw) if grow else fg > 0
    ms = raw & g[None]; keep = [i for i, k in enumerate(ms) if MIN_PIECE <= k.sum() <= MAX_FRAC * g.sum()]   # over MAX_FRAC of the tower = a ghost
    return [ms[i] for i in keep], [m.names[int(r.boxes.cls[i])] for i in keep], [float(r.boxes.conf[i]) for i in keep], g

def _miou(a, b): return (a & b).sum() / max((a | b).sum(), 1)

def pitch_from_pieces(ms, parts):
    """Stud pitch and grid origin from the NAMED pieces: a part's width in studs is known, so its mask width / that width is one pitch measurement. Needs no repeating pattern,
    so it cannot lock on 2x the stud like `measure_pitch` does. -> (pitch, gx0, number of pieces agreeing) or None (fewer than 2 pieces with a known width)."""
    xs = []   # (left edge, width px, width studs)
    for m, p in zip(ms, parts):
        try: ws = {w for _, w in _options(p)[0]}
        except FileNotFoundError: continue
        if len(ws) == 1: c = np.where(m.any(0))[0]; xs.append((c.min(), c.max() - c.min() + 1, ws.pop()))
    if len(xs) < 2: return None
    a = np.array(xs, float); p = float(np.median(a[:, 1] / a[:, 2]))
    for _ in range(3):   # keep the pieces that agree within 20%, then pitch = total width / total studs
        ok = np.abs(a[:, 1] / a[:, 2] / p - 1) < 0.2
        if ok.sum() < 2: return None
        p = float(a[ok, 1].sum() / a[ok, 2].sum())
    ang = 2 * np.pi * (a[ok, 0] / p % 1); w = a[ok, 2]; ph = (np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) / (2 * np.pi)) % 1   # left edges sit on stud lines: circular mean of their phase
    return p, ph * p, int(ok.sum())

GROW = True   # switch: grow the tower mask by touching pieces in name_pieces (see _grow); False stops background blobs joining, but can lose a tower's lower part
WIDTH_FIX = True  # switch for the width check in name_pieces (kept so a notebook can score with and without it)

def _sil_iou(m, part, pitch):
    """Best IoU between the piece mask (cropped to its box) and the part's front silhouette over the rotations that lay it flat; also the width (studs) of that best rotation."""
    ys, xs = np.where(m); crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; opts, h = _options(part); best = (0., None)
    for rot, w in opts:
        s = cv2.resize(_silhouette(part, rot, w, h).astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; v = _miou(s, crop)
        if v > best[0]: best = (v, w)
    return best

def fix_widths(ms, out, pitch, n_namer, tol=0.8, fit=0.6, min_iou=0.5):
    """A namer part whose width (studs) does not fit the piece as measured (|measured - part width| > tol) is swapped for another part the same colour comes in, whose width fits (<= fit); among those the best silhouette match wins if it is at least `min_iou`. The width
    mismatch alone rules the current name out (a merged arch + legs can look more like the wrong part than the right one, so the silhouette cannot arbitrate against the width). Catches size look-alikes: a 1x3 arch called a 1x4 arch, a 1x8 brick called a 1x6. Only namer pieces (the gallery already uses sizes). -> number of pieces changed."""
    changed = 0
    for i in range(n_namer):
        part, col = out[i][0], out[i][1]
        try: ws = {w for _, w in _options(part)[0]}
        except FileNotFoundError: continue
        if len(ws) != 1: continue
        c = np.where(ms[i].any(0))[0]; mw = (c.max() - c.min() + 1) / pitch
        if abs(mw - next(iter(ws))) <= tol: continue
        best = (min_iou, None)
        for q, cols in ALLOWED.items():
            if q == part or col not in cols: continue
            try: wq = {w for _, w in _options(q)[0]}
            except FileNotFoundError: continue
            if len(wq) != 1 or abs(mw - next(iter(wq))) > fit: continue
            v = _sil_iou(ms[i], q, pitch)[0]
            if v > best[0]: best = (v, q)
        if best[1]: out[i] = (best[1], col, out[i][2], out[i][3]); changed += 1
    return changed

def name_pieces(im, fg, base, full=False):
    """-> (masks, [(part, colour name, score, 'namer' | 'gallery')], grid dict or None); with full=True also the tower mask after growing (a 4th value).
    The namer leads: its pieces are used as they are. A cutter piece the namer has no piece for (overlap < 50%) is named by the gallery. The grid pitch comes from the named pieces
    (pitch_from_pieces); the facade estimate (measure_pitch) is used only when it agrees within 15% or there are too few named pieces."""
    mn, cn, kn, g = _pieces(NAMER, im, fg, grow=GROW); mc, _, _, _ = _pieces(CUTTER, im, g)
    extra = [m for m in mc if not any((m & n).sum() > 0.5 * min(m.sum(), n.sum()) for n in mn)]; ms = list(mn) + extra
    out = [(*cn[j].split('_', 1), kn[j], 'namer') for j in range(len(mn))] + [None] * len(extra); todo = list(range(len(mn), len(ms)))
    if mn and os.path.exists(CF.PATH):   # colour second opinion from the piece's own pixels, among the colours its part comes in. Rule (swept on digital val): switch when the classifier is >= 0.7 sure and the namer <= 0.9. On real photos the namer is often confidently wrong about grey / tan / brown.
        for j, (p, c) in enumerate(zip(CF.probs(im, mn), out)):
            cc, q = CF.choose(p, ALLOWED.get(c[0], set()))
            if cc and cc != c[1] and q >= 0.7 and c[2] <= 0.9: out[j] = (c[0], cc, c[2], 'namer')
    gm = measure_pitch(im, g.astype(np.uint8), base); pp = pitch_from_pieces(mn, [o[0] for o in out[:len(mn)]]); cname = colour_names()
    if pp and (gm is None or abs(gm['pitch'] / pp[0] - 1) > 0.15): gm = dict(gm or dict(rowh=pp[0], vx=None, box=None), pitch=pp[0], gx0=pp[1], src='pieces')   # facade pitch missing or disagrees: the pieces win
    elif pp: gm = dict(gm, pitch=pp[0], gx0=pp[1], src='both')   # they agree: still take the pieces' (finer) value and origin
    elif gm: gm = dict(gm, src='facade')
    if WIDTH_FIX and gm: fix_widths(ms, out, gm['pitch'], len(mn))   # size look-alikes: see fix_widths
    if todo:
        sub = [ms[i] for i in todo]
        for i, (sh, s, c, _) in zip(todo, recognize_masks(im, sub, min_sim=-1, sizes=piece_sizes(sub, gm) if gm else None)):
            only = ALLOWED.get(sh, set()); col = next(iter(only)) if len(only) == 1 else cname.get(c, c)   # a part the set has in ONE colour gets that colour
            if len(only) > 1 and col not in only and os.path.exists(CF.PATH): col = CF.choose(CF.probs(im, [ms[i]])[0], only)[0] or col   # a colour this part does not come in (a white 3009): ask the pixel classifier among the colours it does
            out[i] = (sh, col, 0.5 * float(s), 'gallery')   # gallery names rank below namer ones
    return (ms, out, gm, g) if full else (ms, out, gm)

def _options(part):
    """Rotations (0-3) that lay the part in a one-stud-thick wall, with the width in studs each gives, and the body height in LDU (same rule as ldraw_render.make_tower)."""
    ext = R._dims(part)[1]; sx, sz = int(np.ceil(ext[0] / 20 - .1)), int(np.ceil(ext[2] / 20 - .1))
    return [(rot, (sx, sz)[rot % 2]) for rot in range(4) if (sz, sx)[rot % 2] == 1], max(8, int(ext[1] // 8 * 8))

@functools.lru_cache(None)
def _silhouette(part, rot, w, h):
    rgba, _ = R.render_scene([dict(part=part, color=71, i=0, j=0, rot=rot, w=w, d=1, base=0, h=h)], size=256, az=0., el=0., fov=0, zoom=0.9, rng=np.random.default_rng(0))   # straight on, orthographic
    ys, xs = np.where(rgba[..., 3] > 0); return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1, 3] > 0

def _supports(b, ids, me, pitch):
    """Bricks directly under b's BOTTOM edge. Only the columns where b reaches its lowest row count (an arch's legs, not the roof of its opening: the pieces inside an arch
    opening do not hold the arch up). For each such column, the first other piece found just below it. Needs >= 0.15 stud of contact (ignores noise)."""
    m = b['m']; cols = np.where(m.any(0))[0]; low = m.shape[0] - 1 - np.argmax(m[::-1][:, cols], axis=0); win = max(6, int(0.25 * pitch)); hits = []
    for x, y in zip(cols, low):
        if y < b['yb'] - 0.4 * pitch: continue
        for v in ids[y + 1:y + 1 + win, x]:
            if v and v != me: hits.append(v); break
    return [bk for bk, c in __import__('collections').Counter(hits).items() if c >= max(3, 0.15 * pitch)]   # brick numbers (1-based)

def to_bricks(ms, names, gm):
    """-> (bricks as ldraw_render wants them, [(part, why it was left out)]). Sideways: snapped to the stud grid. Height: NOT measured from the picture
    (perspective makes bottoms disagree); each brick rests on the highest brick below it, lowest pieces first, so the stack is always physically valid."""
    bricks, left, taken = [], [], []
    for n in sorted(range(len(ms)), key=lambda n: -names[n][2]):   # sure pieces first; a mask mostly inside a surer one is a double (a pane in its window)
        if any((ms[n] & ms[k]).sum() > 0.5 * min(ms[n].sum(), ms[k].sum()) for k in taken): left.append((names[n][0], 'its mask lies inside a surer piece')); continue
        taken.append(n)
    for m, (part, col, score, src) in ((ms[n], names[n]) for n in taken):
        if part == 'unknown' or col not in LD: left.append((part, f'unknown part or colour ({col})')); continue
        try: opts, h = _options(part)
        except FileNotFoundError: left.append((part, 'not in the LDraw library')); continue
        if not opts: left.append((part, 'thicker than one stud')); continue
        ys, xs = np.where(m); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); crop = m[y0:y1 + 1, x0:x1 + 1]
        if min(x1 - x0 + 1, y1 - y0 + 1) < 0.4 * gm['pitch']: left.append((part, 'a sliver, too thin to be a brick')); continue   # e.g. the cut-off edge of a piece at the photo border: it would hold up everything above it
        def match(o):   # how well the part's front silhouette in this rotation fills the piece's mask
            s = cv2.resize(_silhouette(part, o[0], o[1], h).astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; return _miou(s, crop)
        rot, w = max(opts, key=match)
        bricks.append(dict(part=part, color=LD[col], i=int(round(((x0 + x1 + 1) / 2 - gm['gx0']) / gm['pitch'] - w / 2)), j=0, rot=rot, w=w, d=1, base=0, h=h, score=score, src=src, px=(x0, x1), yb=y1, mw=(x1 - x0 + 1) / gm['pitch'], m=m))   # mw: how many studs wide the piece measures in the photo
    ids = np.zeros(ms[0].shape, np.int32) if bricks else None
    for k, b in enumerate(bricks): ids[b['m']] = b['id'] = k + 1
    done = []; Y0 = max((b['yb'] for b in bricks), default=0)   # Y0: bottom edge of the lowest piece = the floor
    for b in bricks: b['sup'] = _supports(b, ids, b['id'], gm['pitch'])
    row, last = 0, None   # rows: bottoms within 0.1 stud of the row's first piece line up (same floor); lowest row first, and inside a row the pieces that rest on something go first so a piece resting on nothing can copy their floor
    for b in sorted(bricks, key=lambda b: -b['yb']):
        if last is None or last - b['yb'] > 0.1 * gm['pitch']: row, last = row + 1, b['yb']
        b['row'] = row
    for b in sorted(bricks, key=lambda b: (b['row'], not b['sup'])):
        sup = [bricks[v - 1] for v in b['sup'] if any(d['id'] == v for d in done)]   # placed pieces that touch this one's own bottom edge from below
        b['base'] = max((k['base'] + k['h'] for k in sup), default=None)
        if b['base'] is None: b['base'] = max((k['base'] + k['h'] for k in done if min(b['px'][1], k['px'][1]) - max(b['px'][0], k['px'][0]) > 0.5 * gm['pitch']), default=0)   # nothing seen below: old rule (needs a piece that overlaps sideways)
        px = max(0, int(round((Y0 - b['yb']) * 20 / gm['pitch'] / 8)) * 8)   # height measured from the picture: 20 LDU per stud pitch, so LDU per pixel = 20 / pitch
        b['stack'], b['pxh'] = b['base'], px   # both estimates kept for diagnosing floating pieces
        if abs(px - b['base']) > 24:
            row = [k['base'] for k in done if abs(k['yb'] - b['yb']) < 0.1 * gm['pitch']]   # a piece resting on nothing we saw: pieces whose bottoms line up share a floor, so take the row's base, not a rounded pixel height that can float 8 LDU above its neighbours
            b['base'] = int(np.median(row)) if row else px   # stacking drifts (one wrong support or part height shifts everything above); a full brick or more disagreement means the measured height is the better one. Digital test (known bases): stacking alone 89% within a row under a phone camera, measured 100%
        done.append(b)   # shortcut: a slope or arch still counts as a full block for what rests on its top
    i0 = min((b['i'] for b in done), default=0)
    for b in done: b['i'] -= i0
    return sorted(done, key=lambda b: (b['base'], b['i'])), left

def turntable(bricks, path, n=36, size=360):
    """Full turn around the tower as a looping GIF; returns the frames (RGB arrays)."""
    from PIL import Image
    frames = []
    for az in np.linspace(0, 2 * np.pi, n, endpoint=False):
        rgba, _ = R.render_scene(bricks, size=size, az=float(az), el=0.25, fov=45, zoom=0.8, rng=np.random.default_rng(1))   # same seed: same light and framing in every frame
        a = rgba[..., 3:] / 255.; frames.append((rgba[..., :3] * a + 235 * (1 - a)).astype(np.uint8))
    Image.fromarray(frames[0]).save(path, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]], duration=80, loop=0)
    return frames
