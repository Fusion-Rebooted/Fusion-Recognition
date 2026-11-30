# Part metrics ("fingerprint" table): one row per part, made from its LDraw file; the same numbers measured on a cut piece; match = nearest row.
#   .venv/bin/python -I scripts/part_metrics.py            writes data/part_metrics.csv, then scores matching on the hand-labelled towers
# A new part = one more row (no training). Scoring uses the labelled polygons as the cut (perfect cuts) and the TRUE colour, so it measures what the numbers can tell apart, not what the cutter gets wrong.
import sys, json, csv; sys.path.insert(0, '.')
import numpy as np, cv2, collections
import tower_3d as T3
from tower_3d import ALLOWED, _options, _silhouette

FEATS = ['w', 'h', 'fill', 'holes', 'top', 'bot', 'studs']; TOL = dict(w=.35, h=.35, fill=.08, holes=.5, top=.12, bot=.12, studs=.7)   # tolerance = "one unit of difference" for each number

def metrics(sil, w_studs=None, pitch=None):
    """sil = bool mask cropped to its box. w, h in studs (w from the part, or from the mask: box width / pitch), fill = area / box, holes = enclosed gaps (arch openings), top / bot = share of the box width filled
    at 25% / 85% of the height (slopes, arches, stepped pieces), studs = bumps along the top edge."""
    H, W = sil.shape; w = w_studs if w_studs else W / pitch; h = w * H / W; s = sil.astype(np.uint8); pad = np.pad(1 - s, 1, constant_values=1); n, lab, st, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
    holes = sum(1 for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 0.02 * H * W and lab[0, 0] != k)
    row = lambda f: sil[min(int(f * H), H - 1)].mean(); r = sil[max(int(.03 * H), 0)].astype(np.int8); studs = int(((np.diff(np.r_[0, r]) == 1)).sum())
    return dict(w=round(float(w), 2), h=round(float(h), 2), fill=round(float(sil.mean()), 3), holes=holes, top=round(float(row(.25)), 2), bot=round(float(row(.85)), 2), studs=studs)

def table():
    rows = {}
    for part in sorted(ALLOWED):
        try: opts, h = _options(part)
        except FileNotFoundError: continue
        if not opts: continue
        rot, w = opts[0]; rows[part] = dict(part=part, **metrics(_silhouette(part, rot, w, h), w_studs=w), colours=' '.join(sorted(ALLOWED[part])))
    return rows

def dist(a, b): return sum(((a[f] - b[f]) / TOL[f]) ** 2 for f in FEATS)

def match(m, rows, colour=None):
    cand = [r for r in rows.values() if colour is None or colour in r['colours'].split()] or list(rows.values())
    return sorted(cand, key=lambda r: dist(m, r))

def evaluate(nm, rows):
    """Metrics match for every labelled piece of labeling/tower_labels/<nm>.json (perfect cut = the polygon, true colour). -> [dict(true, colour, ranked parts, crop)]"""
    import booklet_ood as B
    d = json.load(open(f'labeling/tower_labels/{nm}.json')); im = cv2.imread(f'labeling/towers/{nm}.png')[..., ::-1].copy(); H, W = im.shape[:2]
    pitch = T3.name_pieces(im, B.foreground(im, nm + '.png'), nm + '.png')[2]['pitch']; out = []
    for k, s in enumerate(d['shapes'], 1):
        _, p, col = s['label'].split('_', 2); col = col.replace('_', ' ')
        if p not in rows: continue
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(s['points'])).astype(np.int32)], 1); ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        r = match(metrics(m[y0:y1, x0:x1] > 0, pitch=pitch), rows, col); crop = im[y0:y1, x0:x1].copy(); crop[m[y0:y1, x0:x1] == 0] = 255
        out.append(dict(n=k, true=p, colour=col, ranked=[x['part'] for x in r], crop=crop))
    return out

def sheet(res, path, only_wrong=True, T=130, cols=8):
    """Picture: each piece cropped, with the true part (green = metrics' first choice is right, red = wrong) and the metrics' top 3 under it."""
    sel = [r for r in res if not only_wrong or r['ranked'][0] != r['true']]; rows_ = max(1, -(-len(sel) // cols)); img = np.full((rows_ * (T + 44), cols * T, 3), 255, np.uint8)
    for n, r in enumerate(sel):
        c = r['crop']; sc = min((T - 6) / c.shape[1], (T - 6) / c.shape[0]); c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); y, x = divmod(n, cols); oy, ox = y * (T + 44), x * T; img[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c[..., ::-1]
        ok = r['ranked'][0] == r['true']; col = (0, 140, 0) if ok else (0, 0, 200)
        cv2.putText(img, f"#{r['n']} true {r['true']}", (ox + 2, oy + T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA); cv2.putText(img, 'top3 ' + ' '.join(r['ranked'][:3]), (ox + 2, oy + T + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(path, img); return len(sel)

def score(res): n = len(res); return dict(n=n, top1=sum(r['ranked'][0] == r['true'] for r in res) / n, top3=sum(r['true'] in r['ranked'][:3] for r in res) / n)

if __name__ == '__main__':
    rows = table(); w = csv.DictWriter(open('data/part_metrics.csv', 'w', newline=''), fieldnames=['part'] + FEATS + ['colours']); w.writeheader(); [w.writerow(r) for r in rows.values()]; print(len(rows), 'parts -> data/part_metrics.csv')
    allres = []
    for nm in ('booklet_p07', 'booklet_p08', 'booklet_p09', 'image copy 3'): res = evaluate(nm, rows); allres += res; sc = score(res); print(f"{nm}: {sc['n']} pieces, top-1 {sc['top1']:.0%}, top-3 {sc['top3']:.0%}")
    sc = score(allres); print(f"ALL: {sc['n']} pieces, top-1 {sc['top1']:.0%}, top-3 {sc['top3']:.0%}")
