# The set's instruction booklet (booklet/pages/, rendered from the PDF) as an OUT-OF-DISTRIBUTION test: flat front-on towers built from this set, drawn as clean renders. Nothing here is trained on.
# No hand labels, so the scores are checks the pipeline can make against the picture itself (see run()). Used by notebooks/booklet_test.ipynb.
import os, csv, collections
import cv2, numpy as np, matplotlib.pyplot as plt
import ldraw_render as R
from tower_3d import *

PAGES = ['p-06', 'p-07', 'p-08', 'p-09', 'p-10', 'p-11', 'p-12', 'p-13']   # 06-09: one tower each (big); 10-13: four small towers each

inv = {r['element_id']: int(r['qty']) for r in csv.DictReader(open('data/set_inventory.csv'))}
QTY = {(r['part_num'], r['color']): inv[r['element_id']] for r in csv.DictReader(open('data/element_map.csv', encoding='utf-8'))}

def _nonwhite(pg, page=''):
    h, w = pg.shape[:2]; roi = np.zeros((h, w), np.uint8); roi[int(0.20 * h):int(0.93 * h if page != 'p-13' else 0.55 * h), 10:w - 10] = 1;   # page 13: the light-bulb panel below the two towers is not a tower
    roi[int(0.88 * h):, :int(0.12 * w)] = 0   # below the header, above the page number
    return ((pg.min(2) < 200) & (roi > 0)).astype(np.uint8)   # shadow is light grey: a pixel counts when its darkest channel is below 200

def page_towers(page, margin=14):
    """-> [(name, crop RGB scaled to 1000 px wide, tower mask from the page itself at that size)] for one page: one tower on pages 06-09, the separate towers on pages 10-13 (connected blobs of non-white)."""
    pg = cv2.imread(f'booklet/pages/{page}.png'); nw = _nonwhite(pg, page); m = cv2.morphologyEx(nw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); out = []
    if page in ('p-06', 'p-07', 'p-08', 'p-09'): ys, xs = np.where(m); boxes = [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))); boxes = [(x, y, x + w, y + h) for x, y, w, h, a in st[1:] if a > 6000]
        boxes = sorted(boxes, key=lambda b: (round(b[1] / 150), b[0]))   # reading order: rows first
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        x0, y0, x1, y1 = max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, pg.shape[1]), min(y1 + margin, pg.shape[0]); crop = pg[y0:y1, x0:x1, ::-1]; s = 1000 / crop.shape[1]
        T = cv2.resize(nw[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0; out.append((page.replace('-', '') + ('abcd'[k] if len(boxes) > 1 else ''), cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), T))
    return out

def model_check(im, ms, bricks):
    """Compare the model with the picture, no labels needed. cover = share of the tower (non-white page pixels, base plate and shadow edge included) that the pieces cover; spill = share of the pieces outside it. fit = IoU of the model's front silhouette (stretched to the pieces' bounding box)
    with the union of the pieces. colour = mean Lab distance between model and picture where both exist (0 = identical, about 15+ = visibly different)."""
    u = np.any(ms, 0); ys, xs = np.where(u); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgba, _ = R.render_scene(bricks, size=700, az=0., el=0., fov=0, zoom=0.9, rng=np.random.default_rng(1)); a = rgba[..., 3] > 0; ay, ax = np.where(a); rgba = rgba[ay.min():ay.max() + 1, ax.min():ax.max() + 1]
    mod = cv2.resize(rgba, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA); ma = mod[..., 3] > 127; pu = u[y0:y1, x0:x1]; fit = (ma & pu).sum() / max((ma | pu).sum(), 1)
    both = ma & pu; lab = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32)
    dist = float(np.linalg.norm(lab(mod[..., :3])[both] - lab(im[y0:y1, x0:x1])[both], axis=1).mean() * [1][0] * 100 / 255) if both.any() else np.nan   # Lab, rescaled so L is 0-100
    return fit, dist

def run(pages=PAGES, draw=True):
    rows = []
    for page in pages:
        tw = page_towers(page); fig, ax = plt.subplots(len(tw), 3, figsize=(24, 8.5 * len(tw)), squeeze=False)
        for r, (name, im, T) in enumerate(tw):
            fg = foreground(im, f'booklet_{name}.png'); ms, names, gm = name_pieces(im, fg, f'booklet_{name}.png'); bricks, left = to_bricks(ms, names, gm)
            cnt = collections.Counter((n[0], n[1]) for n in names); over = {f'{p} {c}': (v, QTY.get((p, c), 0)) for (p, c), v in cnt.items() if v > QTY.get((p, c), 0)}
            fit, dist = model_check(im, ms, bricks) if bricks else (np.nan, np.nan); U = np.any(ms, 0); cover, spill = float((U & T).sum() / max(T.sum(), 1)), float((U & ~T).sum() / max(U.sum(), 1)); xs = np.where(np.any(ms, 0).any(0))[0]
            rows.append(dict(name=name, pieces=len(ms), gallery=sum(n[3] == 'gallery' for n in names), bricks=len(bricks), studs=(xs.max() - xs.min() + 1) / gm['pitch'], cover=cover, spill=spill, fit=fit, colour=dist, over=over, left=len(left)))
            if draw:
                ax[r, 0].imshow(im); ax[r, 1].imshow(tint(im, ms)); a = None
                for j, m in enumerate(ms): yy, xx = np.where(m); ax[r, 1].text(xx.mean(), yy.mean(), names[j][0], color='yellow', fontsize=8, ha='center', bbox=dict(fc='black', alpha=.5, pad=1))
                if bricks: rgba, _ = R.render_scene(bricks, size=700, az=0., el=0.05, fov=30, zoom=0.9, rng=np.random.default_rng(1)); al = rgba[..., 3:] / 255.; ax[r, 2].imshow((rgba[..., :3] * al + 235 * (1 - al)).astype(np.uint8))
                for t, x in zip((f'{name}: booklet picture', f'{len(ms)} pieces cut + named', f'model ({len(bricks)} bricks)'), ax[r]): x.set_title(t); x.axis('off')
        if draw: plt.tight_layout(); fig.savefig(f'output/booklet_ood_{page.replace("-", "")}.png', dpi=36, bbox_inches='tight'); plt.close(fig)
    return rows

def table(rows):
    print('tower   pieces  by gallery  bricks  studs wide  cover  spill  model fit  colour err  more than the set has')
    for r in rows: print(f'{r["name"]:6} {r["pieces"]:6} {r["gallery"]:10} {r["bricks"]:7} {r["studs"]:10.1f} {r["cover"]:6.0%} {r["spill"]:6.0%} {r["fit"]:10.2f} {r["colour"]:10.1f}  {r["over"] or "-"}')
    big = [r for r in rows if r['name'] in ('p06', 'p07', 'p08', 'p09')]
    for tag, g in (('big (p06-p09)', big), ('small (p10-p13)', [r for r in rows if r not in big])):
        if g: print(f'{tag}: {len(g)} towers, mean cover {np.mean([r["cover"] for r in g]):.0%}, model fit {np.nanmean([r["fit"] for r in g]):.2f}, colour err {np.nanmean([r["colour"] for r in g]):.1f}, towers with an over-count {sum(bool(r["over"]) for r in g)}')


def score_labelled(names=('booklet_p07', 'booklet_p09', 'image copy 3'), verbose=True):
    """Per-brick score against hand-reviewed polygons (labeling/tower_labels/<name>.json, picture labeling/towers/<name>.png). A label is FOUND when a piece overlaps it with IoU >= 0.5 (one piece per label, best first);
    RIGHT = found and the part is right; RIGHT+COLOUR = part and colour both right. extra = pieces matching no label."""
    import json; out = []
    for nm in names:
        d = json.load(open(f'labeling/tower_labels/{nm}.json')); im = cv2.imread(f'labeling/towers/{nm}.png')[..., ::-1].copy(); H, W = im.shape[:2]; base = nm + '.png'
        gt = []
        for s in d['shapes']:
            m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(s['points'])).astype(np.int32)], 1); _, p, c = s['label'].split('_', 2); gt.append((p, c.replace('_', ' '), m > 0))
        fg = foreground(im, base); ms, names_, gm = name_pieces(im, fg, base)
        if ms[0].shape != (H, W): ms = [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in ms]
        G = np.stack([g[2].ravel() for g in gt]).astype(np.float32); P = np.stack([m.ravel() for m in ms]).astype(np.float32); inter = G @ P.T; iou = inter / np.maximum(G.sum(1)[:, None] + P.sum(1)[None] - inter, 1)
        pairs, ug, up = [], set(), set()
        for v, i, j in sorted(((iou[i, j], i, j) for i in range(len(gt)) for j in range(len(ms))), reverse=True):
            if v < 0.5: break
            if i in ug or j in up: continue
            pairs.append((i, j, v)); ug.add(i); up.add(j)
        right = sum(names_[j][0] == gt[i][0] for i, j, _ in pairs); both = sum(names_[j][0] == gt[i][0] and names_[j][1] == gt[i][1] for i, j, _ in pairs)
        wrong = [f'{gt[i][0]} {gt[i][1]} -> {names_[j][0]} {names_[j][1]}' for i, j, _ in pairs if (names_[j][0], names_[j][1]) != (gt[i][0], gt[i][1])]; missed = [f'{gt[i][0]} {gt[i][1]}' for i in range(len(gt)) if i not in ug]
        r = dict(name=nm, labels=len(gt), pieces=len(ms), found=len(pairs), right=right, both=both, extra=len(ms) - len(pairs), iou=float(np.mean([v for _, _, v in pairs])) if pairs else 0., wrong=wrong, missed=missed); out.append(r)
        if verbose: print(f'{nm}: {len(gt)} labels, {len(ms)} pieces | found {len(pairs)} ({len(pairs) / len(gt):.0%}), part right {right} ({right / len(gt):.0%}), part+colour right {both} ({both / len(gt):.0%}), extra pieces {len(ms) - len(pairs)}, mean IoU of found {r["iou"]:.2f}')
    return out
