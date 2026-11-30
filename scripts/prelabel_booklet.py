# Pre-label booklet towers (booklet/pages/, rendered from the set's instruction PDF): crop one tower, upscale it to 1000 px wide, cut + name every piece with the current pipeline
# (namer v2 + colour fix + gallery) and write POLYGONS in the tower labeler's format, so you only fix what is wrong. Run from the repo root:
#   .venv/bin/python scripts/prelabel_booklet.py p06 p07 p08 p09
# Then: sh scripts/label_towers.sh  (X-AnyLabeling: drag polygon points, pick the class from the list, Delete removes one; a missed brick: draw a new polygon).
# Writes labeling/towers/booklet_<id>.png and labeling/tower_labels/booklet_<id>.json. Refuses to overwrite a label file (that is hand work).
import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.getcwd())
from tower_3d import *

# id -> page file. One tower per page (the pages with several towers are for later). The crop is found from the page itself: the box around everything that is not white paper
# (shadow is light grey, so a pixel counts when its darkest channel is below 200), the header band and the page-number marker are left out, plus a margin, so no tower is cut off.
PAGE = {'p06': 'p-06', 'p07': 'p-07', 'p08': 'p-08', 'p09': 'p-09'}
def tower_box(img, margin=14):
    h, w = img.shape[:2]; roi = np.zeros((h, w), np.uint8); roi[int(0.22 * h):int(0.93 * h), 10:w - 10] = 1; roi[int(0.88 * h):, :int(0.12 * w)] = 0   # below the header, above the page number
    m = ((img.min(2) < 200) & (roi > 0)).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); ys, xs = np.where(m)
    return max(xs.min() - margin, 0), max(ys.min() - margin, 0), min(xs.max() + margin, w), min(ys.max() + margin, h)
OLD = {'p06': (95, 175, 430, 670)}   # the first (too small) crop of p06, which you had already started labelling: those hand edits are carried over, see below
classes = open('labeling/tower_classes.txt').read().split(); by = {(c.split('_')[1], ' '.join(c.split('_')[2:])): c for c in classes}
for key in sys.argv[1:]:
    page = PAGE[key]; name = f'booklet_{key}'; out_img, out_json = f'labeling/towers/{name}.png', f'labeling/tower_labels/{name}.json'
    assert not os.path.exists(out_json), f'{out_json} exists: that is hand work, delete it yourself if you want to start over'
    pg = cv2.imread(f'booklet/pages/{page}.png'); x0, y0, x1, y1 = tower_box(pg); crop = pg[y0:y1, x0:x1, ::-1]; s = 1000 / crop.shape[1]; im = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    fg = foreground(im, name + '.png'); ms, names, gm = name_pieces(im, fg, name + '.png'); shapes, known = [], 0
    for m, (part, col, score, src) in zip(ms, names):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs: continue
        pts = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True)[:, 0, :].astype(float).tolist()
        if len(pts) < 3: continue
        cls = by.get((part, col), 'unknown'); known += cls != 'unknown'
        shapes.append(dict(review_status='pending', label=cls, score=None, points=pts, group_id=None, description=f'guess {part} {col} {score:.2f} [{src}]', difficult=False, shape_type='polygon', flags={}, attributes={}, kie_linking=[]))
    bk = f'labeling/booklet_{key}_hand_edits_backup.json'
    if key in OLD and os.path.exists(bk):   # keep your hand-edited polygons: move them from the old crop into the new one (same page pixels), drop the ones the old border cut through, and keep a new guess only where no kept hand polygon covers it
        ox0, oy0, ox1, oy1 = OLD[key]; so = 1000 / (ox1 - ox0); old = json.load(open(bk))['shapes']; fill = lambda P: cv2.fillPoly(np.zeros(im.shape[:2], np.uint8), [np.round(np.array(P)).astype(np.int32)], 1) > 0; kept, cover = [], np.zeros(im.shape[:2], bool)
        for sh in old:
            P = np.array(sh['points']); nearb = (P[:, 0] < 4).any() or (P[:, 1] < 4).any() or (P[:, 0] > so * (ox1 - ox0) - 4).any() or (P[:, 1] > so * (oy1 - oy0) - 4).any()
            if nearb: continue
            sh = dict(sh, points=(((P / so + [ox0, oy0]) - [x0, y0]) * s).tolist()); kept.append(sh); cover |= fill(sh['points'])
        new = [sh for sh in shapes if (fill(sh['points']) & cover).sum() < 0.3 * max(fill(sh['points']).sum(), 1)]; print(f'{key}: kept {len(kept)} hand-edited polygons, {len(new)} new guesses around them (dropped {len(old) - len(kept)} old ones cut by the old border, {len(shapes) - len(new)} guesses under hand ones)'); shapes = kept + new
    os.makedirs('labeling/towers', exist_ok=True); os.makedirs('labeling/tower_labels', exist_ok=True); cv2.imwrite(out_img, im[..., ::-1])
    json.dump(dict(version='4.3.3', flags={}, checked=False, shapes=shapes, imagePath=os.path.relpath(out_img, 'labeling/tower_labels'), imageData=None, imageHeight=im.shape[0], imageWidth=im.shape[1]), open(out_json, 'w'), indent=2)
    print(f'{key}: {len(shapes)} polygons, {known} with a class, {len(shapes) - known} marked unknown; pitch {gm["pitch"]:.1f} px per stud -> {out_json}')
