# Apply review corrections to a tower's label file. Numbers are those on scripts/review_sheet.py's pictures (counted from the file as it is before this run); x, y are pixels of the tower picture.
#   12 = 3004 Tan                          rename (part and colour as in labeling/tower_classes.txt)
#   22 = 4490 Light Bluish Gray ; above 463      rename and keep only the part of the polygon above row y=463   (also: ; below Y)
#   15 = delete
#   21+22 = merge                          union becomes one polygon (merge 3004 Tan: and rename it)
#   add 283,586,426,666 = 3004 Tan         new rectangle x0,y0,x1,y1
#   add 735,884 792,884 838,925 = 3040b Light Bluish Gray      new polygon from points
#   add 718,105,905,201 = 4490 Light Bluish Gray ; clear      drop the white background (an arch opening) from the new shape
#   add ... = 3005 Tan ; cut 22,23         also remove the new shape from polygons 22 and 23 (a block carved out of a bigger polygon)
#   .venv/bin/python scripts/apply_review.py booklet_p07 corrections.txt
# The label file is backed up to labeling/<name>_before_review.json first (never overwritten). Lines starting with # are comments.
import os, sys, json, shutil, cv2, numpy as np
name, corr = sys.argv[1], sys.argv[2]; path = f'labeling/tower_labels/{name}.json'; bk = f'labeling/{name}_before_review.json'
if not os.path.exists(bk): shutil.copy(path, bk)
d = json.load(open(path)); sh = d['shapes']; H, W = d['imageHeight'], d['imageWidth']; classes = open('labeling/tower_classes.txt').read().split(); by = {(c.split('_')[1], ' '.join(c.split('_')[2:])): c for c in classes}
def cls(txt):
    if txt.strip() == 'unknown': return 'unknown'   # cutter-only labels (real_towers): the polygon is the point, not the class
    p, c = txt.strip().split(None, 1); assert (p, c.strip()) in by, f'no class for part {p} colour {c.strip()} (labeling/tower_classes.txt)'; return by[(p, c.strip())]
def fill(pts): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 1); return m
def poly(m): cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); return cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True)[:, 0, :].astype(float).tolist()
def new_shape(pts, label, why): return dict(review_status='pending', label=label, score=None, points=pts, group_id=None, description=why, difficult=False, shape_type='polygon', flags={}, attributes={}, kie_linking=[])
drop, add = set(), []
for line in open(corr).read().splitlines():
    line = line.split('#')[0].strip()
    if not line: continue
    main, *opts = [t.strip() for t in line.split(';')]; lhs, rhs = [t.strip() for t in main.split('=', 1)]
    if lhs.startswith('add'):
        nums = [[float(v) for v in t.split(',')] for t in lhs[3:].split()]; pts = [[nums[0][0], nums[0][1]], [nums[0][2], nums[0][1]], [nums[0][2], nums[0][3]], [nums[0][0], nums[0][3]]] if len(nums) == 1 and len(nums[0]) == 4 else nums
        if 'clear' in opts:   # drop the near-white background pixels (an arch opening) from the new shape
            img = cv2.imread(f'labeling/towers/{name}.png'); m = fill(pts) * (img.min(2) < 215); pts = poly(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        add.append(new_shape(pts, cls(rhs), 'added in review'))
        for o in opts:
            if o.startswith('cut'):
                for i in [int(t) - 1 for t in o[3:].split(',')]: m = fill(sh[i]['points']) & (1 - fill(pts)); sh[i] = dict(sh[i], points=poly(m), description=sh[i].get('description', '') + ' | cut in review')
    elif '+' in lhs or rhs.startswith('merge'):
        ids = [int(t) - 1 for t in lhs.split('+')]; m = np.zeros((H, W), np.uint8)
        for i in ids: m |= fill(sh[i]['points'])
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); extra = rhs[len('merge'):].strip(); drop |= set(ids); add.append(dict(sh[ids[0]], points=poly(m), label=cls(extra) if extra else sh[ids[0]]['label'], description='merged in review'))
    elif rhs == 'delete': drop.add(int(lhs) - 1)
    else:
        i = int(lhs) - 1; pts = sh[i]['points']
        for o in opts:   # keep only the part above / below a row
            k, y = o.split(); m = fill(pts); yy = np.arange(H)[:, None]; m = m * ((yy < float(y)) if k == 'above' else (yy >= float(y))); pts = poly(m)
        sh[i] = dict(sh[i], points=pts, label=cls(rhs), description=sh[i].get('description', '') + ' | renamed in review')
d['shapes'] = [s for i, s in enumerate(sh) if i not in drop] + add; json.dump(d, open(path, 'w'), indent=2); print(f'{len(d["shapes"])} polygons now ({len(drop)} removed or merged away, {len(add)} added) -> {path}; backup {bk}')
