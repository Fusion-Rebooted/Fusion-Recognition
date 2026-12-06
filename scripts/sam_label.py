# SAM-assisted tower labelling. Needs sam_b.pt (git-ignored) and the white-out photos in labeling/towers/. Run from the repo root.
#   python scripts/sam_label.py auto  NAME            -> output/sam/NAME_cand.json (polygons, photo px) + NAME_sheet.png with numbered outlines
#   python scripts/sam_label.py apply NAME SPEC.json  -> writes labeling/tower_labels/NAME.json (label 'unknown'); the old file is first copied to output/sam/NAME_labels_before.json
# PRE=1 (set for BOTH commands, or neither): flatten glare before SAM; auto then writes NAME_cand_pre.json and apply reads the same file, so the ids you reviewed on the sheet are the ids that get applied.
# SPEC: {"del":[ids], "merge":[[ids],..], "split":[[id, photo_y],..] (cut a piece into top/bottom), "add":[[x0,y0,x1,y1],..] (SAM box prompt, photo px)}
import os, sys, json, shutil, cv2, numpy as np
sys.path.insert(0, '.')   # the script's own folder is on the path, not the repo root
from enhance import enhance
from ultralytics import SAM
cmd, name = sys.argv[1], sys.argv[2]; im = cv2.imread(f'labeling/towers/{name}.png'); assert im is not None, f'labeling/towers/{name}.png not found'
OUT = 'output/sam/'; os.makedirs(OUT, exist_ok=True)
ys, xs = np.where((im < 250).any(2)); m_ = 12; X0, Y0, X1, Y1 = max(xs.min() - m_, 0), max(ys.min() - m_, 0), xs.max() + m_, ys.max() + m_   # tower box on the white-out photo
K = 1100 / (X1 - X0); c = cv2.resize(im[Y0:Y1, X0:X1], None, fx=K, fy=K); H, W = c.shape[:2]
PRE = os.environ.get('PRE'); SUF = '_pre' if PRE else ''   # PRE=1: flatten glare and sharpen edges before SAM (the outlines are still drawn on the plain photo)
def mask(p): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1); return m
def poly(m):
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]; assert cs, 'a mask came out empty (is a split y outside its piece?); nothing was written'
    return cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5 * K, True)[:, 0]   # straight edges
def photo(p): return [[float(X0 + x / K), float(Y0 + y / K)] for x, y in p]
def sheet(P, path):
    ov = c.copy(); rng = np.random.default_rng(3)
    for i, p in enumerate(P):
        cv2.polylines(ov, [np.round(p).astype(np.int32)], True, tuple(int(v) for v in rng.integers(60, 255, 3)), 2); cx, cy = np.mean(p, 0).astype(int)
        cv2.putText(ov, str(i), (cx - 8, cy + 6), 0, 0.8, (255, 255, 255), 4); cv2.putText(ov, str(i), (cx - 8, cy + 6), 0, 0.8, (0, 0, 0), 2)
    cv2.imwrite(path, ov)
if cmd == 'auto':
    r = SAM('sam_b.pt')(enhance(c) if PRE else c, verbose=False)[0]; M = []
    for p in r.masks.xy:
        if len(p) < 3: continue
        m = mask(p); a = int(m.sum())
        if 1000 * K * K / 4 < a < 0.25 * H * W: M.append((a, m))
    M.sort(key=lambda t: -t[0]); keep = []; hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    for a, m in M:
        h = hsv[m > 0]
        if h[:, 1].mean() < 30 and h[:, 2].mean() > 110: continue    # white hole, grey table
        if any((m & k).sum() > 0.8 * a for k in keep): continue       # studs, window panes: inside a bigger outline
        keep.append(m)
    P = [poly(m) for m in keep]; sheet(P, f'{OUT}{name}_sheet{SUF}.png'); json.dump([photo(p) for p in P], open(f'{OUT}{name}_cand{SUF}.json', 'w')); print(name, len(M), '->', len(P))
else:
    spec = json.load(open(sys.argv[3])); cand = f'{OUT}{name}_cand{SUF}.json'; assert os.path.exists(cand), f'{cand} not found: run auto first, with the same PRE setting'
    P = [np.array([[(x - X0) * K, (y - Y0) * K] for x, y in p]) for p in json.load(open(cand))]; mk = [mask(p) for p in P]
    out = [m for i, m in enumerate(mk) if i not in set(spec.get('del', [])) | {i for g in spec.get('merge', []) for i in g} | {g[0] for g in spec.get('split', [])}]
    k = np.ones((int(12 * K) | 1,) * 2, np.uint8)   # SAM masks of neighbours do not touch: close the gaps so the union is one piece
    out += [cv2.morphologyEx(np.clip(sum(mk[i] for i in g), 0, 1).astype(np.uint8), cv2.MORPH_CLOSE, k) for g in spec.get('merge', [])]
    for i, y in spec.get('split', []):
        s = int((y - Y0) * K)
        for top in (1, 0): m = mk[i].copy(); m[s:] *= top; m[:s] *= 1 - top; out.append(m)
    sam = SAM('sam_b.pt')
    for x0, y0, x1, y1 in spec.get('add', []): out.append(mask(sam(c, bboxes=[[(x0 - X0) * K, (y0 - Y0) * K, (x1 - X0) * K, (y1 - Y0) * K]], verbose=False)[0].masks.xy[0]))
    P = [poly(m) for m in out]; sheet(P, f'{OUT}{name}_final.png')
    p = f'labeling/tower_labels/{name}.json'; d = json.load(open(p)); base = dict(review_status='reviewed', label='unknown', score=None, group_id=None, difficult=False, shape_type='polygon', flags={}, attributes={}, kie_linking=[])
    d['shapes'] = [dict(base, points=photo(q), description='SAM + hand review') for q in P]; txt = json.dumps(d, indent=2)   # serialise first: a failure here leaves the old file alone
    shutil.copy(p, f'{OUT}{name}_labels_before.json'); open(p, 'w').write(txt); print(name, 'saved', len(P), f'(old labels kept in {OUT}{name}_labels_before.json)')
