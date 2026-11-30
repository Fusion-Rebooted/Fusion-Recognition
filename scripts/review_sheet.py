# Fast review of a pre-labelled tower without the labeler: numbered overview + a sheet of every polygon cropped and grouped by its class.
#   .venv/bin/python scripts/review_sheet.py booklet_p07
# Writes output/review_<name>_overview.png (numbers on the tower) and output/review_<name>_sheet.png (crops, class and confidence under each, grouped by class).
# Reply with corrections like:  12 = 3004 Tan   |   15 = delete   |   21+22 = merge   -> scripts/apply_review.py applies them.
import os, sys, json, cv2, numpy as np
name = sys.argv[1]; d = json.load(open(f'labeling/tower_labels/{name}.json')); im = cv2.imread(f'labeling/towers/{name}.png'); H, W = im.shape[:2]
def mask(sh): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.array(sh['points'])).astype(np.int32)], 1); return m
def put(img, text, xy, scale, col=(255, 255, 255)):
    for c, t in (((0, 0, 0), 5), (col, 2)): cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, c, t, cv2.LINE_AA)
ov = im.copy(); rng = np.random.default_rng(3)
for k, sh in enumerate(d['shapes'], 1):
    m = mask(sh); cv2.polylines(ov, [np.round(np.array(sh['points'])).astype(np.int32)], True, tuple(int(x) for x in rng.integers(60, 255, 3)), 3)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3); y, x = np.unravel_index(dt.argmax(), dt.shape); s = 1.0 if k > 9 else 1.2; (tw, th), _ = cv2.getTextSize(str(k), cv2.FONT_HERSHEY_SIMPLEX, s, 2); put(ov, str(k), (int(x - tw / 2), int(y + th / 2)), s, (0, 255, 255))
cv2.imwrite(f'output/review_{name}_overview.png', ov)
order = sorted(range(len(d['shapes'])), key=lambda i: (d['shapes'][i]['label'], i)); T = 150; cols = 8; rows = -(-len(order) // cols); sheet = np.full((rows * (T + 46), cols * T, 3), 255, np.uint8)
for n, i in enumerate(order):
    sh = d['shapes'][i]; m = mask(sh); ys, xs = np.where(m); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; pad = 8
    crop = im[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad].copy(); cm = cv2.dilate(m, np.ones((3, 3), np.uint8)) - m; cm = cm[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]; crop[cm > 0] = (0, 255, 0)
    s = min((T - 4) / crop.shape[1], (T - 4) / crop.shape[0]); crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); r, c = divmod(n, cols); oy, ox = r * (T + 46), c * T
    sheet[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop; put(sheet, str(i + 1), (ox + 3, oy + 22), 0.7, (0, 255, 255))
    lab = sh['label'].split('_', 1)[1].replace('_', ' ') if '_' in sh['label'] else sh['label']; conf = sh['description'].split()[-2] if sh.get('description') else ''
    cv2.putText(sheet, lab[:24], (ox + 3, oy + T + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA); cv2.putText(sheet, f'conf {conf}', (ox + 3, oy + T + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
cv2.imwrite(f'output/review_{name}_sheet.png', sheet); print(f'{len(d["shapes"])} polygons -> output/review_{name}_overview.png and _sheet.png')
