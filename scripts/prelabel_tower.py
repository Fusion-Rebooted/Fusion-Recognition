# Pre-label ONE real tower: cut the pieces, name each by the recognizer (part + colour) and write boxes in the tower labeler's format,
# so you only fix the wrong ones. Run from the repo root:
#   .venv/bin/python scripts/prelabel_tower.py "image copy 3.png"
# Then: sh scripts/label_towers.sh   (opens X-AnyLabeling: drag box corners to resize, drag inside to move, pick the class from the list, Delete removes a box;
# the guess is in each box's description; class numbers are on labeling/brick_sheet.png).
# Writes labeling/towers/<name>.png (the photo at 1000 px wide, the frame the boxes are in) and labeling/tower_labels/<name>.json.
import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.getcwd())   # tower_pipeline.py lives in the repo root, not in scripts/
from tower_pipeline import *

name = sys.argv[1] if len(sys.argv) > 1 else 'image copy 3.png'
out_img, out_json = f'labeling/towers/{os.path.splitext(name)[0]}.png', f'labeling/tower_labels/{os.path.splitext(name)[0]}.json'
assert not os.path.exists(out_json), f'{out_json} exists: that is hand work, delete it yourself if you want to start over'
os.makedirs('labeling/tower_labels', exist_ok=True)

classes = open('labeling/tower_classes.txt').read().split()   # 05_3009_Tan -> (3009, Tan)
by = {(c.split('_')[1], ' '.join(c.split('_')[2:])): c for c in classes}
base, _, im = load_photo(f'real/{name}'); fg = foreground(im, base)
ms = [m for _, m in piece_masks(cleanup(separate(im, fg)))]
res = recognize_masks(im, ms); cal, cname = colour_model(), colour_names()
cores = [core_colour(im, m) for m in ms]; shift, _ = white_shift(cores, cal)
shapes, labelled, kept = [], 0, []
def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - max(w, 0) * max(h, 0))
for m, (part, sim, _, _), core in zip(ms, res, cores):
    ys, xs = np.where(m); x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    if any(iou((x0, y0, x1, y1), k) > 0.6 for k in kept): continue   # one brick cut twice -> one box
    kept.append((x0, y0, x1, y1))
    colour = cname.get(gauss_colour(core + shift, cal)[2], '')   # nearest colour even if 'unknown', like the facade notebook
    cls = by.get((part, colour), 'unknown'); labelled += cls != 'unknown'
    # X-AnyLabeling rectangle = 4 corners (same keys as labeling/labels/*.json), so its box tool can move and resize it
    shapes.append(dict(label=cls, score=None, points=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], group_id=None, description=f'guess {part} {colour} sim {sim:.2f}', difficult=False, shape_type='rectangle', flags={}, review_status='pending'))
cv2.imwrite(out_img, im[..., ::-1])
json.dump(dict(version='4.3.3', flags={}, checked=False, shapes=shapes, imagePath=os.path.relpath(out_img, 'labeling/tower_labels'), imageData=None, imageHeight=im.shape[0], imageWidth=im.shape[1]), open(out_json, 'w'), indent=2)
print(f'{len(shapes)} boxes, {labelled} with a class, {len(shapes) - labelled} marked unknown (no class for that part + colour) -> {out_json}')
