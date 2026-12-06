# Strip cutter: the same one-class cutter, trained on ROW STRIPS of the v3 training pictures: the band between two neighbouring row boundaries (found from the label outlines' tops and bottoms, grid_math.row_bounds),
# plus a quarter row of context above and below, over the tower's width. At test time (notebooks/scanline.ipynb) the boundaries come from a first whole-tower pass and the strips are cut the same way, from the bottom of the tower to the top.
# Why: running the v3 cutter (trained on whole towers) on strips was worse than on the whole picture (5 real towers); the SAHI paper (arXiv 2202.06934) reports that fine-tuning on slices adds to the gain of slicing at test time.
# A piece taller than the band (window, arch, fence) is cut by the strip edges and labelled with its clipped part: the model learns "continues here", and the notebook stitches those parts back together (grid_math.stitch).
# Run from the repo root:  .venv/bin/python scripts/train_strips.py        (builds yolo_cutter_strips from yolo_cutter_v3, then trains; BUILD_ONLY=1 builds only)
# Writes only yolo_cutter_strips/ and runs/.../digital_cutter_strips; the v3 baseline is read, never written. Starts from the v3 cutter weights.
import os, sys, random, shutil
import cv2, numpy as np
sys.path.insert(0, '.')
from grid_math import row_bounds
PER_IMAGE, MARGIN, CTX, MIN_AREA, MIN_BAND = 6, 20, 0.25, 100, 0.6   # strips kept per picture (random); tower margin in px; context above and below in rows; smallest clipped piece kept, px; thinnest band cut, in rows (a tile's 0.33 row is not a band)
random.seed(0)

def polys_of(path, h, w):
    """YOLO-seg label file -> list of (n, 2) polygons in pixels."""
    out = []
    for ln in open(path).read().split('\n'):
        v = ln.split()
        if len(v) >= 7: out.append(np.array(v[1:], float).reshape(-1, 2) * [w, h])
    return out

def strips_of(im, polys):
    """-> list of (strip picture, [clipped polygons in strip pixels], (y0, y1) of the strip in the picture). Row height = median label height (most pieces are one row tall; a proxy, since the pitch of a training picture is not stored).
    Bands are cut between the row boundaries of the labels. A piece cut by a strip edge is labelled with its clipped part."""
    h, w = im.shape[:2]; P = np.vstack(polys); x0, x1 = int(max(P[:, 0].min() - MARGIN, 0)), int(min(P[:, 0].max() + MARGIN, w))
    rowh = float(np.median([np.ptp(p[:, 1]) for p in polys]))
    if rowh < 8: return []   # labels too small to trust
    bd = row_bounds([(p[:, 1].min(), p[:, 1].max()) for p in polys], rowh)
    if len(bd) < 2: return []
    masks = []
    for p in polys: m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1); masks.append(m)
    out = []
    for lo, hi in zip(bd[:-1], bd[1:]):
        if hi - lo < MIN_BAND * rowh: continue
        a, b = int(max(lo - CTX * rowh, 0)), int(min(hi + CTX * rowh, h)); crop = im[a:b, x0:x1]; lab = []
        for m in masks:
            c = m[a:b, x0:x1]
            if c.sum() < MIN_AREA: continue
            cn = max(cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea); cn = cv2.approxPolyDP(cn, 1.2, True)[:, 0]
            if len(cn) >= 3: lab.append(cn.astype(float))
        if len(lab) >= 2: out.append((crop, lab, (a, b)))
    return out

def build(src='yolo_cutter_v3', dst='yolo_cutter_strips'):
    assert os.path.isdir(src), f'{src} is missing, nothing was written'
    shutil.rmtree(dst, ignore_errors=True); n = {}
    for split in ('train', 'val'):
        os.makedirs(f'{dst}/{split}/images'); os.makedirs(f'{dst}/{split}/labels'); n[split] = 0
        for name in sorted(os.listdir(f'{src}/{split}/images')):
            im = cv2.imread(f'{src}/{split}/images/{name}'); stem = os.path.splitext(name)[0]; lp = f'{src}/{split}/labels/{stem}.txt'
            if im is None or not os.path.exists(lp): continue   # not an image / no label: skip
            polys = polys_of(lp, *im.shape[:2])
            if not polys: continue
            S = strips_of(im, polys); random.shuffle(S)
            for k, (crop, lab, _) in enumerate(S[:PER_IMAGE]):
                ch, cw = crop.shape[:2]; cv2.imwrite(f'{dst}/{split}/images/{stem}_s{k}.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 100])   # v3 pictures are already enhanced: no enhance() here
                open(f'{dst}/{split}/labels/{stem}_s{k}.txt', 'w').write('\n'.join('0 ' + ' '.join(f'{x / cw:.5f} {y / ch:.5f}' for x, y in p) for p in lab)); n[split] += 1
    open(f'{dst}/data.yaml', 'w').write(f'path: {os.path.abspath(dst)}\ntrain: train/images\nval: val/images\nnames:\n  0: brick\n'); print('built', dst, n, flush=True); return n

if __name__ == '__main__':
    start = 'runs/segment/runs/digital_cutter_v3/weights/best.pt'; assert os.path.exists(start), f'{start} (the start weights) is missing'
    build()
    if os.environ.get('BUILD_ONLY'): sys.exit(0)
    from ultralytics import YOLO
    YOLO(start).train(data='yolo_cutter_strips/data.yaml', epochs=12, imgsz=1024, batch=8, project='runs', name='digital_cutter_strips', exist_ok=True)   # 12 epochs: a fine-tune of v3, not a from-scratch run
