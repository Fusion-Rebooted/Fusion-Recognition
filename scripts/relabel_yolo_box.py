# The box detector's data (yolo_box/) calls every box class 0 = "brick". This builds yolo_box_parts/ where every box is its PART NUMBER
# (class = the piece), taken from the photo's file name (13965_5_6058093_IMG_7330 -> part 13965). yolo_box/ is not touched; images are symlinked, not copied.
# The 60607 (pane) photos show a window 60594 around the pane: two boxes, the bigger one is the window, the smaller the pane.
# Run from the repo root:   .venv/bin/python scripts/relabel_yolo_box.py
import os, glob, collections

SRC, OUT = 'yolo_box', 'yolo_box_parts'
parts = sorted({os.path.basename(f).split('_')[0] for s in ('train', 'val') for f in glob.glob(f'{SRC}/{s}/labels/*.txt')})
idx = {p: i for i, p in enumerate(parts)}; count = collections.Counter()
for split in ('train', 'val'):
    os.makedirs(f'{OUT}/{split}/images', exist_ok=True); os.makedirs(f'{OUT}/{split}/labels', exist_ok=True)
    for f in sorted(glob.glob(f'{SRC}/{split}/labels/*.txt')):
        stem = os.path.basename(f)[:-4]; part = stem.split('_')[0]; rows = [l.split() for l in open(f).read().splitlines() if l.strip()]
        if len(rows) == 2 and part == '60607': rows.sort(key=lambda r: float(r[3]) * float(r[4]), reverse=True); names = ['60594', '60607']   # window, then pane
        else:
            assert len(rows) == 1, f'{f}: {len(rows)} boxes, do not know which part each one is'
            names = [part]
        open(f'{OUT}/{split}/labels/{stem}.txt', 'w').write(''.join(f'{idx[n]} {" ".join(r[1:])}\n' for n, r in zip(names, rows)))
        for n in names: count[n] += 1
        img = glob.glob(f'{SRC}/{split}/images/{stem}.*'); assert len(img) == 1, f'{stem}: image not found'
        link = f'{OUT}/{split}/images/{os.path.basename(img[0])}'
        if not os.path.lexists(link): os.symlink(os.path.abspath(img[0]), link)
open(f'{OUT}/data.yaml', 'w').write(f'path: {os.path.abspath(OUT)}\ntrain: train/images\nval: val/images\nnames:\n' + ''.join(f'  {i}: "{p}"\n' for i, p in enumerate(parts)))
print(f'{len(parts)} classes, {sum(count.values())} boxes -> {OUT}/ (data.yaml written)'); print('boxes per part:', dict(sorted(count.items())))
