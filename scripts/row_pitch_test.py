# Does the horizontal-seam rhythm alone give the stud pitch? Prints grid_math.row_pitch for the 5 real towers with three kinds of edge picture, next to the pitch the solver ended at.
# Run from the repo root:  .venv/bin/python scripts/row_pitch_test.py      (no models needed, only the cut-out photos and labels)
import os, sys, json
sys.path.insert(0, '.')
import cv2, numpy as np
from grid_math import row_pitch
from enhance import enhance
SOLVER = {'test__p10_br__IMG_1778': 36.5, 'test__p10_br__IMG_1782': 41.8, 'test__p10_br__IMG_1786': 51.6, 'image copy 3': 38.7, 'test__p11_bl__IMG_1796': 41.2}   # pitch the solver ended at (notebook run before the start-pitch fix, cutter v3, copied by hand)
print(f"{'tower':24} | {'grey':>16} | {'enhance, grey':>16} | {'enhance, Lab':>16} | solver     (each: pitch, diff, score)")
for nm, ref in SOLVER.items():
    im = cv2.imread(f'labeling/towers/{nm}.png'); sh = json.load(open(f'labeling/tower_labels/{nm}.json'))['shapes']
    im[int(max(np.array(s['points'])[:, 1].max() for s in sh)) + 5:] = 255   # plate painted white, as the notebook's load()
    tower = (~(im >= 250).all(2)).astype(np.uint8); en = enhance(im)
    pics = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), cv2.cvtColor(en, cv2.COLOR_BGR2LAB)]; cells = []
    for pic in pics:
        r = row_pitch(pic, tower); cells.append(f'{r[0]:5.1f} {100 * (r[0] - ref) / ref:+4.0f}% {r[2]:.2f}' if r else '-')
    print(f'{nm:24} | ' + ' | '.join(f'{c:>16}' for c in cells) + f' | {ref:>5.1f}')
