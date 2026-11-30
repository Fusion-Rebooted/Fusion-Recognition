# Single-brick photo labels: every box says "brick" (the detector only needs "where"). This writes a COPY of each label file
# with the part number as the label, taken from the photo's element id (file name 4109995_IMG_7641 -> element 4109995 -> part 3004).
# Originals in labeling/labels/ are not touched; the copies go to labeling/labels_partnum/. Run from the repo root:
#   .venv/bin/python scripts/relabel_bricks.py
import csv, glob, json, os, collections

SRC, OUT = 'labeling/labels', 'labeling/labels_partnum'
part = {r['element_id']: r['part_num'] for r in csv.DictReader(open('data/element_map.csv', encoding='utf-8'))}
os.makedirs(OUT, exist_ok=True); count = collections.Counter(); bad = []
for f in sorted(glob.glob(f'{SRC}/*.json')):
    d = json.load(open(f)); elem = os.path.basename(f).split('_')[0]
    es = [elem if s['label'] == 'brick' else s['label'] for s in d['shapes']]   # the 20 window photos already carry an element id per box
    if any(e not in part for e in es): bad.append((os.path.basename(f), es)); continue   # all or nothing per file
    for s, e in zip(d['shapes'], es): s['label'], s['description'] = part[e], f'element {e}'; count[part[e]] += 1
    json.dump(d, open(f'{OUT}/{os.path.basename(f)}', 'w'), indent=2)
print(f'{sum(count.values())} boxes relabelled in {len(glob.glob(OUT + "/*.json"))} files -> {OUT}/')
print('boxes per part:', dict(sorted(count.items())))
if bad: print(f'SKIPPED {len(bad)} files with an unknown element id (no copy written):', bad[:10])
