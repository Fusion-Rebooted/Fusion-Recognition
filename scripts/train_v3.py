# Cutter v3 and namer v3: the SAME images, labels, start weights and epochs as v2, only every image is passed through enhance() first.
# Run from the repo root:  python scripts/train_v3.py   (about 2 hours on one RTX 3060; the cutter first, then the namer)
# v3 is the baseline the other models are compared against, and this script writes over its folders: it refuses to run while the v3 weights exist unless you set FORCE=1 (back them up first).
import os, shutil, sys, cv2
sys.path.insert(0, '.')
from enhance import enhance
from ultralytics import YOLO
BASELINE = ['runs/segment/runs/digital_cutter_v3/weights/best.pt', 'runs/segment/runs/digital_namer_v3/weights/best.pt']
have = [w for w in BASELINE if os.path.exists(w)]
if have and not os.environ.get('FORCE'): sys.exit(f'refusing to run: {have} would be overwritten. Copy runs/segment/runs/digital_cutter_v3 and digital_namer_v3 somewhere safe, then run with FORCE=1.')
def build(src, dst):
    assert os.path.isdir(src), f'{src} is missing, nothing was deleted'
    shutil.rmtree(dst, ignore_errors=True); skipped = 0
    for split in ('train', 'val'):
        os.makedirs(f'{dst}/{split}/images'); shutil.copytree(f'{src}/{split}/labels', f'{dst}/{split}/labels')
        for n in os.listdir(f'{src}/{split}/images'):
            im = cv2.imread(f'{src}/{split}/images/{n}')
            if im is None: skipped += 1; continue   # not an image (a stray file): skip it instead of crashing with a half-built dataset
            cv2.imwrite(f'{dst}/{split}/images/{n}', enhance(im), [cv2.IMWRITE_JPEG_QUALITY, 100])   # 100: these are already JPEGs, do not lose more
    t = open(f'{src}/data.yaml').read().replace(os.path.abspath(src), os.path.abspath(dst)); open(f'{dst}/data.yaml', 'w').write(t); print('built', dst, f'({skipped} unreadable files skipped)', flush=True)
build('yolo_cutter_v2', 'yolo_cutter_v3'); build('yolo_digital_named', 'yolo_digital_named_v3')
YOLO('runs/segment/runs/digital_cutter/weights/best.pt').train(data='yolo_cutter_v3/data.yaml', epochs=30, imgsz=1024, batch=8, project='runs', name='digital_cutter_v3', exist_ok=True)
YOLO('runs/segment/runs/digital_cutter/weights/best.pt').train(data='yolo_digital_named_v3/data.yaml', epochs=50, imgsz=1024, batch=8, project='runs', name='digital_namer_v3', exist_ok=True)
