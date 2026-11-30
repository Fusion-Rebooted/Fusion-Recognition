# Train the box detector with one class per PART (yolo_box_parts/, made by scripts/relabel_yolo_box.py). Same settings as the one-class run
# (runs/detect/runs/box: yolo11s, 60 epochs, imgsz 1024, batch 8), so the only change is the labels. Result: runs/box_parts/weights/best.pt
# Run from the repo root:   .venv/bin/python scripts/train_box_parts.py
from ultralytics import YOLO

YOLO('yolo11s.pt').train(data='yolo_box_parts/data.yaml', epochs=60, imgsz=1024, batch=8, project='runs', name='box_parts')
