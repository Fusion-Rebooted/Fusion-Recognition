#!/bin/sh
cd "$(dirname "$0")/.."   # run from repo root wherever called from
# Tower labeler = X-AnyLabeling (move/resize boxes, pick a class from labeling/tower_classes.txt). Photos: labeling/towers/, boxes saved to labeling/tower_labels/.
# Pre-fill a photo first with: .venv/bin/python scripts/prelabel_tower.py "<name in real/>"
# (The old tk labeler, scripts/tower_labeler.py, cannot move or resize boxes and needs labeling/thumbs/.)
exec .venv-label/bin/xanylabeling --filename labeling/towers --output labeling/tower_labels --labels labeling/tower_classes.txt --nodata --autosave --no-auto-update-check
