#!/usr/bin/env bash
# Retrain the three factory models on the current dataset, then export the two COCO models the dashboard lists.
# Run from the project root:  bash train/train_all.sh
# Do not regenerate the dataset while this runs.
PY=train/.venv/Scripts/python.exe
rm -f train/dataset/labels/*.cache
for m in yolov10n yolov8n yolo11n; do
  "$PY" train/train.py "$m" > "train/runs/train_$m.log" 2>&1
done
"$PY" -c "
import shutil
from ultralytics import YOLO
for m in ('yolov8n', 'yolo11n'):
    p = YOLO(m + '.pt').export(format='onnx', imgsz=640, opset=17, simplify=True)
    shutil.copy(p, 'dashboard/models/coco_' + m + '.onnx')
    print('RESULT coco', m)
" > train/runs/export_coco.log 2>&1
grep -ah "RESULT mAP\|RESULT exported\|RESULT coco\|Error" train/runs/train_yolov10n.log train/runs/train_yolov8n.log train/runs/train_yolo11n.log train/runs/export_coco.log
