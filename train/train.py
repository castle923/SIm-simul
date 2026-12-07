"""Train YOLOv10n on the dashboard-generated factory dataset and export ONNX for the dashboard.

Run:  train/.venv/Scripts/python.exe train/train.py [yolov10n|yolov8n|yolo11n]
Classes must stay in the same order as CLS in dashboard/index.html.
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
CLASSES = ["rack", "conveyor", "pallet", "box", "barrel", "cone", "person", "robot", "qr"]

if __name__ == "__main__":  # required on Windows: dataloader workers re-import this file
    data = ROOT / "dataset" / "data.yaml"
    data.write_text(
        f"path: {(ROOT / 'dataset').as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )
    n_train = len(list((ROOT / "dataset" / "images" / "train").glob("*.png")))
    assert n_train >= 100, f"only {n_train} training images: collect the dataset first"

    base = sys.argv[1] if len(sys.argv) > 1 else "yolov10n"
    assert base in ("yolov10n", "yolov8n", "yolo11n"), base
    run = "factory" if base == "yolov10n" else f"factory_{base}"  # v10n keeps the original names
    model = YOLO(f"{base}.pt")
    # fliplr off: the factory layout is not mirror-symmetric and it is free to render more data instead
    # Do not regenerate the dataset while this runs: labels are cached at start, so replaced images
    # silently mismatch them (seen as train loss rising every epoch, mAP50 0.85 -> 0.02).
    model.train(data=str(data), epochs=40, imgsz=640, batch=32, device=0, workers=4,
                fliplr=0.0, project=str(ROOT / "runs"), name=run, exist_ok=True)

    best = YOLO(str(ROOT / "runs" / run / "weights" / "best.pt"))
    metrics = best.val(data=str(data), imgsz=640, device=0)
    print(f"RESULT mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
    for i, c in enumerate(CLASSES):
        print(f"RESULT {c}: AP50={metrics.box.ap50[i]:.3f}" if i < len(metrics.box.ap50) else f"RESULT {c}: no val samples")

    # opset 17: readable by the onnxruntime-web version pinned in the dashboard
    onnx_path = best.export(format="onnx", imgsz=640, opset=17, simplify=True)
    out = ROOT.parent / "dashboard" / "models" / f"{run}.onnx"
    out.parent.mkdir(exist_ok=True)
    shutil.copy(onnx_path, out)
    print("RESULT exported", out, f"{out.stat().st_size / 1e6:.1f} MB")
