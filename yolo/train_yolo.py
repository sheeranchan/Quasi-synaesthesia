#!/usr/bin/env python3
"""Train a YOLO detector against an audited per-camera dataset."""

import argparse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data.yaml"
RUNS = ROOT / "runs"
RUN_NAME = "detetion"  # Preserve the path used by the RealSense viewer.


def audit_dataset(data_file, task):
    import yaml

    data = yaml.safe_load(data_file.read_text())
    names = data["names"]
    coordinate_count = 8 if task == "obb" else 4
    image_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    for split in ("train", "val"):
        image_dir = data_file.parent / data[split]
        label_dir = data_file.parent / "labels" / split
        counts = Counter()
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in image_suffixes:
                continue
            label = label_dir / image.with_suffix(".txt").name
            if not label.is_file():
                raise ValueError(f"Missing label for {image.name}: {label}")
            expected = image.stem.rsplit("_", 1)[0].casefold()
            class_names = set()
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                class_id, *corners = line.split()
                if (not class_id.isdecimal() or int(class_id) not in names
                        or len(corners) != coordinate_count
                        or not all(0 <= float(value) <= 1 for value in corners)):
                    raise ValueError(f"Invalid {task} label row in {label}: {line}")
                class_names.add(names[int(class_id)].casefold())
                counts[names[int(class_id)]] += 1
            if expected in {name.casefold() for name in names.values()} and expected not in class_names:
                raise ValueError(f"{label.name} expects {expected}, has {sorted(class_names)}")
        missing = set(names.values()) - counts.keys()
        if missing:
            raise ValueError(f"{split} is missing labels for: {', '.join(sorted(missing))}")
        print(f"{split}: " + ", ".join(f"{name}={counts[name]}" for name in names.values()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Starting weights or model YAML")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--task", choices=("obb", "detect"), default="obb")
    parser.add_argument("--degrees", type=float, help="Rotation augmentation (default: 45 for OBB, 0 for detect)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="GPU index or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=RUN_NAME, help="Run directory name under yolo/runs")
    parser.add_argument("--check-data", action="store_true", help="Audit labels without training")
    args = parser.parse_args()
    try:
        audit_dataset(args.data.expanduser().resolve(), args.task)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    if args.check_data:
        return

    from ultralytics import YOLO

    starting_model = args.model or ("yolo11n-obb.pt" if args.task == "obb" else "yolo11n.pt")
    model = YOLO(starting_model)
    if model.task != args.task:
        parser.error(f"--model has task {model.task}, expected {args.task}")
    degrees = args.degrees if args.degrees is not None else (45.0 if args.task == "obb" else 0.0)
    model.train(
        data=str(args.data.expanduser().resolve()), epochs=args.epochs, patience=30, imgsz=args.imgsz,
        batch=args.batch, device=args.device, seed=42, workers=args.workers,
        project=str(RUNS), name=args.name, exist_ok=False,
        degrees=degrees, translate=0.10, scale=0.20, fliplr=0.5, mosaic=0.0,
    )
    print(f"Best weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
