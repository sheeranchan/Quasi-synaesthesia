#!/usr/bin/env python3
"""Display live YOLO predictions from RealSense D435i and D455 color streams."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import time

WEIGHTS = Path.home() / "quasi-synnaethesia/yolo/runs/detetion/weights/best.pt"
SIDE_WEIGHTS = WEIGHTS.parents[2] / "d435i_detect/weights/best.pt"
WINDOW = "RealSense YOLO"


def load_model(path, task):
    from ultralytics import YOLO

    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{task} checkpoint not found: {path}")
    model = YOLO(str(path))
    if model.task != task:
        raise ValueError(f"{path} is a {model.task} checkpoint; expected {task}.")
    return model


def select_cameras(devices, serials):
    if serials:
        missing = [serial for serial in serials if serial not in devices]
        if missing:
            raise RuntimeError(f"Camera serials not found: {', '.join(missing)}. Check --list.")
        return {serial: devices[serial] for serial in serials}

    selected = {}
    for model in ("D435i", "D455"):
        matches = [serial for serial, name in devices.items() if model.lower() in name.lower()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {model}, found {len(matches)}. Use --list and --serial.")
        serial = matches[0]
        selected[serial] = devices[serial]
    return selected


def start_color(rs, context, serial, args):
    pipeline = rs.pipeline(context)
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    try:
        pipeline.start(config)
    except RuntimeError as error:
        raise RuntimeError(
            f"Could not start color stream for {serial} at "
            f"{args.width}x{args.height}@{args.fps}: {error}"
        ) from error
    return pipeline


def show_detections(args, rs, context, cameras, models, cv2, np):
    with ExitStack() as stack:
        streams = {}
        for serial, name in cameras.items():
            pipeline = start_color(rs, context, serial, args)
            stack.callback(pipeline.stop)
            streams[serial] = pipeline
            print(f"Streaming {name} [{serial}]", flush=True)

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        stack.callback(cv2.destroyAllWindows)
        cv2.resizeWindow(WINDOW, min(args.width * len(streams), 1280), args.height)
        print("Press q or Esc to quit.", flush=True)
        panels = {
            serial: np.zeros((args.height, args.width, 3), dtype=np.uint8)
            for serial in streams
        }
        last_frame = dict.fromkeys(streams, None)
        while True:
            updated = []
            for serial, pipeline in streams.items():
                frames = pipeline.poll_for_frames()
                color = frames.get_color_frame() if frames else None
                if color:
                    updated.append((serial, np.asanyarray(color.get_data()).copy()))
                    last_frame[serial] = time.monotonic()

            if updated:
                for serial, image in updated:
                    result = models[serial].predict(
                        image, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False,
                    )[0]
                    panels[serial] = result.plot()

            now = time.monotonic()
            display = []
            for serial, panel in panels.items():
                seen = last_frame[serial]
                waiting = seen is None or now - seen > 3
                view = panel.copy()
                name = f"{cameras[serial]} [{serial}]"
                caption = f"{name} | waiting for frames" if waiting else name
                cv2.rectangle(view, (0, 0), (view.shape[1], 31), (0, 0, 0), -1)
                cv2.putText(view, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.53, (255, 255, 255), 1, cv2.LINE_AA)
                display.append(view)
            cv2.imshow(WINDOW, np.hstack(display))
            key = cv2.waitKey(1 if updated else 10) & 0xff
            if key in (ord("q"), 27):
                return
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
            except cv2.error:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", "--overhead-weights", type=Path,
                        default=WEIGHTS.parents[2] / "d455_obb/weights/best.pt")
    parser.add_argument("--side-weights", type=Path, default=SIDE_WEIGHTS)
    parser.add_argument("--list", action="store_true", help="List RealSense names and serials")
    parser.add_argument("--serial", action="append", help="Select a camera by serial; repeat for both")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--device", help="YOLO device, e.g. cpu or 0")
    args = parser.parse_args()
    if min(args.width, args.height, args.fps, args.imgsz) <= 0:
        parser.error("Stream dimensions, FPS, and inference image size must be positive.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1.")

    try:
        import pyrealsense2 as rs

        context = rs.context()
        devices = {
            dev.get_info(rs.camera_info.serial_number): dev.get_info(rs.camera_info.name)
            for dev in context.query_devices()
        }
        if args.list:
            for serial, name in devices.items():
                print(f"{serial}  {name}")
            if not devices:
                print("No RealSense cameras visible to this process.")
            return

        cameras = select_cameras(devices, args.serial)
        import cv2
        import numpy as np

        models = {}
        for serial, name in cameras.items():
            side = "d435i" in name.casefold()
            path, task = (args.side_weights, "detect") if side else (args.weights, "obb")
            models[serial] = load_model(path, task)
            print(f"{name}: {path} ({task})", flush=True)
        show_detections(args, rs, context, cameras, models, cv2, np)
    except KeyboardInterrupt:
        return
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
