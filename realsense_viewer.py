#!/usr/bin/env python3
"""Show raw color feeds from the RealSense D435i and D455 side by side."""

import argparse
from contextlib import ExitStack
import time

from realsense_yolo import select_cameras, start_color

WINDOW = "RealSense color viewer"


def run_viewer(args, rs, context, cameras, cv2, np):
    with ExitStack() as cleanup:
        streams = {}
        for serial, name in cameras.items():
            pipeline = start_color(rs, context, serial, args)
            cleanup.callback(pipeline.stop)
            streams[serial] = pipeline
            print(f"Streaming {name} [{serial}]")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cleanup.callback(cv2.destroyAllWindows)
        cv2.resizeWindow(WINDOW, min(args.width * len(streams), 1280), args.height)
        print("Press q or Esc to quit.", flush=True)

        empty = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        latest = {}
        while True:
            panels = []
            now = time.monotonic()
            for serial, pipeline in streams.items():
                frames = pipeline.poll_for_frames()
                frame = frames.get_color_frame() if frames else None
                if frame:
                    latest[serial] = (now, np.asanyarray(frame.get_data()).copy())
                received, image = latest.get(serial, (float("-inf"), empty))
                waiting = now - received > 3
                panel = empty.copy() if waiting else image.copy()
                caption = f"{cameras[serial]} [{serial}]"
                if waiting:
                    caption += " | waiting for frames"
                cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, 31), (0, 0, 0), -1)
                cv2.putText(panel, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.53, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            cv2.imshow(WINDOW, np.hstack(panels))
            key = cv2.waitKey(15) & 0xff
            if key in (ord("q"), 27):
                return
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                return
            if visible < 1:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available cameras and serials")
    parser.add_argument("--serial", action="append", help="Select a serial; repeat for two cameras")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("Width, height and FPS must be positive.")

    try:
        import pyrealsense2 as rs

        context = rs.context()
        devices = {
            device.get_info(rs.camera_info.serial_number): device.get_info(rs.camera_info.name)
            for device in context.query_devices()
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

        run_viewer(args, rs, context, cameras, cv2, np)
    except KeyboardInterrupt:
        return
    except (ImportError, OSError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
