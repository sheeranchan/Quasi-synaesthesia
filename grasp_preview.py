#!/usr/bin/env python3
"""Preview a YOLO grasp candidate with aligned RealSense depth. Sends no robot commands."""

import argparse
from contextlib import ExitStack
import json
import runpy
from pathlib import Path

from realsense_yolo import SIDE_WEIGHTS, load_model

PNP = Path.home() / "pnpDemo"
CALIBRATED_D455 = "341222300363"
WEIGHTS = Path.home() / "quasi-synnaethesia/yolo/runs/d455_obb/weights/best.pt"


def metal_surface_samples(corners, depth, depth_scale, np):
    """Select the closest consistent 5x5 patch near the box center."""
    center = corners.mean(axis=0)
    horizontal = (corners[1] - corners[0]) * 0.18
    vertical = (corners[3] - corners[0]) * 0.18
    patches = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x, y = np.rint(center + i * horizontal + j * vertical).astype(int)
            if not (2 <= x < depth.shape[1] - 2 and 2 <= y < depth.shape[0] - 2):
                continue
            patch = depth[y-2:y+3, x-2:x+3]
            values = patch[patch > 0] * depth_scale
            if values.size >= 15 and np.ptp(values) <= .012:
                patches.append(values)
    if not patches:
        raise ValueError("No consistent depth patch near the metal block center.")
    return min(patches, key=np.median)


def grasp_candidate(corners, depth, depth_scale, deproject, np, cv2, *,
                    metal_surface=False, plastic_cup=False):
    center = corners.mean(axis=0)
    # Sample only the middle half of the detection to reduce table/edge pixels.
    inner = np.rint(center + 0.5 * (corners - center)).astype(np.int32)
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, inner, 1)
    if metal_surface:
        samples = metal_surface_samples(corners, depth, depth_scale, np)
    else:
        samples = depth[(mask != 0) & (depth > 0)] * depth_scale
    if samples.size < 10:
        raise ValueError("Too few valid depth samples in the detection.")
    if plastic_cup:
        # Depth through the cup opening can include the interior or table.
        # Estimate the nearer surface while downweighting isolated near pixels.
        z = float(np.percentile(samples, 25))
    else:
        near, far = np.percentile(samples, [10, 90])
        if (far - near) * 1000 > 20 + 1e-9:
            raise ValueError("Depth inside the box varies by more than 20 mm.")
        z = float(np.median(samples))
    mids = (corners + np.roll(corners, -1, axis=0)) / 2
    points = np.array([deproject(pixel.tolist(), z) for pixel in mids])
    spans = [np.linalg.norm(points[i + 2] - points[i]) for i in range(2)]
    axis = min(range(2), key=spans.__getitem__)
    return {
        "center_camera_m": deproject(center.tolist(), z),
        "estimated_short_span_mm": round(float(spans[axis]) * 1000, 2),
        "jaw_axis_pixels": mids[[axis, axis + 2]].tolist(),
        "depth_samples": int(samples.size),
    }


def find_camera(cameras, model_name):
    matches = [serial for serial, name in cameras.items() if model_name.casefold() in name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {model_name}; found {len(matches)}. Check camera enumeration.")
    return matches[0]


def calibrated_cube_poses(cfg, planner, point, corners, deproject, np):
    heading = planner["cube_heading"](
        corners, np.asarray(point), cfg["right_base_from_color"],
        lambda pixel: deproject(pixel, 1.0),
    )
    if heading is None:
        raise ValueError("Cube heading could not be projected consistently.")
    above, grasp, *_ = planner["plan_pick_and_place"](cfg, point, heading)
    lift = grasp.copy()
    lift[2] += 0.010
    planner["check_workspace"](cfg, lift, "10 mm trial lift")
    return {"right_base_approach_tcp": above.tolist(),
            "right_base_grasp_tcp": grasp.tolist(),
            "right_base_trial_lift_tcp": lift.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="Planning camera serial (default: auto-select D455)")
    parser.add_argument("--monitor-serial", help="Side camera serial (auto-select D435i in default dual mode)")
    parser.add_argument("--class-name", required=True, help="Class name from the trained model")
    parser.add_argument("--weights", "--overhead-weights", type=Path, default=WEIGHTS)
    parser.add_argument("--side-weights", type=Path, default=SIDE_WEIGHTS)
    parser.add_argument("--calibration", type=Path, help="Optional pnpDemo cube calibration JSON")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs
        model = load_model(args.weights, "obb")
        if model.task != "obb" or args.class_name not in model.names.values():
            parser.error(f"Expected OBB weights and a class in {list(model.names.values())}")
        context = rs.context()
        cameras = {
            device.get_info(rs.camera_info.serial_number): device.get_info(rs.camera_info.name)
            for device in context.query_devices()
        }
        use_default_pair = args.serial is None
        planning_serial = args.serial or find_camera(cameras, "D455")
        planner = calibration = None
        if args.calibration:
            if planning_serial != CALIBRATED_D455 or args.class_name != "beige_cube":
                raise ValueError("This calibration is for beige_cube and D455 serial " + CALIBRATED_D455)
            planner = runpy.run_path(str(PNP / "grasp_beige_cube.py"))
            calibration = planner["load_config"](args.calibration.expanduser())
            print("Loaded taught cube calibration. Keep the left arm at its calibrated camera pose.",
                  flush=True)
        side_serial = args.monitor_serial
        if side_serial is None and use_default_pair:
            side_serial = find_camera(cameras, "D435i")
        side_model = load_model(args.side_weights, "detect") if side_serial else None
        if planning_serial == side_serial:
            raise ValueError("Choose different serials for planning and side monitoring.")
        if any(serial not in cameras for serial in (planning_serial, side_serial) if serial):
            raise ValueError("Requested RealSense serial was not found.")
        pipeline = rs.pipeline(context)
        config = rs.config()
        config.enable_device(planning_serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        with ExitStack() as cleanup:
            profile = pipeline.start(config)
            cleanup.callback(pipeline.stop)
            side = None
            if side_serial:
                side = rs.pipeline(context)
                side_config = rs.config()
                side_config.enable_device(side_serial)
                side_config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                side.start(side_config)
                cleanup.callback(side.stop)
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            align = rs.align(rs.stream.color)
            window = "YOLO grasp preview"
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            print("Press P to print a valid grasp candidate, Q or Esc to quit.", flush=True)
            try:
                while True:
                    frames = align.process(pipeline.wait_for_frames(2000))
                    color = frames.get_color_frame()
                    depth = frames.get_depth_frame()
                    if not color:
                        continue
                    intrinsics = color.profile.as_video_stream_profile().get_intrinsics()

                    def deproject(pixel, z):
                        return rs.rs2_deproject_pixel_to_point(intrinsics, pixel, z)

                    image = np.asanyarray(color.get_data())
                    result = model.predict(image, imgsz=320, conf=args.conf, verbose=False)[0]
                    overlay = result.plot()
                    boxes = result.obb
                    candidates = [
                        i for i, cls in enumerate(boxes.cls.tolist())
                        if model.names[int(cls)] == args.class_name
                    ]
                    plan = None
                    detail = ""
                    if not candidates:
                        status, tint = "not detected", (80, 90, 255)
                    elif len(candidates) > 1:
                        status, tint = f"{len(candidates)} matches (ambiguous)", (0, 215, 255)
                    else:
                        i = candidates[0]
                        confidence = float(boxes.conf[i])
                        status, tint = f"detected ({confidence:.0%})", (100, 245, 120)
                        if not depth:
                            detail = "Grasp preview unavailable: no aligned depth"
                        else:
                            try:
                                plan = grasp_candidate(
                                    boxes.xyxyxyxy[i].cpu().numpy(),
                                    np.asanyarray(depth.get_data()), scale, deproject, np, cv2,
                                    metal_surface=args.class_name == "metal_block",
                                    plastic_cup=args.class_name == "plastic_cup",
                                )
                            except ValueError as error:
                                detail = f"Grasp preview unavailable: {error}"
                            else:
                                a, b = (tuple(p) for p in np.rint(plan["jaw_axis_pixels"]).astype(int))
                                cv2.line(overlay, a, b, (0, 255, 255), 2)
                                detail = f"Estimated jaw span: {plan['estimated_short_span_mm']:.1f} mm"
                    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 56), (18, 18, 18), -1)
                    cv2.putText(overlay, f"{args.class_name}: {status}", (9, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.61, tint, 2, cv2.LINE_AA)
                    cv2.putText(overlay, detail or "P: print candidate | Q / Esc: quit", (9, 44),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
                    if side is not None:
                        side_frames = side.poll_for_frames()
                        side_color = side_frames.get_color_frame() if side_frames else None
                        if side_color:
                            frame = np.asanyarray(side_color.get_data())
                            side_image = side_model.predict(frame, imgsz=320, conf=args.conf,
                                                            verbose=False)[0].plot()
                        else:
                            side_image = np.zeros_like(overlay)
                        side_caption = ("D435i side view | watch object relative to jaws"
                                        if side_color else "Side view | waiting for frame")
                        cv2.rectangle(side_image, (0, 0), (side_image.shape[1], 30), (18, 18, 18), -1)
                        cv2.putText(side_image, side_caption, (9, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.53, (235, 235, 235), 1, cv2.LINE_AA)
                        overlay = np.hstack((overlay, side_image))
                    cv2.imshow(window, overlay)
                    key = cv2.waitKey(1) & 0xff
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p") and plan:
                        output = {"class": args.class_name, "confidence": confidence,
                                  "trial_lift_mm": 10, **plan}
                        if calibration is not None:
                            try:
                                output.update(calibrated_cube_poses(
                                    calibration, planner, plan["center_camera_m"],
                                    boxes.xyxyxyxy[i].cpu().numpy(), deproject, np,
                                ))
                            except ValueError as error:
                                output["calibration_error"] = str(error)
                        print(json.dumps(output, indent=2), flush=True)
                    try:
                        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
            finally:
                cv2.destroyAllWindows()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
