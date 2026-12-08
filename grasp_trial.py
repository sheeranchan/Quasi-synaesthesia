#!/usr/bin/env python3
"""Run an edge-aligned grasp and 50 mm trial lift on the calibrated right UR5e."""

import argparse
import json
import hashlib
from contextlib import ExitStack
from pathlib import Path

from realsense_yolo import SIDE_WEIGHTS, load_model
import runpy
import socket
import time

import numpy as np

PNP = Path.home() / "pnpDemo"
WEIGHTS = Path.home() / "quasi-synnaethesia/yolo/runs/d455_obb/weights/best.pt"
MAX_CLOSE = 191
FULLY_CLOSED_POS = 255
MAX_GRIPPER_SPEED = 255
MAX_CUP_BLIND_CLOSURE_STEPS = 9
MAX_CUBE_BLIND_CLOSURE_STEPS = 16
CUP_SQUARE_ASPECT_LIMIT = 1.10
FRONTAL_GAP_CLASSES = ("plastic_cup", "beige_cube")
CUP_SIDEWALL_DROP_M = 0.004
SIDE_WINDOW = "D435i lift verification"
NOMINAL_OPEN_MM = 85.0
MEASURED_GRASP_SPANS_MM = {"plastic_cup": 70.0, "nude_cracker": 35.0}
NUDE_CRACKER_HEIGHT_M = 0.005
NUDE_CRACKER_FORCE = 13
LIFT_M = 0.050
CRACKER_DEMO_LIFT_M = 0.005
OPEN_TOLERANCE = 5
MAX_FORCE_REGISTER = 255


def command_gripper(gripper, pos, force, check_camera, *, speed=1):
    check_camera()
    if pos == 0:
        fault, actual, go_to = (gripper.read(name) for name in ("FLT", "POS", "GTO"))
        state = gripper.read("OBJ") if go_to == 1 else None
        if fault:
            raise RuntimeError(f"Robotiq fault 0x{fault:02x} before opening.")
        if actual <= OPEN_TOLERANCE and state in (None, 3):
            print(f"Jaws already open (POS={actual}).", flush=True)
            return state, actual

    command = f"SET POS {pos} SPE {speed} FOR {force} GTO 1"
    if gripper.command(command) != "ack":
        raise RuntimeError("Gripper did not acknowledge the move.")
    deadline = time.monotonic() + 8
    previous = None
    repeats = 0
    readings = {}
    time.sleep(0.15)
    while time.monotonic() < deadline:
        check_camera()
        readings = {name: gripper.read(name) for name in ("FLT", "GTO", "PRE", "OBJ", "POS")}
        if readings["FLT"]:
            raise RuntimeError(f"Robotiq fault during requested POS {pos}: {readings}")
        state, actual = readings["OBJ"], readings["POS"]
        active = readings["GTO"] == 1
        if pos == 0:
            terminal = (readings["PRE"] == 0 and actual <= OPEN_TOLERANCE
                        and (not active or state == 3))
        else:
            terminal = (active and readings["PRE"] == pos
                        and (state == 2 or (state == 3 and abs(actual - pos) <= 2)))
        sample = (state, actual) if terminal else None
        repeats = repeats + 1 if sample is not None and sample == previous else int(sample is not None)
        previous = sample
        if repeats >= 3:
            if pos > 0:
                if gripper.read("FOR") != force:
                    raise RuntimeError("Controller force readback differs from the requested setting.")
            return state, actual
        time.sleep(0.1)
    action = "opening the jaws" if pos == 0 else "closing the jaws"
    raise RuntimeError(f"Timed out {action} (requested POS {pos}). Last gripper readback: {readings}")


def fit_cup_outer_rim(image, corners, cv2):
    """Fit the dominant bright elliptical rim, rejecting an incomplete or ambiguous outline."""
    height, width = image.shape[:2]
    padding = np.maximum(4, np.ceil(np.ptp(corners, axis=0) * .12)).astype(int)
    low = np.maximum(np.floor(corners.min(axis=0)).astype(int) - padding, 0)
    high = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + padding, [width, height])
    x0, y0 = low
    x1, y1 = high
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, max(160, threshold), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("D455 cannot see the cup's outer rim.")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(contour) < 24 or cv2.contourArea(contour) < .15 * roi.shape[0] * roi.shape[1]:
        raise ValueError("D455 cup rim outline is too small.")
    if np.any(contour.min(axis=0) <= 1) or np.any(contour.max(axis=0) >= [x1-x0-2, y1-y0-2]):
        raise ValueError("D455 cup rim touches the edge of its detection.")
    best = None
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.tile(contour, (2, 1))
    # A contiguous arc can exclude a protruding cup body from the outer contour.
    arc_length = int(.70 * len(contour))
    for start in range(0, len(contour), max(1, len(contour) // 16)):
        center, diameters, angle_deg = cv2.fitEllipse(points[start:start + arc_length])
        axes = np.array(diameters) / 2
        if min(axes) < 7 or max(axes) / min(axes) > 1.45:
            continue
        angle = np.deg2rad(angle_deg)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        local = ((contour - center) @ rotation) / axes
        residual = np.abs(np.linalg.norm(local, axis=1) - 1)
        inliers = local[residual <= .045]
        if len(inliers) < .55 * len(contour):
            continue
        sectors = np.unique(np.floor((np.arctan2(inliers[:,1], inliers[:,0]) + np.pi)
                                     * 12 / (2 * np.pi)).astype(int) % 12)
        if len(sectors) < 9:
            continue
        score = (len(inliers), len(sectors), -float(np.median(residual)))
        if best is None or score > best[0]:
            rim = np.asarray(center) + (circle * axes) @ rotation.T + low
            best = (score, rim)
    if best is None:
        raise ValueError("D455 could not fit a consistent outer cup rim.")
    return best[1]


def cup_rim_geometry(rim_pixels, depth, depth_scale, deproject, transform):
    """Use the upper rim depth and intersect its outline rays with the rim plane."""
    center = rim_pixels.mean(axis=0)
    ring = np.concatenate([center + fraction * (rim_pixels - center)
                           for fraction in (.90, .95, 1.0)])
    coordinates = np.unique(np.rint(ring).astype(int), axis=0)
    if np.any(coordinates < 0) or np.any(coordinates >= [depth.shape[1], depth.shape[0]]):
        raise ValueError("D455 cup rim is clipped.")
    samples = depth[coordinates[:, 1], coordinates[:, 0]] * depth_scale
    rotation, translation = transform[:3, :3], transform[:3, 3]
    points = np.array([deproject(pixel.tolist(), float(z))
                       for pixel, z in zip(coordinates, samples) if np.isfinite(z) and z > 0])
    if len(points) < 20:
        raise ValueError("Too few D455 depth samples around the cup rim.")
    heights = (points @ rotation.T + translation)[:, 2]
    upper = float(np.percentile(heights, 85))
    near_rim = heights[np.abs(heights - upper) <= .004]
    if len(near_rim) < max(12, int(.25 * len(heights))):
        raise ValueError("D455 could not verify the height of the outer cup rim.")
    rim_z = float(np.median(near_rim))
    rays = np.array([deproject(pixel.tolist(), 1.0) for pixel in rim_pixels]) @ rotation.T
    center_ray = rotation @ np.array(deproject(center.tolist(), 1.0))
    if np.any(rays[:, 2] >= -1e-6) or center_ray[2] >= -1e-6 or rim_z >= translation[2]:
        raise ValueError("D455 rays cannot be projected onto the cup rim.")
    rim_base = translation + rays * ((rim_z - translation[2]) / rays[:, 2, None])
    center_base = translation + center_ray * ((rim_z - translation[2]) / center_ray[2])
    return rotation.T @ (center_base - translation), rim_base[:, :2] - center_base[:2]


def locate_target(model, name, cfg, check_camera, plan, *, square_cup_heading=None, cup_opening_mm=NOMINAL_OPEN_MM):
    import cv2
    import pyrealsense2 as rs
    from grasp_preview import CALIBRATED_D455, grasp_candidate

    if model.task != "obb" or name not in model.names.values():
        raise ValueError(f"Expected OBB weights with class {name}; found {model.names}.")
    pipe = rs.pipeline()
    config = rs.config()
    config.enable_device(CALIBRATED_D455)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipe.start(config)
    window = "D455 trial grasp"
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        stable = []
        last_error = None
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            check_camera()
            frames = align.process(pipe.wait_for_frames(2000))
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color:
                continue
            intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
            image = np.asanyarray(color.get_data())
            result = model.predict(image, imgsz=320, conf=0.5, verbose=False)[0]
            display = result.plot()
            boxes = result.obb
            matches = [i for i, cls in enumerate(boxes.cls.tolist()) if model.names[int(cls)] == name]
            detail = f"{name}: {len(matches)} matches"
            if depth and len(matches) == 1:
                try:
                    corners = boxes.xyxyxyxy[matches[0]].cpu().numpy()
                    if np.any(corners < 2) or np.any(corners >= [depth.get_width()-2, depth.get_height()-2]):
                        raise ValueError("Target box is clipped.")
                    def deproject(pixel, z):
                        return rs.rs2_deproject_pixel_to_point(intrinsics, pixel, z)
                    depth_image = np.asanyarray(depth.get_data())
                    if name == "plastic_cup":
                        rim_pixels = fit_cup_outer_rim(image, corners, cv2)
                        cv2.polylines(display, [np.rint(rim_pixels).astype(np.int32)], True, (0, 220, 255), 2)
                        cv2.circle(display, tuple(np.rint(rim_pixels.mean(axis=0)).astype(int)),
                                   4, (0, 220, 255), -1)
                        point, rim_xy = cup_rim_geometry(
                            rim_pixels, depth_image, scale, deproject, cfg["right_base_from_color"],
                        )
                        # Keep the box's short direction only when it is appreciably rectangular.
                        edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
                        mids = (corners + np.roll(corners, -1, axis=0)) / 2
                        axis = int(np.argmax(edges)) % 2
                        jaw_pixels = mids[[axis, axis + 2]].tolist()
                    else:
                        candidate = grasp_candidate(corners, depth_image, scale, deproject, np, cv2,
                                                    metal_surface=name == "metal_block")
                        point = np.asarray(candidate["center_camera_m"])
                        jaw_pixels = candidate["jaw_axis_pixels"]
                        grasp_span = candidate["estimated_short_span_mm"]
                    rotation = cfg["right_base_from_color"][:3, :3]
                    rays = np.asarray([deproject(pixel, 1.0)
                                       for pixel in jaw_pixels]) @ rotation.T
                    if np.any(rays[:, 2] >= -1e-6):
                        raise ValueError("Jaw axis cannot be projected onto the work plane.")
                    xy = rays[:, :2] * ((rotation @ point)[2] / rays[:, 2, None])
                    direction = xy[1] - xy[0]
                    heading = np.arctan2(direction[1], direction[0])
                    if name == "plastic_cup" and square_cup_heading is not None:
                        if min(edges) > 0 and max(edges) <= CUP_SQUARE_ASPECT_LIMIT * min(edges):
                            heading = square_cup_heading
                    if name == "plastic_cup":
                        projected = rim_xy @ [np.cos(heading), np.sin(heading)] * 1000
                        grasp_span = 2 * float(np.max(np.abs(projected)))
                        clearance_mm = (cup_opening_mm - grasp_span) / 2
                        if clearance_mm < 2.0:
                            raise ValueError(f"Cup rim leaves only {clearance_mm:.1f} mm jaw clearance per side.")
                    for old_point, old_heading in stable:
                        angle_error = (heading - old_heading + np.pi / 2) % np.pi - np.pi / 2
                        if np.linalg.norm(point-old_point) > .006 or abs(angle_error) > np.deg2rad(8):
                            stable.clear()
                            break
                    poses = plan(point, heading)
                    stable.append((point, heading))
                    if name == "plastic_cup":
                        detail = f"Outer rim | jaw clearance {clearance_mm:.1f} mm | stable {len(stable)}/5"
                    else:
                        detail = f"{name}: edge-aligned | stable {len(stable)}/5"
                        a, b = (tuple(p) for p in np.rint(jaw_pixels).astype(int))
                        cv2.line(display, a, b, (0, 255, 255), 2)
                except ValueError as error:
                    stable.clear()
                    detail = last_error = str(error)
            else:
                stable.clear()
            cv2.putText(display, detail, (8,26), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 2)
            cv2.imshow(window, display)
            if (cv2.waitKey(1) & 0xff) in (ord("q"), 27):
                raise RuntimeError("Grasp acquisition cancelled.")
            if len(stable) >= 5:
                return poses, grasp_span
        message = f"No stable, usable {name} target within 20 seconds."
        if last_error is not None:
            message += f" Last rejected target: {last_error}"
        raise RuntimeError(message)
    finally:
        pipe.stop()
        cv2.destroyWindow(window)


def width_to_count(width_mm, calibration=None):
    if not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("The grasp span must be positive and finite.")
    if calibration is None:
        if width_mm > NOMINAL_OPEN_MM:
            raise ValueError(f"Grasp span {width_mm:.1f} mm exceeds the nominal 85 mm opening.")
        requested = round(255 * (1 - width_mm / NOMINAL_OPEN_MM))
    else:
        near_count, near_gap, far_count, far_gap = calibration
        if not far_gap <= width_mm <= near_gap:
            raise ValueError(f"Grasp span {width_mm:.1f} mm is outside the measured jaw-gap range.")
        requested = round(near_count + (near_gap - width_mm) * (far_count - near_count)
                          / (near_gap - far_gap))
    return min(requested, MAX_CLOSE), requested


def visible_jaw_clearance(box, jaw_centers):
    """Return the two signed clearances for a roughly frontal jaw view."""
    x1, y1, x2, y2 = box
    left, right = sorted(jaw_centers, key=lambda point: point[0])
    if not (y1 <= left[1] <= y2 and y1 <= right[1] <= y2):
        return None
    if abs(right[1] - left[1]) > 0.2 * (right[0] - left[0]):
        return None
    return x1 - left[0], right[0] - x2


class JawMarkersUnavailable(RuntimeError):
    """A camera cannot resolve the marker pair needed for jaw alignment."""


class SideTargetLost(RuntimeError):
    """The side camera delivered frames but lost the target detection."""


def show_side_view(image, status):
    import cv2

    cv2.putText(image, status, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .58,
                (0, 255, 255), 2)
    cv2.imshow(SIDE_WINDOW, image)
    if (cv2.waitKey(1) & 0xff) in (ord("q"), 27):
        raise RuntimeError("Side verification cancelled.")


def side_observation(stream, model, name, check_camera, *, phase, jaw_ids=None, minimum=5):
    """Read a stable target center and, before a lift, the bilateral jaw gap."""
    import cv2

    detector = None
    if jaw_ids:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary)
    points, gaps, contact_states = [], [], []
    missing_frames = 0
    deadline = time.monotonic() + 4
    # Discard a buffered frame from before the arm finished moving.
    stream.poll_for_frames()
    while time.monotonic() < deadline:
        check_camera()
        color = stream.wait_for_frames(1000).get_color_frame()
        if not color:
            continue
        frame = np.asanyarray(color.get_data())
        result = model.predict(frame, imgsz=320, conf=.5, verbose=False)[0]
        matches = [i for i, cls in enumerate(result.boxes.cls.tolist()) if model.names[int(cls)] == name]
        overlay = result.plot()
        missing_frames = missing_frames + 1 if not matches else 0
        if len(matches) == 1:
            box = result.boxes.xyxy[matches[0]].cpu().numpy()
            x1, y1, x2, y2 = box
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            if points and np.linalg.norm(center - points[0]) > 4:
                points.clear()
                gaps.clear()
                contact_states.clear()
            points.append(center)
            gap_ratio = None
            contact = "unclear"
            if detector is not None and x2 > x1:
                corners, marker_ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                if marker_ids is not None:
                    centers = {int(marker): corners[i].reshape(4, 2).mean(axis=0)
                               for i, marker in enumerate(marker_ids.ravel())}
                    if all(marker in centers for marker in jaw_ids):
                        jaws = sorted((centers[marker] for marker in jaw_ids), key=lambda point: point[0])
                        clearance = visible_jaw_clearance(box, jaws)
                        if clearance is not None and all(abs(gap) <= 3 for gap in clearance):
                            contact = "both"
                        elif clearance is not None and min(clearance) >= -3 and max(clearance) >= minimum:
                            contact = "gap"
                            if name in FRONTAL_GAP_CLASSES:
                                # Use the visible clearance even when only one jaw has a gap.
                                gap_ratio = sum(max(0, gap) for gap in clearance) / (x2 - x1)
                            else:
                                gap_ratio = max(0, min(clearance)) / (x2 - x1)
                            for left, right in ((jaws[0][0], x1), (x2, jaws[1][0])):
                                cv2.rectangle(overlay, (round(left), round(y1)),
                                              (round(right), round(y2)), (0, 0, 255), 2)
            gaps.append(gap_ratio)
            contact_states.append(contact)
        else:
            points.clear()
            gaps.clear()
            contact_states.clear()
        show_side_view(overlay, f"{phase} | {name}: {len(matches)} matches")
        if len(points) == 3:
            contact = contact_states[0] if all(item == contact_states[0] for item in contact_states) else "unclear"
            gap = min(gaps) if contact == "gap" else None
            return np.mean(points, axis=0), gap, contact
    if missing_frames >= 3:
        raise SideTargetLost("D435i lost the target in consecutive side-view frames.")
    raise RuntimeError("D435i could not verify a unique, stable target. Check the side view.")


def retry_closure_step(width_mm, gap_ratio, normal_step, calibration, *, aggressive=False):
    if gap_ratio is None:
        return normal_step
    if calibration:
        open_count, open_mm, close_count, close_mm = calibration
        counts_per_mm = (close_count - open_count) / (open_mm - close_mm)
    else:
        counts_per_mm = 255 / NOMINAL_OPEN_MM
    # The rigid cube can use the projected total gap in a frontal view.
    fraction, limit = (1.0, 18) if aggressive else (0.5, 12)
    gap_step = round(width_mm * gap_ratio * counts_per_mm * fraction)
    return max(normal_step, min(gap_step, limit))


def matches_table_reference(reference, observations):
    points = np.asarray(observations)
    return bool(np.max(np.linalg.norm(points - reference, axis=1)) <= 4)


def can_recheck_table(before, observations, minimum_rise, slip_threshold):
    points = np.asarray(observations)
    displacement = points - before
    drift = np.linalg.norm(points - points[0], axis=1)
    return bool(np.max(np.abs(displacement[:, 0])) <= 6
                and np.max(displacement[:, 1]) <= 8
                and np.max(-displacement[:, 1]) < minimum_rise
                and np.max(drift) <= slip_threshold)


def assess_lift(before, observations, minimum_rise, slip_threshold, contact_lost):
    """Classify the visual hold before handing off a lifted object."""
    points = np.asarray(observations)
    rise = before[1] - points[:, 1]
    drift = np.linalg.norm(points - points[0], axis=1)
    if np.max(np.linalg.norm(points - before, axis=1)) <= 4:
        return "on_table"
    if min(rise) >= minimum_rise and max(drift) <= slip_threshold and not contact_lost:
        return "stable"
    lateral_from_grasp = np.max(np.abs(points[:, 0] - before[0]))
    if (max(rise) < minimum_rise and min(rise) >= -4
            and lateral_from_grasp <= 6 and max(drift) <= slip_threshold):
        return "near_table"
    lateral = np.max(np.abs(points[:, 0] - points[0, 0]))
    if rise[0] >= minimum_rise and min(rise) >= -4 and lateral <= 8 and max(drift) <= 12:
        return "slipped"
    return "uncertain"


def start_side_camera(serial, cleanup, *, depth=False):
    import cv2
    import pyrealsense2 as rs

    context = rs.context()
    from grasp_preview import find_camera
    cameras = {d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
               for d in context.query_devices()}
    serial = serial or find_camera(cameras, "D435i")
    if "d435i" not in cameras.get(serial, "").casefold():
        raise ValueError("The side verification camera must be a D435i.")
    stream = rs.pipeline(context)
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    if depth:
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    stream.start(config)
    cleanup.callback(stream.stop)
    cv2.namedWindow(SIDE_WINDOW, cv2.WINDOW_NORMAL)
    cleanup.callback(cv2.destroyWindow, SIDE_WINDOW)
    show_side_view(np.zeros((480, 640, 3), dtype=np.uint8), "D435i ready")
    return stream


def read_side_calibration(path):
    path = path.expanduser()
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a D435i calibration JSON object.")
    if "cube_midpoint_z_m" in cfg:
        raise ValueError(f"{path} is a cube height reference. Use it with --cube-reference. "
                         "--check-side-alignment requires a measured D435i calibration "
                         "via --side-calibration.")
    required = {"serial", "right_base_from_color", "tcp_minus_jaw_center_z_m", "min_grasp_tcp_z_m"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing D435i calibration fields: {', '.join(sorted(missing))}.")
    serial = str(cfg["serial"])
    transform = np.asarray(cfg["right_base_from_color"], dtype=float)
    offset = float(cfg["tcp_minus_jaw_center_z_m"])
    floor = float(cfg["min_grasp_tcp_z_m"])
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("D435i calibration requires a finite 4x4 right_base_from_color.")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)):
        raise ValueError("D435i camera-to-base transform must be rigid.")
    if not serial or not np.isfinite([offset, floor]).all():
        raise ValueError("D435i calibration requires a serial, TCP-to-jaw-center offset and clearance floor.")
    return serial, transform, offset, floor


def reachable_tcp_height(midpoints, tops, offset, floor, fraction_from_top=.5, *,
                         allow_tip_approach=False, extra_depth_m=0.0):
    if np.ptp(midpoints) > .006 or np.ptp(tops) > .008:
        raise ValueError("D435i grasp height is unstable.")
    center_tcp = float(np.median(midpoints)) + offset
    highest_object_tcp = float(np.median(tops)) + offset
    estimated_height = 2 * (highest_object_tcp - center_tcp)
    if estimated_height <= 0:
        raise ValueError("D435i top is not above the detected midpoint.")
    target = max(highest_object_tcp - fraction_from_top * estimated_height - extra_depth_m, floor)
    if target >= highest_object_tcp and not allow_tip_approach:
        raise ValueError("The clearance floor puts the jaw contact center above the target.")
    return target


def side_pick_height(stream, model, name, calibration, workspace_floor, check_camera,
                     fraction_from_top=.5, *, extra_depth_m=0.0):
    import pyrealsense2 as rs

    _, transform, offset, floor = calibration
    align = rs.align(rs.stream.color)
    deadline = time.monotonic() + 8
    midpoints, tops = [], []
    while time.monotonic() < deadline:
        check_camera()
        frames = align.process(stream.wait_for_frames(1000))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            midpoints.clear()
            tops.clear()
            continue
        result = model.predict(np.asanyarray(color.get_data()), imgsz=320, conf=.5, verbose=False)[0]
        show_side_view(result.plot(), "Measuring grasp height")
        matches = [i for i, cls in enumerate(result.boxes.cls.tolist()) if model.names[int(cls)] == name]
        if len(matches) != 1:
            midpoints.clear()
            tops.clear()
            continue
        x1, y1, x2, y2 = result.boxes.xyxy[matches[0]].cpu().numpy()
        if not (2 <= x1 < x2 < depth.get_width() - 2 and 2 <= y1 < y2 < depth.get_height() - 2):
            midpoints.clear()
            tops.clear()
            continue
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = round(x), round(y)
        sample = [depth.get_distance(i, j) for j in range(iy - 2, iy + 3)
                  for i in range(ix - 2, ix + 3)]
        valid = np.asarray([value for value in sample if np.isfinite(value) and value > 0])
        if len(valid) < 15 or np.ptp(valid) > .015:
            midpoints.clear()
            tops.clear()
            continue
        intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
        distance = float(np.median(valid))
        # Project the box top at the central surface depth to bound the visible side face.
        center = rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], distance)
        top = rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y1)], distance)
        midpoints.append(float((transform @ np.r_[center, 1])[2]))
        tops.append(float((transform @ np.r_[top, 1])[2]))
        if len(midpoints) == 5:
            height = reachable_tcp_height(
                midpoints, tops, offset, max(floor, workspace_floor), fraction_from_top,
                extra_depth_m=extra_depth_m,
            )
            print(f"D435i height reference: {fraction_from_top:.3%} down from the top; "
                  f"commanded grasp TCP Z: {height:.4f} m.", flush=True)
            return height
    raise RuntimeError("D435i could not establish a stable, depth-valid grasp midpoint.")


def side_object_height(stream, model, name, check_camera):
    """Estimate the side-face height from two interior RGB-D samples."""
    import pyrealsense2 as rs

    align = rs.align(rs.stream.color)
    deadline = time.monotonic() + 8
    heights = []
    while time.monotonic() < deadline:
        check_camera()
        aligned = align.process(stream.wait_for_frames(1000))
        color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        if not color or not depth:
            heights.clear()
            continue
        result = model.predict(np.asanyarray(color.get_data()), imgsz=320, conf=.5, verbose=False)[0]
        show_side_view(result.plot(), "Measuring object height")
        hits = [i for i, cls in enumerate(result.boxes.cls.tolist()) if model.names[int(cls)] == name]
        if len(hits) != 1:
            heights.clear()
            continue
        x1, y1, x2, y2 = result.boxes.xyxy[hits[0]].cpu().numpy()
        if not (2 <= x1 < x2 < depth.get_width() - 2 and 2 <= y1 < y2 < depth.get_height() - 2
                and y2 - y1 >= 12):
            heights.clear()
            continue
        x = float((x1 + x2) / 2)
        intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
        points = []
        for fraction in (.25, .75):
            y = float(y1 + fraction * (y2 - y1))
            samples = [depth.get_distance(i, j) for j in range(round(y)-2, round(y)+3)
                       for i in range(round(x)-2, round(x)+3)]
            valid = np.asarray([d for d in samples if np.isfinite(d) and d > 0])
            if len(valid) < 15 or np.ptp(valid) > .012:
                break
            points.append(rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], float(np.median(valid))))
        if len(points) != 2:
            heights.clear()
            continue
        span = 2 * np.linalg.norm(np.subtract(*points))
        if not .005 <= span <= .30:
            heights.clear()
            continue
        heights.append(span)
        if len(heights) == 5:
            if np.ptp(heights) <= .006:
                return float(np.median(heights))
            heights.pop(0)
    raise RuntimeError("D435i could not measure a stable side-face height.")


def midpoint_relative_height(reference, top_base, height, workspace_floor, fraction_from_top=.5, *,
                             allow_tip_approach=False, extra_depth_m=0.0):
    """Reuse the cube's measured jaw-center offset at the selected object height."""
    top_base = np.asarray(top_base, dtype=float)
    cube_xy = np.asarray(reference["cube_top_base_xy_m"], dtype=float)
    if (top_base.shape != (3,) or cube_xy.shape != (2,)
            or not np.isfinite(np.r_[top_base, cube_xy, height, workspace_floor,
                                    reference["cube_midpoint_z_m"], reference["cube_tcp_z_m"]]).all()
            or not .005 <= height <= .30):
        raise ValueError("Invalid cube reference or measured object height.")
    if np.linalg.norm(top_base[:2] - cube_xy) > .08:
        raise ValueError("Place the target within 80 mm of the saved cube reference in the pick area.")
    offset = reference["cube_tcp_z_m"] - reference["cube_midpoint_z_m"]
    center_z = top_base[2] - height * fraction_from_top - extra_depth_m
    pick_z = max(center_z + offset, workspace_floor)
    # A tip approach can use the clearance floor when the jaw center cannot reach the side.
    if pick_z - offset >= top_base[2] and not allow_tip_approach:
        raise ValueError(
            f"The object top ({top_base[2] * 1000:.1f} mm in robot Z) is at or below "
            f"the reachable jaw-center height ({(pick_z - offset) * 1000:.1f} mm)."
        )
    return float(pick_z)


def verify_transport_grip(gripper, held_position, *, allowed_states=(2,)):
    fault, gto, obj, actual = (gripper.read(key) for key in ("FLT", "GTO", "OBJ", "POS"))
    if fault or gto != 1 or obj not in allowed_states or abs(actual - held_position) > 2:
        raise RuntimeError(f"Transport grip could not be verified (FLT={fault}, GTO={gto}, "
                           f"OBJ={obj}, POS={actual}, lift POS={held_position}).")


def side_lateral_direction(rotation):
    # Project onto the camera's horizontal viewing axis expressed on the robot tabletop.
    lateral = np.cross(rotation[:, 2], [0., 0., 1.])
    length = np.linalg.norm(lateral)
    if length < .1:
        raise ValueError("D435i viewing direction is too close to vertical for a side check.")
    lateral /= length
    if lateral @ rotation[:, 0] < 0:
        lateral = -lateral
    return lateral


def side_lateral_error(object_point, jaw_points, rotation):
    delta = np.mean(jaw_points, axis=0) - object_point
    return float((rotation @ delta) @ side_lateral_direction(rotation))


def verify_side_alignment(stream, model, name, rotation, marker_ids, tolerance, check_camera,
                          *, measure_only=False):
    import cv2
    import pyrealsense2 as rs

    align = rs.align(rs.stream.color)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    readings = []
    deadline = time.monotonic() + 5
    stream.poll_for_frames()
    while time.monotonic() < deadline:
        check_camera()
        frames = align.process(stream.wait_for_frames(1000))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            readings.clear()
            continue
        image = np.asanyarray(color.get_data())
        result = model.predict(image, imgsz=320, conf=.5, verbose=False)[0]
        show_side_view(result.plot(), "Checking jaw alignment")
        matches = [i for i, cls in enumerate(result.boxes.cls.tolist())
                   if model.names[int(cls)] == name]
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        centers = ({int(marker): corners[i].reshape(4, 2).mean(axis=0)
                    for i, marker in enumerate(ids.ravel())} if ids is not None else {})
        if len(matches) != 1 or not all(marker in centers for marker in marker_ids):
            readings.clear()
            continue
        x1, y1, x2, y2 = result.boxes.xyxy[matches[0]].cpu().numpy()
        pixels = [((x1+x2)/2, (y1+y2)/2), *(centers[marker] for marker in marker_ids)]
        intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
        points = []
        for x, y in pixels:
            ix, iy = round(x), round(y)
            if not (2 <= ix < depth.get_width()-2 and 2 <= iy < depth.get_height()-2):
                break
            samples = [depth.get_distance(i, j) for i in range(ix-2, ix+3)
                       for j in range(iy-2, iy+3)]
            valid = [v for v in samples if np.isfinite(v) and v > 0]
            if len(valid) < 15 or np.ptp(valid) > .012:
                break
            points.append(rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)],
                                                           float(np.median(valid))))
        if len(points) != 3:
            readings.clear()
            continue
        readings.append(side_lateral_error(np.asarray(points[0]), points[1:], rotation))
        if len(readings) == 3:
            if np.ptp(readings) > tolerance / 2:
                readings.pop(0)
                continue
            error = float(np.median(readings))
            print(f"D435i jaw midpoint lateral error: {error * 1000:+.1f} mm "
                  "(negative = left in side view).", flush=True)
            if not measure_only and max(abs(reading) for reading in readings) > tolerance:
                raise RuntimeError("D435i side alignment is outside tolerance. Descent cancelled.")
            return error
    raise JawMarkersUnavailable("D435i could not verify the object and both jaw markers in depth.")


def measure_top_jaw_midpoint(stream, align, detector, depth_scale, marker_ids, transform,
                             tolerance, check_connection):
    """Measure the open-jaw center in robot XY using two D455-visible jaw markers."""
    import cv2
    import pyrealsense2 as rs

    readings = []
    deadline = time.monotonic() + 6
    stream.poll_for_frames()
    while time.monotonic() < deadline:
        check_connection()
        frames = align.process(stream.wait_for_frames(1000))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            readings.clear()
            continue
        image = np.asanyarray(color.get_data()).copy()
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        centers = ({int(marker): corners[i].reshape(4, 2).mean(axis=0)
                    for i, marker in enumerate(ids.ravel())} if ids is not None else {})
        points = []
        if all(marker in centers for marker in marker_ids):
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
            depth_image = np.asanyarray(depth.get_data())
            for marker in marker_ids:
                x, y = centers[marker]
                ix, iy = round(float(x)), round(float(y))
                if not (2 <= ix < depth_image.shape[1] - 2 and 2 <= iy < depth_image.shape[0] - 2):
                    break
                patch = depth_image[iy-2:iy+3, ix-2:ix+3]
                valid = patch[patch > 0] * depth_scale
                if valid.size < 12 or np.ptp(valid) > .010:
                    break
                point = rs.rs2_deproject_pixel_to_point(
                    intrinsics, [float(x), float(y)], float(np.median(valid)),
                )
                points.append((transform @ np.r_[point, 1.0])[:2])
        if len(points) == 2 and np.linalg.norm(points[0] - points[1]) >= .020:
            readings.append(np.mean(points, axis=0))
            pixel = tuple(np.rint(np.mean([centers[m] for m in marker_ids], axis=0)).astype(int))
            cv2.circle(image, pixel, 5, (0, 255, 255), -1)
        else:
            readings.clear()
        cv2.putText(image, "D455 open-jaw alignment", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    .58, (0, 255, 255), 2)
        cv2.imshow("D455 cup alignment", image)
        if (cv2.waitKey(1) & 0xff) in (ord("q"), 27):
            raise RuntimeError("Cup alignment cancelled.")
        if len(readings) == 3:
            midpoint = np.median(readings, axis=0)
            if np.max(np.linalg.norm(np.asarray(readings) - midpoint, axis=1)) <= tolerance / 2:
                return midpoint
            readings.pop(0)
    raise JawMarkersUnavailable("D455 cannot resolve both open-jaw markers in depth.")


def measure_side_jaw_error_pixels(stream, model, detector, marker_ids, check_connection, *,
                                  class_name="plastic_cup", timeout=5):
    """Track the signed horizontal error between the open jaws and the cup in the side image."""
    import cv2

    readings = []
    deadline = time.monotonic() + timeout
    stream.poll_for_frames()
    while time.monotonic() < deadline:
        check_connection()
        color = stream.wait_for_frames(1000).get_color_frame()
        if not color:
            readings.clear()
            continue
        frame = np.asanyarray(color.get_data())
        result = model.predict(frame, imgsz=320, conf=.5, verbose=False)[0]
        matches = [i for i, cls in enumerate(result.boxes.cls.tolist())
                   if model.names[int(cls)] == class_name]
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        centers = ({int(marker): corners[i].reshape(4, 2).mean(axis=0)
                    for i, marker in enumerate(ids.ravel())} if ids is not None else {})
        overlay = result.plot()
        if len(matches) == 1 and all(marker in centers for marker in marker_ids):
            x1, _, x2, _ = result.boxes.xyxy[matches[0]].cpu().numpy()
            left, right = sorted((centers[m] for m in marker_ids), key=lambda p: p[0])
            separation = right[0] - left[0]
            minimum_span = max(8, .65 * (x2 - x1)) if class_name == "beige_cube" else 8
            if separation >= minimum_span and abs(right[1] - left[1]) <= .2 * separation:
                jaw_x = float((left[0] + right[0]) / 2)
                cup_x = float((x1 + x2) / 2)
                readings.append(jaw_x - cup_x)
                for x, color_value in ((jaw_x, (0, 255, 255)), (cup_x, (0, 180, 255))):
                    x = round(x)
                    cv2.line(overlay, (x, 35), (x, overlay.shape[0] - 1), color_value, 2)
            else:
                readings.clear()
        else:
            readings.clear()
        show_side_view(overlay, "D435i open-jaw centerline fallback")
        if len(readings) == 3:
            if np.ptp(readings) <= 1.5:
                return float(np.median(readings))
            readings.pop(0)
    raise JawMarkersUnavailable("D435i could not resolve the target and both jaw markers for alignment.")


def main(*, failure_demo=False):
    description = "Demonstrate one deliberate grasp failure on the right UR5e." if failure_demo else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--class-name", required=True, help="Object class from the YOLO checkpoint")
    parser.add_argument("--teach-cube-reference", action="store_true",
                        help="Measure the cube in the pick area without moving the robot")
    parser.add_argument("--cube-reference", type=Path,
                        default=Path(__file__).resolve().parent / "cube_height_reference.json",
                        help="Saved cube-relative grasp-height measurements")
    parser.add_argument("--pick-z-m", type=float, help="Optional absolute TCP height override")
    parser.add_argument("--check-side-alignment", action="store_true",
                        help="Verify lateral alignment with calibrated D435i depth before descent")
    parser.add_argument("--side-alignment-mm", type=float, default=5.0,
                        help="Allowed side-view lateral error in mm (default: 5)")
    parser.add_argument("--side-calibration", type=Path, default=PNP / "d435i_grasp_calibration.json",
                        help="D435i camera-to-base and jaw-height calibration JSON")
    parser.add_argument("--execute", action="store_true", help="Enable arm and gripper motion")
    parser.add_argument("--config", type=Path, default=PNP / "grasp_calibration.json")
    parser.add_argument("--model", "--overhead-weights", type=Path, default=WEIGHTS)
    parser.add_argument("--side-weights", type=Path, default=SIDE_WEIGHTS)
    parser.add_argument("--force-start", type=int, help="Override the current Robotiq force setting")
    parser.add_argument("--force-step", type=int, default=3, help="Raw force increment (3 is about 1%%)")
    parser.add_argument("--closure-step", type=int, default=5,
                        help="Extra closure counts per failed lift (default: 5)")
    parser.add_argument("--jaw-marker-ids", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        help="DICT_4X4_50 markers centered on the two inner jaw edges in the side view")
    parser.add_argument("--cup-top-jaw-marker-ids", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Two D455-visible markers placed symmetrically on the jaws; defaults to --jaw-marker-ids")
    parser.add_argument("--gap-px", type=float, default=5,
                        help="Minimum visible clearance on each side (default: 5 pixels)")
    parser.add_argument("--gap-force-step", type=int, default=5,
                        help="Force increment in raw counts after a confirmed gap (default: 5)")
    parser.add_argument("--side-serial", help="D435i serial (auto-detected if omitted)")
    parser.add_argument("--hold-seconds", type=float, default=1.0,
                        help="Observe the stationary object this long after lift (default: 1 second)")
    parser.add_argument("--slip-px", type=float, default=4,
                        help="Maximum center drift during a stable hold (default: 4 pixels)")
    parser.add_argument("--min-rise-px", type=float, default=8,
                        help="D435i upward pixel threshold (default: 8)")
    parser.add_argument("--jaw-cal", type=float, nargs=4,
                        metavar=("OPEN_COUNT", "OPEN_MM", "CLOSED_COUNT", "CLOSED_MM"),
                        help="Optional override for nominal 85 mm jaw conversion")
    args = parser.parse_args()
    if failure_demo and (args.teach_cube_reference
                         or args.class_name not in ("beige_cube", "metal_block", "nude_cracker")):
        parser.error("The failure demo supports beige_cube, metal_block, and nude_cracker.")
    crush_demo = failure_demo and args.class_name == "nude_cracker"
    if (not 1 <= args.force_step <= MAX_FORCE_REGISTER
            or (args.force_start is not None and not 0 <= args.force_start <= MAX_FORCE_REGISTER)):
        parser.error("Require 0 <= force-start <= 255 and 1 <= force-step <= 255.")

    if not 1 <= args.closure_step <= MAX_CLOSE:
        parser.error(f"--closure-step must be between 1 and {MAX_CLOSE}.")
    if args.execute and not args.jaw_marker_ids:
        parser.error("--execute requires --jaw-marker-ids for D435i bilateral contact checks.")
    if args.cup_top_jaw_marker_ids and (len(set(args.cup_top_jaw_marker_ids)) != 2
                                       or not all(0 <= marker < 50 for marker in args.cup_top_jaw_marker_ids)):
        parser.error("--cup-top-jaw-marker-ids requires two distinct IDs from 0 through 49.")
    if args.jaw_marker_ids and (len(set(args.jaw_marker_ids)) != 2
                               or not all(0 <= marker < 50 for marker in args.jaw_marker_ids)):
        parser.error("--jaw-marker-ids requires two distinct IDs from 0 through 49.")
    if not np.isfinite(args.gap_px) or args.gap_px <= 0 or not 1 <= args.gap_force_step <= 255:
        parser.error("Require positive --gap-px and a --gap-force-step between 1 and 255.")
    if (not np.isfinite([args.hold_seconds, args.slip_px]).all()
            or args.hold_seconds <= 0 or not 0 < args.slip_px < 12):
        parser.error("Require a positive hold duration and slip threshold between 0 and 12 pixels.")
    if args.min_rise_px is not None and (not np.isfinite(args.min_rise_px) or args.min_rise_px <= 4):
        parser.error("--min-rise-px must be finite and above the four-pixel stability tolerance.")
    if args.jaw_cal:
        a, b, c, d = args.jaw_cal
        if (not np.isfinite(args.jaw_cal).all() or not a.is_integer() or not c.is_integer()
                or not 0 <= a < c <= MAX_CLOSE or not 0 <= d < b):
            parser.error("--jaw-cal requires increasing integer counts (up to 191) and decreasing gaps.")
    model = load_model(args.model, "obb")
    if args.class_name not in model.names.values():
        parser.error(f"The D455 checkpoint has no {args.class_name} class.")
    print(f"D455 grasp model (OBB): {args.model.expanduser()}", flush=True)
    if args.teach_cube_reference and (args.execute or args.class_name != "beige_cube"):
        parser.error("--teach-cube-reference requires --class-name beige_cube without --execute.")
    alignment = None
    if not np.isfinite(args.side_alignment_mm) or args.side_alignment_mm <= 0:
        parser.error("--side-alignment-mm must be finite and positive.")
    if args.check_side_alignment:
        if not args.execute:
            parser.error("--check-side-alignment runs at the approach pose and requires --execute.")
        if not args.side_calibration.expanduser().is_file():
            parser.error("D435i alignment needs a measured --side-calibration file.")
        alignment = read_side_calibration(args.side_calibration)
    if args.class_name == "plastic_cup" and args.pick_z_m is not None:
        parser.error("Plastic cup grasp height must be verified by the D435i. Omit --pick-z-m.")
    calibration = None
    relative_reference = None
    config_id = hashlib.sha256(args.config.expanduser().read_bytes()).hexdigest()
    if args.pick_z_m is None and not args.teach_cube_reference:
        if args.side_calibration.expanduser().is_file():
            calibration = read_side_calibration(args.side_calibration)
        elif args.class_name != "beige_cube":
            path = args.cube_reference.expanduser()
            if not path.is_file():
                parser.error("Capture a cube reference first with --class-name beige_cube --teach-cube-reference.")
            relative_reference = json.loads(path.read_text())
            if relative_reference.get("config_sha256") != config_id:
                parser.error("The robot calibration changed. Capture the cube reference again.")
    side_model = (load_model(args.side_weights, "detect")
                  if args.execute or calibration or relative_reference or args.teach_cube_reference else None)
    if side_model is not None:
        if args.class_name not in side_model.names.values():
            parser.error(f"The D435i checkpoint has no {args.class_name} class.")
        print(f"D435i lift verification model (upright boxes): {args.side_weights.expanduser()}",
              flush=True)
    demo = runpy.run_path(str(PNP / "grasp_beige_cube.py"))
    demo["configure_preview_fonts"]()
    cfg = demo["load_config"](args.config)
    stage = cfg["right_stage_pose"]
    if args.pick_z_m is not None:
        if not np.isfinite(args.pick_z_m):
            parser.error("--pick-z-m must be finite.")
        cfg["right_pick_reference_pose"][2] = args.pick_z_m

    def plan(point, heading):
        import cv2

        surface = (cfg["right_base_from_color"] @ np.r_[point, 1.0])[:3]
        # Preserve the measured TCP height while using the D455 box center directly for XY.
        height_offset = np.array([0.0, 0.0, cfg["right_pick_reference_pose"][2] - surface[2]])
        above, grasp = demo["plan_pick"]({**cfg, "grasp_tcp_offset_m": height_offset}, point)
        reference = np.asarray(cfg["right_pick_reference_pose"][3:])
        reference_rotation = cv2.Rodrigues(reference)[0]
        jaw_angle = np.deg2rad(cfg.get("gripper_jaw_angle_tcp_deg", 0.0))
        jaw = reference_rotation @ [np.cos(jaw_angle), np.sin(jaw_angle), 0]
        delta = (heading - np.arctan2(jaw[1], jaw[0]) + np.pi / 2) % np.pi - np.pi / 2
        rotation = cv2.Rodrigues(np.array([0., 0., delta]))[0] @ reference_rotation
        above[3:] = grasp[3:] = cv2.Rodrigues(rotation)[0].ravel()
        lift = grasp.copy()
        lift[2] += CRACKER_DEMO_LIFT_M if crush_demo else LIFT_M
        demo["check_workspace"](cfg, lift, "5 mm cracker soft lift" if crush_demo else "50 mm lift")
        return above, grasp, lift, stage

    side_serial = args.side_serial
    side_reference = alignment or calibration
    if side_reference is not None:
        if side_serial and side_serial != side_reference[0]:
            parser.error("--side-serial must match the calibrated D435i serial.")
        side_serial = side_reference[0]

    cup_opening_mm = min(NOMINAL_OPEN_MM, args.jaw_cal[1]) if args.jaw_cal else NOMINAL_OPEN_MM
    square_cup_heading = None
    if args.class_name == "plastic_cup":
        if side_reference is not None:
            direction = side_lateral_direction(side_reference[1][:3, :3])
        else:
            import cv2

            reference = np.asarray(cfg["right_pick_reference_pose"][3:])
            jaw_angle = np.deg2rad(cfg.get("gripper_jaw_angle_tcp_deg", 0.0))
            direction = cv2.Rodrigues(reference)[0] @ [np.cos(jaw_angle), np.sin(jaw_angle), 0]
        square_cup_heading = float(np.arctan2(direction[1], direction[0]))

    def overhead_point(point, _heading):
        return (cfg["right_base_from_color"] @ np.r_[point, 1.0])[:3]

    if args.teach_cube_reference:
        with ExitStack() as cleanup:
            side = start_side_camera(side_serial, cleanup, depth=True)
            height = side_object_height(side, side_model, "beige_cube", lambda: None)
            top, _ = locate_target(model, "beige_cube", cfg, lambda: None, overhead_point)
        reference = {
            "config_sha256": config_id,
            "cube_top_base_xy_m": top[:2].tolist(),
            "cube_midpoint_z_m": float(top[2] - height / 2),
            "cube_tcp_z_m": float(cfg["right_pick_reference_pose"][2]),
        }
        destination = args.cube_reference.expanduser()
        destination.write_text(json.dumps(reference, indent=2) + "\n")
        print(f"Saved cube reference to {destination} (side height {height * 1000:.1f} mm).")
        return

    fraction_from_top = {
        "metal_block": 0.25,
        "plastic_cup": 0.125,
    }.get(args.class_name, 0.5)

    def update_pick_height(side, check_camera):
        extra_depth_m = CUP_SIDEWALL_DROP_M if args.class_name == "plastic_cup" else 0.0
        if extra_depth_m:
            print("Cup sidewall grasp: targeting 4 mm lower, subject to the existing TCP floor.", flush=True)
        if args.class_name == "nude_cracker" and calibration is not None:
            _, _, offset, floor = calibration
            height_floor = max(floor, cfg["workspace_min_m"][2])
            print(f"Cracker tip approach using 5 mm thickness and a TCP floor of "
                  f"{height_floor * 1000:.1f} mm.", flush=True)

            def cracker_plan(point, heading):
                top = overhead_point(point, heading)[2]
                midpoint = top - NUDE_CRACKER_HEIGHT_M / 2
                cfg["right_pick_reference_pose"][2] = reachable_tcp_height(
                    [midpoint], [top], offset, height_floor, fraction_from_top,
                    allow_tip_approach=True,
                )
                return plan(point, heading)

            return cracker_plan
        if calibration is not None:
            cfg["right_pick_reference_pose"][2] = side_pick_height(
                side, side_model, args.class_name, calibration, cfg["workspace_min_m"][2],
                check_camera, fraction_from_top, extra_depth_m=extra_depth_m,
            )
        elif relative_reference is not None:
            if args.class_name == "nude_cracker":
                height = NUDE_CRACKER_HEIGHT_M
                height_source = "Measured cracker thickness"
            else:
                height = side_object_height(side, side_model, args.class_name, check_camera)
                height_source = "D435i measured object height"
            print(f"{height_source}: {height * 1000:.1f} mm; "
                  f"height reference: {fraction_from_top:.3%} down from the top.", flush=True)

            height_floor = cfg["workspace_min_m"][2]
            if args.class_name == "plastic_cup":
                height_floor = max(height_floor, float(relative_reference["cube_tcp_z_m"]))
                print(f"Plastic cup fallback minimum TCP Z: {height_floor:.4f} m.", flush=True)
            elif args.class_name == "nude_cracker":
                print(f"Cracker tip approach with a TCP floor of {height_floor * 1000:.1f} mm.", flush=True)

            def relative_plan(point, heading):
                top = overhead_point(point, heading)
                cfg["right_pick_reference_pose"][2] = midpoint_relative_height(
                    relative_reference, top, height, height_floor, fraction_from_top,
                    allow_tip_approach=args.class_name == "nude_cracker", extra_depth_m=extra_depth_m,
                )
                return plan(point, heading)

            return relative_plan
        return plan

    if not args.execute:
        with ExitStack() as cleanup:
            height_plan = plan
            if calibration is not None or relative_reference is not None:
                side = start_side_camera(side_serial, cleanup, depth=True)
                height_plan = update_pick_height(side, lambda: None)
            poses, yolo_width = locate_target(
                model, args.class_name, cfg, lambda: None, height_plan,
                square_cup_heading=square_cup_heading, cup_opening_mm=cup_opening_mm,
            )
        print(f"Planned grasp TCP XYZ (m): {poses[1][:3].tolist()}")
        width = MEASURED_GRASP_SPANS_MM.get(args.class_name, yolo_width)
        span_source = "D455 outer-rim span" if args.class_name == "plastic_cup" else "YOLO jaw span"
        print(f"{span_source}: {yolo_width:.1f} mm; using {width:.1f} mm for jaw settings.", flush=True)
        target, requested = width_to_count(width, args.jaw_cal)
        if crush_demo:
            print(f"Cracker demo: gentle pickup at POS {target}, then full closure after the 5 mm lift.")
            print(f"Approach, grasp and release preview only: {[pose.tolist() for pose in poses[:3]]}")
        elif failure_demo:
            print(f"Failure demo closure command: POS {target}, SPE 1.")
            print(f"Approach and grasp preview only: {[pose.tolist() for pose in poses[:2]]}")
        else:
            print(f"Calculated closure count: {requested}; command target: {target}.")
            print(f"Approach, grasp and lift preview only: {[pose.tolist() for pose in poses[:3]]}")
        return

    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface

    with ExitStack() as cleanup:
        right_address = demo["RIGHT"]
        print(f"Connecting right-arm RTDE at {right_address}:30004", flush=True)
        with socket.create_connection((right_address, 30004), timeout=2):
            pass
        right = RTDEReceiveInterface(right_address)
        cleanup.callback(right.disconnect)

        def check_right_connection():
            if not right.isConnected():
                raise RuntimeError("Right-arm RTDE receiver is not connected.")

        def check_stage():
            check_right_connection()
            actual = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
            speed = np.max(np.abs(demo["vector"](right.getActualQd(), (6,), "right joint speed")))
            if (np.linalg.norm(actual[:3] - stage[:3]) > 0.003
                    or np.linalg.norm(actual[3:] - stage[3:]) > 0.02 or speed > 0.01):
                raise RuntimeError("Right arm is not stationary at its taught staging TCP.")

        check_stage()
        side = start_side_camera(side_serial, cleanup,
                                 depth=side_reference is not None or relative_reference is not None)
        height_plan = update_pick_height(side, check_right_connection)
        attempt = 1
        (above, grasp, lift, _), yolo_width = locate_target(
            model, args.class_name, cfg, check_right_connection, height_plan,
            square_cup_heading=square_cup_heading, cup_opening_mm=cup_opening_mm,
        )
        print(f"Planned grasp TCP XYZ (m): {grasp[:3].tolist()}", flush=True)
        width = MEASURED_GRASP_SPANS_MM.get(args.class_name, yolo_width)
        span_source = "D455 outer-rim span" if args.class_name == "plastic_cup" else "YOLO jaw span"
        print(f"{span_source}: {yolo_width:.1f} mm; using {width:.1f} mm for jaw settings.", flush=True)
        target, requested = width_to_count(width, args.jaw_cal)
        if requested > target:
            print(f"Grasp span maps to POS {requested}; closure ceiling caps it at {target}.", flush=True)
        if target == 0:
            raise ValueError("The grasp span maps to fully open jaws.")
        check_stage()
        connection = cleanup.enter_context(socket.create_connection((right_address, 63352), timeout=2))
        gripper = demo["RobotiqGripper"](connection)
        if gripper.read("STA") != 3 or gripper.read("FLT"):
            raise RuntimeError("Activate and check the gripper on the pendant.")
        if gripper.read("GTO") == 1 and gripper.read("OBJ") in (0, 2):
            raise RuntimeError("Start with an empty, stationary gripper.")
        nude_cracker = args.class_name == "nude_cracker"
        force = gripper.read("FOR") if args.force_start is None else args.force_start
        if nude_cracker and args.force_start is None:
            force = NUDE_CRACKER_FORCE
        if not 0 <= force <= MAX_FORCE_REGISTER:
            raise RuntimeError(f"Invalid Robotiq force readback: {force}.")
        force_limit = force if nude_cracker else MAX_FORCE_REGISTER
        if crush_demo:
            print(f"Cracker demo: gentle pickup at POS {target}, FOR {force}/255; "
                  "full closure after the 5 mm lift.", flush=True)
        elif failure_demo:
            print(f"Failure demo: one closure to POS {target} at FOR {force}/255.", flush=True)
        else:
            print(f"Grasp span maps to POS {requested}; sending POS {target}. Starting at FOR {force}/255; "
                  f"retry increment {args.force_step}.", flush=True)
        control = RTDEControlInterface(right_address)
        cleanup.callback(control.disconnect)
        cleanup.callback(control.stopScript)
        waypoints = (stage, above, grasp, lift) if crush_demo or not failure_demo else (stage, above, grasp)
        for pose in waypoints:
            if not control.isPoseWithinSafetyLimits(pose.tolist()):
                raise RuntimeError(f"Controller rejected waypoint: {pose.tolist()}")

        def move(pose):
            check_right_connection()
            if not control.moveL(pose.tolist(), 0.025, 0.10):
                raise RuntimeError("Right-arm linear move failed.")
            check_right_connection()

        def return_to_stage(held_position, *, allowed_states=(2,)):
            verify_transport_grip(gripper, held_position, allowed_states=allowed_states)
            move(above)
            verify_transport_grip(gripper, held_position, allowed_states=allowed_states)
            move(stage)
            verify_transport_grip(gripper, held_position, allowed_states=allowed_states)
            check_stage()
            print("Right arm reached its taught staging TCP. Jaws remain closed.", flush=True)

        plastic_cup = args.class_name == "plastic_cup"
        beige_cube = args.class_name == "beige_cube" and not failure_demo
        single_verification_lift = plastic_cup or beige_cube

        def observe_lift(phase):
            try:
                return side_observation(
                    side, side_model, args.class_name, check_right_connection, phase=phase,
                    jaw_ids=args.jaw_marker_ids,
                )
            except SideTargetLost:
                if not single_verification_lift:
                    raise
                print("D435i lost sight of the object. Holding position for another check.", flush=True)
                return side_observation(
                    side, side_model, args.class_name, check_right_connection, phase=phase,
                    jaw_ids=args.jaw_marker_ids,
                )

        cup_blind_closure_steps = 0
        cube_blind_closure_steps = 0
        metal_block = args.class_name == "metal_block"
        measure_tape = args.class_name == "measure_tape"
        if failure_demo or not metal_block:
            table_reference, _, _ = side_observation(
                side, side_model, args.class_name, check_right_connection, phase="Clear table reference"
            )
        command_gripper(gripper, 0, force, check_right_connection)
        print("Jaws open. Moving right arm to the approach pose.", flush=True)
        move(above)
        cube_front_view = False
        if plastic_cup or beige_cube:
            import cv2
            import pyrealsense2 as rs
            from grasp_preview import CALIBRATED_D455

            detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        if beige_cube:
            try:
                measure_side_jaw_error_pixels(
                    side, side_model, detector, args.jaw_marker_ids, check_right_connection,
                    class_name=args.class_name, timeout=2,
                )
            except JawMarkersUnavailable:
                print("D435i jaw faces unavailable for the cube. Checking alignment before descent.", flush=True)
            else:
                cube_front_view = True
                print("D435i sees the cube jaw faces. Using measured-gap convergence at grasp height.", flush=True)
        if plastic_cup or (beige_cube and not cube_front_view):
            if gripper.read("FLT") or gripper.read("POS") > OPEN_TOLERANCE:
                raise RuntimeError("Descent cancelled because the jaws are not fully open.")
            rim_center_xy = grasp[:2].copy()
            rim_margin_m = ((cup_opening_mm - yolo_width) / 2 - 2.0) / 1000
            tolerance = min(args.side_alignment_mm / 1000, .0025, rim_margin_m)
            if tolerance <= 0:
                raise RuntimeError("Target has insufficient jaw clearance for alignment.")
            # Align at a hover where the D455 can range the jaws and the rim is still clear.
            hover = grasp.copy()
            hover[2] = min(above[2], grasp[2] + .100)
            if hover[2] - grasp[2] < .050:
                raise RuntimeError("Grasp alignment needs at least 50 mm of vertical hover clearance.")
            marker_ids = (args.cup_top_jaw_marker_ids if plastic_cup else None) or args.jaw_marker_ids

            def move_cup_hover(pose):
                demo["check_workspace"](cfg, pose, "Grasp alignment hover")
                if not control.isPoseWithinSafetyLimits(pose.tolist()):
                    raise RuntimeError("Controller rejected cup alignment hover.")
                move(pose)

            alignment_offset_observed = False

            def correct_cup_hover(measure_correction, camera_name):
                nonlocal above, grasp, lift, hover, alignment_offset_observed
                for attempt_index in range(3):
                    move_cup_hover(hover)
                    correction = measure_correction()
                    error = float(np.linalg.norm(correction))
                    print(f"{camera_name} open-jaw center error: {error * 1000:.1f} mm.", flush=True)
                    if error <= tolerance:
                        return
                    alignment_offset_observed = True
                    next_xy = hover[:2] + correction
                    if attempt_index == 2 or np.linalg.norm(next_xy - rim_center_xy) > .050:
                        raise RuntimeError(f"{camera_name} could not align the jaw midpoint within the correction limit.")
                    corrected = [pose.copy() for pose in (above, grasp, lift, hover)]
                    for pose in corrected:
                        pose[:2] = next_xy
                        demo["check_workspace"](cfg, pose, "Grasp alignment correction")
                        if not control.isPoseWithinSafetyLimits(pose.tolist()):
                            raise RuntimeError("Controller rejected a grasp alignment waypoint.")
                    above, grasp, lift, hover = corrected

            try:
                stream = rs.pipeline()
                camera = rs.config()
                camera.enable_device(CALIBRATED_D455)
                camera.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                camera.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                with ExitStack() as alignment_cleanup:
                    profile = stream.start(camera)
                    alignment_cleanup.callback(stream.stop)
                    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                    align = rs.align(rs.stream.color)
                    cv2.namedWindow("D455 cup alignment", cv2.WINDOW_NORMAL)
                    alignment_cleanup.callback(cv2.destroyWindow, "D455 cup alignment")

                    def overhead_correction():
                        midpoint = measure_top_jaw_midpoint(
                            stream, align, detector, depth_scale, marker_ids, cfg["right_base_from_color"],
                            tolerance, check_right_connection,
                        )
                        return rim_center_xy - midpoint

                    correct_cup_hover(overhead_correction, "D455")
            except JawMarkersUnavailable as error:
                print(f"{error} Switching to D435i at hover height.", flush=True)
                def align_with_side_camera():
                    nonlocal alignment_offset_observed
                    if side_reference is not None:
                        rotation = side_reference[1][:3, :3]
                        lateral = side_lateral_direction(rotation)[:2]

                        def calibrated_side_correction():
                            error_m = verify_side_alignment(
                                side, side_model, args.class_name, rotation, args.jaw_marker_ids,
                                tolerance, check_right_connection, measure_only=True,
                            )
                            return -error_m * lateral

                        try:
                            correct_cup_hover(calibrated_side_correction, "D435i")
                            return
                        except JawMarkersUnavailable:
                            pass

                    def measure_pixels():
                        return measure_side_jaw_error_pixels(
                            side, side_model, detector, args.jaw_marker_ids, check_right_connection,
                            class_name=args.class_name,
                        )

                    # Learn the camera's horizontal response to small robot XY moves at hover.
                    anchor = hover.copy()
                    baseline = measure_pixels()
                    alignment_offset_observed |= abs(baseline) > 2
                    probe_m = .006
                    gradient = np.empty(2)
                    try:
                        for axis in range(2):
                            probe = anchor.copy()
                            probe[axis] += probe_m
                            move_cup_hover(probe)
                            gradient[axis] = (measure_pixels() - baseline) / probe_m
                    except JawMarkersUnavailable:
                        move_cup_hover(anchor)
                        raise
                    move_cup_hover(anchor)
                    response = float(gradient @ gradient)
                    if response < (2 / probe_m) ** 2:
                        raise JawMarkersUnavailable("D435i could not track the jaws reliably during the hover probes.")

                    def image_side_correction():
                        return -measure_pixels() * gradient / response

                    correct_cup_hover(image_side_correction, "D435i image")

                side_hover_heights = sorted(
                    {hover[2], min(hover[2], grasp[2] + .075), min(hover[2], grasp[2] + .050)},
                    reverse=True,
                )
                for height in side_hover_heights:
                    hover[2] = height
                    print(f"D435i checking open jaws at {(height - grasp[2]) * 1000:.0f} mm "
                          "above grasp height.", flush=True)
                    move_cup_hover(hover)
                    try:
                        align_with_side_camera()
                        break
                    except JawMarkersUnavailable as error:
                        print(str(error), flush=True)
                else:
                    if alignment_offset_observed:
                        raise RuntimeError("An alignment offset was measured but could not be corrected.")
                    visible, _, _ = side_observation(
                        side, side_model, args.class_name, check_right_connection,
                        phase="Verify target position at lowest hover",
                    )
                    if not matches_table_reference(table_reference, [visible]):
                        raise RuntimeError("D435i sees the target shifted from its planned position. Descent cancelled.")
                    tcp = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
                    if np.linalg.norm(tcp[:2] - rim_center_xy) > tolerance:
                        raise RuntimeError("Right TCP is outside the planned grasp clearance.")
                    if gripper.read("FLT") or gripper.read("POS") > OPEN_TOLERANCE:
                        raise RuntimeError("Descent cancelled because the jaws are not fully open.")
                    print("Jaw markers unavailable; target is still in place. "
                          "Continuing on the checked D455-centered path.", flush=True)
        elif alignment is not None:
            verify_side_alignment(side, side_model, args.class_name, alignment[1][:3, :3],
                                  args.jaw_marker_ids, args.side_alignment_mm / 1000, check_right_connection)
        print(f"Descending with jaws fully open; first closure at grasp height will be POS {target}.",
              flush=True)
        move(grasp)
        if failure_demo:
            state, position = command_gripper(gripper, target, force, check_right_connection)
            if crush_demo:
                if state == 3 and target < MAX_CLOSE:
                    target = min(target + 2, MAX_CLOSE)
                    state, position = command_gripper(gripper, target, force, check_right_connection)
                verify_transport_grip(gripper, position, allowed_states=(state,))
                move(lift)
                if state == 3:
                    observations = []
                    for phase in ("Cracker after soft lift", "Cracker hold"):
                        point, _, contact = observe_lift(phase)
                        if contact == "gap":
                            raise RuntimeError("D435i sees a jaw gap. Cracker demo stopped at lift height.")
                        observations.append(point)
                    if assess_lift(
                        table_reference, observations, args.min_rise_px, args.slip_px, False
                    ) != "stable":
                        raise RuntimeError("D435i could not verify the lifted cracker. Full closure cancelled.")
                verify_transport_grip(gripper, position, allowed_states=(state,))
                state, position = command_gripper(
                    gripper, FULLY_CLOSED_POS, MAX_FORCE_REGISTER, check_right_connection, speed=MAX_GRIPPER_SPEED,
                )
                print(f"Cracker demo closure at lift height: POS {position}, OBJ={state}. Opening jaws.",
                      flush=True)
                command_gripper(gripper, 0, force, check_right_connection)
                move(above)
                move(stage)
                check_stage()
                print("Cracker demo complete. Right arm reached its taught TCP with jaws open.", flush=True)
                return
            _, _, contact = side_observation(
                side, side_model, args.class_name, check_right_connection, phase="Failure demo closed jaws",
                jaw_ids=args.jaw_marker_ids, minimum=args.gap_px,
            )
            empty_closure = state == 3 and gripper.read("OBJ") == 3 and contact != "gap"
            command_gripper(gripper, 0, force, check_right_connection)
            if not empty_closure:
                print("Failure demo condition was not observed. Arm stopped with jaws open.", flush=True)
                return
            visible, _, _ = side_observation(
                side, side_model, args.class_name, check_right_connection, phase="Confirm object on table"
            )
            if not matches_table_reference(table_reference, [visible]):
                raise RuntimeError("D435i could not verify the object on the table after release.")
            move(above)
            move(stage)
            check_stage()
            print("Failure demonstrated: the right arm returned empty to its taught staging TCP.", flush=True)
            return
        previous_position = None
        while True:
            print(f"Attempt {attempt}: {args.class_name}, grasp span {width:.1f} mm, "
                  f"POS {target}, FOR {force}/255.", flush=True)
            state, position = command_gripper(gripper, target, force, check_right_connection)
            close_delta = "" if previous_position is None else f"; change from last closure {position - previous_position:+d} counts"
            print(f"Closure feedback: requested POS {target}, actual POS {position}, "
                  f"OBJ={state}, motor current ~{10 * gripper.read('COU')} mA{close_delta}.", flush=True)
            if nude_cracker and attempt == 1 and state == 3 and target < MAX_CLOSE:
                target = min(target + 2, MAX_CLOSE)
                state, position = command_gripper(gripper, target, force, check_right_connection)
                print(f"Cracker gentle closure at POS {target}, OBJ={state}.", flush=True)
            previous_position = position
            if metal_block and state == 2:
                print("Gripper reports contact on closing. Returning to the taught staging TCP.", flush=True)
                return_to_stage(position)
                return
            if state == 3 and (metal_block or measure_tape):
                next_target = min(target + args.closure_step, MAX_CLOSE)
                if next_target == target:
                    raise RuntimeError("No gripper contact confirmed at the closure limit. Inspect before continuing.")
                print(f"No contact reported. Narrowing POS {target} → {next_target} at grasp height.",
                      flush=True)
                target = next_target
                attempt += 1
                continue
            print("D435i: checking the closed jaws at grasp height, before lifting.", flush=True)
            try:
                before, gap_ratio, contact = side_observation(
                    side, side_model, args.class_name, check_right_connection, phase="Before lift",
                    jaw_ids=args.jaw_marker_ids, minimum=args.gap_px,
                )
            except SideTargetLost:
                if gripper.read("FLT"):
                    raise
                before, gap_ratio, contact = table_reference, None, "object_occluded"
                print("D435i lost the object at grasp height.",
                      flush=True)
            if contact == "gap" and not nude_cracker:
                normal_step = args.closure_step
                if args.class_name in FRONTAL_GAP_CLASSES:
                    normal_step = min(normal_step, 5)
                step = retry_closure_step(width, gap_ratio, normal_step, args.jaw_cal, aggressive=beige_cube)
                if state == 2:
                    step = min(step, 4) if beige_cube else 1
                next_target = min(target + step, MAX_CLOSE)
                if next_target == target:
                    raise RuntimeError("D435i still sees a jaw gap at the maximum closure position.")
                print(f"D435i sees a jaw gap. Staying at grasp height and narrowing POS "
                      f"{target} → {next_target}.", flush=True)
                target = next_target
                attempt += 1
                continue
            if plastic_cup:
                if state == 2 or contact == "both":
                    boosted_force = min(force + round(.02 * MAX_FORCE_REGISTER), MAX_FORCE_REGISTER)
                    print(f"Cup contact established. Tightening at grasp height: FOR {force} → "
                          f"{boosted_force}/255 before the verification lift.", flush=True)
                    if boosted_force > force:
                        state, position = command_gripper(gripper, target, boosted_force, check_right_connection)
                        force = boosted_force
                        if state != 2 and contact != "both":
                            raise RuntimeError("Cup contact was lost during tightening. Stopping before lift.")
                elif cup_blind_closure_steps < MAX_CUP_BLIND_CLOSURE_STEPS and target < MAX_CLOSE:
                    next_target = min(target + min(args.closure_step, 2), MAX_CLOSE)
                    print(f"D435i cannot resolve the cup jaw gaps. Gently narrowing POS "
                          f"{target} → {next_target} at grasp height.", flush=True)
                    target = next_target
                    cup_blind_closure_steps += 1
                    attempt += 1
                    continue
                else:
                    print("Cup tightening limit reached with jaw contact unclear. "
                          "Performing one soft lift for D435i verification.", flush=True)
            if (beige_cube and state == 3 and contact != "both"
                    and cube_blind_closure_steps < MAX_CUBE_BLIND_CLOSURE_STEPS and target < MAX_CLOSE):
                next_target = min(target + min(args.closure_step, 2), MAX_CLOSE)
                print(f"D435i cannot resolve the cube jaw gaps. Narrowing POS {target} → "
                      f"{next_target} at grasp height before the single verification lift.", flush=True)
                target = next_target
                cube_blind_closure_steps += 1
                attempt += 1
                continue
            if contact == "unclear" and not single_verification_lift and not measure_tape:
                next_force = min(force + min(args.force_step, 3), force_limit)
                if next_force > force:
                    print(f"D435i jaw edges unclear. Raising FOR {force} → {next_force}/255 "
                          "at the same jaw position before the verification lift.", flush=True)
                    force = next_force
                    state, position = command_gripper(gripper, target, force, check_right_connection)
                else:
                    print("D435i jaw edges unclear and FOR is at the configured limit. "
                          "Proceeding with the verification lift at the current setting.", flush=True)
            move(lift)
            observations = []
            visible_gap = False
            check_visual_hold = state == 3 and single_verification_lift
            allowed_states = (2, 3) if check_visual_hold else (2,)
            contact_lost = state not in allowed_states or gripper.read("OBJ") not in allowed_states
            try:
                after, _, contact = observe_lift("After lift")
                visible_gap |= contact == "gap"
                observations.append(after)
                hold_until = time.monotonic() + args.hold_seconds
                while time.monotonic() < hold_until:
                    point, _, contact = observe_lift("Checking hold")
                    visible_gap |= contact == "gap"
                    observations.append(point)
                    contact_lost |= gripper.read("OBJ") not in allowed_states
            except SideTargetLost:
                if single_verification_lift:
                    raise RuntimeError(
                        "D435i could not verify the lifted object. Arm stopped at lift height with jaws closed."
                    ) from None
                if check_visual_hold or contact_lost or visible_gap:
                    raise
                if observations and assess_lift(
                    before, observations, args.min_rise_px, args.slip_px, False
                ) != "stable":
                    raise
                verify_transport_grip(gripper, position)
                boosted_force = min(force + round(0.02 * MAX_FORCE_REGISTER), force_limit)
                print(f"D435i lost sight of the lifted object; gripper contact confirmed. "
                      f"FOR {force} → {boosted_force}/255.", flush=True)
                if boosted_force > force:
                    command_gripper(gripper, target, boosted_force, check_right_connection)
                return_to_stage(position)
                return
            if gripper.read("FLT"):
                raise RuntimeError("Gripper fault after lift. Check the pendant before continuing.")
            # A stable visual lift plus sustained gripper contact can verify the hold
            # when the side camera cannot see the jaw edges.
            outcome = assess_lift(
                before, observations, args.min_rise_px, args.slip_px, contact_lost or visible_gap
            )
            visual_hold = False
            if single_verification_lift and outcome == "stable":
                # Compare against the open-jaw table view as well as the pre-lift view.
                visual_hold = assess_lift(
                    table_reference, observations, args.min_rise_px, args.slip_px, False
                ) == "stable"
                if not visual_hold:
                    outcome = "uncertain"
            if (state == 3 and gripper.read("GTO") == 1 and gripper.read("OBJ") == 3
                    and matches_table_reference(table_reference, observations)):
                if outcome != "on_table":
                    print("D435i: the post-lift view matches the clear table reference; "
                          "the closed-jaw view likely obscured the object.", flush=True)
                outcome = "on_table"
            rise = float(before[1] - after[1])
            drift = max(float(np.linalg.norm(point - after)) for point in observations)
            print(f"D435i: initial rise {rise:.1f} px, hold drift {drift:.1f} px "
                  f"over {args.hold_seconds:g} s.", flush=True)
            if outcome == "stable":
                if visual_hold:
                    print("D435i verified the lift and steady hold against both references.", flush=True)
                print("D435i verified a stable hold. Checking gripper state before transport.", flush=True)
                return_to_stage(position, allowed_states=(2, 3) if visual_hold and check_visual_hold else (2,))
                return
            if single_verification_lift:
                if outcome == "uncertain":
                    raise RuntimeError("D435i could not confirm the hold. Stopping at lift height.")
                empty_at_lift = (outcome == "on_table" and gripper.read("OBJ") == 3
                                 and matches_table_reference(table_reference, observations))
                if not empty_at_lift:
                    move(grasp)
                    resting, _, _ = side_observation(
                        side, side_model, args.class_name, check_right_connection, phase="Verify set-down",
                    )
                    if np.linalg.norm(resting - table_reference) > 6 or gripper.read("FLT"):
                        raise RuntimeError("Set-down could not be verified. Jaws remain closed.")
                command_gripper(gripper, 0, force, check_right_connection)
                print("Hold was not verified. Object left on the table after one soft lift.", flush=True)
                return
            if outcome == "uncertain":
                if (state == 3 and gripper.read("GTO") == 1 and gripper.read("OBJ") == 3
                        and can_recheck_table(before, observations, args.min_rise_px, args.slip_px)):
                    outcome = "recheck_table"
                    print("Target is steady and the gripper reports no contact. "
                          "Checking the table with the jaws open before retrying.", flush=True)
                else:
                    raise RuntimeError("Object moved too far or its lift is unclear. Inspect before continuing.")
            if outcome in ("slipped", "near_table"):
                reason = ("Lift hold could not be confirmed" if outcome == "slipped"
                          else "Small movement below the lift threshold")
                print(f"{reason}. Lowering with the jaws closed and checking the set-down.",
                      flush=True)
                move(grasp)
                resting, _, _ = side_observation(side, side_model, args.class_name, check_right_connection,
                                              phase="Verify set-down")
                if np.linalg.norm(resting - before) > 6 or gripper.read("FLT"):
                    raise RuntimeError("Set-down could not be verified. Jaws remain closed.")
            if nude_cracker:
                command_gripper(gripper, 0, force, check_right_connection)
                print("Cracker left on the table after the tip-grasp trial.", flush=True)
                return
            if outcome == "slipped":
                increment = min(args.force_step, 3)
                closure_step = 1
            else:
                increment = args.force_step if gap_ratio is None else max(args.force_step, args.gap_force_step)
                closure_step = retry_closure_step(width, gap_ratio, args.closure_step, args.jaw_cal)
            next_target = min(target + closure_step, MAX_CLOSE)
            next_force = min(force + increment, force_limit)
            can_adjust = (next_target, next_force) != (target, force)
            if not can_adjust:
                print(f"No further adjustment available at POS {target}, FOR {force}/255.", flush=True)
                return
            command_gripper(gripper, 0, force, check_right_connection)
            if outcome == "recheck_table":
                visible, _, _ = side_observation(
                    side, side_model, args.class_name, check_right_connection, phase="Clear table recheck"
                )
                if not matches_table_reference(table_reference, [visible]):
                    raise RuntimeError("The clear view shows the object shifted. Inspect before retrying.")
            print(f"Retrying from grasp height with POS {target} → {next_target} "
                  f"and FOR {force} → {next_force}/255.", flush=True)
            if outcome in ("on_table", "recheck_table"):
                move(grasp)
            target, force = next_target, next_force
            attempt += 1


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
