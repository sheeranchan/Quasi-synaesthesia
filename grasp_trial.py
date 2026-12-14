#!/usr/bin/env python3
"""Run a fixed-orientation grasp and 5 mm proof lift and 300 mm final lift on the calibrated right UR5e."""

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
WEIGHTS = Path.home() / "quasi-synaesthesia/yolo/runs/d455_obb/weights/best.pt"
MAX_CLOSE = 191
FULLY_CLOSED_POS = 255
MAX_GRIPPER_SPEED = 255
MAX_CUP_BLIND_CLOSURE_STEPS = 9
CUP_SQUARE_ASPECT_LIMIT = 1.10
FRONTAL_GAP_CLASSES = ("plastic_cup", "beige_cube")
CUP_SIDEWALL_DROP_M = 0.004
SIDE_WINDOW = "D435i lift verification"
NOMINAL_OPEN_MM = 85.0
MEASURED_GRASP_SPANS_MM = {"plastic_cup": 70.0, "nude_cracker": 35.0}
NUDE_CRACKER_HEIGHT_M = 0.005
NUDE_CRACKER_FORCE = 13
LIFT_M = 0.100
CRACKER_DEMO_LIFT_M = 0.005
OPEN_TOLERANCE = 5
MAX_FORCE_REGISTER = 255
CONSOLIDATION_STEP = round(.025 * MAX_FORCE_REGISTER)
CUBE_FORCE_RESERVE = 3 * CONSOLIDATION_STEP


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
    box_low = np.floor(corners.min(axis=0)).astype(int)
    box_high = np.ceil(corners.max(axis=0)).astype(int)
    seed = None
    for margin in (padding, 2 * padding, 4 * padding):
        low = np.maximum(box_low - margin, 0)
        high = np.minimum(box_high + margin, [width, height])
        x0, y0 = low
        x1, y1 = high
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if seed is None:
            threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            min_area = .15 * gray.size
        _, mask = cv2.threshold(gray, max(160, threshold), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if seed is not None:
            # Follow the original bright component when the crop is expanded.
            seed_in_crop = tuple((seed - low).astype(float))
            contours = [c for c in contours if cv2.pointPolygonTest(c, seed_in_crop, False) >= 0]
        if not contours:
            raise ValueError("D455 cannot see the cup's outer rim.")
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        if len(contour) < 24 or cv2.contourArea(contour) < min_area:
            raise ValueError("D455 cup rim outline is too small.")
        near_low = contour.min(axis=0) <= 1
        near_high = contour.max(axis=0) >= high - low - 2
        if not (np.any(near_low) or np.any(near_high)):
            break
        if np.any(near_low & (low == 0)) or np.any(near_high & (high == [width, height])):
            raise ValueError("D455 cup rim touches the edge of the camera image.")
        seed = contour[0] + low
    else:
        raise ValueError("D455 rim outline still reaches outside the search crop. Check cup position and nearby bright objects.")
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


def fit_bright_cup_opening(image, corners, cv2):
    """Locate the bright opening itself, excluding the dark surround and OBB edges."""
    corners = np.asarray(corners, dtype=float)
    short = float(min(np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)))
    if short < 20:
        raise ValueError("Cup opening is too small for reliable measurement.")
    lo = np.maximum(np.floor(corners.min(axis=0)).astype(int)-3, 0)
    hi = np.minimum(np.ceil(corners.max(axis=0)).astype(int)+4, [image.shape[1], image.shape[0]])
    gray = cv2.GaussianBlur(cv2.cvtColor(image[lo[1]:hi[1],lo[0]:hi[0]], cv2.COLOR_BGR2GRAY), (3,3), 0)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(corners-lo).astype(np.int32), 255)
    values = gray[mask > 0]
    if len(values) == 0:
        raise ValueError("Empty cup search region.")
    otsu, _ = cv2.threshold(values.reshape(-1,1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    theta = np.linspace(0, 2*np.pi, 96, endpoint=False)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    center_box = corners.mean(axis=0)-lo
    best = None
    def sample(points):
        return cv2.remap(gray, points[:,0].astype(np.float32)[None,:], points[:,1].astype(np.float32)[None,:],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(float)
    for threshold in sorted(set([max(145, otsu), max(165, otsu), 185, 205, 225])):
        binary = ((gray >= threshold) & (mask > 0)).astype(np.uint8)*255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 12 or cv2.contourArea(contour) < .12*short**2:
                continue
            c, diam, angle = cv2.fitEllipse(contour)
            c, a = np.asarray(c), np.asarray(diam)/2
            if min(a) < .22*short or max(a) > .53*short or max(a)/min(a) > 1.35:
                continue
            if np.linalg.norm(c-center_box) > .28*short:
                continue
            angle = np.deg2rad(angle)
            rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            rim = c + (unit*a) @ rot.T
            if np.any(rim < 2) or np.any(rim >= np.array(gray.shape[::-1])-2):
                continue
            normal = (unit/a) @ rot.T
            normal /= np.linalg.norm(normal,axis=1,keepdims=True)
            delta = max(1.5,.025*short)
            contrast = sample(rim-delta*normal)-sample(rim+delta*normal)
            supported = contrast >= 15
            sectors = np.count_nonzero(supported.reshape(12,8).sum(axis=1)>=3)
            if np.mean(supported) < .55 or sectors < 9:
                continue
            inside = sample(c+.65*(rim-c))
            if np.median(inside) < 150:
                continue
            local = ((contour.reshape(-1,2)-c) @ rot)/a
            residual = np.abs(np.linalg.norm(local,axis=1)-1)
            if np.median(residual) > .05 or np.mean(residual < .10) < .75:
                continue
            score = np.mean(supported)+.25*np.mean(np.clip(contrast,0,100)/100)+.2*np.median(inside)/255-.3*np.median(residual)
            if best is None or score > best[0]:
                best = (score, rim+lo)
    if best is None:
        raise ValueError("No independently verified bright cup opening.")
    return best[1]


def fit_cup_image_rim(image, corners, cv2):
    """Find the bright circular/elliptical cup opening, not the full OBB silhouette.

    The OBB limits the search only. Require an actual closed, bright-inside
    edge with distributed support; a box-derived ellipse is never accepted.
    """
    corners = np.asarray(corners, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Invalid cup OBB.")
    try:
        return fit_bright_cup_opening(image, corners, cv2)
    except ValueError:
        pass  # Retain the edge-based fit for less brightly illuminated cups.
    short = float(min(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)))
    if short < 25:
        raise ValueError("Cup opening is too small for reliable rim localisation.")
    pad = max(2, round(.04 * short))
    lo = np.maximum(np.floor(corners.min(axis=0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + pad + 1,
                    [image.shape[1], image.shape[0]])
    gray = cv2.cvtColor(image[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5) if short >= 100 else (3, 3), 0)
    edge = cv2.Canny(gray, 25, 65)
    polygon = np.rint(corners - lo).astype(np.int32)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, polygon, 255)
    edge[mask == 0] = 0
    ys, xs = np.nonzero(edge)
    cloud = np.column_stack((xs, ys)).astype(np.float32)
    if len(cloud) < 20:
        raise ValueError("Cup opening edge is not resolved in the D455 image.")
    distance = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 5)
    theta = np.linspace(0., 2 * np.pi, 72, endpoint=False)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    center_box = corners.mean(axis=0) - lo
    h, w = gray.shape
    edge_tol = max(1.0, .012 * short)
    delta = max(1.5, .025 * short)
    best = None
    seen = set()

    def sample(arr, p):
        return cv2.remap(arr, p[:, 0].astype(np.float32).reshape(1, -1),
                         p[:, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    def evaluate(ellipse):
        nonlocal best
        c, diam, angle = ellipse
        c = np.asarray(c, dtype=float)
        a = np.asarray(diam, dtype=float) / 2
        if not np.isfinite(np.r_[c, a, angle]).all():
            return
        if min(a) < .22 * short or max(a) > .55 * short or max(a) / min(a) > 1.25:
            return
        if np.linalg.norm(c - center_box) > .28 * short:
            return
        key = tuple(np.rint(np.r_[c, a] / max(1., short * .008)).astype(int)) + (round(angle / 10),)
        if key in seen:
            return
        seen.add(key)
        ang = np.deg2rad(angle)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        rim = c + (unit * a) @ rot.T
        normal = (unit / a) @ rot.T
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        inner, outer = rim - delta * normal, rim + delta * normal
        if np.any(outer < 0) or np.any(outer >= [w-1, h-1]):
            return
        # Bright opening inside, darker surroundings outside. The body and
        # other bright regions can interrupt a portion of the rim.
        contrast = sample(gray, inner).astype(float) - sample(gray, outer).astype(float)
        gap = sample(distance, rim)
        supported = (gap <= edge_tol) & (contrast >= 10)
        sectors = supported.reshape(12, 6).sum(axis=1) >= 2
        coverage = float(np.mean(supported))
        if coverage < .50 or np.count_nonzero(sectors) < 8:
            return
        # Require broad angular evidence and reward a sharp image boundary.
        interior = sample(gray, c + .75 * (rim - c)).astype(float)
        score = (coverage + .20 * np.mean(sectors)
                 + .35 * np.mean(interior / 255.)
                 + .18 * np.mean(np.clip(contrast, 0, 80) / 80)
                 - .08 * np.mean(np.minimum(gap / edge_tol, 2))
                 - .30 * (max(a) / min(a) - 1)
                 - .15 * (np.mean(a) / short))
        if best is None or score > best[0]:
            best = (score, rim, c, a, rot)

    def try_fit(points):
        if len(points) < 5:
            return
        try:
            evaluate(cv2.fitEllipse(points.astype(np.float32)))
        except cv2.error:
            pass

    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        p = contour.reshape(-1, 2)
        if len(p) < max(16, .35 * short):
            continue
        try_fit(p)
        for fraction in (.45, .65, .85):
            n = max(5, round(fraction * len(p)))
            doubled = np.concatenate((p, p))
            for start in range(0, len(p), max(1, len(p)//10)):
                try_fit(doubled[start:start+n])
    # Seed with circular candidates for broken contours.
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=max(8, .10 * short), param1=65, param2=20,
                               minRadius=max(5, int(.22 * short)), maxRadius=int(.55 * short))
    if circles is not None:
        for x, y, r in circles[0]:
            evaluate(((x, y), (2*r, 2*r), 0.))
    rng = np.random.default_rng(42)
    # Deterministic RANSAC supplements arcs fragmented by the cup body.
    for _ in range(450):
        try_fit(cloud[rng.choice(len(cloud), 6, replace=False)])
    if best is None:
        raise ValueError("D455 could not verify the actual cup rim edge inside the YOLO box.")
    # Refine with nearby edge points that agree with the selected ellipse.
    _, _, c, a, rot = best
    local = ((cloud - c) @ rot) / a
    residual = np.abs(np.linalg.norm(local, axis=1) - 1) * min(a)
    try_fit(cloud[residual <= edge_tol])
    return best[1] + lo


def cup_table_top_z(corners, depth, scale, deproject, transform, cup_height):
    """Estimate cup top independently from surrounding tabletop depth and side height."""
    corners = np.asarray(corners, dtype=float)
    center = corners.mean(axis=0)
    rotation, translation = transform[:3,:3], transform[:3,3]
    points = []
    for factor in (1.35, 1.65, 1.95):
        border = center + factor*(corners-center)
        for a,b in zip(border,np.roll(border,-1,axis=0)):
            for pixel in np.linspace(a,b,24,endpoint=False):
                x,y = np.rint(pixel).astype(int)
                if 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]:
                    z = float(depth[y,x])*scale
                    if np.isfinite(z) and z > 0:
                        points.append((rotation @ deproject([float(x),float(y)],z)+translation)[2])
    if len(points) < 60:
        return None
    heights = np.asarray(points)
    # Select the dominant horizontal plane; no extrapolation from a single pixel.
    bins = np.arange(heights.min()-.003, heights.max()+.006, .003)
    if len(bins) < 2:
        return None
    counts, edges = np.histogram(heights,bins)
    i = int(np.argmax(counts))
    peak = (edges[i]+edges[i+1])/2
    support = heights[np.abs(heights-peak) <= .004]
    if len(support) < max(40,.55*len(heights)):
        return None
    return float(np.median(support)+cup_height)


def cup_rim_geometry(rim_pixels, depth, depth_scale, deproject, transform, *, expected_top_z=None):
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
    if expected_top_z is not None and np.isfinite(expected_top_z):
        # Hollow cups often return depth from the bottom or the table, not the rim.
        # An independently measured top can correct this downward range bias.
        if rim_z > expected_top_z + .015:
            raise ValueError("D455 rim is above the independently measured cup top; check calibration.")
        if rim_z < expected_top_z - .008:
            rim_z = float(expected_top_z)
    rays = np.array([deproject(pixel.tolist(), 1.0) for pixel in rim_pixels]) @ rotation.T
    center_ray = rotation @ np.array(deproject(center.tolist(), 1.0))
    if np.any(rays[:, 2] >= -1e-6) or center_ray[2] >= -1e-6 or rim_z >= translation[2]:
        raise ValueError("D455 rays cannot be projected onto the cup rim.")
    rim_base = translation + rays * ((rim_z - translation[2]) / rays[:, 2, None])
    center_base = translation + center_ray * ((rim_z - translation[2]) / center_ray[2])
    return rotation.T @ (center_base - translation), rim_base[:, :2] - center_base[:2]


def cube_length_midpoint(corners, jaw_pixels, depth, scale, z):
    """Refine the OBB center along the long axis using the two top-face ends."""
    center = corners.mean(axis=0)
    across = np.subtract(*jaw_pixels, dtype=float)
    width = np.linalg.norm(across)
    if width < 4:
        return center
    across /= width
    along = np.array([-across[1], across[0]])
    length = np.ptp((corners - center) @ along)
    # Look beyond the detection to find both depth transitions. Three tracks
    # must agree, so a hole or a single noisy edge cannot move the grasp.
    radius = int(np.ceil(.7 * length))
    distance = np.arange(-radius, radius + 1)
    midpoints = []
    for offset in (-.2, 0., .2):
        pixels = np.rint(center + distance[:, None] * along + offset * width * across).astype(int)
        x, y = pixels.T
        if min(x) < 0 or min(y) < 0 or max(x) >= depth.shape[1] or max(y) >= depth.shape[0]:
            return center
        samples = depth[y, x] * scale
        background = samples > z + .012
        # Require neighboring background samples on each end.
        pairs = background[:-1] & background[1:]
        left = distance[:-1][pairs & (distance[:-1] < 0)]
        right = distance[:-1][pairs & (distance[:-1] > 0)]
        if not len(left) or not len(right):
            return center
        lo, hi = left[-1] + 1, right[0]
        if not .7 * length <= hi - lo <= 1.3 * length:
            return center
        face = samples[(distance > lo) & (distance < hi)]
        if not len(face) or np.mean(np.abs(face - z) <= .012) < .8:
            return center
        midpoints.append((lo + hi) / 2)
    if np.ptp(midpoints) > 3:
        return center
    return center + along * np.median(midpoints)


def locate_target(model, name, cfg, check_camera, plan, *, square_cup_heading=None, cup_opening_mm=NOMINAL_OPEN_MM,
                  fixed_jaw_heading=None):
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
        previous_rim_source = None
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
                        # YOLO locates the cup; the actual rim must come from RGB edges.
                        rim_source = "Image rim + D455 depth"
                        rim_pixels = fit_cup_image_rim(image, corners, cv2)
                        expected_top = cfg.get("_cup_side_top_z_m")
                        if expected_top is None and cfg.get("_cup_side_height_m") is not None:
                            expected_top = cup_table_top_z(corners, depth_image, scale, deproject,
                                                          cfg["right_base_from_color"], cfg["_cup_side_height_m"])
                        point, rim_xy = cup_rim_geometry(
                            rim_pixels, depth_image, scale, deproject, cfg["right_base_from_color"],
                            expected_top_z=expected_top,
                        )
                        cv2.polylines(display, [np.rint(rim_pixels).astype(np.int32)], True, (0, 220, 255), 2)
                        cv2.circle(display, tuple(np.rint(rim_pixels.mean(axis=0)).astype(int)),
                                   4, (0, 220, 255), -1)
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
                        if name == "beige_cube":
                            pixel = cube_length_midpoint(corners, jaw_pixels, depth_image, scale, point[2])
                            point = np.asarray(deproject(pixel.tolist(), float(point[2])))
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
                    observed_heading = heading
                    if fixed_jaw_heading is not None:
                        heading = fixed_jaw_heading
                    if name == "plastic_cup":
                        projected = rim_xy @ [np.cos(heading), np.sin(heading)] * 1000
                        grasp_span = 2 * float(np.max(np.abs(projected)))
                        clearance_mm = (cup_opening_mm - grasp_span) / 2
                        if clearance_mm < 2.0:
                            raise ValueError(f"Cup rim span {grasp_span:.1f} mm; opening {cup_opening_mm:.1f} mm; "
                                             f"clearance {clearance_mm:.1f} mm/side (need 2 mm).")
                    across = np.array([-np.sin(heading), np.cos(heading)])
                    if name == "plastic_cup":
                        cross_span = 2000 * np.max(np.abs(rim_xy @ across))
                    else:
                        rays = np.array([deproject(pixel.tolist(), 1.) for pixel in corners]) @ rotation.T
                        if np.any(rays[:, 2] >= -1e-6):
                            raise ValueError("Target corners cannot be projected onto the work plane.")
                        corners_xy = rays[:, :2] * ((rotation @ point)[2] / rays[:, 2, None])
                        # Include any offset of the refined grasp center from the box center.
                        cross_span = 2000 * np.max(np.abs((corners_xy - (rotation @ point)[:2]) @ across))
                        if fixed_jaw_heading is not None or name in ("nude_cracker", "rice_cracker"):
                            # Measure clearance along the jaws that will actually be used.
                            jaw_axis = np.array([np.cos(heading), np.sin(heading)])
                            grasp_span = 2000 * np.max(np.abs((corners_xy - (rotation @ point)[:2]) @ jaw_axis))
                    if name == "plastic_cup":
                        if rim_source != previous_rim_source:
                            stable.clear()
                        previous_rim_source = rim_source
                    for old_point, old_heading in stable:
                        angle_error = (observed_heading - old_heading + np.pi / 2) % np.pi - np.pi / 2
                        if name == "plastic_cup" and fixed_jaw_heading is not None:
                            # A round cup's apparent OBB yaw is not the commanded jaw yaw.
                            angle_error = 0.0
                        if np.linalg.norm(point-old_point) > .006 or abs(angle_error) > np.deg2rad(8):
                            stable.clear()
                            break
                    poses = plan(point, heading)
                    stable.append((point, observed_heading))
                    if name == "plastic_cup":
                        detail = f"{rim_source} | clearance {clearance_mm:.1f} mm | stable {len(stable)}/5"
                    else:
                        detail = f"{name}: fixed jaws | stable {len(stable)}/5" if fixed_jaw_heading is not None else f"{name}: edge-aligned | stable {len(stable)}/5"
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
                return poses, grasp_span, cross_span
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


def cracker_positions(span, calibration):
    edge, requested = width_to_count(span, calibration)
    if requested != edge or edge == 0 or edge >= MAX_CLOSE:
        raise ValueError("Cracker edge setting leaves no calibrated travel for a gentle grasp.")
    return edge, min(edge + 2, MAX_CLOSE)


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


def cube_pad_gap(gray, box, minimum):
    """Look for a light clearance strip followed by a dark pad beside the cube."""
    x1, y1, x2, y2 = np.rint(box).astype(int)
    width, height = x2 - x1, y2 - y1
    if width < 16 or height < 16:
        return None
    rows = np.linspace(y1 + .35 * height, y1 + .70 * height, 7).astype(int)
    if rows.min() < 0 or rows.max() >= gray.shape[0]:
        return None
    gaps = []
    for edge, outward in ((x1, -1), (x2, 1)):
        columns = edge + outward * np.arange(1, max(8, width // 2))
        columns = columns[(columns >= 0) & (columns < gray.shape[1])]
        measurements = []
        for row in rows:
            profile = gray[row, columns].astype(float)
            # Require a contiguous dark pad beyond a distinctly brighter strip.
            dark = profile < 65
            starts = np.flatnonzero(dark[:-2] & dark[1:-1] & dark[2:])
            if len(starts):
                gap = int(starts[0])
                if (gap >= minimum and np.percentile(profile[:gap], 20)
                        > np.mean(profile[gap:gap+3]) + 25):
                    measurements.append(gap)
        if len(measurements) >= 5 and np.ptp(measurements) <= max(3, width * .05):
            gaps.append(np.median(measurements))
    return sum(gaps) / width if gaps else None


def side_observation(stream, model, name, check_camera, *, phase, jaw_ids=None, minimum=5, check_cube_pads=False, check_cracker_pads=False, confidence=.50):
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
        frames = stream.wait_for_frames(1000)
        color = frames.get_color_frame()
        if not color:
            continue
        frame = np.asanyarray(color.get_data())
        result = model.predict(frame, imgsz=320, conf=confidence, verbose=False)[0]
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
                        elif (clearance is not None and max(clearance) >= minimum
                              and (check_cube_pads or min(clearance) >= -3)):
                            contact = "gap"
                            if name in FRONTAL_GAP_CLASSES:
                                # Use the visible clearance even when only one jaw has a gap.
                                gap_ratio = sum(max(0, gap) for gap in clearance) / (x2 - x1)
                            else:
                                gap_ratio = max(0, min(clearance)) / (x2 - x1)
                            for left, right in ((jaws[0][0], x1), (x2, jaws[1][0])):
                                cv2.rectangle(overlay, (round(left), round(y1)),
                                              (round(right), round(y2)), (0, 0, 255), 2)
            if check_cracker_pads:
                edges = cracker_side_edges(frame, box)
                if edges is not None:
                    pad_left, cracker_left, cracker_right, pad_right = edges
                    gaps_px = (cracker_left - pad_left, pad_right - cracker_right)
                    if min(gaps_px) >= -2 and max(gaps_px) > 2:
                        contact = "gap"
                        gap_ratio = sum(max(0, gap) for gap in gaps_px) / (cracker_right - cracker_left)
                    elif max(abs(gap) for gap in gaps_px) <= 2 and contact != "gap":
                        contact = "both"
            if check_cube_pads and contact != "gap":
                pad_gap = cube_pad_gap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), box, minimum)
                if pad_gap is not None:
                    gap_ratio, contact = pad_gap, "gap"
            gaps.append(gap_ratio)
            contact_states.append(contact)
        else:
            points.clear()
            gaps.clear()
            contact_states.clear()
        show_side_view(overlay, f"{phase} | {name}: {len(matches)} matches")
        if len(points) == 3:
            contact = contact_states[0] if all(item == contact_states[0] for item in contact_states) else "unclear"
            if check_cube_pads and "gap" in contact_states:
                contact = "gap"
            gap = min(value for value in gaps if value is not None) if contact == "gap" else None
            return np.mean(points, axis=0), gap, contact
    if missing_frames >= 3:
        raise SideTargetLost("D435i found no target above the configured confidence threshold in consecutive side-view frames.")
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


def matches_table_reference(reference, observations, tolerance_px=5):
    points = np.asarray(observations)
    return bool(np.max(np.linalg.norm(points - reference, axis=1)) <= tolerance_px)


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
    if min(rise) >= minimum_rise and max(drift) <= slip_threshold and not contact_lost:
        return "stable"
    if np.max(np.linalg.norm(points - before, axis=1)) <= 4:
        return "on_table"
    lateral_from_grasp = np.max(np.abs(points[:, 0] - before[0]))
    if (max(rise) < minimum_rise and min(rise) >= -4
            and lateral_from_grasp <= 6 and max(drift) <= slip_threshold):
        return "near_table"
    lateral = np.max(np.abs(points[:, 0] - points[0, 0]))
    if rise[0] >= minimum_rise and min(rise) >= -4 and lateral <= 8 and max(drift) <= 12:
        return "slipped"
    return "uncertain"


def classify_cup_proof_hold(before, observations, minimum_rise, slip_threshold,
                            hard_conflict, contact_unverified):
    """Keep observed motion separate from ambiguous Robotiq contact feedback."""
    points = np.asarray(observations, dtype=float)
    rise = before[1] - points[:, 1]
    drift = np.linalg.norm(points - points[0], axis=1)
    visual_hold = min(rise) >= minimum_rise and max(drift) <= slip_threshold
    if visual_hold:
        if hard_conflict:
            return "contact_unverified"
        if contact_unverified:
            return "visual_hold"
        return "stable"
    outcome = assess_lift(before, points, minimum_rise, slip_threshold, hard_conflict)
    if outcome == "slipped":
        # A loss of confidence alone is not observed downward motion.
        downward = points[:, 1] - np.minimum.accumulate(points[:, 1])
        if max(downward) <= slip_threshold:
            return "uncertain"
    return outcome


def side_depth_snapshot(stream, align, check_connection):
    """Median aligned depth in metres for a stationary D435i view."""
    frames = []
    stream.poll_for_frames()
    for _ in range(3):
        check_connection()
        depth = align.process(stream.wait_for_frames(1000)).get_depth_frame()
        if not depth:
            return None
        frames.append(np.asanyarray(depth.get_data()).astype(float) * depth.get_units())
    return np.median(frames, axis=0), depth.profile.as_video_stream_profile().get_intrinsics().fx


def visible_tip_width(background, view, target):
    """Measure the new foreground just above the target, across the open fingertips."""
    if background is None or view is None:
        return None
    image, fx = view
    x, y = np.rint(target).astype(int)
    # Restrict the search to a jaw-width either side of the target at its range.
    samples = background[0][max(0,y-3):y+4, max(0,x-3):x+4]
    valid = samples[samples > 0]
    if valid.size < 12:
        return None
    z = float(np.median(valid))
    radius = int(np.ceil(.11 * fx / z))
    left, right = max(0, x-radius), min(image.shape[1], x+radius+1)
    crop = image[:y, left:right]
    prior = background[0][:y, left:right]
    foreground = (crop > 0) & (np.abs(crop-z) < .20) & (prior - crop > .025)
    rows = np.flatnonzero(foreground.sum(axis=1) >= 4)
    if rows.size < 5:
        return None
    widths = []
    for row in rows[rows >= rows[-1]-8]:
        cols = np.flatnonzero(foreground[row])
        if cols[0] == 0 or cols[-1] == crop.shape[1]-1:
            return None
        widths.append((cols[-1]-cols[0]) * np.median(crop[row, cols]) / fx)
    return float(np.median(widths)) if len(widths) >= 5 else None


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
                     fraction_from_top=.5, *, extra_depth_m=0.0, top_callback=None):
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
            if top_callback is not None:
                top_callback(float(np.median(tops)))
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
    # Reuse the calibrated vertical TCP offset across the validated workspace.
    # This assumes unchanged tool orientation, TCP and camera calibration.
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


def pad_inner_edges(gray, box, opening_ratio, *, cracker=False):
    """Find a persistent pair of upright pad edges around the target."""
    x1, y1, x2, y2 = box
    width = x2 - x1
    center = (x1 + x2) / 2
    expected = width * opening_ratio
    if width < 12:
        return None
    lo = max(0, int(center - (1.8 if cracker else .95) * expected))
    hi = min(gray.shape[1], int(center + (1.8 if cracker else .95) * expected))
    # Work upwards from the tips. Reject ambiguous rows and isolated dark edges.
    track = []
    for y in range(min(gray.shape[0]-1, int(y1 + .30 * (y2-y1))),
                   max(0, int(y1 - 1.8 * width)), -1):
        dark = gray[y, lo:hi] < (45 if cracker else 65)
        changes = np.diff(np.r_[False, dark, False].astype(int))
        runs = [(lo+l, lo+r) for l,r in zip(np.flatnonzero(changes == 1),
                                            np.flatnonzero(changes == -1))
                if (.08 if cracker else .035) * width <= r-l <= (.4 if cracker else .24) * width and l > 0 and lo+r < hi]
        pairs = [(left[1], right[0]) for left in runs for right in runs
                 if left[1] < center < right[0]
                 and (.65 if cracker else .78) * expected <= right[0]-left[1] <= (2.8 if cracker else 1.25) * expected]
        if len(pairs) != 1:
            track.clear()
            continue
        if track and max(abs(a-b) for a,b in zip(pairs[0], track[0])) > max(2, .02*width):
            track.clear()
        track.append(pairs[0])
        if len(track) >= max(5, round(.075 * width)):
            return np.median(track, axis=0)
    return None


def cracker_side_edges(frame, box):
    """Use the detected cracker ROI to isolate its golden outline from the table."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1, y1, x2, y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
    if x2-x1 < 12 or y2-y1 < 3:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 35, 75), (45, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if (width >= .45*(x2-x1) and x <= (x2-x1)/2 <= x+width
                and cv2.contourArea(contour) >= .2 * width * height):
            candidates.append((x1+x, y1+y, x1+x+width, y1+y+height))
    if len(candidates) != 1:
        return None
    left, top, right, bottom = candidates[0]
    pads = pad_inner_edges(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (left, top, right, bottom), 1., cracker=True)
    if pads is None:
        return None
    return np.array([pads[0], left, right, pads[1]])


def read_cracker_edges(stream, model, name, check_connection):
    samples = []
    missing = 0
    stream.poll_for_frames()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        check_connection()
        color = stream.wait_for_frames(1000).get_color_frame()
        if not color:
            samples.clear()
            continue
        frame = np.asanyarray(color.get_data())
        prediction = model.predict(frame, imgsz=320, conf=.20, verbose=False)[0]
        matches = [i for i,c in enumerate(prediction.boxes.cls.tolist()) if model.names[int(c)] == name]
        missing = missing + 1 if not matches else 0
        edges = None
        if len(matches) == 1:
            edges = cracker_side_edges(frame, prediction.boxes.xyxy[matches[0]].cpu().numpy())
        overlay = prediction.plot()
        if edges is not None:
            import cv2
            for x in edges:
                cv2.line(overlay, (round(x), 0), (round(x), frame.shape[0]-1), (0,255,255), 1)
        show_side_view(overlay, "D435i cracker pre-grasp edges")
        if edges is None:
            samples.clear()
            continue
        samples.append(edges)
        if len(samples) == 3:
            if np.max(np.ptp(samples, axis=0)) <= 2:
                return np.median(samples, axis=0)
            samples.pop(0)
    if missing >= 3:
        return None
    raise RuntimeError("D435i could not verify both pad and cracker edges. Remaining at hover.")


def measure_side_jaw_error_pixels(stream, model, detector, marker_ids, check_connection, *,
                                  class_name="plastic_cup", timeout=5, require_clearance=False, opening_ratio=None):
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
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        centers = {}
        if marker_ids:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is not None:
                centers = {int(m): corners[i].reshape(4, 2).mean(axis=0) for i,m in enumerate(ids.ravel())}
        overlay = result.plot()
        if len(matches) == 1 and marker_ids and all(marker in centers for marker in marker_ids):
            x1, _, x2, _ = result.boxes.xyxy[matches[0]].cpu().numpy()
            left, right = sorted((centers[m] for m in marker_ids), key=lambda p: p[0])
            separation = right[0] - left[0]
            minimum_span = max(8, .65 * (x2 - x1)) if class_name == "beige_cube" else 8
            clear = left[0] < x1 and right[0] > x2
            if (clear or not require_clearance) and separation >= minimum_span and abs(right[1] - left[1]) <= .2 * separation:
                jaw_x = float((left[0] + right[0]) / 2)
                cup_x = float((x1 + x2) / 2)
                readings.append(jaw_x - cup_x)
                for x, color_value in ((jaw_x, (0, 255, 255)), (cup_x, (0, 180, 255))):
                    x = round(x)
                    cv2.line(overlay, (x, 35), (x, overlay.shape[0] - 1), color_value, 2)
            else:
                readings.clear()
        elif len(matches) == 1 and opening_ratio is not None:
            box = result.boxes.xyxy[matches[0]].cpu().numpy()
            pads = pad_inner_edges(gray, box, opening_ratio)
            jaw_x = None if pads is None else float(np.mean(pads))
            if jaw_x is None:
                readings.clear()
            else:
                cup_x = float((box[0] + box[2]) / 2)
                readings.append(jaw_x - cup_x)
                for x, tint in ((jaw_x, (0,255,255)), (cup_x, (0,180,255))):
                    cv2.line(overlay, (round(x), 0), (round(x), overlay.shape[0]-1), tint, 2)
        else:
            readings.clear()
        show_side_view(overlay, "D435i open-jaw centerline fallback")
        if len(readings) == 3:
            if np.ptp(readings) <= 1.5:
                return float(np.median(readings))
            readings.pop(0)
    raise JawMarkersUnavailable("D435i could not resolve the target and both jaw markers for alignment.")


def detect_object_class(model, *, timeout=20.0, stable_frames=5):
    """Identify one stable D455 OBB target without commanding robot motion."""
    import cv2
    import pyrealsense2 as rs
    from grasp_preview import CALIBRATED_D455

    if model.task != "obb":
        raise ValueError("Automatic class selection requires the D455 OBB model.")
    pipe = rs.pipeline()
    config = rs.config()
    config.enable_device(CALIBRATED_D455)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    window = "D455 automatic object selection"
    pipe.start(config)
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        deadline = time.monotonic() + timeout
        stable_name = None
        anchor = None
        count = 0
        detail = "Waiting for one object"
        while time.monotonic() < deadline:
            color = pipe.wait_for_frames(2000).get_color_frame()
            if not color:
                stable_name, anchor, count = None, None, 0
                continue
            image = np.asanyarray(color.get_data())
            result = model.predict(image, imgsz=320, conf=0.5, verbose=False)[0]
            boxes = result.obb
            n = len(boxes) if boxes is not None else 0
            display = result.plot()
            if n == 1:
                name = model.names[int(boxes.cls.tolist()[0])]
                corners = boxes.xyxyxyxy[0].cpu().numpy()
                center = corners.mean(axis=0)
                confidence = float(boxes.conf.tolist()[0])
                if (not np.isfinite(corners).all() or np.any(corners < 2)
                        or np.any(corners >= [image.shape[1]-2, image.shape[0]-2])):
                    stable_name, anchor, count = None, None, 0
                    detail = "Target is clipped or invalid"
                else:
                    if name != stable_name or anchor is None or np.linalg.norm(center - anchor) > 5:
                        stable_name, anchor, count = name, center, 1
                    else:
                        count += 1
                    detail = f"{name} ({confidence:.0%}) | stable {count}/{stable_frames}"
            else:
                stable_name, anchor, count = None, None, 0
                detail = ("No target detected" if n == 0 else
                          f"{n} objects visible; isolate one or specify --class-name")
            cv2.putText(display, detail, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (0, 255, 255), 2)
            cv2.imshow(window, display)
            if (cv2.waitKey(1) & 0xff) in (ord("q"), 27):
                raise RuntimeError("Automatic object selection cancelled.")
            if count >= stable_frames:
                print(f"[AUTO-CLASS] Detected {stable_name} ({confidence:.0%}); "
                      f"confirmed in {count} consecutive frames.", flush=True)
                return stable_name
        raise RuntimeError(f"No unique stable object for automatic selection within {timeout:g} seconds. "
                           f"Last observation: {detail}. No robot motion commanded.")
    finally:
        try:
            pipe.stop()
        finally:
            cv2.destroyWindow(window)


def main(*, failure_demo=False):
    description = "Demonstrate one deliberate grasp failure on the right UR5e." if failure_demo else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--class-name", default=None,
                        help="Object class from the YOLO checkpoint (automatic D455 detection if omitted)")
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
    parser.add_argument("--confirm-final-cup", action="store_true",
                        help="If the cup is out of view and OBJ=3 at 300 mm, request an operator visual confirmation before returning")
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
    if args.teach_cube_reference and args.class_name is None:
        args.class_name = "beige_cube"
    if failure_demo and args.class_name is None:
        parser.error("The deliberate failure demo requires an explicit --class-name.")
    if failure_demo and (args.teach_cube_reference
                         or args.class_name not in ("beige_cube", "metal_block", "nude_cracker")):
        parser.error("The failure demo supports beige_cube, metal_block, and nude_cracker.")
    crush_demo = failure_demo and args.class_name == "nude_cracker"
    if (not 1 <= args.force_step <= MAX_FORCE_REGISTER
            or (args.force_start is not None and not 0 <= args.force_start <= MAX_FORCE_REGISTER)):
        parser.error("Require 0 <= force-start <= 255 and 1 <= force-step <= 255.")

    if not 1 <= args.closure_step <= MAX_CLOSE:
        parser.error(f"--closure-step must be between 1 and {MAX_CLOSE}.")
    if args.execute and (failure_demo or args.check_side_alignment) and not args.jaw_marker_ids:
        parser.error("The failure demo and explicit side alignment require --jaw-marker-ids.")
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
    if args.class_name is None:
        print("[AUTO-CLASS] Waiting for a single stable D455 object...", flush=True)
        args.class_name = detect_object_class(model)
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

    cracker_approach = not failure_demo and args.class_name in ("nude_cracker", "rice_cracker")

    def plan(point, heading):
        surface = (cfg["right_base_from_color"] @ np.r_[point, 1.0])[:3]
        # Preserve the measured TCP height while using the D455 box center directly for XY.
        height_offset = np.array([0.0, 0.0, cfg["right_pick_reference_pose"][2] - surface[2]])
        above, grasp = demo["plan_pick"]({**cfg, "grasp_tcp_offset_m": height_offset}, point)
        orientation = stage[3:]
        if cracker_approach:
            orientation, _ = demo["grasp_rotation"](
                np.asarray(cfg["right_pick_reference_pose"][3:], dtype=np.float64),
                heading, cfg.get("gripper_jaw_angle_tcp_deg", 0.0),
            )
        above[3:] = grasp[3:] = orientation
        lift = grasp.copy()
        lift[2] += CRACKER_DEMO_LIFT_M if crush_demo else (.050 if failure_demo else LIFT_M)
        demo["check_workspace"](cfg, lift, "5 mm cracker soft lift" if crush_demo else "300 mm final lift")
        return above, grasp, lift, stage

    side_serial = args.side_serial
    side_reference = alignment or calibration
    if side_reference is not None:
        if side_serial and side_serial != side_reference[0]:
            parser.error("--side-serial must match the calibrated D435i serial.")
        side_serial = side_reference[0]

    cup_opening_mm = min(NOMINAL_OPEN_MM, args.jaw_cal[1]) if args.jaw_cal else NOMINAL_OPEN_MM
    def overhead_point(point, _heading):
        return (cfg["right_base_from_color"] @ np.r_[point, 1.0])[:3]

    if args.teach_cube_reference:
        with ExitStack() as cleanup:
            side = start_side_camera(side_serial, cleanup, depth=True)
            height = side_object_height(side, side_model, "beige_cube", lambda: None)
            top, _, _ = locate_target(model, "beige_cube", cfg, lambda: None, overhead_point)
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

    # The taught stage already faces the D435i. Use its jaw axis for span measurement.
    import cv2

    reference = np.asarray(stage[3:])
    jaw_angle = np.deg2rad(cfg.get("gripper_jaw_angle_tcp_deg", 0.0))
    direction = cv2.Rodrigues(reference)[0] @ [np.cos(jaw_angle), np.sin(jaw_angle), 0.0]
    if not np.isfinite(direction).all() or np.linalg.norm(direction[:2]) < 1e-6:
        raise ValueError("The taught staging jaw axis cannot be projected onto the work plane.")
    fixed_jaw_heading = float(np.arctan2(direction[1], direction[0]))

    if cracker_approach:
        fixed_jaw_heading = None  # use the detected short-axis heading for the thin cracker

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
                top_callback=(lambda z: cfg.__setitem__("_cup_side_top_z_m", z))
                if args.class_name == "plastic_cup" else None,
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
                cfg["_cup_side_height_m"] = height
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
            poses, yolo_width, _ = locate_target(
                model, args.class_name, cfg, lambda: None, height_plan,
                fixed_jaw_heading=fixed_jaw_heading, cup_opening_mm=cup_opening_mm,
            )
        print(f"Planned grasp TCP XYZ (m): {poses[1][:3].tolist()}")
        width = MEASURED_GRASP_SPANS_MM["nude_cracker"] if cracker_approach else MEASURED_GRASP_SPANS_MM.get(args.class_name, yolo_width)
        span_source = "D455 outer-rim span" if args.class_name == "plastic_cup" else "YOLO jaw span"
        print(f"{span_source}: {yolo_width:.1f} mm; using {width:.1f} mm for jaw settings.", flush=True)
        target, requested = width_to_count(width, args.jaw_cal)
        if cracker_approach:
            print(f"Open-jaw cracker approach; first closure at grasp height: POS {target}.")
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
                                 depth=not failure_demo or side_reference is not None or relative_reference is not None)
        height_plan = update_pick_height(side, check_right_connection)
        attempt = 1
        (above, grasp, lift, _), yolo_width, cross_span = locate_target(
            model, args.class_name, cfg, check_right_connection, height_plan,
            fixed_jaw_heading=fixed_jaw_heading, cup_opening_mm=cup_opening_mm,
        )
        print(f"Planned grasp TCP XYZ (m): {grasp[:3].tolist()}", flush=True)
        width = MEASURED_GRASP_SPANS_MM["nude_cracker"] if cracker_approach else MEASURED_GRASP_SPANS_MM.get(args.class_name, yolo_width)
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
        if cracker_approach:
            force = 4 if args.force_start is None else int(np.clip(args.force_start, 3, 5))
            print(f"Cracker grasp force: FOR {force}/255 ({100 * force / 255:.2f}% of full scale).",
                  flush=True)
        elif nude_cracker and args.force_start is None:
            force = NUDE_CRACKER_FORCE
        if not 0 <= force <= MAX_FORCE_REGISTER:
            raise RuntimeError(f"Invalid Robotiq force readback: {force}.")
        if args.class_name == "beige_cube" and not failure_demo:
            reserve = CUBE_FORCE_RESERVE
            initial_limit = MAX_FORCE_REGISTER - reserve
            if force > initial_limit:
                print(f"Starting cube at FOR {initial_limit}/255 to reserve "
                      f"{reserve} counts for consolidation.", flush=True)
                force = initial_limit
        force_limit = force if nude_cracker else MAX_FORCE_REGISTER
        if cracker_approach:
            force_limit = force + 4  # one additional 1.57% consolidation at grasp height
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

        def move(pose, *, speed=.025, acceleration=.10):
            check_right_connection()
            demo["check_workspace"](cfg, pose, "Trial waypoint")
            if not control.isPoseWithinSafetyLimits(pose.tolist()):
                raise RuntimeError("Controller rejected trial waypoint.")
            if not control.moveL(pose.tolist(), speed, acceleration):
                raise RuntimeError("Right-arm linear move failed.")
            check_right_connection()

        plastic_cup = args.class_name == "plastic_cup"
        beige_cube = args.class_name == "beige_cube" and not failure_demo
        single_verification_lift = plastic_cup or beige_cube

        def observe_lift(phase, *, retry=True, confidence=.50):
            try:
                return side_observation(
                    side, side_model, args.class_name, check_right_connection, phase=phase,
                    jaw_ids=args.jaw_marker_ids, confidence=confidence,
                )
            except SideTargetLost:
                if not retry or not single_verification_lift:
                    raise
                print("D435i lost sight of the object. Holding position for another check.", flush=True)
                return side_observation(
                    side, side_model, args.class_name, check_right_connection, phase=phase,
                    jaw_ids=args.jaw_marker_ids, confidence=confidence,
                )

        def converge_cracker(target, state, position, observation):
            nonlocal force
            unclear_travel = 0
            while True:
                _, ratio, edges = observation
                if state == 2 or edges == "both":
                    if force >= force_limit:
                        break
                    force = force_limit
                    print(f"Loading cracker contact at FOR {force}/255.", flush=True)
                elif state == 3 and abs(position - target) <= 2 and edges in ("gap", "unclear"):
                    if edges == "gap":
                        step = min(12, retry_closure_step(width, ratio, args.closure_step,
                                                         args.jaw_cal, aggressive=True))
                    else:
                        step = min(5, args.closure_step, 15 - unclear_travel)
                        unclear_travel += step
                    if step == 0 or target == MAX_CLOSE:
                        break
                    target = min(MAX_CLOSE, target + step)
                    print(f"Closing at grasp height: jaw view={edges}, POS {target}, FOR {force}/255.", flush=True)
                else:
                    break
                state, position = command_gripper(gripper, target, force, check_right_connection)
                try:
                    observation = side_observation(
                        side, side_model, args.class_name, check_right_connection,
                        phase="Cracker closure", jaw_ids=args.jaw_marker_ids, minimum=args.gap_px,
                        check_cracker_pads=True, confidence=.20,
                    )
                except SideTargetLost:
                    if gripper.read("FLT"):
                        raise
                    observation = table_reference, None, "object_occluded"
                    break
            return target, state, position, observation

        cube_consolidations = 0
        def close_cube_to_contact(target, state, position, observation):
            while True:
                center, ratio, edges = observation
                if edges != "gap" and (state == 2 or edges == "both"):
                    return target, state, position, observation
                step = min(2, args.closure_step)
                if edges == "gap":
                    step = retry_closure_step(width, ratio, min(args.closure_step, 5),
                                              args.jaw_cal, aggressive=True)
                    if state == 2:
                        step = min(step, 4)
                narrowed = min(target + step, MAX_CLOSE)
                if narrowed == target:
                    raise RuntimeError("Cube contact unverified at closure limit. Arm remains at grasp height.")
                print(f"Cube jaw view={edges}, OBJ={state}. Closing at grasp height: "
                      f"POS {target} → {narrowed}.", flush=True)
                target = narrowed
                state, position = command_gripper(gripper, target, force, check_right_connection)
                observation = side_observation(
                    side, side_model, args.class_name, check_right_connection, phase="Cube contact before lift",
                    jaw_ids=args.jaw_marker_ids, minimum=args.gap_px, check_cube_pads=True,
                )

        regrasped = False
        while True:
            cup_blind_closure_steps = 0
            metal_block = args.class_name == "metal_block"
            measure_tape = args.class_name == "measure_tape"
            table_reference, _, _ = side_observation(
                side, side_model, args.class_name, check_right_connection, phase="Clear table reference"
            )
            if not failure_demo:
                margin_m = ((cup_opening_mm - yolo_width) / 2 - 2.) / 1000
                if not np.isfinite(margin_m) or margin_m <= 0:
                    raise RuntimeError("D455 plan leaves insufficient open-jaw clearance.")
                tolerance = min(args.side_alignment_mm / 1000, margin_m)
                if cracker_approach:
                    tolerance = min(tolerance, .001)
                print("D455 target pose and open-jaw clearance verified at staging.", flush=True)
            command_gripper(gripper, 0, force, check_right_connection)
            print("Jaws open. Moving right arm to the approach pose.", flush=True)
            if failure_demo:
                move(above)
            else:
                move(above, speed=.10, acceleration=.25)
            if alignment is not None and not plastic_cup:
                verify_side_alignment(side, side_model, args.class_name, alignment[1][:3, :3],
                                      args.jaw_marker_ids, args.side_alignment_mm / 1000, check_right_connection)
            elif plastic_cup and args.cup_top_jaw_marker_ids:
                import cv2
                import pyrealsense2 as rs
                from grasp_preview import CALIBRATED_D455

                detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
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
                except JawMarkersUnavailable:
                    if alignment_offset_observed:
                        raise RuntimeError("Measured jaw offset could not be verified after correction.")
                    print("Top jaw markers unavailable. Using the verified D455 target pose.", flush=True)
            if not failure_demo:
                # Follow the selected pose and verify actual TCP and jaw opening at each height.
                for fraction in (1.0, 0.67, 0.33):
                    waypoint = grasp.copy()
                    waypoint[2] += fraction * (above[2] - grasp[2])
                    move(waypoint)
                    tcp = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
                    if (np.linalg.norm(tcp[:2] - waypoint[:2]) > tolerance
                            or abs(tcp[2] - waypoint[2]) > .003
                            or gripper.read("FLT")
                            or gripper.read("POS") > OPEN_TOLERANCE):
                        raise RuntimeError("Approach TCP or jaw setting check failed.")
            if plastic_cup and not failure_demo:
                # Measure image direction on this setup; camera-left need not be base-left.
                markers = (cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
                           if args.jaw_marker_ids else None)
                def cup_error():
                    if gripper.read("FLT") or gripper.read("POS") > OPEN_TOLERANCE:
                        raise RuntimeError("Cup centering requires fully open jaws.")
                    return measure_side_jaw_error_pixels(
                        side, side_model, markers, args.jaw_marker_ids, check_right_connection,
                        opening_ratio=cup_opening_mm / yolo_width,
                    )

                anchor = grasp.copy()
                anchor[2] += .050
                if anchor[2] > above[2]:
                    raise RuntimeError("Insufficient hover clearance for cup centering.")
                hover = anchor.copy()
                move(hover)
                error = cup_error()
                axis = np.array([np.cos(fixed_jaw_heading), np.sin(fixed_jaw_heading)])
                response = None
                checking_grasp = False
                for _ in range(8):
                    if checking_grasp or abs(error) <= 2:
                        checking_grasp = True
                        candidate = grasp.copy()
                        candidate[:2] = hover[:2]
                        move(candidate)
                        error = cup_error()
                        if abs(error) <= 2:
                            for pose in (above, grasp, lift):
                                pose[:2] = candidate[:2]
                            print(f"D435i cup centered at grasp height ({error:+.1f} px).", flush=True)
                            break
                        move(hover)
                    if response is None:
                        baseline = cup_error()
                        probe = hover.copy()
                        probe[:2] += .004 * axis
                        move(probe)
                        response = (cup_error() - baseline) / .004
                        move(hover)
                        if abs(response) < 250:
                            raise RuntimeError("D435i could not measure lateral jaw motion.")
                    step = np.clip(-error / response, -.006, .006)
                    hover[:2] += step * axis
                    if np.linalg.norm(hover[:2] - anchor[:2]) > .025:
                        raise RuntimeError("Cup centering exceeded the 25 mm correction limit.")
                    move(hover)
                    error = cup_error()
                else:
                    raise RuntimeError("Cup centerlines did not align. Closure cancelled.")
            if not (plastic_cup and not failure_demo):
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
                if cracker_approach and previous_position is None and state == 3 and target < MAX_CLOSE:
                    target = min(target + 2, MAX_CLOSE)
                    state, position = command_gripper(gripper, target, force, check_right_connection)
                    print(f"Cracker gentle closure at POS {target}, OBJ={state}.", flush=True)
                previous_position = position
                print("D435i: checking the closed jaws at grasp height, before lifting.", flush=True)
                try:
                    before, gap_ratio, contact = side_observation(
                        side, side_model, args.class_name, check_right_connection, phase="Before lift", confidence=.20 if cracker_approach else .50,
                        jaw_ids=args.jaw_marker_ids, minimum=args.gap_px, check_cube_pads=beige_cube,
                        check_cracker_pads=cracker_approach,
                    )
                except SideTargetLost:
                    if gripper.read("FLT"):
                        raise
                    before, gap_ratio, contact = table_reference, None, "object_occluded"
                    print("D435i lost the object at grasp height.",
                          flush=True)
                if beige_cube:
                    target, state, position, observation = close_cube_to_contact(
                        target, state, position, (before, gap_ratio, contact),
                    )
                    before, gap_ratio, contact = observation
                if cracker_approach:
                    target, state, position, observation = converge_cracker(
                        target, state, position, (before, gap_ratio, contact),
                    )
                    before, gap_ratio, contact = observation
                elif contact == "gap" or (state == 3 and (metal_block or measure_tape)):
                    normal_step = args.closure_step
                    if args.class_name in FRONTAL_GAP_CLASSES:
                        normal_step = min(normal_step, 5)
                    step = retry_closure_step(width, gap_ratio, normal_step, args.jaw_cal, aggressive=beige_cube)
                    if nude_cracker:
                        step = min(step, 2)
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
                if contact == "unclear" and not single_verification_lift and not measure_tape and not cracker_approach:
                    next_force = min(force + min(args.force_step, 5), force_limit)
                    if next_force > force:
                        print(f"D435i jaw edges unclear. Raising FOR {force} → {next_force}/255 "
                              "at the same jaw position before the verification lift.", flush=True)
                        force = next_force
                        state, position = command_gripper(gripper, target, force, check_right_connection)
                    else:
                        print("D435i jaw edges unclear and FOR is at the configured limit. "
                              "Proceeding with the verification lift at the current setting.", flush=True)
                short = grasp.copy()
                short[2] += .005
                move(short)

                def stationary_hold(phase, reference, minimum_rise, *, retry=True):
                    observations = []
                    lost = False
                    vision_only = False
                    cup_contact_unverified = False
                    conflict_reasons = set()
                    deadline = time.monotonic() + args.hold_seconds
                    while len(observations) < 2 or time.monotonic() < deadline:
                        point, _, edges = observe_lift(phase, retry=retry, confidence=.20 if cracker_approach else .50)
                        observations.append(point)
                        if gripper.read("FLT"):
                            raise RuntimeError("Gripper fault during lift verification.")
                        obj = gripper.read("OBJ")
                        gto = gripper.read("GTO")
                        actual_pos = gripper.read("POS")
                        if edges == "gap":
                            conflict_reasons.add("visible jaw gap")
                        if gto != 1:
                            conflict_reasons.add(f"GTO={gto}")
                        if abs(actual_pos - position) > 2:
                            conflict_reasons.add(f"POS changed: {actual_pos} vs {position}")
                        if obj not in (2, 3):
                            conflict_reasons.add(f"OBJ={obj}")
                        lost |= (edges == "gap" or gto != 1
                                 or abs(actual_pos - position) > 2
                                 or obj not in (2, 3)
                                 or (obj == 3 and edges != "both" and not beige_cube and not plastic_cup
                                     and not cracker_approach))
                        vision_only |= obj == 3 and edges != "both"
                        cup_contact_unverified |= plastic_cup and obj == 3
                    if vision_only and not plastic_cup:
                        # Preserve the original threshold for other object classes.
                        minimum_rise = max(5., minimum_rise)
                        lost |= any(table_reference[1] - point[1] < 5 for point in observations)
                        if cracker_approach and cracker_reference is None:
                            lost = True
                    # A 5 mm cup lift uses the original scaled proof-rise threshold.
                    # Do not impose an additional five-pixel floor for OBJ=3.
                    if plastic_cup and conflict_reasons:
                        print("[CUP] Actual grip conflicts: " + ", ".join(sorted(conflict_reasons)), flush=True)
                    if plastic_cup:
                        outcome = classify_cup_proof_hold(
                            reference, observations, minimum_rise, args.slip_px,
                            lost, cup_contact_unverified,
                        )
                    else:
                        outcome = assess_lift(reference, observations, minimum_rise, args.slip_px, lost)
                    rise = min(reference[1] - point[1] for point in observations)
                    drift = max(np.linalg.norm(point - observations[0]) for point in observations)
                    print(f"{phase}: {outcome}, stationary drift {drift:.1f}/{args.slip_px:.1f} px, "
                          f"hold conflict={bool(lost)}, minimum rise {rise:.1f}/{minimum_rise:.1f} px, "
                          f"OBJ={obj}, jaw view={edges}.", flush=True)
                    return outcome, observations

                def confirm_cup_hold(outcome, observations, reference, minimum_rise):
                    """A repeatable visual proof may authorize a cup lift with OBJ=3."""
                    if not plastic_cup:
                        return outcome, observations
                    if outcome == "contact_unverified":
                        raise RuntimeError("[CUP] Actual jaw gap or conflicting controller feedback. "
                                           "Holding at 5 mm; automatic lift cancelled.")
                    if outcome != "visual_hold":
                        return outcome, observations
                    tcp = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
                    qd = demo["vector"](right.getActualQd(), (6,), "right joint speed")
                    if (not np.isfinite(tcp).all() or not np.isfinite(qd).all()
                            or np.linalg.norm(tcp[:3] - short[:3]) > .003
                            or np.max(np.abs(qd)) > .01):
                        raise RuntimeError("[CUP] Proof TCP is not stationary at the commanded height.")
                    verify_transport_grip(gripper, position, allowed_states=(2, 3))
                    # The first stationary_hold already collects multiple frames
                    # over the hold duration. Confirm once more without lowering.
                    checked, new_points = stationary_hold(
                        "Cup stationary recheck", reference, minimum_rise,
                    )
                    combined = np.asarray([*observations, *new_points])
                    if (checked in ("stable", "visual_hold")
                            and np.max(np.linalg.norm(combined - combined[0], axis=1)) <= args.slip_px):
                        verify_transport_grip(gripper, position, allowed_states=(2, 3))
                        print("[CUP] 5 mm visual proof confirmed. OBJ=3 alone is not a slip. "
                              "Continuing to 300 mm lift without lowering or tightening.", flush=True)
                        return "stable", list(combined)
                    raise RuntimeError("[CUP] Repeat visual proof failed; holding at 5 mm.")

                def boost_force():
                    nonlocal cube_consolidations
                    if cracker_approach:
                        return min(force + 4, force_limit)
                    increased = min(force_limit, force + CONSOLIDATION_STEP)
                    if not beige_cube and increased - force < round(.02 * MAX_FORCE_REGISTER):
                        raise RuntimeError("Insufficient force headroom for consolidation.")
                    if beige_cube:
                        cube_consolidations += 1
                        print(f"Cube consolidation {cube_consolidations}.", flush=True)
                    return increased

                # express the expected 5 mm displacement in the side camera image
                # Keep the first observed closed-jaw center fixed across consolidations.
                cracker_reference = before.copy() if cracker_approach and contact != "object_occluded" else None
                short_rise = max(1., args.min_rise_px * .005 / .050)
                outcome, points = stationary_hold("5 mm proof lift", before, short_rise)
                outcome, points = confirm_cup_hold(outcome, points, before, short_rise)
                while outcome != "stable":
                    if outcome == "uncertain":
                        raise RuntimeError("Short-lift target moved outside the recovery range.")
                    move(grasp)
                    resting, _, _ = side_observation(
                        side, side_model, args.class_name, check_right_connection, phase="Verify set-down",
                    )
                    # At the same TCP with closed jaws, the box center can differ
                    # from the unobstructed table view even for a stationary cube.
                    same_closed_view = (beige_cube and outcome == "on_table"
                                        and contact != "object_occluded"
                                        and matches_table_reference(before, [resting]))
                    table_tolerance_px = 6 if cracker_approach else 5
                    table_match = matches_table_reference(table_reference, [resting], table_tolerance_px)
                    if (not table_match and cracker_approach and outcome in ("on_table", "slipped")
                            and contact != "object_occluded"
                            and cracker_reference is not None
                            and matches_table_reference(cracker_reference, [resting])
                            and abs(resting[1] - table_reference[1]) <= table_tolerance_px
                            and matches_table_reference(before, [resting])):
                        print("Cracker set-down confirmed against the closed-jaw view "
                              "and the table height reference.", flush=True)
                        table_match = True
                    if not (same_closed_view or table_match):
                        table_offset = resting - table_reference
                        grasp_offset = resting - before
                        raise RuntimeError(f"Set-down unverified. Offset from table view {table_offset} px, "
                                           f"from pre-lift view {grasp_offset} px (table tolerance {table_tolerance_px} px).")
                    next_force = boost_force()
                    next_target = target
                    if (beige_cube or cracker_approach) and gripper.read("OBJ") == 3 and position >= target - 2:
                        step = 5 if cracker_approach and contact != "object_occluded" else 2
                        next_target = min(MAX_CLOSE, target + min(step, args.closure_step))
                    if cracker_approach and (next_target, next_force) == (target, force):
                        raise RuntimeError("No further gentle adjustment available at this grasp.")
                    if beige_cube and (next_target, next_force) == (target, force):
                        print("No further adjustment at this grasp. Reacquiring the cube.", flush=True)
                        break
                    target = next_target
                    print(f"Consolidating at grasp height: FOR {force} → {next_force}/255, "
                          f"POS {target}. Repeating the 5 mm proof lift.", flush=True)
                    force = next_force
                    state, position = command_gripper(gripper, target, force, check_right_connection)
                    if beige_cube:
                        observation = side_observation(
                            side, side_model, args.class_name, check_right_connection, phase="Consolidated jaws",
                            jaw_ids=args.jaw_marker_ids, minimum=args.gap_px, check_cube_pads=True,
                        )
                        target, state, position, observation = close_cube_to_contact(
                            target, state, position, observation,
                        )
                        resting = observation[0]
                    if cracker_approach:
                        try:
                            observation = side_observation(
                                side, side_model, args.class_name, check_right_connection,
                                phase="Consolidated jaws", jaw_ids=args.jaw_marker_ids,
                                minimum=args.gap_px, check_cracker_pads=True, confidence=.20,
                            )
                        except SideTargetLost:
                            if gripper.read("FLT"):
                                raise
                            observation = resting, None, "object_occluded"
                        target, state, position, observation = converge_cracker(
                            target, state, position, observation,
                        )
                        resting = observation[0]
                    move(short)
                    outcome, points = stationary_hold("Consolidated proof lift", resting, short_rise)
                    outcome, points = confirm_cup_hold(outcome, points, resting, short_rise)
                    before = resting
                    contact = "observed at set-down"
                    retry_cracker = cracker_approach and outcome in ("on_table", "slipped")
                    if outcome != "stable" and not beige_cube and not retry_cracker:
                        raise RuntimeError("Consolidated grasp failed the proof lift.")

                else:
                    if cracker_approach:
                        verify_transport_grip(gripper, position, allowed_states=(2, 3))
                        check_pose = grasp.copy()
                        check_pose[2] += .100
                        print("Checking cracker grip 100 mm above grasp height.", flush=True)
                        move(check_pose)
                        actual = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
                        if not np.isfinite(actual).all() or np.linalg.norm(actual[:3] - check_pose[:3]) > .003:
                            raise RuntimeError("Right TCP did not reach the 100 mm check pose.")
                        try:
                            points = []
                            for _ in range(2):
                                point, _, edges = observe_lift("100 mm cracker check", retry=False, confidence=.20)
                                if edges == "gap":
                                    raise RuntimeError("Visible jaw gap at the 100 mm cracker check.")
                                points.append(point)
                            if assess_lift(table_reference, points, args.min_rise_px, args.slip_px, False) != "stable":
                                raise RuntimeError("D435i could not confirm a lifted cracker at 100 mm.")
                        except SideTargetLost:
                            verify_transport_grip(gripper, position, allowed_states=(2,))
                            print("Cracker occluded at 100 mm. Gripper confirms contact.", flush=True)
                            allowed_states = (2,)
                        else:
                            allowed_states = (2, 3)
                        verify_transport_grip(gripper, position, allowed_states=allowed_states)
                        move(stage, speed=.10, acceleration=.25)
                        check_stage()
                        print("Execution succeeded. Taught TCP reached.", flush=True)
                        return
                    # Preserve the original non-cup transport gate. A cup may
                    # use visual proof at 5 mm, but needs fresh evidence at 300 mm.
                    allowed = (2, 3) if plastic_cup else (2,)
                    verify_transport_grip(gripper, position, allowed_states=allowed)
                    print("[FINAL-LIFT] 5 mm proof passed. Moving to 300 mm lift height.", flush=True)
                    move(lift, speed=.10, acceleration=.25)

                    hold_duration = max(1.0, args.hold_seconds)
                    print(f"[FINAL-LIFT] Pausing for {hold_duration:.1f} s at 300 mm; "
                          "checking grip and stationary TCP.", flush=True)
                    deadline = time.monotonic() + hold_duration
                    samples = 0
                    contact_confirmed = True
                    def check_final_tcp():
                        check_right_connection()
                        actual = demo["vector"](right.getActualTCPPose(), (6,), "actual right TCP")
                        qd = demo["vector"](right.getActualQd(), (6,), "right joint speed")
                        if (not np.isfinite(actual).all() or not np.isfinite(qd).all()
                                or np.linalg.norm(actual[:3] - lift[:3]) > .003
                                or np.max(np.abs(qd)) > .01):
                            raise RuntimeError("Final lift TCP is not stationary at the planned height. "
                                               "Automatic return cancelled.")
                    while True:
                        check_final_tcp()
                        verify_transport_grip(gripper, position, allowed_states=allowed)
                        contact_confirmed &= gripper.read("OBJ") == 2
                        samples += 1
                        if samples >= 3 and time.monotonic() >= deadline:
                            break
                        time.sleep(.10)

                    verified_by = "Robotiq contact"
                    if plastic_cup and not contact_confirmed:
                        # OBJ=3 is not a positive grip indication. Obtain fresh
                        # visual evidence at the final height if it is visible.
                        final_points = []
                        final_edges = []
                        try:
                            for _ in range(2):
                                check_final_tcp()
                                point, _, edges = observe_lift("300 mm cup final check", retry=False, confidence=.20)
                                verify_transport_grip(gripper, position, allowed_states=allowed)
                                if edges == "gap":
                                    raise RuntimeError("[CUP] Visible jaw gap at 300 mm. Return cancelled.")
                                final_points.append(point)
                                final_edges.append(edges)
                        except SideTargetLost:
                            print("[CUP] No cup detection above 20% confidence at 300 mm; visibility is unverified.", flush=True)
                        # Use the observed 5 mm rise as a conservative scale
                        # check, plus a stationary final target. Two visible jaw
                        # contacts provide stronger corroboration when available.
                        if len(final_points) == 2:
                            proof_rise = float(before[1] - np.mean(np.asarray(points)[:, 1]))
                            final_reference = np.mean(points, axis=0)
                            rise = min(final_reference[1] - p[1] for p in final_points)
                            drift = float(np.linalg.norm(final_points[1] - final_points[0]))
                            required_rise = max(args.min_rise_px,
                                .5 * proof_rise * (LIFT_M - .005) / .005)
                            visual_ok = (drift <= args.slip_px and rise >= args.min_rise_px
                                         and (all(e == "both" for e in final_edges)
                                              or rise >= required_rise))
                            print(f"[CUP] Final visual rise={rise:.1f}px, drift={drift:.1f}px, "
                                  f"jaw views={final_edges}.", flush=True)
                        else:
                            visual_ok = False
                        if visual_ok:
                            verified_by = "D435i final visual hold plus stable gripper feedback"
                        elif gripper.read("OBJ") == 2:
                            # Require sustained contact, not a single late sample.
                            until = time.monotonic() + hold_duration
                            while True:
                                check_final_tcp()
                                verify_transport_grip(gripper, position, allowed_states=(2,))
                                if time.monotonic() >= until:
                                    break
                                time.sleep(.10)
                        elif args.confirm_final_cup:
                            print("[CUP] Inspect the cup from a safe position. Confirm only if "
                                  "it is securely held and the return path is clear.", flush=True)
                            if input("Type HELD to confirm final grip: ").strip() != "HELD":
                                raise RuntimeError("Final grip not confirmed. Return cancelled.")
                            verified_by = "operator visual confirmation plus stable gripper feedback"
                        else:
                            raise RuntimeError("[CUP] Final grip unverified: OBJ=3 and no valid visual hold. "
                                               "Remaining at 300 mm; automatic return cancelled.")
                    check_final_tcp()
                    verify_transport_grip(gripper, position, allowed_states=allowed if plastic_cup and verified_by != "Robotiq contact" else (2,))
                    print(f"[FINAL-LIFT] 300 mm check passed ({verified_by}). "
                          "Ending D435i tracking; returning directly to taught TCP.", flush=True)
                    move(stage, speed=.20, acceleration=.50)
                    print("Execution succeeded. Taught TCP reached.", flush=True)
                    return
                command_gripper(gripper, 0, force, check_right_connection)
                move(above)
                move(stage)
                check_stage()
                height_plan = update_pick_height(side, check_right_connection)
                (above, grasp, lift, _), yolo_width, cross_span = locate_target(
                    model, args.class_name, cfg, check_right_connection, height_plan,
                    fixed_jaw_heading=fixed_jaw_heading, cup_opening_mm=cup_opening_mm,
                )
                width = MEASURED_GRASP_SPANS_MM["nude_cracker"] if cracker_approach else MEASURED_GRASP_SPANS_MM.get(args.class_name, yolo_width)
                target, _ = width_to_count(width, args.jaw_cal)
                if target == 0:
                    raise RuntimeError("Reacquired target maps to fully open jaws.")
                regrasped = True
                attempt += 1
                break


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
