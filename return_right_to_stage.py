#!/usr/bin/env python3
"""Preview or execute a return to the taught right UR5e staging TCP."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

RIGHT = "192.168.10.13"
CONFIG = Path.home() / "pnpDemo/grasp_calibration.json"


def vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Invalid {label}; expected {size} finite numbers.")
    return result


def return_path(current, stage, minimum, maximum):
    lifted = current.copy()
    lifted[2] = max(current[2], stage[2])
    translated = lifted.copy()
    translated[:2] = stage[:2]
    aligned = translated.copy()
    aligned[3:] = stage[3:]
    waypoints = []
    previous = current
    for name, pose in (
        ("Current TCP", current),
        ("Vertical rise", lifted),
        ("Transfer above staging", translated),
        ("Align with taught orientation", aligned),
        ("Taught staging TCP", stage),
    ):
        if np.any(pose[:3] < minimum) or np.any(pose[:3] > maximum):
            raise ValueError(f"{name} is outside the calibrated workspace: {pose[:3].tolist()}")
        if not np.allclose(pose, previous, rtol=0, atol=1e-5):
            waypoints.append((name, pose))
        previous = pose
    return waypoints


def stationary_pose(receiver):
    if not receiver.isConnected():
        raise RuntimeError("Right-arm RTDE receive is disconnected.")
    if receiver.isProtectiveStopped() or receiver.isEmergencyStopped():
        raise RuntimeError("The right arm reports a protective or emergency stop.")
    if np.max(np.abs(vector(receiver.getActualQd(), 6, "joint speeds"))) > 0.01:
        raise RuntimeError("Wait until the right arm is stationary.")
    return vector(receiver.getActualTCPPose(), 6, "actual right-arm TCP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--execute", action="store_true", help="Move after confirming the route is clear")
    parser.add_argument("--speed", type=float, default=.20,
                        help="Linear return speed in m/s (default: %(default)s)")
    parser.add_argument("--acceleration", type=float, default=.50,
                        help="Linear acceleration in m/s² (default: %(default)s)")
    args = parser.parse_args()
    if (not np.isfinite([args.speed, args.acceleration]).all()
            or min(args.speed, args.acceleration) <= 0):
        parser.error("--speed and --acceleration must be finite and positive.")
    cfg = json.loads(args.config.expanduser().read_text())
    stage = vector(cfg["right_stage_pose"], 6, "taught right-arm staging TCP")
    minimum = vector(cfg["workspace_min_m"], 3, "workspace minimum")
    maximum = vector(cfg["workspace_max_m"], 3, "workspace maximum")
    if np.any(minimum >= maximum):
        raise ValueError("Invalid calibrated workspace bounds.")

    from rtde_receive import RTDEReceiveInterface

    with ExitStack() as stack:
        receiver = RTDEReceiveInterface(RIGHT)
        stack.callback(receiver.disconnect)
        current = stationary_pose(receiver)
        waypoints = return_path(current, stage, minimum, maximum)
        print(f"Current TCP: {current.tolist()}", flush=True)
        print(f"Taught staging TCP: {stage.tolist()}", flush=True)
        print(f"Return settings: {args.speed * 1000:g} mm/s, "
              f"{args.acceleration * 1000:g} mm/s².", flush=True)
        for name, pose in waypoints:
            print(f"{name}: {pose.tolist()}", flush=True)
        if not waypoints:
            print("Right arm is already at the taught staging TCP.")
            return
        if not args.execute:
            print("Preview only. Add --execute once you have confirmed the route is clear.")
            return

        import cv2
        from rtde_control import RTDEControlInterface

        control = RTDEControlInterface(RIGHT)
        stack.callback(control.disconnect)
        stack.callback(control.stopScript)
        for name, pose in waypoints:
            if not control.isPoseWithinSafetyLimits(pose.tolist()):
                raise RuntimeError(f"Controller rejected waypoint: {name}.")
        if not np.allclose(stationary_pose(receiver), current, rtol=0, atol=.002):
            raise RuntimeError("Right-arm TCP changed after planning.")
        for name, pose in waypoints:
            stationary_pose(receiver)
            if not control.moveL(pose.tolist(), args.speed, args.acceleration):
                raise RuntimeError(f"Linear move failed: {name}.")
        arrived = stationary_pose(receiver)
        if np.linalg.norm(arrived[:3] - stage[:3]) > .003:
            raise RuntimeError(f"Controller finished outside the 3 mm staging tolerance: {arrived.tolist()}")
        actual_rotation = cv2.Rodrigues(arrived[3:])[0]
        taught_rotation = cv2.Rodrigues(stage[3:])[0]
        error_rotation = cv2.Rodrigues(taught_rotation.T @ actual_rotation)[0]
        if np.linalg.norm(error_rotation) > .02:
            raise RuntimeError("Right-arm orientation is outside the taught staging tolerance.")
        print("Right arm reached the taught staging TCP.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(str(error)) from error
