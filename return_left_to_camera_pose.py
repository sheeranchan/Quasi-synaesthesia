#!/usr/bin/env python3
"""Preview or execute a return to the taught left-arm D455 camera pose."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

LEFT = "192.168.10.12"
CONFIG = Path.home() / "pnpDemo/grasp_calibration.json"
POSE_TOLERANCE = .005
STATIONARY_TOLERANCE = .01


def joints(value, label):
    values = np.asarray(value, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"Expected six finite values for {label}.")
    return values


def nearest_equivalent(current, taught):
    return current + (taught - current + np.pi) % (2 * np.pi) - np.pi


def stationary_position(receiver):
    if not receiver.isConnected():
        raise RuntimeError("Left-arm RTDE receive is disconnected.")
    if receiver.isProtectiveStopped() or receiver.isEmergencyStopped():
        raise RuntimeError("Left arm reports a protective or emergency stop.")
    speed = np.max(np.abs(joints(receiver.getActualQd(), "left joint speeds")))
    if speed > STATIONARY_TOLERANCE:
        raise RuntimeError(f"Left arm is moving ({speed:.5f} rad/s).")
    return joints(receiver.getActualQ(), "left joint positions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--execute", action="store_true", help="Move after checking the joint path is clear")
    args = parser.parse_args()
    config = json.loads(args.config.expanduser().read_text())
    taught = joints(config["left_camera_joints_rad"], "taught left camera pose")

    from rtde_receive import RTDEReceiveInterface

    with ExitStack() as cleanup:
        receiver = RTDEReceiveInterface(LEFT)
        cleanup.callback(receiver.disconnect)
        current = stationary_position(receiver)
        target = nearest_equivalent(current, taught)
        print(f"Current left joints (rad): {current.tolist()}", flush=True)
        print(f"Taught left joints (rad): {taught.tolist()}", flush=True)
        print(f"Commanded joint target (rad): {target.tolist()}", flush=True)
        if np.max(np.abs(target - current)) <= POSE_TOLERANCE:
            print("Left arm is already at the stationary D455 pose.")
            return
        if not args.execute:
            print("Preview only. Check the joint path before adding --execute.")
            return

        from rtde_control import RTDEControlInterface

        control = RTDEControlInterface(LEFT)
        cleanup.callback(control.disconnect)
        cleanup.callback(control.stopScript)
        if not control.isJointsWithinSafetyLimits(target.tolist()):
            raise RuntimeError("Controller rejected the joint target.")
        if np.max(np.abs(stationary_position(receiver) - current)) > .002:
            raise RuntimeError("Left arm changed position after planning.")
        if not control.moveJ(target.tolist(), .10, .15):
            raise RuntimeError("Left-arm joint move failed.")
        arrived = stationary_position(receiver)
        error = np.max(np.abs(nearest_equivalent(arrived, taught) - arrived))
        if error > POSE_TOLERANCE:
            raise RuntimeError(f"Final joint error {error:.5f} rad exceeds {POSE_TOLERANCE:.3f} rad.")
        print("Left arm reached the stationary D455 camera pose.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
