#!/usr/bin/env python3
"""Interactive control for one activated Robotiq 2F-85 on a UR controller."""

import argparse
import math
import socket
import time

STATUS = ("moving", "contact while opening", "contact while closing", "at target")
HELP = ("status | watch | pos 115 | pos 45.1% | step +1 | step -0.4% | "
        "force 10 | force 5% | quit")
SPEED = 1


def raw_value(value, relative=False):
    """Convert a raw count or a percentage of the 255-count range."""
    if value.endswith("%"):
        number = float(value[:-1])
        limit = 100
        scale = 255 / 100
    else:
        number = int(value)
        limit = 255
        scale = 1
    if not (-limit if relative else 0) <= number <= limit:
        raise ValueError("Value is outside the allowed range.")
    return round(number * scale)


class Gripper:
    def __init__(self, connection):
        self.connection = connection

    def get(self, register):
        self.connection.sendall(f"GET {register}\n".encode("ascii"))
        reply = bytearray()
        while len(reply) < 64:
            byte = self.connection.recv(1)
            if not byte:
                raise OSError("Gripper closed the connection.")
            if byte == b"\n":
                if reply.strip():
                    break
                reply.clear()
            else:
                reply.extend(byte)
        fields = reply.split()
        if (len(fields) == 2 and fields[0] == register.encode("ascii")
                and fields[1].isdigit() and 0 <= int(fields[1]) <= 255):
            return int(fields[1])
        raise OSError(f"Unexpected reply for {register}: {bytes(reply)!r}")

    def set_move(self, target, force):
        self.connection.sendall(
            f"SET POS {target} SPE {SPEED} FOR {force} GTO 1\n".encode("ascii")
        )
        reply = bytearray()
        for _ in range(3):
            byte = self.connection.recv(1)
            if not byte:
                raise OSError("Gripper closed the connection before acknowledging.")
            reply.extend(byte)
        if reply != b"ack":
            raise OSError(f"Unexpected move acknowledgment: {bytes(reply)!r}")

    def ready(self):
        fault = self.get("FLT")
        if fault or self.get("STA") != 3:
            raise OSError(f"Gripper is not ready (FLT=0x{fault:02x}). Check the pendant.")

    def report(self, args):
        position = self.get("POS")
        go_to = self.get("GTO")
        state = self.get("OBJ") if go_to == 1 else None
        self.print_status(position, state, self.get("COU"), args, go_to)

    def print_status(self, position, state, current, args, go_to=1):
        force = "spring force unavailable"
        if args.cal and state in (1, 2, 3):
            contact, compressed, compression_mm, rate = args.cal
            if contact <= position <= compressed:
                compression = compression_mm * (position - contact) / (compressed - contact)
                force = f"estimated spring force {rate * compression:.2f} N"
        if state is None:
            label = f"no active go-to (GTO={go_to})"
        else:
            label = STATUS[state] if state < len(STATUS) else f"OBJ={state}"
        print(f"POS {position:3d}/255 ({100 * position / 255:5.1f}%) | "
              f"{label} | motor current ~{10 * current} mA | {force}")

    def move(self, value, force, args, relative=False):
        if not args.move:
            raise ValueError("Read-only session. Supply --move and --max-pos to enable motion.")
        self.ready()
        if self.get("GTO") == 1 and self.get("OBJ") == 0:
            raise ValueError("Gripper is already moving.")
        start = self.get("POS")
        target = start + value if relative else value
        if not 0 <= target <= args.max_pos:
            raise ValueError(f"Target {target} is outside the range 0–{args.max_pos}.")
        print(f"Requesting POS {target} from {start} (force setting {force}/255).")
        self.set_move(target, force)
        deadline = time.monotonic() + 20
        previous = None
        stable_samples = 0
        go_to = echo = state = position = None
        time.sleep(0.15)
        while time.monotonic() < deadline:
            self.ready()
            go_to = self.get("GTO")
            echo = self.get("PRE")
            state = self.get("OBJ")
            position = self.get("POS")
            at_target = state == 3 and abs(position - target) <= 1
            contact = ((state == 2 and start <= position < target)
                       or (state == 1 and target < position <= start))
            if go_to == 1 and echo == target and (at_target or contact):
                sample = (state, position)
                stable_samples = stable_samples + 1 if sample == previous else 1
                previous = sample
            else:
                previous = None
                stable_samples = 0
            if stable_samples >= 3:
                self.print_status(position, state, self.get("COU"), args)
                return
            time.sleep(0.1)
        raise OSError(
            f"Could not confirm target {target} from {start}. "
            f"Last reply: POS={position}, PRE={echo}, GTO={go_to}, OBJ={state}. "
            "Check the pendant and whether another program is commanding the gripper."
        )


def run(gripper, args):
    force = 1
    print(HELP)
    print("Force setting for next move: 1/255. Use Ctrl+C to exit the session.")
    gripper.report(args)
    while True:
        words = input("gripper> ").lower().split()
        if not words:
            continue
        command, *parameters = words
        try:
            if command == "quit" and not parameters:
                return
            if command == "status" and not parameters:
                gripper.report(args)
            elif command == "watch" and not parameters:
                while True:
                    gripper.report(args)
                    time.sleep(0.5)
            elif command in ("pos", "step", "force") and len(parameters) == 1:
                value = raw_value(parameters[0], relative=command == "step")
                if command == "force":
                    if value == 0:
                        raise ValueError("Use 1–255 for the force setting.")
                    force = value
                    print(f"Next move force setting: {force}/255 ({100 * force / 255:.1f}%)")
                else:
                    if command == "step" and value == 0:
                        raise ValueError("Step rounds to zero. Use at least one raw count.")
                    gripper.move(value, force, args, relative=command == "step")
            else:
                print(HELP)
        except ValueError as error:
            print(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.10.13")
    parser.add_argument("--port", default=63352, type=int)
    parser.add_argument("--move", action="store_true", help="Enable explicit position commands")
    parser.add_argument("--max-pos", type=int, help="Measured maximum closure count (0–255)")
    parser.add_argument("--cal", nargs=4, type=float,
                        metavar=("CONTACT_COUNT", "COMPRESSED_COUNT", "COMPRESSION_MM", "N_PER_MM"),
                        help="Two measured positions and spring rate for static force estimation")
    args = parser.parse_args()
    if args.move and (args.max_pos is None or not 0 <= args.max_pos <= 255):
        parser.error("--move requires --max-pos between 0 and 255")
    if args.cal:
        contact, compressed, compression_mm, rate = args.cal
        if (not all(math.isfinite(value) for value in args.cal)
                or not 0 <= contact < compressed <= 255
                or not contact.is_integer() or not compressed.is_integer()
                or compression_mm <= 0 or rate <= 0):
            parser.error("--cal requires increasing integer counts and positive compression and rate")
    try:
        with socket.create_connection((args.host, args.port), timeout=2) as connection:
            run(Gripper(connection), args)
    except (EOFError, KeyboardInterrupt):
        print()
    except OSError as error:
        parser.exit(1, f"Gripper session ended: {error}\n")


if __name__ == "__main__":
    main()
