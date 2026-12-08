#!/usr/bin/env python3
"""Run a deliberate grasp-failure demonstration using the calibrated trial setup."""

from grasp_trial import main


if __name__ == "__main__":
    try:
        main(failure_demo=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
