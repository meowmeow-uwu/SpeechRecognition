"""Evaluate the group's BT4 word recognizer."""

import sys

from .__main__ import main, predict_bt4_directory

__all__ = ["predict_bt4_directory"]

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
