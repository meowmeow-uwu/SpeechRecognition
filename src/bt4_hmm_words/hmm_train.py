"""Train the group's BT4 word recognizer."""

import sys

from .__main__ import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
