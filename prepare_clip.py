"""Extract a fixed interval from a prepared recording."""

import sys

from moca4d.prepare import main

if __name__ == "__main__":
    main(["recording", *sys.argv[1:]])
