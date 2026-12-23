"""Parallel CLI using the same grcwa solver and units as rcwa_batch."""
import sys

from rcwa_batch import main

if __name__ == "__main__":
    if not any(arg.split("=")[0] == "--output" for arg in sys.argv):
        sys.argv.extend(["--output", "data/rcwa_fast.pkl"])
    if not any(arg.split("=")[0] == "--n-jobs" for arg in sys.argv):
        sys.argv.extend(["--n-jobs", "4"])
    main()
