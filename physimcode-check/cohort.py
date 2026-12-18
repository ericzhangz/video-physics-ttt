"""IDs use the numeric within-family rank followed by the family number."""
from itertools import product

ALL = tuple(f"{i:02d}{f}" for i,f in product(range(15),range(3)))
# Centers of three equal-size blocks per family. Never selected by outcome.
SMALL = tuple(f"{i:02d}{f}" for i,f in product((2,7,12),range(3)))


def complete_traces(root):
    paths = sorted(root.glob("*/trace.json"))
    ids = tuple(f.parent.name for f in paths)
    if ids not in (SMALL, ALL):
        raise ValueError(f"Incomplete cohort: found {len(ids)} traces. Expect the fixed 9 or the original 45.")
    return paths
