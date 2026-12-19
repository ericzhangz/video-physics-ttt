"""IDs use the numeric within-family rank followed by the family number."""
from itertools import product
import os
from pathlib import Path

ALL = tuple(f"{i:02d}{f}" for i,f in product(range(15),range(3)))
# Centers of three equal-size blocks per family. Never selected by outcome.
SMALL = tuple(f"{i:02d}{f}" for i,f in product((2,7,12),range(3)))
# Execution-moment validation. Groups 6 and 11 remain outside both cohorts.
VAL = tuple(f"{i:02d}{f}" for i,f in product((0,1,3,4,5,8,9,10,13,14),range(3)))
# The only inputs permitted for fitting or developing the internal write.
FIT = SMALL
HELD = tuple(f"{i:02d}{f}" for i, f in product((6, 11), range(3)))
if set(HELD) & (set(FIT) | set(VAL)) or set(FIT + HELD + VAL) != set(ALL):
    raise ValueError("invalid source group split")
EXECUTION_RESULTS = Path(os.environ.get("PSC_EXECUTION_RESULTS",
                                        Path(__file__).resolve().parent/"execution-results"))
INTERNAL_RESULTS = Path(os.environ.get("PSC_INTERNAL_RESULTS",
                                       Path(__file__).resolve().parent/"internal-results"))


def complete_traces(root):
    paths = sorted(root.glob("*/trace.json"))
    ids = tuple(f.parent.name for f in paths)
    if ids not in (SMALL, ALL):
        raise ValueError(f"Incomplete cohort: found {len(ids)} traces. Expect the fixed 9 or the original 45.")
    return paths
