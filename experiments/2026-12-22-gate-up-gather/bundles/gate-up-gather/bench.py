#!/usr/bin/env python3
"""Today's gate/up kernel against the same kernel with gathered loads (variants.py).

Shapes, byte comparison, timing and output are those of the overlapped-load test
(pipeline_bench.py), whose resident kernel runs here as the ``pipeline`` arm.
"""

import sys

import pipeline_bench
from variants import GATHER, LANDED, build

if __name__ == "__main__":
    sys.exit(pipeline_bench.main({
        "landed": build("landed", LANDED),
        "gather": build("gather", GATHER),
    }))
