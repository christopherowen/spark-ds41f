"""The index selection at the rows of whole requests and of copied text, by either route: scorer_rows.py's `plan` with this record's rows.

    index_routes.py plan 524288                 the layers that select from all positions
    index_routes.py plan 1048576 candidates     the layer that also publishes candidates
`copied` after either: only steps of 12 and 24 rows of one request. `full`: 6 and 48 rows with every row in use or with two or three requests' copied text.
`base` is the parent commit, `new` what this checkout serves, `blocks` and `all` the two routes.
"""
import functools
import sys

import scorer_rows

# (requests, rows a request, live rows a request)
scorer_rows.SHAPES = [(1, 6, 1), (1, 6, 3), (2, 6, 1), (2, 6, 3), (3, 6, 3), (4, 6, 3), (5, 6, 3), (8, 6, 1), (8, 6, 3), (10, 6, 3), (16, 6, 1), (16, 6, 3), (16, 6, 6),
                      (1, 16, 16), (1, 24, 24), (1, 31, 31)]
if "copied" in sys.argv:  # one request with copied text at the launch sizes that are multiples of six
    sys.argv.remove("copied")
    scorer_rows.SHAPES = [(1, 12, 9), (1, 12, 12), (1, 24, 21), (1, 24, 24)]
if "full" in sys.argv:
    sys.argv.remove("full")
    scorer_rows.SHAPES = [(1, 6, 6), (8, 6, 6), (2, 24, 21), (2, 24, 24), (3, 16, 13), (3, 16, 16)]
scorer_rows.CONTEXTS = (4096, 16384, 65536, 131072, 262144)
scorer_rows.compare = functools.partial(scorer_rows.compare, states=("cold",))  # every layer selects from another text
scorer_rows.main()
