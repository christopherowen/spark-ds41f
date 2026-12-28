"""The index selection at the rows of whole requests and of copied text, by either route: scorer_rows.py's `plan` with this record's rows.

    index_routes.py plan 524288                 the layers that select from all positions
    index_routes.py plan 1048576 candidates     the layer that also publishes candidates
`base` is the parent commit, `new` what this checkout serves, `blocks` and `all` the two routes.
"""
import functools

import scorer_rows

# (requests, rows a request, live rows a request)
scorer_rows.SHAPES = [(1, 6, 1), (1, 6, 3), (2, 6, 1), (2, 6, 3), (3, 6, 3), (4, 6, 3), (5, 6, 3), (8, 6, 1), (8, 6, 3), (10, 6, 3), (16, 6, 1), (16, 6, 3), (16, 6, 6),
                      (1, 16, 16), (1, 24, 24), (1, 31, 31)]
scorer_rows.CONTEXTS = (4096, 16384, 65536, 131072, 262144)
scorer_rows.compare = functools.partial(scorer_rows.compare, states=("cold",))  # every layer selects from another text
scorer_rows.main()
