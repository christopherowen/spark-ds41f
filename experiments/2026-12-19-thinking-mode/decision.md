# Retain for review

The running 1214 service returned the same 32 prompt IDs for the default,
`"thinking"`, `"chat"` and an invalid mode. Both false boolean controls
returned the same six IDs. The CPU comparison also reproduced the parser
misclassifying a streamed answer.

The first patch passed all 18 prompt and parser checks. Two of ten new
streaming HTTP probes reached the absent engine client in the test harness.
Both requests supplied an invalid mode alongside nonempty startup defaults.
The shared merge removed `"auto"` and `null` before the parser saw them.

The revised renderer validates the mode before the merge. All 40 final
cases passed, including 20 HTTP 400 checks, against six passes on 1214.
Replaying the same 40 cases on the first patch yielded 36 passes. Only
the two invalid values with defaults failed, each with streaming on and off.
The HTTP tests stop before rendering. The parser tests replay fixed replies
to isolate parsing from sampling. The candidate was not deployed. Live
generation, gateway behavior and end-to-end streaming remain unqualified.
