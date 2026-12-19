# Retain for review

The running 1214 service returned the same 32 prompt IDs for the default,
`"thinking"`, `"chat"` and an invalid mode. Both false boolean controls
returned the same six IDs. The CPU comparison also reproduced the parser
misclassifying a streamed answer.

With patch 0025 all 18 cases passed, including exact prompt and token ID
agreement with the checkpoint, full and streamed replies, invalid inputs
and the existing defaults. The test uses fixed replies to isolate parsing
from sampling. The candidate was not deployed. A served API check of
invalid-request handling and streamed output remains for qualification.
