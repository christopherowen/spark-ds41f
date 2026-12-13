# Verify idle admission on TP4

Base `7df11eb437fe49d17213a022a106fdf42ee8d2ec`, candidate 82 r21.
Keep 128 tokens of CED replay and local prefix reuse. Change only
the idle-burst quiet gap, which this candidate unsets relative to
the inherited 1209 profile. Reapply the inherited 0.4 ms value.
Compare the same TP4 ring, 64 KiB, 1017 image and pinned Sonar client
with the gap disabled and with the recorded 1126 and 1209 releases.
Measure simultaneous arrival spread, request completion, decode rate
and cold and warm prefix latency. Reject a repeatable loss at c1.
