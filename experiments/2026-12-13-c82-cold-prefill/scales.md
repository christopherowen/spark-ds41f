# TP4 expert scale traffic

Base ad55d4d48310b0df4527d9572a35cd31abced8cd. Use the existing
joint-wave profile. This is an offline study of the 128-row gate
on the registered 2,560 replay path. Check two independent changes
and their interaction without starting or stopping a server.

* Apply the existing scale transform before taking the maximum,
  then take the warp maximum of the unsigned code in hardware.
  The input is the same rounded BF16 SwiGLU result.
* Read each activation row's 40 existing scale words in groups of
  four. The scale inputs to the matrix multiplies retain their
  original order and encoding. Two shared buffers can alternate
  between adjacent groups on the two-stage schedule.

First validate all BF16 patterns and the staging schedule. Compile
the exact profile's gate in a CPU container to compare static
instructions and resource usage. Do not infer latency from these
counts. Measure outputs and serving performance before adopting
any change.
