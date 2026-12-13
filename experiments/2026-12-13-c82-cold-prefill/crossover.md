# Expert scale and column crossover checks

Base 525106664fb7bf5c6f1fce9a5cf47502b01f1a43. Use the same joint-wave plan,
unchanged settings and existing GPU timing primitive. A single
isolated GPU receives synthetic routes and weights from the existing
mixed-height tests with seed 1017. All changes to the earlier gate
or experimental send width live in a temporary Python module. There
is no change to the serving sources.

1. With the same already dispatched routes, measure the old five-step
   shuffle against the warp maximum on all three fused heights. Check
   all live bytes of the quantized activation and its scales after
   poisoning the output. Include highly skewed and uniform assignments,
   dropped routes and the capacity endpoints.
2. With the same integrated gate, measure full output vs the 128-column
   projection and native 1,280 or 512 column submissions. Trial an extra
   256-column send where the message would fit the TP4 slot. Compare
   every BF16 output bit including rank padding against full projection.

3. At 3,073–8,191, also measure the former 64-row full projection
   against the new 128-row one with identical scale math, dispatch
   bound, working allocation, inputs, outputs and placement.

Use ten CUDA event samples per variant in alternating order. Project
every real row. Local copies of three other slots model the placement
work on a single device. They omit all interconnect cost and the
benefit of overlapping a real transfer. This is a crossover screen
for the kernels. The live TP4 comparison has separate results.
