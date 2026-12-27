# Decision

Status: **not adopted**

- It misses the criterion set in advance: with one prose stream one of the two `layers` boots is no better than the better `halves` boot, and code and eight streams show no difference ([table](runs/tp3-switched/table.txt)).
- It did what it was meant to do: a layer's dense weights and experts are in different halves 27% of the time instead of 50% ([physical check](runs/physical.txt)). The speed hardly depends on it.
- The change to the loader stays on this branch only.

For the sort of `exp/2026-12-27-page-kind-sort`, measured here on three Sparks for the first time: decode 0.7 to 1.3% faster at one and eight streams, prefill 0.7 to 0.8% slower, both in both boots. It keeps a layer's experts 95 to 97% in one half in a running engine.

Not covered: the 64 KiB kernel, the ring and the triangle, and these nodes without the override that makes them use the memory pool.
