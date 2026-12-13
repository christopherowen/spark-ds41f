# Context coverage of the fixed expert plan

Base a2ed0039b2a418985caf638c65dfd53d53fb12d8 on the separate
performance branch. Make expert tile selection depend on routes
in this forward. Leave the send policy independent. This removes
the old fixed plan's medium-width fallback and its unused 64-row
gate, down and dispatch preparations. The earlier diagnostic
profiles retain the 64-row comparison. No batch settings change.

Check dispatch, registered kernel identities and workspace bounds
on CPU for both index types at every possible scheduled row count.
Count every possible last chunk of a cold single-request prefill.
The full GPU measurements and exact score validation for this
revision remain outstanding.

### Layout capacity

Follow-up to 765f4f7d15a. With R possible routes, E logical experts
and tile height H, at most A = min(R, E) experts can be active. A
nonempty expert with t tiles needs at least 1 + (t − 1) H routes.
For any actual active count a, summing gives at most
a + floor((R − a) / H) tiles. Increasing a by one cannot decrease
this bound. Use A even for masked rows or a sparse expert-slot map.
The formula is tight for unconstrained routing. Give each active
expert one route and all remaining routes to one of them.

This changes the allocated grid and scratch capacity. The dispatch
prefix sums, route order, BF16 writes and all arithmetic for live
tiles stay fixed. Only impossible tiles are removed. GPU correctness
and time still need validation. The first CPU sweep used the
no-device fallback of 20 SMs. The second uses the 48-SM GB10 in
the model's existing late-trigger formula.
