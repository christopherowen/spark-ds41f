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
