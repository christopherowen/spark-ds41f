# Decision

Two steps stay for long documents. The trial passes the marks we set. On our own eight nodes a few people write while someone reads in a long document, and 1.2 to 1.9 s more for the document is worth it.

They go for prompts with 32,768 new tokens or fewer. There the second step made the first token 36 to 75% later and the streams lost more tokens, not fewer. Our nodes ran the wider rule from 2026-12-26 until we measured this. Since then they run the narrowed rule: those new parts take as long as with one step again, and the 130k document did not change.

It is a trade and not a free gain. Beside eight streams the document pays almost as much as we were willing to accept. Whoever wants prompts first keeps `max_interleave_steps: 1`, which is what the released profile has.
