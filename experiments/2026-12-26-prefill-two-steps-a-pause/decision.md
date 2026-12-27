# Decision

We dropped this on our own nodes on 2026-12-27. Beside a 130k document the streams write faster with two steps, but the document takes 17 to 24% longer, and by the time it is read the streams have lost more tokens in total, 3 to 6% beside four and 7 to 10% beside eight. All they get is a steadier flow.

The trial passes the marks we set. They had no limit for the tokens lost in total, and that is the one we were missing.

For prompts with 32,768 new tokens or fewer the second step was worse still: it made the first token 36 to 75% later. Our nodes ran the wider rule from 2026-12-26 and the narrowed one on the afternoon of 2026-12-27.

Whoever prefers a steady flow to a faster document can still use it. The released profile keeps `max_interleave_steps: 1`, and so do we.
