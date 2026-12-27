# Decision

Status: **reject** sending distinct bitmask rows once. Stopped at the sizing; nothing was built.

- The wait is the transfer: with the same prompts in the same boot it follows the rate of the engine's
  queue (`runs/boot1.rates.txt`, `runs/boot2.rates.txt`).
- At 9.5 Gb/s the step and the head's sampling equal those on an open link, so no smaller payload can do
  better. `tp4-ring` runs its queue on 10 Gb/s links.
- Where the wait exists, a node map that names the ConnectX-7 address removes all of it without code.

Reopen if a cluster of five to eight nodes has to run its queue on 10 Gb/s ports or slower
(`runs/boot2.rates.txt`, 4 Gb/s, has the transfer time of eight nodes at 10 Gb/s), or if a timing on the
ring shows its ranks launching their sampling more than about 10 ms after the head.
