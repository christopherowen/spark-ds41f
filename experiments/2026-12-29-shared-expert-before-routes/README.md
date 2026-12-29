# The shared expert starts before the host has the routes

- **Date:** 2026-12-29
- **Status:** unit tests passed; no boot has run yet.
- **Branch:** `exp/2026-12-29-shared-expert-before-routes`, on `exp/2026-12-29-proven-for-candidate-91` (09ae09fccde). An older form, on candidate-91 r10, is `exp/2026-12-28-shared-expert-before-routes` (5e473454b79)
- **One variable:** where the shared expert is launched in a decode layer whose experts are in slots: behind the layer's own experts, or before the host waits for the routes.

## Question

The host waits at each layer of a decode step until the GPU has computed the routes, and then launches the experts. Meanwhile the GPU has nothing to do. The shared expert needs no routes, so the GPU can compute it in that time.

By calculation from recorded steps, not measured: 2.2 to 2.7 ms a step on one Spark with one request and 1.2 ms with four; 1.6 to 2.2 ms and 1 to 1.5 ms on two Sparks.

## The change

- The shared expert is launched right after the mark that the host waits for, so the host does not wait for it. It is ahead of the copies of guessed experts in the stream.
- The pool's log line has one number more: "routes to first launch", the time from the end of the wait to the first kernel of the layer's own experts, without the waits for reads.
- Test: `test_the_routes_are_read_while_the_shared_expert_runs`.

There is no switch.

## Rule, written before any run

- Every answer at temperature 0 is the same as today's.
- It stays if a step gets shorter with one request or with four, by whatever amount, and neither gets longer.

## Commands

Unit tests and boots together with the change that builds on this one, `exp/2026-12-29-dispatch-before-wait`: its `tests.sh` runs this branch's commit on its own as well, and its `ways.py` measures today's way, this change alone and both in one engine.

## Results

**Unit tests** (`dgx1`, 29 December, 06:59 to 07:07 UTC, r12 image, code of `8b226fd98b3`): all passed, 474. The small steps bit by bit 13, the reader 31, the rest of the experts' list 351 and 79.
The script is `tests.sh` of `exp/2026-12-29-dispatch-before-wait`.

## Cluster shapes

- **Acts on:** one and two Sparks. Three and four Sparks hold all experts in memory and run none of this code.
- **Measured on:** nothing yet.
- **To test on the others:** nothing.
