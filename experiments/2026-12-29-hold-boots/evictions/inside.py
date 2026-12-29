"""evictions_inside.py of 2026-12-29-gap-to-the-candidate with three more columns. Runs inside the engine's process (sys.remote_exec, after the counted requests), for record.sh: notes for each decode step which experts are read again soon after they lost their slot.
It wraps three methods of the slot pool until evictions.stop appears, then puts them back and writes evictions.tsv. It only reads the pool's state; a fault in it is noted and never reaches the engine.
Columns: start of the step (s, wall), rows, then experts of the target's layers: evicted in this step; asked on demand / ahead of time; and of each of the two those evicted in the step before,
those of them that the step before (or the one of the eviction) had still used, and those evicted earlier in this same step. Then, of the last ones, those used within the last pass over all layers (on demand / ahead), and how many such experts the step evicted at all."""
import threading


def _record():
    import collections, os, time, traceback
    from spark_ds41.expert_slots import cache
    d, View, Pool = "/cache/ds41_kv_nvme/evictions", cache.PooledLayerSlotView, cache.GlobalExpertSlotPool
    run, allocate, clear = View.run, Pool.allocate_slots, Pool._clear_owner
    steps, gone, faults, last = [], {}, collections.Counter(), [1 << 30]
    def fault(): faults[traceback.format_exc()[-600:]] += 1
    def new_run(self, plan, x, topk_ids, *args, **kw):
        try:
            if not self.nowait_decode:
                if self.view_id <= last[0]: steps.append([time.time(), int(topk_ids.shape[0])] + [0] * 12)
                last[0] = self.view_id
        except Exception: fault()
        return run(self, plan, x, topk_ids, *args, **kw)
    def new_clear(self, slot):
        try:
            layer, expert = int(self.slot_owner_layer[slot]), int(self.slot_owner_expert[slot])
            if steps and layer >= 0 and expert >= 0 and not self.views[layer].nowait_decode:
                used = int(self.slot_last_call[slot]); gone[layer, expert] = (len(steps), used > 0 and int(self.call_counter) - used <= len(self.views)); steps[-1][2] += 1; steps[-1][13] += gone[layer, expert][1]
        except Exception: fault()
        return clear(self, slot)
    def new_allocate(self, view_id, experts, **kw):
        got = allocate(self, view_id, experts, **kw)
        try:
            if steps and not self.views[view_id].nowait_decode:
                at = 7 if kw.get("probationary") else 3; now = len(steps); s = steps[-1]
                for e in got[0]:
                    s[at] += 1; when, used = gone.pop((view_id, int(e)), (-9, False))
                    if when == now - 1: s[at + 1] += 1; s[at + 2] += used
                    elif when == now: s[at + 3] += 1; s[11 + (at == 7)] += used
        except Exception: fault()
        return got
    def finish():
        end = time.time() + 400
        while time.time() < end and not os.path.exists(d + ".stop"): time.sleep(0.05)
        View.run, Pool.allocate_slots, Pool._clear_owner = run, allocate, clear; time.sleep(0.5)
        with open(d + ".part", "w") as out:
            for s in steps: out.write("\t".join(map(str, s)) + "\n")
            for text, n in faults.items(): out.write(f"# {n} times: {text!r}\n")
        os.rename(d + ".part", d + ".tsv")
    View.run, Pool.allocate_slots, Pool._clear_owner = new_run, new_allocate, new_clear
    open(d + ".ready", "w").write("ok\n"); threading.Thread(target=finish, daemon=True).start()


try: _record()
except BaseException:
    import traceback
    open("/cache/ds41_kv_nvme/evictions.ready", "w").write(traceback.format_exc())
