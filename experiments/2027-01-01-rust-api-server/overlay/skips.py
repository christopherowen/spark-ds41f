"""Write scheduler.py and the connector's scheduler.py of the prepared tree again, with a log line for every waiting request that a step skips, and for what the step took."""
import re, sys
src, out = sys.argv[1], sys.argv[2]
p = "vllm/v1/core/sched/scheduler.py"
s = open(f"{src}/{p}").read()
old = """                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
"""
assert s.count(old) == 1
s = s.replace(old, old + """                import sys as _sys
                logger.warning(
                    "SKIP step %d line %d %s status %s tokens %d computed %d; %d running, scheduled %s",
                    self.current_step, _sys._getframe(1).f_lineno, request_to_skip.request_id[-8:],
                    request_to_skip.status.name, request_to_skip.num_tokens,
                    request_to_skip.num_computed_tokens, len(self.running),
                    list(num_scheduled_tokens.values()),
                )
""")
old = "            # re-queue requests skipped in this pass ahead of older skipped items.\n"
assert s.count(old) == 1
s = s.replace(old, """            if len(self.waiting) + len(step_skipped_waiting) + len(num_scheduled_tokens) > 1 and prefill_scheduled | bool(step_skipped_waiting or self.waiting):
                logger.warning(
                    "PLAN step %d: scheduled %s, skipped %d, waiting %d, %d running, budget left %d, seg %s, yield %s, due %s, stopped on kv %s, free blocks %d",
                    self.current_step, list(num_scheduled_tokens.values()), len(step_skipped_waiting), len(self.waiting),
                    len(self.running), token_budget, _spark_seg_mode, _spark_yield_long, _spark_interleave_decode_due, stopped_on_kv,
                    self.kv_cache_manager.block_pool.get_num_free_blocks(),
                )
""" + old)
import os
def put(path, text):
    os.makedirs(os.path.dirname(f"{out}/{path}"), exist_ok=True); open(f"{out}/{path}", "w").write(text); compile(text, path, "exec")
put(p, s)
p = "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
s = open(f"{src}/{p}").read()
s, n = re.subn(r'logger\.debug\((\s*"(?:Offloading manager delayed|Delaying request|Offloading manager committed))', r'logger.warning(\1', s)
assert n == 4, n
put(p, s)
