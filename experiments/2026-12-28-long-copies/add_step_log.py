#!/usr/bin/env python3
"""add_step_log.py SPARK_DS41_DIR: put step_log.py into an unpacked spark_ds41 and call it. Measurement only."""
import shutil, sys
from pathlib import Path

d = Path(sys.argv[1])
shutil.copy(Path(__file__).with_name("step_log.py"), d / "step_log.py")


def insert(name, line, before, start="", last=False):
    """``line`` before the first ``before`` that comes after ``start``, or before the last one that comes before ``start``."""
    s = (d / name).read_text()
    at = s.rindex(before, 0, s.index(start)) if last else s.index(before, s.index(start))
    (d / name).write_text(s[:at] + line + s[at:])


pool, copies, price = "expert_slots/cache.py", "sampling/copy_drafts.py", "spec_decode/adaptive_verification.py"
insert(pool, "from spark_ds41 import step_log\n", "from spark_ds41 import prompt_memory")
insert(pool, '        step_log.layer(self, "prompt" if is_prefill else "decode", topk_np)\n', "        if is_prefill:\n",
       "            return self._run_prefill(\n", last=True)
insert(pool, '        step_log.layer(self, "decode", stage_host.numpy()[:n_elem].reshape(rows, topk))\n',
       "        if p.pair_gain is not None:\n", "    def _run_resident_first_decode_fast(")
insert(copies, "from spark_ds41 import step_log\n", "from spark_ds41.sampling import tilelang_inputs\n")
insert(copies, "        step_log.source(idx_mapping, self.req_states, self.chosen[:num_reqs], drafts)\n",
       "        return drafts, confidences, planned\n")
insert(price, "from spark_ds41 import step_log\n", "\n\nclass OnlineStepCostModel")
insert(price, "            step_log.plan(self, slots, scheduled_drafts, num_non_draft_tokens, draft_budget, pure_decode)\n",
       "            online.observe(\n")
