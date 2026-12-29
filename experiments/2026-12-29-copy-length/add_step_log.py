#!/usr/bin/env python3
"""add_step_log.py SPARK_DS41_DIR: put step_log.py into an unpacked spark_ds41 and call it. Measurement only."""
import shutil, sys
from pathlib import Path

d = Path(sys.argv[1])
shutil.copy(Path(__file__).with_name("step_log.py"), d / "step_log.py")
for name, wanted, line in (
    ("expert_slots/cache.py", "    def update_pair_gain(self, view_id: int, ids: np.ndarray, *, weigh: bool = True)", "on_pool(GlobalExpertSlotPool)"),
    ("spec_decode/adaptive_verification.py", "    def get_num_tokens(\n        self,\n        num_tokens_per_req:", "on_plan(AdaptiveVerificationManager)"),
):
    text = (d / name).read_text()
    assert text.count(wanted) == 1, f"{name} is not the file this was written for"
    (d / name).write_text(text + f"\n\nfrom spark_ds41 import step_log  # noqa: E402\n\nstep_log.{line}\n")
