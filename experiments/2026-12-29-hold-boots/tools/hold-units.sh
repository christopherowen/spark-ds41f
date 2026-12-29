#!/usr/bin/env bash
# hold-units.sh   Unit tests of the hold of the step before, about five minutes on a node without other work.
C=14f628b43bd86185d4789a956549369f63db51b0 M=tests/kernels/moe
timeout 600 bash ~/one-spark-work/units2.sh ~/hold-units ~/projects/two-spark-window 0-19 \
  "hold-pool=$C:$M/test_expert_pool_fast_decode.py $M/test_expert_pool_optimizations.py $M/test_expert_pool_moves.py $M/test_prompt_victims.py" \
  "hold-plan=$C:$M/test_expert_pool_prefill_plan.py $M/test_copied_text.py $M/test_expert_idle_reads.py $M/test_expert_first_fill.py $M/test_expert_start_without_reading.py tests/test_cluster_features.py" \
  "hold-slots=$C:$M/test_deepseek_v41_expert_slots.py $M/test_tilelang_moe_column_strips.py tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py tests/test_native_reader_failures.py tests/test_expert_guess.py tests/test_prompt_memory.py tests/test_host_memory_for_kernels.py"
