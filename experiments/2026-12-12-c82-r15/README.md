# Candidate 82 revision 15

Base `1ccce70e0f0e5daef51a91489d11b97f7a27f1c9`. This is a failure-reporting
check. Sampling, memory budgets, inference kernels, upstream pins and serving
arguments are unchanged. No throughput comparison was run.

- `e34f6f1bf23` uses the existing steady guard for unexpected exits. It
  retains the cached PID check. The five-poll test observes two Docker
  inspections, at startup and after the PID disappears. A deliberate stop
  disarms the guard. No new polling service is installed.
- `32094f8ec47` adds correlation details in the existing fault path after
  filtering stale, absent and finished requests. The client receives
  an incident ID, position, row, phase, signal and per-request scheduled
  count. Only the server sees batch size, prompt length and request ID.
  A failed cold TileLang process job also logs its specialization key.
- `319d0238b55` pins tree
  `e2ade0d469e85bc2e751b813d2944a1a67191a208d0cfcea33d18589f9cafad3`
  and the r15 tag in all 16 normal profiles. They mount no diagnostic
  code and set no experiment controls. The 21 vLLM patches still
  produce `b9e1e647e2e21eafc2bda594c9f2ff7f0ef0c94a`.
- `52696d08f2b10629d6a76e54167b6f88814946ae` adds CLI and guard
  context. The build, sync and live checks use that exact revision.
  Report collection is lazy on command failure. Tests cover private
  inputs, exit preservation, stopped ranks, recovery refusal and rollback
  with failed evidence capture. The existing model-list probe stays
  outside serving and is off by default.

## Checks before launch

The build checkout is isolated on the build node. The same three local
site maps are restored and compared after the host suite. Both doctor
commands and build check passed. The host suite passed 1,004 tests
before the report tests and 1,013 with them and 1,014 after the transfer regression. The initial CPU check
mounted two modules over r14 and passed eight targeted cases.

```sh
R=$PWD
D=$HOME/spark-lab/agents/quality-82-r14/records
P=$HOME/projects/spark-ds41f
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-12-c82-r14
OLD=sha256:1901b32214dd1f0c7ad0af545a4d64db4edf412b6d649b6e5ea96a255593b26b
NEW=sha256:75127997ff2b93a2e678221473865927dd6f1edd1a9c3915ffb1d798d0c02021
# At 32094f8ec47
tag=cpu-fault-32094f8ec47
docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/packages/spark_ds41/spark_ds41/scheduler/mixin.py":/usr/local/lib/python3.14/dist-packages/spark_ds41/scheduler/mixin.py:ro -v "$R/packages/spark_ds41/spark_ds41/tilelang/prepare.py":/usr/local/lib/python3.14/dist-packages/spark_ds41/tilelang/prepare.py:ro --entrypoint sh "$OLD" -ec '
cp /src/tests/v1/worker/test_blast_radius.py /src/tests/v1/core/test_sink_draft_zero.py .
mkdir tests
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -m pytest -q -rs --disable-warnings --tb=short -k "corrupt and not quarantine_corrupt_requests_isolates_nan"
' >"$D/$tag.log" 2>&1 || { tail -28 "$D/$tag.log"|cut -c1-180; exit 1; }
tail -5 "$D/$tag.log"
# After pinning at 319d0238b55
bin/spark --cluster-config "$C/image-dgx4.json" build prepare
# In the isolated checkout after each update
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
bin/spark --cluster-config "$C/image-dgx4.json" build check
bin/spark --cluster-config "$C/image-dgx4.json" build image
trap 'cp "$P/config/nodes.json" config/nodes.json' EXIT
cp config/nodes.example.json config/nodes.json
python3 -m unittest discover -s tests -p "test_*.py"
cp "$P/config/nodes.json" config/nodes.json
trap - EXIT
for map in nodes.json site.json nodes-ring4.local.json; do cmp "$P/config/$map" "config/$map"; done
git diff --check 4324e53739f..HEAD
# At 52696d08f2b and on the host-only follow-up
python3 tests/test_failure_report.py
```

## Four-node window

The TP4 ring uses 64 KiB host pages, 1,048,576 context and 16.5 GiB
of KV per rank. All four nodes were unreserved. The reconciled November
request remained untouched. The watchdog opened at 09:19:07 UTC on
2026-12-12. Active and waiting requests were both zero before stop.
Each plan was reviewed before applying it.

```sh
# Head at 55e1e3c915fc5e3fe674e75171d0998b6421224d
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-quality-r15
bin/spark site shape
bin/spark --cluster-config config/cluster.json cluster stop
bin/spark --cluster-config config/cluster.json cluster stop --apply --parallel
# Build node at 52696d08f2b
bin/spark --cluster-config "$C/image-dgx4.json" build image --apply
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
```

The GB10, TileLang and Sparknet smoke checks passed on the single build.
Its image ID is `sha256:75127997ff2b93a2e678221473865927dd6f1edd1a9c3915ffb1d798d0c02021`.
The build host synchronized all checkouts and transferred the image to the
head, then failed to resolve a worker transfer alias. The first command
report had the operation, deployment and time but lacked the affected rank.
`dba65451494` adds the rank, stage and a fixed signature for such failures.
Its regression test uses the observed lookup error. The follow-up changes
host error handling only. The package and candidate profiles match the build.
No engine started during the partial transfer. On the head the planned stop
appeared as exit 0 on rank 0 and exit 1 on workers, all OOM flags false,
all guards inactive, and the same 1209 image on all ranks.

## Fault checks outside serving

The installed image passed 21 GPU cases including synthetic corruption,
row quarantine and wide compaction. The [HTTP test](request_error.py)
at `019f7cfb19c` pairs a corrupt request at output position 11,430 with
a healthy request. It uses the real scheduler mixin, MessagePack encoder
and typed decoder, and vLLM's registered FastAPI exception handlers in
a local test client. Both CPU and GPU returned 200, 500, 200. The
healthy peer kept its token and the error preserved the incident ID.
In CPU mode the image warned about the absent native vLLM extension.
The CUDA run had no such warning. The test uses a simulated engine step.
No fault was injected into the live API.

```sh
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro -v "$R/$E":/probe:ro --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
mkdir tests
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
cp /src/tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py .
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
cp /src/tests/v1/worker/test_blast_radius.py .
python3 -m pytest -q -rs --disable-warnings --tb=short -k "corrupt or wide or compact_tiles or quarantine" test_*.py'
set -o pipefail
umask 077
git show "019f7cfb19c:experiments/2026-12-12-c82-r15/request_error.py" | docker run --rm --pull=never --runtime=runc --network none --cpus=2 --memory=7g -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e HF_HUB_OFFLINE=1 -w /tmp/qtests -i --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -
' >"$D/wire-r15.log" 2>&1 || { tail -18 "$D/wire-r15.log"|cut -c1-195;exit 1; }
tail -5 "$D/wire-r15.log" |cut -c1-290
set -o pipefail
umask 077
git show "019f7cfb19c:experiments/2026-12-12-c82-r15/request_error.py" | docker run --rm --pull=never --gpus all --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -i --entrypoint sh "$NEW" -ec '
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -
' >"$D/wire-gpu-r15.log" 2>&1 || { tail -18 "$D/wire-gpu-r15.log"|cut -c1-195;exit 1; }
tail -5 "$D/wire-gpu-r15.log" |cut -c1-290
```

## Live checks and restoration

The head completed the remaining two transfers. Preflight found the same
shape and the same image ID on all four nodes. Startup took 96.7 seconds.
The live doctor verified 64 KiB pages and pinned GLP and loop files.
It recommended offline weight-shard defragmentation on two nodes.
No files were defragmented. Both concurrent request waves returned the
same 96 native token IDs per alias as the corresponding solo request.
Stock and Weightless repeated their solo IDs after looping finished.
That accounts for 11 requests. A client barrier aligns submissions,
but does not by itself prove a shared engine step.

Host MemAvailable in KiB was sampled on each rank. Startup lows were not measured. Both checks of the rank logs found
no numerical fault, compiler failure or thread fallback.

| Rank | Ready | After mixed requests |
| --- | ---: | ---: |
| 0 | 17500544 | 17830976 |
| 1 | 19795072 | 19651968 |
| 2 | 19185792 | 19632256 |
| 3 | 19135616 | 19310080 |

```sh
# Head with the same candidate directory C
D=results/private/c82-r15
bin/spark --cluster-config "$C/tp4.json" cluster sync
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
# During the copy, status returned 1 as expected for the stopped group
bin/spark --cluster-config "$C/tp4.json" status
bin/spark --cluster-config "$C/tp4.json" cluster start --replace
bin/spark --cluster-config "$C/tp4.json" cluster start --replace --apply
bin/spark --cluster-config "$C/tp4.json" doctor --live
bin/spark --cluster-config "$C/tp4.json" status
python3 -u -I experiments/2026-12-12-c82-quality/canary.py mixed "$D/mixed" > "$D/mixed.log" 2>&1 || { tail -12 "$D/mixed.log" | cut -c1-165; exit 1; }
grep -E 'available|parity' "$D/mixed.log"
python3 - "$D/mixed" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
def ids(name):
 x=json.loads((d/(name+".json")).read_text())["choices"][0]["token_ids"]
 assert x
 return x
for i in range(3):
 ref=ids(f"alone-{i}")
 for step in (0,1):assert ref==ids(f"mixed-{step}-{i}")
 if i<2:assert ref==ids(f"after-{i}")
 print(i,len(ref),"ids matched")
PY
python3 -I spark_ds41f/model_watch.py --samples 1
bin/spark --cluster-config "$C/tp4.json" doctor --live
# After confirming no active or queued requests
PROD=55e1e3c915fc5e3fe674e75171d0998b6421224d
bin/spark --cluster-config config/cluster.json cluster sync --revision "$PROD"
python3 scripts/lab.py window close --production-config config/cluster.json --dry-run
bin/spark --cluster-config config/cluster.json cluster sync --revision "$PROD" --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/v1/models
```

All four nodes returned to `55e1e3c915fc5e3fe674e75171d0998b6421224d`
on the unchanged TP4 ring. The 1209 boot was ready after 83.1 seconds.
The live doctor passed and the hold was removed at 09:35:13 UTC. The
repeat check found the same fragmentation warning, both production
aliases and the original running image ID on every node
(`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`).

The report and containment checks passed. The release probes remain
outside the normal profiles. These checks cover isolation and request
behavior. They do not measure throughput or change the prior
[quality findings](../2026-12-12-c82-r14/README.md).
