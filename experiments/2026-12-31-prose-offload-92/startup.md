# Cold starts on the four-node ring

An isolated TP4 comparison on the same hosts and image as the TP1 screen. This trial uses the 64 KiB kernel, Flash-1214, the site's direct four-rank ring, local NVMe cache roots, the same on-disk weight packs on both sides and no existing engine. The existing weights and site maps are unchanged. Only the JIT directories start empty. A warm restart reuses the same cache as its preceding cold trial.

| Arm | Revision | Change |
|---|---|---|
| A | `481e0257918a4d9fb7b23834e88b65993f62c757` | Reader and KV fixes, independent compile per rank |
| B | `753f4ca1e8801a8c30674b0004136d8e8277a5c0` | A plus mandatory shared compilation during startup |
| C | `cd213e8c1681918a26b46570ed7651c4e150dcb8` | B plus the existing thread path for batches of four before attachment of the exchange |

Measure in A1 B1 C1 C2 B2 A2 order. Restart A2 and B2 with warm caches. The test-specific profile files are in `experiments/2026-12-31-startup-92/` at each recorded revision. All six profile files are identical across revisions. The first plan with writable Engram packs failed because the pack directories were owned by the container user. No service started from that plan. The recorded profiles mount the populated directories read-only.

## Gates

- Require matching tokens and reported log probabilities at temperature zero across cache, concurrency and repeated requests. Compare reference digests across matched starts. Use the wide gate on A1 and B1 with scores enabled and disabled.
- Confirm a distinct running engine on every rank, exactly one image ID and one source revision, memory guards throughout, clean logs, no compiler error or unexpected thread retry and no rank with a mismatched transferred key. Record the worker count and the two small vocabulary batches separately.
- Use the slowest rank's preparation time and the controller's apply-to-ready duration. Both starts count. Compare within the sequence and report both observations. A faster kernel phase alone does not establish a faster service. Check memory above the startup guard, the change in headroom per rank, and energy. Keep a second change only on repeatable evidence.
- The board counters sample just before the start command through each rank's ready marker, at quarter-second intervals. They include startup preflight. Exclude all client work. They do not measure energy at the socket.

From a clean controller using the matching commit, for the slot in each pair run the following. Inspect the sync and start plans, verify all holds and a cool, idle cluster, and skip sync when all four nodes already match. Check each disposable cache is empty for a cold test and populated for its paired warm check. Use the stop plan and stop even after an unsuccessful launch.

```bash
profile="experiments/2026-12-31-startup-92/$slot.json"
bin/spark --cluster-config "$profile" doctor
bin/spark --cluster-config "$profile" cluster sync
bin/spark --cluster-config "$profile" cluster sync --apply
bin/spark --cluster-config "$profile" cluster start --unqualified-shape
bin/spark --cluster-config "$profile" cache status
bin/spark --cluster-config "$profile" cluster start --unqualified-shape --apply
bin/spark --cluster-config "$profile" doctor --live
url=http://127.0.0.1:8000
# A1 and B1
python3 -B scripts/sonar_determinism.py "$url" --tokens 192 --long-lines 700 --wide
python3 -B scripts/sonar_determinism.py "$url" --tokens 192 --long-lines 700 --wide --no-logprobs
# Remaining launches
python3 -B scripts/sonar_determinism.py "$url" --tokens 32 --long-lines 100
bin/spark --cluster-config "$profile" cluster stop --remove
bin/spark --cluster-config "$profile" cluster stop --remove --apply
```

## Measurements

[All nine starts](results/startup.json) use a different container per rank. The per-rank logs are summarized in [one](results/1-starts.jsonl), [two](results/2-starts.jsonl), [three](results/3-starts.jsonl) and [four](results/4-starts.jsonl). Each row retains the engine log SHA-256. The command column includes SSH, preflight and memory preparation. The next column uses the controller's last rank-launch and ready markers. For the energy column sum the four NVML counter changes from each rank's first timestamped engine log through its ready marker. The counters over the entire startup including preflight are in the JSON as `preflight_board_j`.

| Boot | Command to ready, s | Last rank launch to ready, s | Kernel phase, s | First two batches on rank 0, s | Low GiB during engine start | Engine start, kJ |
|---|---:|---:|---:|---:|---:|---:|
| solo1 | 377.6 | 306.0 | 189.7 | 9.65 | 10.66 | 15.90 |
| shared1 | 249.8 | 214.2 | 97.8 | 9.64 | 10.67 | 11.11 |
| small1 | 244.0 | 208.8 | 97.6 | 3.31 | 10.68 | 10.85 |
| small2 | 233.9 | 205.3 | 95.1 | 3.31 | 10.66 | 10.67 |
| shared2 | 240.8 | 211.1 | 96.2 | 9.54 | 10.69 | 10.94 |
| solo2 | 333.9 | 305.9 | 189.7 | 9.60 | 10.70 | 15.86 |
| warmbase | 104.4 | 77.1 | 4.0 | 0.03 | 10.50 | 4.71 |
| warmshare | 103.1 | 76.9 | 3.9 | 0.03 | 10.59 | 4.70 |
| solo3 | 329.7 | 304.7 | 188.4 | 9.61 | 10.72 | 15.81 |

On solo1 the global cache drop on the head waited on an NFSv4 delegation return. The standard preparation timed out after 60 s and verified the held pages were released. Keep its gate and compiler results, exclude it from the primary speed and energy comparison. The replacement solo3 used `de891cb10a118a62dc7868edae2e3b4a989ef854`, identical to A except for the additional profile a3.json with its own empty directory. It followed the warm starts. All holds, image checks and guard checks passed. The controller's drop operation does not enumerate NFS files.

All seven cold boots started with empty TileLang caches. Each rank had batches of 4, 4, 456 and 240 calls. Both warm restarts loaded all 704 from cache per rank. Every B and C boot delivered 1,977 calls across ranks, all with the same keys computed by the receiving ranks. No unexpected retries in threads or later compilation appeared in the logs. Each cold arm showed the same four existing TileLang buffer initialization diagnostics across ranks (`sfa_r`, `slab_tile_base`, `m_g`, `acc_g`). Neither warm restart had those warnings. The diagnostics predate these changes. Passing output checks alone cannot prove every buffer access safe.

The lowest live startup reading was 10.50 GiB. Three preflight lows on dgx3 before launch reached 4.65 to 4.98 GiB, all within 14 s of the first measurement, before the startup guards and engines. No live guard tripped. All score checks passed. All reference and long digests agreed between the two 192-token runs with scores, and the two text-only runs. The seven 32-token sets matched each other. These compare the reported scores of the generated tokens and exercise the named histories.

## Decision

Averaging solo2 and solo3, the command took 331.8 s, the last launch to ready took 305.3 s and the kernel phase took 189.1 s. Mandatory sharing brought those to 245.3, 212.7 and 97.0 s. The second change brought them to 239.0, 207.1 and 96.4 s. The last-launch savings from the second change were 5.4 and 5.8 s with the two paired starts. The four-call batches on every rank shrank from 9.54–10.03 s combined to 3.28–3.36 s. Each already had an in-process path. Avoiding two pool launches is useful even though the big batches should keep their pool. Keep both changes in the combined check.

Engine start energy averaged 15.84, 11.03 and 10.76 kJ for A, B and C. Including preparation it averaged 16.66, 12.01 and 11.72 kJ. Only two clean starts per arm were measured. The two-sided 95% Student half-widths for the three mean kernel times are 8.3, 10.2 and 15.9 s. The small batches precede that phase. One warm pair cannot establish a warm speedup.
