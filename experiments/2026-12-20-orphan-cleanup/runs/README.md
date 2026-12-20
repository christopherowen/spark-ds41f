# Receipt index

Raw outputs from the transport probe and the four-host cleanup controls.
Each directory keeps the files as emitted, including failures. Where present,
`status.txt` records the driver's completion hash or failure status.

| Receipt | What it records |
| --- | --- |
| [transport-four-hosts](transport-four-hosts/output.txt) ([status](transport-four-hosts/status.txt)) | All four independent host runs (`dgx1` to `dgx4`) of the stock, monitored, transient and partition cases, with source hashes and the unchanged-serving check. `transport_complete` is the final line. |
| [local-monitor-failure](local-monitor-failure/output.txt) | First local probe run. The reader announced expiry but failed the designated exit-code assertion during teardown. The local checkout prefix in the traceback is shown as `<checkout>/`; all other bytes are unchanged. |
| [local-monitor-corrected](local-monitor-corrected/output.txt) | Local probe run after closing the monitor socket before queue teardown; all four cases passed. |
| [source-image-base](source-image-base/output.txt) ([status](source-image-base/status.txt)) | Initial isolated image inspection, which resolved the base package instead of the patched overlay files. |
| [source-overlay](source-overlay/output.txt) ([status](source-overlay/status.txt)) | Configured overlay inspection. Both patched files match the hashes reported by every host run, with the container runtime versions. |
| [four-host-precheck-first](four-host-precheck-first/output.txt) ([status](four-host-precheck-first/status.txt)) | Precheck at 2026-12-20T20:05:07Z before the first controller launch: helpers, guards, serving state and no test collisions. |
| [four-host-controller-failure](four-host-controller-failure/output.txt) ([status](four-host-controller-failure/status.txt)) | First four-host controller attempt at 2026-12-20T20:11:00Z. It stopped before launching any test container because a local `http` variable shadowed the module (`UnboundLocalError`). Status is `incomplete rc=1`. |
| [four-host-controls-first](four-host-controls-first/output.txt) ([status](four-host-controls-first/status.txt)) | First successful controller run at 2026-12-20T20:19:15Z. Covers the control, inhibited and crash cases with the earlier module revision. All 13 disposable containers were removed and production kept its four container IDs and start times. |
| [four-host-precheck-final](four-host-precheck-final/output.txt) ([status](four-host-precheck-final/status.txt)) | Precheck at 2026-12-20T21:27:48Z before the final controller run. |
| [four-host-controls-final](four-host-controls-final/output.txt) ([status](four-host-controls-final/status.txt)) | Second successful controller run at 2026-12-20T21:28:45Z on the final module hashes. Repeats the three cases, stops only the original crash-case workers, verifies all four cgroups gone and all 13 disposable containers removed. |

The four-host controller uses a private test harness outside this repository;
the raw records here preserve its observations without deploying it.
