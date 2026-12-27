# Setting up DeepSeek V4.1 Flash on DGX Spark

This guide takes one to four DGX Sparks from a fresh DGX OS install to the
promoted deployment: DeepSeek V4.1 Flash on the TileLang kernel family, with
tensor parallelism across the Sparks over direct-cabled ConnectX-7 links (a
single Spark serves alone, with no fabric).

Every stage says what it changes on your machines, which profiles need it,
how to check it, and how to undo it. Read the [summary of host
changes](#what-changes-on-your-machines) before you start.

## Requirements and tested configurations

One recipe, [config/cluster.json](../config/cluster.json), serves every
shape on one image; a shape changes only its cabling and its memory sizing.

| Sparks | Cabling | Shape | Context | Sequences | KV per rank | Kernel | Memory saver |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | none | `tp1` | 1,048,576 | 4 | 1.5 GiB (+ 128 GiB NVMe) | 64 KiB | required |
| 2 | one cable | `tp2-direct` | 1,048,576 | 8 | 3.0 GiB (+ 128 GiB NVMe) | 64 KiB | required |
| 3 | triangle | `tp3-triangle-4k` | 262,144 | 8 | 2.2 GiB | stock 4 KiB | not needed |
| 3 | triangle | `tp3-triangle` | 1,048,576 | 16 | 4.91 GiB (+ 64 GiB NVMe) | 64 KiB | required |
| 4 | ring | `tp4-ring` | 1,048,576 | 32 | 16.5 GiB (+ 64 GiB NVMe) | 64 KiB | required |

A shape is qualified for the recipe's image when the recipe names its release
benchmark (`benchmark_reference`); `cluster start` refuses an unqualified one
unless given `--unqualified-shape`. Two to eight Sparks cabled into a switch
are in [switched-fabric.md](switched-fabric.md).

**Externally reported, not qualified here.** Another site ran `tp4-ring` at
the recipe's sizing of the time (1,048,576 context, 16 sequences, KV 10.5 GiB) on the
stock 4 KiB kernel of DGX OS 7.5.0 (`6.17.0-1032-nvidia`), with no memory saver
and Secure Boot on. MemAvailable stayed at 18-21 GiB per node, including
through a 993K-token prefill. That run used the r6u image plus r6v's vLLM 0180
and was started with `--unqualified-shape`
([receipt](../experiments/2026-10-17-site-tp4-4k-1017/README.md)). The
qualified recipe is unchanged: `tp4-ring` requires the 64 KiB kernel and the
memory saver.

**One or two Sparks** (`tp1`, `tp2-direct`, `tp2-switched`) load cold routed experts
from NVMe into a unified `GlobalExpertSlotPool` (`5,480` target slots + `64` graphed
DSpark slots on `tp1`; `10,240` target slots per rank + resident DSpark
experts on `tp2-direct` / `tp2-switched`) on demand, through a zero-copy `io_uring`
cache under the checkout's `cache/ds41_expert_slots`, paired with a `128 GiB`/rank
leaf-first `SparkNVMeKVConnector` ring (`cache/ds41_kv_nvme`). That is what lets the native
weights and full `1,048,576`-token context fit on one or two nodes (`1.5 GiB` GPU KV on `tp1`,
`3.0 GiB` GPU KV/rank and `8` concurrent sequences on `tp2-direct` / `tp2-switched`),
with `>= 4.0 GiB` `MemAvailable` headroom even on 4 KiB-page kernels (each shape's release
benchmark in [manifests/benchmarks](../manifests/benchmarks/)).

**Conversations saved on NVMe survive a restart.** The head keeps a list of them,
`cache/ds41_kv_nvme/kv_slots.bin`, and the next start of the same image, model, adapter and
settings goes on from it. Any difference in those starts empty, and so does
`cluster start --empty-kv-cache`. Nothing has to be cleaned up after a crash, a lost file or a
damaged one: every block is checked when it is read, and what fails the check is prefilled again.

**The 4 KiB profile is the shortest path to a running service**: it needs no
kernel change and no out-of-tree module. The 64 KiB profiles recover about
1.8 GiB per node with the [memory saver](https://github.com/christopherowen/dgx-spark-memory-saver),
which pays for their larger context.

Each node needs:

- a DGX Spark (GB10, 128 GB unified memory) on DGX OS 26.09.2 or later;
- Docker with the NVIDIA container runtime and `buildx`, `/dev/infiniband`,
  and the SSH user in the `docker` group (`sudo usermod -aG docker "$USER"`,
  then reconnect);
- about 480 GiB of free disk (the model, including Engram tables read from
  disk, plus caches); the build host also needs 64 GiB of free memory;
- a wired management network for SSH, the API and per-step control traffic
  (Ray, Gloo and ZMQ; Wi-Fi tail spikes stall decode steps, see
  [#712](https://github.com/christopherowen/spark-ds41f/issues/712), or set
  `control_ip` / `*_SOCKET_IFNAME` to route control traffic over the
  ConnectX-7 links when no RJ45 management network is cabled), with
  passwordless SSH from the head node to every node as one user, who also has
  passwordless `sudo` (the memory guards and several checks use `sudo -n`);
- the ConnectX-7 cabling for its topology ([stage 3](#3-fabric-cabling-and-addressing)).

## What changes on your machines

| Change | 4 KiB | 64 KiB, TP4 | Checked by | Revert |
| --- | --- | --- | --- | --- |
| [Host recovery policy](#host-recovery-policy) (watchdog, SSH/Tailscale protection, text console) | recommended | recommended | `scripts/host-recovery check`, `doctor --live` | [remove the drop-ins](#revert-the-host-baseline) |
| [Headless boot](#headless-boot-the-trade-off) (no desktop, idle services off) | required by `doctor --live` | same | `doctor --live` | `sudo systemctl set-default graphical.target`, re-enable the services |
| [Kernel mode setting](#kernel-mode-setting) (`nvidia-drm modeset=Y`) | required only for a legacy pre-1120 profile; recommended otherwise | same | `doctor --live` | reinstall `nvidia-drm-options-modeset0` |
| [`vm.watermark_boost_factor=0`](#memory-accounting) | recommended | recommended | — | delete the sysctl file |
| [NVMe interrupt coalescing off](#nvme-interrupt-coalescing) | optional | optional | `doctor --live` (warn) | unmask the service |
| [NVMe sleeps only when idle](#nvme-power-states-apst) (APST timeouts 2 s / 60 s) | recommended | recommended | `doctor --live` (warn) | delete the modprobe file |
| [UEFI boot order](#boot-order) | optional | optional | `doctor --live` (warn) | `efibootmgr --bootorder` |
| [Fan-floor control](#fan-floor-control) | recommended | recommended | `doctor --live` (warn until installed) | its [uninstall guide](https://github.com/christopherowen/dgx-spark-fan-control/blob/v0.1.6/docs/maintenance.md#uninstall) |
| [64 KiB kernel, swap and memory policy](#2-kernel-64-kib-profiles) | — | required | `doctor --live`, launch | [boot the 4 KiB kernel](#revert-the-64-kib-kernel) |
| [Memory saver](#2-kernel-64-kib-profiles) (signed DKMS UVM module) | — | required | `doctor --live`, launch | its [removal guide](https://github.com/christopherowen/dgx-spark-memory-saver/blob/main/docs/dkms.md#remove-and-restore-stock-uvm) |
| [ConnectX-7 addressing](#3-fabric-cabling-and-addressing) (netplan) | required | required | `doctor --live`, launch | remove `40-cx7.yaml` |
| Docker image and container | required | required | `doctor --live` | `bin/spark --cluster-config <profile> cluster stop --apply`, `docker image rm` |

The repository changes nothing on the hosts by itself. Each change is a
command you run, and `doctor` only reports and prints fixes ([doctor.md](doctor.md)).
`bin/spark cluster start` refuses to launch a profile whose kernel
requirements are not met, so a skipped step fails before any container
starts.

## Order of operations

Do the stages in order on every node, and keep the nodes identical:
`doctor --live` fails when they differ in kernel, driver or memory policy.

| Stage | What | Check before moving on |
| --- | --- | --- |
| 1 | [Host baseline](#1-host-baseline) | `scripts/host-recovery check` on each node |
| 2 | [64 KiB kernel and memory saver](#2-kernel-64-kib-profiles) (skip for the 4 KiB profile) | `getconf PAGESIZE` is 65536; packing is `Y` |
| 3 | [Fabric](#3-fabric-cabling-and-addressing) | 9000-byte pings on every path; one IPv4 RoCE v2 GID per port |
| 4 | [Site configuration](#4-site-configuration) | `bin/spark doctor` |
| 5 | [Model](#5-model) | the pinned revision on every node |
| 6 | [Image](#6-image) | the same image content (ordered layers and runtime configuration) on every node |
| 7 | [First start](#7-first-start) | `bin/spark doctor --live` |
| 8 | [Verify](#8-verify) | `bin/spark bench` |

Until stage 7, `doctor --live` also reports the missing container; that is
expected ([doctor.md](doctor.md#modes)).

## 1. Host baseline

### Host recovery policy

From a clean checkout on each node:

```sh
scripts/host-recovery apply
scripts/host-recovery check
```

It installs a narrow management-plane policy ([host/recovery](../host/recovery/README.md)):

- systemd feeds the SBSA hardware watchdog, which reboots only after a real
  system stall;
- SSH (and Tailscale, when installed) get a little reclaim protection and
  strongly negative OOM scores, and a once-a-minute timer restarts either if it
  stops answering;
- Plymouth's boot gate is bounded, and `splash` is removed from the kernel
  command line, so an attached display shows a text console;
- the display manager (`gdm3`) and unused desktop services are disabled
  ([headless boot](#headless-boot-the-trade-off)).

It never stops the serving container and never reboots on a network outage.
The `splash` change takes effect at the next reboot, and `check` fails until
then; reboot with the service stopped.

### Headless boot: the trade-off

The recipe runs every node without a graphical session:

```sh
sudo systemctl set-default multi-user.target
sudo systemctl disable --now display-manager.service   # host-recovery apply does this
```

**What you gain:** the desktop's processes and GPU buffers come out of the
same unified memory as the model. At TP3 the head node runs within about
3 GiB of its steady memory guard during a 1M-token prefill, so a desktop
session can push a long prefill into the guard, which kills the container.
`scripts/host-recovery apply` also disables Bluetooth, CUPS, snapd, fwupd's
refresh timer and the DGX Dashboard, whose update checks peak near 850 MiB.

**What you lose:** the GNOME desktop on an attached monitor (a text console
remains: kernel mode setting keeps it working), the DGX Dashboard web UI,
Bluetooth, printing and snap applications.

**To get them back:**

```sh
sudo systemctl set-default graphical.target
sudo systemctl enable --now gdm3.service
sudo systemctl enable --now dgx-dashboard.service dgx-dashboard-admin.service
sudo systemctl enable --now bluetooth.service cups.service snapd.service   # as needed
```

`doctor --live` then reports the display manager as an error and the
services as warnings; serving still starts, with less memory margin.

### Kernel mode setting

DGX OS ships `nvidia-drm-options-modeset0`, which turns `nvidia-drm` mode
setting off. Without mode setting, a display attached after boot stays dark (and
legacy pre-1120 rollback profiles that mount `/dev/dri/card0` for the display
carve-out refuse to start; `spark-ds41f-1120` allocates the carve-out directly
through NVIDIA RM on `/dev/nvidiactl`):

```sh
sudo apt-get purge nvidia-drm-options-modeset0
sudo update-initramfs -u -k all
sudo reboot   # with the service stopped
```

Revert: `sudo apt-get install nvidia-drm-options-modeset0` and reboot; an
attached display after boot will stay dark, and legacy pre-1120 DRM carve-out
profiles will refuse to start.

### Memory accounting

The memory guards read MemAvailable. With the kernel default, a watermark
boost hides up to 0.87 GiB of it:

```sh
echo "vm.watermark_boost_factor = 0" | sudo tee /etc/sysctl.d/90-watermark-boost.conf
sudo sysctl -w vm.watermark_boost_factor=0
```

Revert: delete the file and `sudo sysctl -w vm.watermark_boost_factor=15000`.

### NVMe interrupt coalescing

DGX OS turns on NVMe interrupt coalescing at every boot (one interrupt per 8
completions or 100 µs). Engram's small disk reads then wait for the timer
([measurement](../experiments/2026-10-02-nvme-coalescing/README.md)):

```sh
sudo systemctl mask --now nvidia-nvme-interrupt-coalescing.service
sudo /usr/bin/nvidia-nvme-interrupt-coalescing.sh disable
```

Revert: `sudo systemctl unmask nvidia-nvme-interrupt-coalescing.service` and
reboot.

### NVMe power states (APST)

With the kernel's defaults the drive enters a sleep state 100 ms after its last
I/O (PS3, 11 ms to wake) and a deeper one 2 s later (PS4, 46 ms). Engram reads
its tables from the drive on the decode critical path, so the first read after a
pause waits for the drive to wake. On TP3 at eight streams the steps are longer
than 100 ms: the GPU waited 1.5 s for Engram rows in a 62 s run, and throughput
was 3% higher with the drive kept awake
([measurement](../experiments/2026-10-16-r6p/README.md)). Longer timeouts keep
the drive awake while serving and let it sleep when idle:

```sh
echo 2000 | sudo tee /sys/module/nvme_core/parameters/apst_primary_timeout_ms
echo 60000 | sudo tee /sys/module/nvme_core/parameters/apst_secondary_timeout_ms
for c in /sys/class/nvme/nvme*; do  # re-arm APST with the new timeouts
  t=$(cat "$c/power/pm_qos_latency_tolerance_us")
  echo $((t - 1)) | sudo tee "$c/power/pm_qos_latency_tolerance_us" >/dev/null
  echo "$t" | sudo tee "$c/power/pm_qos_latency_tolerance_us" >/dev/null
done
echo 'options nvme_core apst_primary_timeout_ms=2000 apst_secondary_timeout_ms=60000' \
  | sudo tee /etc/modprobe.d/nvme-apst.conf
sudo update-initramfs -u   # nvme_core loads from the initramfs
```

Revert: delete `/etc/modprobe.d/nvme-apst.conf`, `sudo update-initramfs -u` and
reboot.

### Boot order

A firmware update can leave a network (PXE) entry ahead of the installed OS,
adding about a minute of DHCP timeouts to every boot. `doctor --live` prints
the `sudo efibootmgr --bootorder …` that puts Ubuntu first.

### Fan-floor control

[dgx-spark-fan-control](https://github.com/christopherowen/dgx-spark-fan-control)
(version 0.1.6, which `doctor --live` checks) adds a fan floor the EC enforces on top of NVIDIA's curve
([installation](https://github.com/christopherowen/dgx-spark-fan-control/blob/v0.1.6/docs/installation.md)). Serving does not use
it; `doctor --live` warns until it is installed and does not fail the command.
`bin/spark bench` and kernel-lab jobs use it to cool every node below 55 °C
before measuring; without it they wait for the nodes to cool on NVIDIA's
curve. With Secure Boot, its installation creates and enrolls a MOK signing
key, and the memory saver's install script in [stage 2](#2-kernel-64-kib-profiles)
signs with the same key.

On kernels from `7.0.0-1022` use 0.1.6 or later. NVIDIA's built-in
`nvidia-ffa-ec` driver there holds the firmware service that earlier versions need
to clear a stuck fan request, so they lose fan control within hours of a boot, until
the next one. `scripts/install-fan-control` upgrades an installed version.

The driver binds only where a unit's firmware answers as the one it was
validated on. Where it does not, `scripts/install-fan-control` builds and loads
the module, prints the driver's lines from the kernel log (it logs as
`dgx-ec-fan-control`, with hyphens), unloads the module again and names what an
earlier install left on the node. `doctor --live` reports a module that is loaded
without its fan device as a refused unit, not as a missing install. A site that
runs without fan control says so in `config/site.json`, and `doctor --live` and
the bench stop asking for it:

```json
{"shape": "tp4-ring", "set": {"host": {"fan_control": false}}}
```

Install its `dgx-fan-control.service` as well; `doctor --live` warns until it
is installed. `bin/spark bench` starts the
service's performance curve on every node while it measures, so every
benchmark runs under the same fan policy, and stops it again where it started
it. Without fan control the bench still runs: it waits for the nodes to cool
by themselves (up to `--cool-timeout`, then measures from where they are, with
a warning) and measures on NVIDIA's curve, so its numbers are not comparable
with a reference that ran the performance curve. Whether it also runs while serving is your choice. The curve raises the fan floor from 50 °C, well before
NVIDIA's curve, so nodes run cooler and louder under load; serving does not
need it. Pick either
[startup mode](https://github.com/christopherowen/dgx-spark-fan-control/blob/v0.1.6/docs/installation.md#5-choose-your-startup-mode),
the same on every node.

### Check

On each node, `scripts/host-recovery check` passes and
`systemctl --failed` lists nothing. `kho=off` is on the kernel command line
(`grep -o kho=off /proc/cmdline`); DGX OS 26.09.2 adds it through
`nvidia-spark-grub-kho`. Without it, RDMA memory registration fails under
memory pressure on the 7.0 kernels ([recovery.md](recovery.md#kernel)).

### Revert the host baseline

`scripts/host-recovery` has no remove action. To remove the policy, delete
what it installed, then `sudo update-grub`, `sudo systemctl daemon-reload` and
reboot:

- `/etc/systemd/system.conf.d/95-spark-recovery.conf`
- `/etc/sysctl.d/95-spark-recovery.conf`
- `/etc/ssh/sshd_config.d/95-spark-recovery.conf`
- `/etc/systemd/system/{ssh,tailscaled,plymouth-quit-wait}.service.d/95-spark-recovery.conf`
- `/usr/local/libexec/spark-management-health` and
  `/etc/systemd/system/spark-management-health.{service,timer}` (disable the
  timer first)
- `/etc/default/grub.d/zz-spark-console.cfg`

## 2. Kernel (64 KiB profiles)

Skip this stage for the `tp3-triangle-4k` shape.

Two things about the kernel, for every shape:

- **Every node runs the same kernel.** This is the rule that matters most.
  `cluster start` and `doctor --live` refuse nodes that differ in kernel release
  or page size, whatever they run.
- **`7.0.0-1019` is the kernel this recipe is qualified on, not the only one that
  works.** A newer kernel is unqualified here, not known bad: the check for it is
  a warning. The 64 KiB shapes also need the 64 KiB flavour and a memory saver
  built for the kernel they boot.

**The NVIDIA driver decides which 64 KiB kernel a node can use.** Ubuntu builds
each kernel's NVIDIA modules for one driver. Check what is installed:

```sh
dpkg-query -W 'nvidia-kernel-common-*'
```

| Installed driver | 64 KiB kernel | Status here |
| --- | --- | --- |
| 580.178.04 | `7.0.0-1019-nvidia-64k` | qualified |
| 580.196.07 | `7.0.0-1027-nvidia-64k` (or `7.0.0-1025-nvidia-64k` where it already runs) | not qualified; the memory saver for it has only been checked on GPUs at another site ([#1403](https://github.com/christopherowen/spark-ds41f/issues/1403)) |
| any other | `7.0.0-1027-nvidia-64k` | update the node first (`sudo apt-get full-upgrade`), which installs 580.196.07 |

Ubuntu's archive has carried only 580.196.07 since 2026-12-04, so a new unit gets the
second row. An ordinary `apt full-upgrade` also moves a node from the first row to
the second, and removes the `7.0.0-1019` kernels' NVIDIA modules on the way
([recovery.md](recovery.md#an-update-replaced-the-nvidia-driver)). To keep
580.178.04, hold it on every node before updating:

```sh
sudo apt-mark hold nvidia-kernel-common-580 nvidia-kernel-source-580-open
```

A held driver gets no security updates, so lift the hold (`apt-mark unhold`) when you
move the cluster to the newer driver.

Under Secure Boot, the signed modules of this stage and of
[fan control](#fan-floor-control) need a signing key enrolled once per node, at
a firmware screen during a reboot: plan for a keyboard and display, or a KVM, at
each node that one time.

The 64 KiB profiles run one of those kernels with the memory saver, a patched,
signed `nvidia-uvm` DKMS module that stops GPU page tables wasting whole 64 KiB
pages. The exact package versions, drivers and memory-saver revision are pinned in
[config/kernel-trial.json](../config/kernel-trial.json) (`archive_sets` holds the
580.196.07 rows). The install scripts and `doctor --live` pick the row from the
node's installed driver. The repository checks these; installing them is
yours to run, as root, with the service stopped.

The commands below use `$kernel`; set it to the kernel from the table:

```sh
kernel=7.0.0-1027-nvidia-64k    # or 7.0.0-1019-nvidia-64k with driver 580.178.04
```

1. **Kernel packages.** Install the five `$kernel` packages at
   the versions in `config/kernel-trial.json` (image, modules, headers,
   `linux-tools` for the CPU governor, and `linux-modules-nvidia-580-open`).
   The NVIDIA modules package carries the kernel version plus a packaging suffix
   (`+1`, `+2`, ...) that Ubuntu raises on a resync; install the archive's current
   one, which `doctor --live` accepts.
   Keep the 4 KiB kernel installed: it is the fallback. With fan control
   installed, also run `sudo dkms autoinstall -k "$kernel"` so
   its module is built for the new kernel. `sudo scripts/install-64k-kernel` does all
   of this and step 5, so it makes the 64 KiB kernel the default from the next
   reboot, without a trial boot. The memory saver's [kernel guide](https://github.com/christopherowen/dgx-spark-memory-saver/blob/main/docs/kernel.md)
   lists the same steps.
2. **Swap and memory policy.** Run
   `sudo scripts/configure-swap`. It adds a
   16 GiB `/swap-64k.img` with a 64 KiB header, marks the original
   `/swap.img` `noauto`, and enables `spark-ds41f-kernel-memory.service`, which at
   boot activates the swap file that matches the running page size and, on
   64 KiB only, sets THP to `never` and `vm.min_free_kbytes=45166`. Sites that
   still run `spark3-kernel-memory.service` have the same policy; `doctor --live`
   accepts that unit and warns to run this installer so the name matches.
   ([host/kernel-memory](../host/kernel-memory/README.md)). It does not
   reboot or touch the running system.
3. **Memory saver.** Run `scripts/install-memory-saver`
   from a clean checkout. It clones the memory saver at the revision pinned
   in `config/kernel-trial.json`, replaces an older registration, then builds and
   installs the module for the node's 64 KiB kernel. It signs with the key that dgx-spark-fan-control created
   (`/root/.local/share/dgx-spark-fan-control/keys`) and refuses to run unless
   that key is enrolled in MOK. Without fan control, follow the memory
   saver's [DKMS guide](https://github.com/christopherowen/dgx-spark-memory-saver/blob/main/docs/dkms.md), which sets up your own
   enrolled key.
4. **Trial boot.** On one node, boot the 64 KiB kernel once, leaving GRUB's
   default alone:

   ```sh
   uuid=$(findmnt -n -o UUID /)
   sudo grub-reboot "gnulinux-advanced-$uuid>gnulinux-$kernel-advanced-$uuid"
   sudo reboot
   ```

   Check it (below); any later reboot returns to the default. Then repeat on
   the other nodes.
5. **Make it the default.** Pin GRUB's normal default, so that a later kernel
   installation cannot silently change the boot kernel:

   ```sh
   uuid=$(findmnt -n -o UUID /)
   echo "GRUB_DEFAULT=\"gnulinux-advanced-$uuid>gnulinux-$kernel-advanced-$uuid\"" |
     sudo tee /etc/default/grub.d/zz-spark-kernel-trial.cfg
   sudo update-grub
   ```

### Check

On every node:

```sh
getconf PAGESIZE                                                 # 65536
cat /sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables   # Y
swapon --show                                                    # /swap-64k.img
```

Then from the head node, `bin/spark doctor --live` must show no memory-saver
findings and no `nodes differ` line. With 580.196.07 it also says, for each node, that
the kernel is not qualified here; with 580.178.04 it shows no kernel findings.

### Revert the 64 KiB kernel

Stop the service. On every node, put the retained 4 KiB entry in the pin
file (`gnulinux-advanced-$uuid>gnulinux-7.0.0-1019-nvidia-advanced-$uuid`, or `1027` for
`1019` with 580.196.07),
run `sudo update-grub` and reboot. The memory service activates the original swap and leaves THP alone,
and the memory saver is not built for the 4 KiB kernel, so stock UVM loads.
Serve the `tp3-triangle-4k` shape (`bin/spark site shape tp3-triangle-4k --apply`). To remove everything,
follow the memory saver's [removal guide](https://github.com/christopherowen/dgx-spark-memory-saver/blob/main/docs/maintenance.md),
disable `spark-ds41f-kernel-memory.service`, restore
`/var/lib/spark-ds41f/kernel-64k-boot/fstab.before`, and delete `/swap-64k.img`
once it is inactive ([host/kernel-memory](../host/kernel-memory/README.md)).
Never remove an active swap file.

## 3. Fabric: cabling and addressing

Each Spark has one ConnectX-7 card with two 200 GbE ports. Each port carries
two PCIe paths (for example `enp1s0f0np0` and `enP2p1s0f0np0`), so one cable
between two Sparks gives two RDMA paths.

| Topology | Cables | Cabling | Transport |
| --- | ---: | --- | --- |
| 1 Spark | 0 | none | `local` |
| 2 Sparks, direct | 1 | one cable between the two nodes | `oneshot-direct` |
| 3 Sparks, triangle | 3 | every pair cabled directly: port 0 to the next node, port 1 to the previous | `oneshot-direct` |
| 4 Sparks, ring | 4 | each node to the next and the previous, `1-2-3-4-1` | `oneshot-ring4` |

No switch is involved. In the ring each rank exchanges data only with its
previous and next ranks, so the ranks in the node map must follow the cable
order.

**Addressing.** Give every cable path its own /24 subnet,
`10.<a><b>.<path>.<node>`: the dgx1-dgx2 cable's first path is `10.12.1.1` on
dgx1 and `10.12.1.2` on dgx2, its second path `10.12.2.x`. Use MTU 9000. The
addresses live in a netplan file such as `/etc/netplan/40-cx7.yaml`.
[sparknet](https://github.com/christopherowen/dgx-spark-networking) generates
both the node map and each node's netplan from the actual cabling. Install
its CPU tooling on the head node (`pip install` from a clone; see its
[integration guide](https://github.com/christopherowen/dgx-spark-networking/blob/main/docs/integration.md#21-install)).
Discovery reads each node's LLDP neighbours over SSH with `sudo -n lldpctl`,
so every node needs `lldpd` running (`sudo apt install lldpd`); without it
discovery reports every port as unresolved and writes no node map. Nothing that
serves uses LLDP: a site that addresses its cables another way (by hand, or with
NVIDIA Sync) writes the node map itself in [stage 4](#4-site-configuration), and
`bin/spark doctor --live` then only warns that lldpd is missing. NVIDIA Sync's
Cluster Assistant is a supported way to do this stage: set MTU 9000 in the
netplan it generates, and keep the `cluster_details.yaml` it saves, which
[stage 4](#4-site-configuration) turns into the node map. Discovery changes
nothing on a host:

```sh
sparknet topology discover dgx1 dgx2 dgx3 --out site --management-ip dgx1=<ip> ...
```

Review the generated files, install each node's `40-cx7.yaml` and run
`sudo netplan apply`. [sparknet's topology guide](https://github.com/christopherowen/dgx-spark-networking/blob/main/docs/topology.md)
and [host prerequisites](https://github.com/christopherowen/dgx-spark-networking/blob/main/docs/host-prerequisites.md)
cover the details.

### Check

From each node, a 9000-byte ping reaches both ends of every cable path:

```sh
ping -c2 -M do -s 8972 10.12.1.2
```

and each RoCE device's port carries exactly one IPv4 RoCE v2 GID, its cable
address (`ibv_devinfo -v -d <device> | grep 'GID\['` lists one `::ffff:<address>,
RoCE v2` line). With the netplan above it sits at index 3. `doctor --live` and the
launch preflight check both.

The index can move. The kernel files a re-added address in the next free slot,
and a slot that running RDMA resources still reference is not free: when a node
reboots under its neighbours' ranks, their ports facing it come back with the GID
at index 4 and index 3 empty. NCCL with `NCCL_IB_GID_INDEX` unset, and sparknet
0.5.0 and later, find the GID by address (sparknet in each HCA's cable
subnet, which `roce_subnets` gives it), so a configuration that pins no slot
starts again as it is. A configuration that pins one needs the slot back:
stop the cluster, then
`sudo nmcli connection up <connection>` for each moved port.

Revert: remove (or restore) the netplan file and `sudo netplan apply`.
Switching between a triangle and a ring is a recabling plus new addressing for
the cables that moved; re-run the discovery.

## 4. Site configuration

Two files describe your site and stay out of git:

- **Node map.** `config/nodes.json` for the three-node profiles (start from
  [config/nodes.example.json](../config/nodes.example.json)),
  `config/nodes-tp1.local.json` for one Spark (start from
  [config/examples/nodes-tp1.json](../config/examples/nodes-tp1.json)),
  `config/nodes-direct2.local.json` for two cabled directly (start from
  [config/examples/nodes-direct2.json](../config/examples/nodes-direct2.json)),
  `config/nodes-ring4.local.json` for the TP4 ring profile (start from
  [config/examples/nodes-ring4.json](../config/examples/nodes-ring4.json)),
  or `config/nodes-switched*.local.json` for switched deployments (start from
  [config/examples/nodes-switched.json](../config/examples/nodes-switched.json) and see
  [switched-fabric.md](switched-fabric.md)). For offline checks on a fresh clone before writing host maps, `./scripts/example_site.py` initializes git-ignored example maps for every shape.
  It names each node (`name`, which is used both as the SSH target and in status
  messages and must resolve via `~/.ssh/config` or DNS/hosts; if an earlier node
  map set `ssh_host`, either rename nodes to their SSH targets or add SSH
  aliases, because `name` is now the SSH target),
  its rank (the head is rank 0), management IP, `ssh_user`, `roce_peer_hcas` (for
  each peer rank, the local RoCE devices cabled to it; `rdma link` shows them), and
  `roce_subnets` (each local RoCE device's `/24` cable subnet, which NCCL and
  sparknet use to select each HCA's IPv4 RoCEv2 GID by address; do not set
  `roce_gid_index`).
  `sparknet topology discover` writes it. A site set up with NVIDIA Sync
  converts the Cluster Assistant's file instead; Sync does not record the
  management addresses, so name one per device:

  ```sh
  scripts/sync_node_map.py cluster_details.yaml --out config/nodes.json \
      --management-ip Spark-1=<ip> --management-ip Spark-2=<ip> --management-ip Spark-3=<ip> \
      --hostname Spark-1=<name> --hostname Spark-2=<name> --hostname Spark-3=<name>
  ```

  `--hostname` gives each node the name it already has on the management
  network (`hostname` on the node, `spark-a1b2` on a stock unit) in place of
  Sync's alias. Sync's aliases are `~/.ssh/config` entries that point at the
  cable addresses, and a node has none for itself, so `doctor --live` cannot
  reach a node by one. Without the option a node keeps its alias, and the
  command says so. The first device is the head unless `--head` names another, and a four-node
  ring is ranked round its cables. An optional `transfer_host` field per
  node overrides the host used only for bulk copies (image distribution and the
  lab's kernel bundles, inputs and profiler traces). Setting `transfer_host` to
  the node's name on a CX7 link cabled to the head (the `dgxN-internal` names in
  `/etc/hosts`) keeps large copies off a struggling LAN switch; the head's
  `known_hosts` must know that name. A node the head is not cabled to keeps its
  LAN route.
- **The shape.** Name your cabling once: `bin/spark site shape tp3-triangle
  --apply` (or `tp3-triangle-4k`, `tp4-ring`) writes the git-ignored
  `config/site.json`, which `cluster sync` copies to every node. Every command
  then resolves the recipe at that shape; `--shape NAME` overrides it. A site
  that names none gets the recipe's `default_shape`, `tp4-ring`.
- **The recipe.** `config/cluster.json` needs no edit for a site cabled and
  addressed as this guide describes. The head's address
  (`distributed.master_addr`) comes from the node map's head node, and the home
  directory (`host.home`) is `$HOME`: on a node, the shell's home directory; from a
  controller elsewhere, `/home/<ssh_user>` of the node map.
- **What differs at your site.** The values that name a site, not the engine, go
  under `set` in the same git-ignored `config/site.json`, beside the shape:

  ```json
  {
    "shape": "tp4-ring",
    "set": {
      "environment": {
        "GLOO_SOCKET_IFNAME": "enP7s7",
        "NCCL_SOCKET_IFNAME": "enP7s7",
        "TP_SOCKET_IFNAME": "enP7s7"
      }
    }
  }
  ```

  `set` may name `distributed.master_addr` (a head address other than the node
  map's), `host.home` (a home directory that is not the node user's own),
  `deployment.path` (a checkout somewhere other than
  `{home}/projects/spark-ds41f`), `deployment.repository` and `deployment.branch`
  (a fork; the launch checks every node's `origin` against it), the three
  socket interface names above (the wired management interface, when yours is
  not `enP7s7`), `environment.VLLM_DS41_CED_REPLAY_WINDOW` (bounded CED
  prefill replay window, decimal integer string `>= 128`, default `"128"`),
  `host.fan_control` (`false` where the units run without
  [fan control](#fan-floor-control)), and `server.api_key`
  ([below](#api-key)). Nothing else: any other change to the recipe changes what is
  served, and is a commit ([below](#carrying-a-site-change-of-your-own)).
  A node map entry that names `management_interface` sets the three socket
  interfaces for that node itself, in place of the site value; `bin/spark doctor`
  refuses a site value that differs from it, so change the interface in one place.
  `bin/spark site shape NAME --apply` keeps `set`, and `cluster sync` copies the
  file to every node, so no commit and no fork is needed for these. Keep
  `distributed.master_port` below the head's ephemeral port range
  (`sysctl net.ipv4.ip_local_port_range`); inside it, an outgoing connection can
  take the port and the head fails to start.

Node paths in a profile take two placeholders: `{home}` is `host.home`, and
`{checkout}` is `deployment.path`, which itself names only `{home}`. The JIT
cache mount is `{checkout}/cache`, so it follows the checkout wherever you
clone it. A start refuses a read-write mount whose source a node cannot write
(`rw mount source is unavailable`); a mount you add that lives in the checkout
should name `{checkout}` too.

`bin/spark --cluster-config <profile> cluster sync --apply` moves every node's checkout to the head's
commit, copies the head's node map to the others, and copies the profile's image from the head to
every node whose ordered image layers or runtime configuration differ.

Commands that change the nodes need the configuration named with
`--cluster-config` before the subcommand, for example
`bin/spark --cluster-config config/cluster.json cluster start --apply`.

### API key

The server accepts any API key, and requests without one, unless the site names
its own in `config/site.json`:

```json
{
  "shape": "tp4-ring",
  "set": {"server": {"api_key": "<your key>"}}
}
```

Any printable ASCII without spaces works; an empty string, the default, accepts
any key again. Keep the file to yourself, copy it to the nodes and restart the
engine, which reads the key only when it starts:

```sh
chmod 600 config/site.json
bin/spark --cluster-config config/cluster.json cluster sync --apply
bin/spark --cluster-config config/cluster.json cluster start --replace --apply
```

Clients then send `Authorization: Bearer <your key>`, as OpenAI clients do with
their API key; a request without it gets `401 Unauthorized`. The server does not
read `x-api-key`, so give an Anthropic client the key as its auth token
(`ANTHROPIC_AUTH_TOKEN`). `bin/spark bench`, the lab's scripts and the model
watcher send the key by themselves to the machines of the site's node maps, when
`config/site.json` of the checkout they run from has it. `scripts/agentx.py run`
refuses to run against a server with a key.

**The key does not close the port.** vLLM checks it only on paths that start
with `/v1`, `/v2`, `/inference` or `/cohere`. Everything else still answers
anyone who reaches port 8000: `/tokenize` and `/detokenize`, the health checks,
`/metrics` and `/load`. They return no prompts or replies of other clients. On a
network you do not trust, put a firewall or a reverse proxy that passes only
`/v1` in front.

Three groups of vLLM's routes that need no key are not served: Amazon SageMaker's
`/invocations` and `/ping`, `/generative_scoring`, and `/scale_elastic_ep`. Images
up to `spark-ds41f-1221`, and candidate-88 up to r8c, still serve them: there,
`/invocations` generates text and `/generative_scoring` runs the model without
the key.

The key is not in a plan, a command line, a log or a benchmark record. Whoever
may run `docker` on the head can read it from the container.

### A site profile replaces `serve_args` wholesale

`serve_args` in a profile is the complete command; an overlay that names its own
list does not merge with the recipe's, it replaces it. Copying
`config/cluster.json` into a site profile therefore carries every default in that
list, including the recipe's per-prompt image cap:

```
--limit-mm-per-prompt '{"image":67}'
```

67 is the recipe's chosen per-request limit, not a limit of the model, and
it counts the images a chat client resends with its history. A site that
serves more than 67 images in one prompt gets, on every such request:

```
400: At most 67 image(s) may be provided in one prompt (parameter=image)
```

Write another count in that entry to raise the cap, or remove both list
entries to lift it (vLLM's default is 999 per prompt);
[current-state.md](current-state.md#images-per-request) describes the memory
trade-off. `bin/spark doctor` compares the running command against the
profile, so the change is visible in its report before the next start.

### Carrying a site change of your own

`build image --apply`, `cluster sync --apply` and `cluster start --apply` refuse a
checkout with uncommitted files on any node, and `cluster sync` deploys only a
commit published on `origin`: every node runs a commit anyone can name. The
[site settings](#4-site-configuration) of `config/site.json` are not such a
change: they are git-ignored and need no commit. Any other change you keep for
your site lives on a branch of your own fork, not in the working tree:

1. Fork the repository, commit the change on a branch (for example `site`), and
   push it to the fork.
2. In `config/site.json`, set `deployment.repository` to the fork's URL and
   `deployment.branch` to that branch under `set`. Point every node's `origin` at
   the fork (`git remote set-url origin <fork>`); the launch checks each against
   `deployment.repository`.
3. Deploy the branch's commit: `bin/spark --cluster-config <profile> cluster sync --apply`
   from the head's checkout on that branch.

For each release, rebase the branch onto the new `main`, push, and sync again.
A change that would help other sites belongs in a pull request here instead, so
the branch can drop it.

### Check

`bin/spark doctor` reports `configuration OK`.

## 5. Model

Every node needs the pinned revision of the recipe's model,
DeepSeek-V4.1-Flash-1214 (476 GiB), in the Hugging Face cache the profile
mounts. Download it once, on one node:

```sh
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
```

Then copy it from that node to each of the others over the cluster's internal
network, not from the Hub again. Use the peer's address on a ConnectX-7 link
([stage 3](#3-fabric-cabling-and-addressing)); a single Spark has no peers and
skips this:

```sh
rsync -a --mkpath --info=progress2 \
  ~/.cache/huggingface/hub/blobs \
  ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214 \
  <peer-address>:.cache/huggingface/hub/
```

(Or use `bin/spark doctor --download` to fetch and verify the pinned snapshot directly.)

`bin/spark doctor --live` and `cluster start` check the snapshot on every node:
that the pinned revision is there, with its `config.json` and every weight shard
its index lists, and no link to a file the cache lacks. The check reads names and
sizes and hashes nothing, so a download cut short or an earlier revision shows
here, with the `hf download` command, rather than at the first start.

The profile (`models.v41-flash-1214` in [config/cluster.json](../config/cluster.json))
mounts the whole hub cache, because recent `hf` versions link a repository's blobs
into a shared store under `hub/blobs`. That is why the copy above takes both
`hub/blobs` and the repository's folder. Earlier checkpoints
(`v41-flash-1017` at `1bae0e1088993b9b82de08f59de5be5a34e42170`, or `v41-flash` at
`dba1be0a40aa45a94ad051997016db3960a90277`) remain listed in `config/cluster.json`.

### Co-served model selectors (`weightless`, `lite`, and `ultra`)

One engine serves up to four OpenAI model names simultaneously from the single loaded
`DeepSeek-V4.1-Flash-1214` checkpoint, with `0.0`-ULP isolation between requests in mixed
batches:

1. **`deepseek-v4.1-flash`** — stock `1214` weights and exact `KL = 0` target sampling.
2. **`deepseek-v4.1-flash-weightless`** *(optional `glp` block)* — per-request GLP steering
   using `msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`
   (`glp.dsv41-flash-1214-GLP-40-L1-39.gguf`, revision
   `551591433fca0920816fa1b7508518a468fa4f03`, `alpha: 0.75`, generation defaults
   `temperature: 0.3, top_p: 0.95`, sha256
   `b2864d11bd33bed2eb77109e8fc3cff7c463812d772dea4f22cfbaff618b4113`). That Hugging Face
   repository is gated with a click-through **Responsible Use Agreement** checkbox: accept it
   once at https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40 and
   ensure `hf auth login` is authenticated before downloading (or download once on an
   authenticated head node and copy `~/.cache/huggingface/hub/models--msuiche--DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40` to peer nodes):

   ```sh
   hf download msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40 \
     glp.dsv41-flash-1214-GLP-40-L1-39.gguf \
     --revision 551591433fca0920816fa1b7508518a468fa4f03
   ```

3. **`deepseek-v4.1-flash-lite`** *(built-in `lite` block; no extra download)* — low-latency
   co-served selector configured in `lite` (`reasoning_effort: "low"`,
   `thinking_token_budget: 512`, `generation_defaults: {"temperature": 0.0}`,
   `dead_rows_tau`, `gcouple_scale`). Its expert pruning (`moe`) and relaxed draft
   acceptance (`relax_acceptance`) are what make it `lite`: a profile may name them, and
   can't turn them off.
   Every request samples its drafts at half its temperature; `gcouple_scale` sets another
   divisor for `lite`'s, and `false` drafts them at their own temperature.
4. **`deepseek-v4.1-flash-ultra`** *(optional `lora` / `ultra` block)* — per-request rank-16
   `TinyERC2` LoRA adapter (`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2`, revision
   `51d564197d509291d07c404eba56d9143664ee7b`, sha256
   `7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1`):

   ```sh
   hf download JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2 \
     --revision 51d564197d509291d07c404eba56d9143664ee7b
   ```

`bin/spark doctor --check-gates` checks whether your Hugging Face account has accepted the
gated GLP agreement (`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`) before
downloading, and `bin/spark doctor --download` fetches and verifies the checkpoint plus both
optional artifacts (`glp` and `lora`). Both `glp` and `lora` degrade gracefully when absent: if a
node lacks either file or an offline `--download` cannot reach it, `doctor` and
`cluster start` emit a `WARN`, omit that optional block on every rank so ranks stay
uniform, and serve the remaining model names; a present file whose `sha256` does not match
the pinned digest stays a hard `ERROR` ([doctor](doctor.md#glp-steering-file)).

## 6. Image

On one idle node (the build host), from a clean checkout of `main`:

```sh
bin/spark build prepare
bin/spark --cluster-config config/cluster.json build image --apply
```

`build prepare` fetches the pinned canonical `vllm-project/vllm`, `NCCL`,
`TileLang` (with its submodules) and `sparknet` sources, stages
the in-repository `packages/spark_ds41` runtime package, applies each patch
series, and checks every result against the recorded trees over the official
ARM64 `cu135-nightly` base image digest (CUDA `13.5.79`, Python `3.14.10`,
PyTorch `2.16`). `build image --apply` refuses to run next to a
live service, sizes its compile jobs to available memory, never overwrites
an existing tag, and runs a GPU import smoke test. The first build takes
longer because it builds TileLang. More detail is in
[docker/README.md](../docker/README.md).

`cluster sync` (step 7) copies the image to the other nodes in your node map and checks that
every node has the same image content. To copy it without a sync, or to copy another tag:

```sh
bin/spark --cluster-config config/cluster.json build distribute --apply
```

Compare ordered layers and runtime configuration: a node on Docker's containerd image store names an image
by its manifest and an `overlay2` node by its config, so a faithful copy between the two shows
a different ID (#488). A faithful copy preserves the ordered layers and runtime configuration
on every node whatever its storage. Matching layers alone is insufficient: labels,
environment or entrypoint can differ while the filesystem stays the same. A missing image
can be copied; failed or malformed inspections stop distribution instead of authorizing it.
Your image differs from ours because the image records the deployment
commit. The source-tree labels must match the profile's `expected_labels`;
`doctor --live` and the launch preflight check them.

Revert: `docker image rm "$image"` on each node.

## 7. First start

The first start JIT-compiles every kernel into `cache/spark-ds41f/jit/`. Expect it
to take up to 45 minutes on four nodes; a first install of the ring reported
2,700 s. Later starts read the cache and are ready in about two minutes.
`cluster start` prints a line every minute with the time so far and the head
rank's latest log line, and gives up after `deployment.ready_timeout_seconds`
(3,600). Leave it running: a second `cluster start` beside it is refused, because
the first one's container is already there.

From the head node, with a clean checkout of a published commit:

```sh
bin/spark --cluster-config config/cluster.json cluster sync --apply
bin/spark --cluster-config config/cluster.json cluster start --apply
bin/spark --cluster-config config/cluster.json doctor --live
```

On a ring the site's shape is `tp4-ring`, and `sync` reaches the fourth node
too. Every `--apply` needs the configuration named: there is no default for a
command that changes the nodes.

`cluster start` runs the [launch preflight](doctor.md#launch-preflight),
arms a 5 GiB startup memory guard on every node (`3 GiB` on `tp1` and `tp2-*`),
starts the ranks, waits for the API, then switches to the 3 GiB steady guard
(`2 GiB` on `tp1` and `tp2-*`). If a guard trips, the
launch rolls back and each rank's log is kept under
`results/private/failed-starts/`.

The API is OpenAI-compatible on the head node's port 8000, model
`deepseek-v4.1-flash`. Reasoning is on by default; pass
`"chat_template_kwargs": {"thinking": false}` to turn it off per request.

A start that finds the profile's container on a node refuses and says which case
it is: a running container (the engine is serving, or an earlier start is still
compiling) or a stopped one left by an earlier start or stop. Pass `--replace` to
`cluster start` to remove it and start again.

`cluster start`, `sync` and `reboot` each lock every node of their profile
(`~/.spark-cluster.lock` there) and refuse, naming the holder, while another one
is at work from any machine. The lock ends with the command, or two minutes after
its machine goes silent. `cluster stop` warns about a holder and goes ahead.

Stop: `bin/spark --cluster-config <profile> cluster stop --apply`, with the
profile the engine was started from (the plan names it). It stops the exact
containers and their memory guards and keeps the containers for inspection. It
refuses a profile that covers only some of the running engine's nodes.

The JIT caches outlive the image that filled them. Inspect them on every node,
and empty them once the engine is stopped:

```sh
bin/spark --cluster-config <profile> cache status
bin/spark --cluster-config <profile> cache clear --apply
```

`cache clear` acts on the directories the profile's environment names under the
`/cache` mount and keeps the directories themselves. It refuses unless every
node of the profile can be reached and none runs a serving container. Without
`--apply` it prints the plan; `--only tilelang` (or `nv-compute`, `triton`,
`vllm`) clears one cache. The next start compiles the kernels again.

## 8. Verify

First, one request from the head node:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Say hello in five words."}],
  "max_tokens": 64,
  "chat_template_kwargs": {"thinking": false}
}'
```

A JSON reply with a `choices` entry means the cluster serves. If the site sets an
[API key](#api-key), add `-H 'Authorization: Bearer <your key>'`. Then measure it,
from the head node, against the running, otherwise idle service:

```sh
bin/spark bench
```

It checks that the live cluster matches the profile, runs the quality gate
and the decode matrix (about six minutes), and compares the result with the
profile's promoted reference run, which has the same node count, transport and
kernel backend. `--full` runs every suite to tighter intervals (about
35 minutes). It exits non-zero if the quality gate fails, any request fails,
or a point is significantly slower than the reference (Welch 95% interval) by
more than 3%. See the README's [Benchmarking](../README.md#benchmarking)
section.

## 9. Upgrading an existing site

To upgrade an existing deployment (for example `spark-ds41f-1209` or `spark-ds41f-1126`) to
`spark-ds41f-1214`:

1. **Stop the running release** using the frozen recipe it started from (for example
   `releases/spark-ds41f-1209/cluster.json`), then pull `main` (or check out tag
   `spark-ds41f-1214`) on the head node:

   ```sh
   bin/spark --cluster-config releases/spark-ds41f-1209/cluster.json cluster stop --apply
   git fetch --tags origin
   git pull --ff-only origin main
   ```

2. **Download `DeepSeek-V4.1-Flash-1214` (`8108c1f4`)** onto every node (or download on one
   node and copy `models--deepseek-ai--DeepSeek-V4.1-Flash-1214` plus `hub/blobs` to the
   others):

   ```sh
   bin/spark doctor --download
   ```

   If your site upgrades from `spark-ds41f-1126` or earlier and its git-ignored
   `config/nodes.json` or `config/nodes-*.local.json` still carries `"roce_gid_index": 3`,
   delete `"roce_gid_index"` from every node entry (keeping `roce_subnets`). Verify with
   `bin/spark doctor` (`configuration OK`).
3. **Build, sync, and start `spark-ds41f:1214`:**

   ```sh
   bin/spark build prepare
   bin/spark --cluster-config config/cluster.json build check
   bin/spark --cluster-config config/cluster.json build image --apply
   bin/spark --cluster-config config/cluster.json cluster sync --apply
   bin/spark --cluster-config config/cluster.json cluster start --replace --apply
   bin/spark --cluster-config config/cluster.json doctor --live
   ```

   On first boot with `1214`, `spark_ds41` fingerprints each Engram shard and automatically
   repacks `cache/ds41_engram/engram-layer{1,14}-tp*-rank*-<digest>.packed` for `1214`,
   removing legacy untagged or prior-checkpoint `.packed` files for that layer/rank so `1017`
   Engram tables are never reused (`#1407`). `tp1`/`tp2-*` expert-slot packs also key on the
   checkpoint revision and rebuild automatically. `TileLang` and `vLLM` namespace their JIT
   cache entries automatically; to reclaim disk space from older builds' JIT caches while the
   engine is stopped, run `bin/spark --cluster-config config/cluster.json cache clear --apply`
   (the first boot after a clear recompiles the kernels).

## When something fails

Keep the first error and the lines beginning with `spark report ` on
stderr. Include those report lines, what you expected, what happened,
and how often it happens. Redact the first error before sharing it.
See [reporting a failure](model-watch.md#reporting-a-failure) for API
incidents, stopped ranks and private logs.

- [doctor.md](doctor.md) lists every check, what a failure means and its fix.
- [recovery.md](recovery.md) covers host incidents: a node that stops
  answering SSH, the boot gate, and the GB10 clock latch.
- [memory-profiles.md](memory-profiles.md) covers the page-size profiles in
  more depth.
- [switchless-topology.md](switchless-topology.md) covers three- and
  four-node fabrics and their transports.
- [switched-fabric.md](switched-fabric.md) covers a fabric through a switch
  (`fabric.topology=switched`) and what of it is qualified.
