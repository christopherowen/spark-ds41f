# Base-page memory policy

The 4 KiB and 64 KiB kernels need different swap-file headers. The boot service
selects `/swap.img` on 4 KiB or `/swap-64k.img` on 64 KiB. The original swap file
is retained unchanged; its fstab entry is `noauto` because the service owns
activation. Rollback to the old kernel therefore restores the original swap.

On 64 KiB only, the service disables transparent huge pages and sets
`vm.min_free_kbytes=45166`, the reserve observed on the original 4 KiB profile.
This avoids the large PMD-THP watermark while preserving a free-memory reserve.
This policy change is recorded as part of the host trial; it is not a claim that
changing the base page size alone determines every memory or timing difference.
The 4 KiB THP policy remains unchanged.

On 64 KiB only, the service also sets `vm.percpu_pagelist_high_fraction=768`.
The driver frees GPU memory in 64 KiB blocks. Those are single pages on this
kernel, and Linux puts freed single pages on a list of the CPU that freed them.
By default such a list may grow to an eighth of the memory divided by the number
of CPUs, 788 MiB on a Spark, and shrinks by about 6 MiB a second. `MemAvailable`
does not count these pages, so the memory guard and the expert slots see too
little. With 768 a list holds at most 8.2 MiB, about what an idle one keeps by
default. The value 128 would let every CPU keep 49 MiB for good, because a fixed
limit switches the shrinking off. On 4 KiB the driver's blocks
are 16 pages, which Linux does not put on these lists, so nothing is set there.
Writing 0 restores the default without a reboot.

Installation and the initial swap formatting are performed by the published
`scripts/configure-swap`. It does not reboot,
activate the service, or swap off a live file. The service runs at boot before
swap.target and Docker, with no GPU operations or serving control.

To remove this policy after returning to 4 KiB, disable the service, restore
the saved `/var/lib/spark-ds41f/kernel-64k-boot/fstab.before`, reload systemd and
verify the original swap is active. Never remove an active swap file.

The service is `spark-ds41f-kernel-memory.service`, running
`/usr/local/sbin/spark-ds41f-kernel-memory`. Until the release after spark-ds41f-1022 it was
`spark3-kernel-memory.service` with its backup under `/var/lib/spark3`; the installer
replaces that service and moves the backup. `doctor --live` treats an active
`spark3-kernel-memory.service` as the same policy and warns to rename it.
