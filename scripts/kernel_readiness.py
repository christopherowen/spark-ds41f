"""Read-only kernel and memory-saver inventory, sent over SSH (no GPU work).

Installed artifacts establish preparation only, never successful boot or CUDA
qualification. GRUB identifiers contain node-local filesystem UUIDs; compare
their resolved kernel releases across nodes, not the identifiers themselves.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=20,
                            env=dict(os.environ, LC_ALL="C"))
    if result.returncode:
        raise RuntimeError(f"{' '.join(args)}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def installed_driver():
    """The NVIDIA driver version apt has installed, or "" when no package says.

    The next boot loads this one; until then the loaded module can be older."""
    try:
        text = command("dpkg-query", "-W", "-f=${db:Status-Status} ${Version}\n", "nvidia-kernel-common-*")
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return ""
    for line in text.splitlines():
        status, _, version = line.partition(" ")
        if status == "installed":
            return version.split("-")[0]
    return ""


def driver_version_tuple(version):
    """Numeric tuple for an NVIDIA driver release (e.g. '580.196.07' -> (580, 196, 7))."""
    if not isinstance(version, str) or not re.fullmatch(r"\d+(?:\.\d+)+", version.strip()):
        return None
    return tuple(int(part) for part in version.strip().split("."))


def kernel_version_tuple(release):
    """Numeric tuple (major, minor, patch, abi) for an Ubuntu kernel release."""
    if not isinstance(release, str):
        return None
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)-(\d+)\b", release.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def _tuple_below(actual, minimum):
    if actual is None or minimum is None:
        return False
    width = max(len(actual), len(minimum))
    padded_actual = actual + (0,) * (width - len(actual))
    padded_min = minimum + (0,) * (width - len(minimum))
    return padded_actual < padded_min


def driver_below_minimum(driver, minimum):
    """True when ``driver`` is a parseable version strictly older than ``minimum``."""
    return bool(minimum) and _tuple_below(driver_version_tuple(driver), driver_version_tuple(minimum))


def kernel_below_minimum(release, minimum):
    """True when ``release`` is a parseable kernel strictly older than ``minimum``."""
    return bool(minimum) and _tuple_below(kernel_version_tuple(release), kernel_version_tuple(minimum))


def host_policy(policy, driver, kernel):
    """The policy for one node, by its NVIDIA driver.

    Ubuntu ties each kernel's NVIDIA modules to one driver. When ``archive_sets`` is
    configured for newer archive drivers above the baseline, select the matching entry;
    drivers below ``minimum_driver`` remain on the baseline policy so ``doctor`` and the
    installers report the minimum floor directly.
    """
    base = {key: value for key, value in policy.items() if key != "archive_sets"}
    sets = policy.get("archive_sets")
    min_driver = policy.get("minimum_driver")
    if not sets or not driver or driver == policy["driver"] or driver_below_minimum(driver, min_driver):
        return base
    chosen = next((s for s in sets if kernel in (s["candidate"], s["fallback"])), sets[0])
    return {**base, **chosen, "memory_saver": {**base["memory_saver"], **chosen["memory_saver"]}}


def node_policy(data, policy):
    """`host_policy` for a collected inventory."""
    return host_policy(policy, data.get("installed_driver") or data.get("driver"), data.get("kernel"))


def this_host_policy(path):
    """`host_policy` for the machine this runs on; the installers use it.

    Exits when the policy has no kernel for the installed driver or the installed driver
    is below ``minimum_driver``: installing a kernel anyway would move the driver's kernel
    packages without matching libraries."""
    raw = json.loads(Path(path).read_text())
    driver = installed_driver()
    min_driver = raw.get("minimum_driver") or raw["driver"]
    policy = host_policy(raw, driver, os.uname().release)
    if not driver or driver_below_minimum(driver, min_driver) or driver != policy["driver"]:
        below = f" (below minimum {min_driver})" if driver_below_minimum(driver, min_driver) else ""
        sys.exit(f"This node has NVIDIA {driver or '(no driver package)'}{below} installed; {policy['candidate']} needs "
                 f"{policy['driver']}. Update the node first (sudo apt-get update && sudo apt-get full-upgrade), then "
                 "run this again. If it is up to date, this checkout has no kernel for its driver yet.")
    return policy


def grub_inventory(text, environment):
    entries = {}
    submenu = ""
    entry = ""
    for line in text.splitlines():
        match = re.search(r"\$menuentry_id_option '([^']+)'", line)
        if match and line.startswith("submenu "):
            submenu = match[1]
        elif match and line.lstrip().startswith("menuentry "):
            entry = (submenu + ">" if line[:1].isspace() and submenu else "") + match[1]
        match = re.search(r"^\s*linux\s+\S*/vmlinuz-([^\s]+)", line)
        if match and entry:
            entries[entry] = match[1]
    defaults = re.findall(r'^\s*set default="([^"$]+)"', text, re.M)
    default = defaults[-1] if defaults else ""
    env = dict(line.split("=", 1) for line in environment.splitlines() if "=" in line)
    if 'set default="${saved_entry}"' in text and not default:
        default = env.get("saved_entry", "")
    next_entry = env.get("next_entry", "")
    # Numeric and title defaults are deliberately not assumed to be stable.
    return {"entries": entries, "default": default,
            "default_kernel": entries.get(default, ""), "next_entry": next_entry,
            "next_kernel": entries.get(next_entry, ""),
            "initrdfail": env.get("initrdfail", ""),
            "prev_entry": env.get("prev_entry", "")}


def key_enrolled(returncode, output):
    # Ubuntu's mokutil returns 1 for an already-enrolled certificate. Treat
    # its explicit result, not shell truthiness, as the enrollment evidence.
    return returncode in (0, 1) and output.strip().endswith(" is already enrolled")


def collect(policy):
    data = {"kernel": os.uname().release, "page_size": os.sysconf("SC_PAGE_SIZE"),
            "errors": [], "packages": {}, "modules": {}, "files": {}}
    def read(label, *args):
        try:
            return command(*args)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            data["errors"].append(f"{label}: {error}")
            return ""
    def probe(*args):
        try:
            return command(*args)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return ""
    data["driver"] = read("loaded driver", "cat", "/sys/module/nvidia/version")
    data["installed_driver"] = installed_driver()
    policy = node_policy(data, policy)
    target = policy["candidate"]
    # A locally built UVM module can report the same release as the packaged
    # driver. Compare the loaded binaries' source identities across nodes too.
    data["loaded_nvidia_sources"] = {
        module: read(module + " loaded source", "cat", f"/sys/module/{module}/srcversion")
        for module in ("nvidia", "nvidia_uvm")
    }
    if policy.get("rm_build_note"):
        data["rm_build_note"] = Path("/sys/module/nvidia/notes/.note.gnu.build-id").read_bytes().hex()
    if policy.get("rm_system_memory_pools") is not None:
        params = read("NVIDIA parameters", "cat", "/proc/driver/nvidia/params")
        data["rm_system_memory_pools"] = next((line.split(":", 1)[1].strip() for line in params.splitlines()
                                               if line.startswith("EnableSystemMemoryPools:")), None)
    packing = Path("/sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables")
    data["uvm_leaf_packing"] = packing.read_text().strip() if packing.exists() else "stock"
    for name in policy["packages"]:
        value = probe("dpkg-query", "-W", "-f=${Status}|${Version}", name)
        data["packages"][name] = value.removeprefix("install ok installed|") if value.startswith("install ok installed|") else ""
    for release in (policy["fallback"], target):
        for kind in ("vmlinuz", "initrd.img", "config"):
            path = f"/boot/{kind}-{release}"
            data["files"][path] = Path(path).is_file() and Path(path).stat().st_size > 0
    data["headers"] = Path(f"/lib/modules/{target}/build/Makefile").is_file()
    data["cpu_tools"] = Path(f"/usr/lib/linux-tools/{target}/cpupower").is_file()
    data["running_cpu_tools"] = Path(f"/usr/lib/linux-tools/{data['kernel']}/cpupower").is_file()
    data["governors"] = sorted({p.read_text().strip() for p in Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor")})
    config = Path(f"/boot/config-{target}")
    data["config_64k"] = config.exists() and "CONFIG_ARM64_64K_PAGES=y" in config.read_text()
    for module in ("nvidia", "nvidia_uvm", "nvidia_drm", "mlx5_core", "mlx5_ib", "dgx_ec_fan_control"):
        data["modules"][module] = {
            "vermagic": probe("modinfo", "-k", target, "-F", "vermagic", module),
            "version": probe("modinfo", "-k", target, "-F", "version", module),
        }
    data["fan_dkms"] = probe("dkms", "status", "-m", "dgx-spark-fan-control", "-k", target)
    if policy.get("memory_saver"):
        saver = policy["memory_saver"]
        data["memory_saver_dkms"] = probe("dkms", "status", "-m", saver["package"], "-k", target)
        data["memory_saver_disk"] = {
            field: probe("modinfo", "-k", target, "-F", field, "nvidia_uvm")
            for field in ("filename", "srcversion", "signer")
        }
    data["secure_boot"] = read("Secure Boot", "mokutil", "--sb-state")
    data["fan_signer"] = probe("modinfo", "-k", target, "-F", "signer", "dgx_ec_fan_control")
    if data["secure_boot"] == "SecureBoot enabled":
        result = subprocess.run(["mokutil", "--test-key", policy["fan_signing_certificate"]],
                                capture_output=True, text=True, timeout=20,
                                env=dict(os.environ, LC_ALL="C"))
        data["fan_key_enrollment"] = (result.stdout + result.stderr).strip()
        data["fan_key_enrolled"] = key_enrolled(result.returncode, data["fan_key_enrollment"])
    grub = read("GRUB menu", "cat", "/boot/grub/grub.cfg")
    environment = read("GRUB environment", "grub-editenv", "list")
    data["grub"] = grub_inventory(grub, environment)
    data["thp"] = read("THP", "cat", "/sys/kernel/mm/transparent_hugepage/enabled")
    data["min_free_kbytes"] = read("memory reserve", "cat", "/proc/sys/vm/min_free_kbytes")
    data["percpu_pagelist_high_fraction"] = read(
        "per-CPU page lists", "cat", "/proc/sys/vm/percpu_pagelist_high_fraction")
    swaps = read("active swap", "cat", "/proc/swaps")
    data["active_swap"] = [line.split()[0] for line in swaps.splitlines()[1:] if line.split()]
    data["swap_64k_ready"] = (
        Path("/swap-64k.img").is_file()
        and Path("/etc/systemd/system/spark-ds41f-kernel-memory.service").is_file()
    )
    if data["page_size"] == 65536:
        unit = memory_policy_unit()
        data["memory_service"] = "active" if unit else ""
        data["memory_service_unit"] = unit
    return data


MEMORY_POLICY_UNITS = (
    "spark-ds41f-kernel-memory.service",
    "spark3-kernel-memory.service",
)


def memory_policy_unit() -> str:
    """The active boot-memory unit, if any.

    Sites that installed before the release after spark-ds41f-1022 still run
    ``spark3-kernel-memory.service``; the installer renames it. ``systemctl
    is-active`` exits 3 when a unit is inactive, so this does not treat that
    as an inventory error.
    """
    for unit in MEMORY_POLICY_UNITS:
        result = subprocess.run(
            ["systemctl", "is-active", unit],
            capture_output=True,
            text=True,
            timeout=20,
            env=dict(os.environ, LC_ALL="C"),
        )
        if result.stdout.strip() == "active":
            return unit
    return ""


def findings(name, data, policy, *, fan_control):
    """Warnings plus separate corrective commands; never execute corrections.

    ``fan_control`` is the site's host.fan_control. A site that runs without the
    fan-floor control has no fan module to prepare for the candidate kernel, so
    its module, DKMS build and signature are not checked.
    """
    issues = []
    fixes = []
    policy = node_policy(data, policy)
    target = policy["candidate"]
    min_kernel = policy.get("minimum_kernel")
    min_driver = policy.get("minimum_driver") or policy["driver"]
    running = data.get("kernel")
    expected_page = 65536 if running == target else 4096 if running == policy["fallback"] else None
    if kernel_below_minimum(running, min_kernel):
        issues.append(
            f"{name}: running kernel {running!r} ({data.get('page_size')!r}-byte pages) is below minimum "
            f"{min_kernel} (qualified: {target} / {policy['fallback']})"
        )
    elif expected_page is None or data.get("page_size") != expected_page:
        issues.append(f"{name}: running kernel/page size is outside the prepared pair: {running!r}/{data.get('page_size')!r}")
    loaded_driver = data.get("driver")
    if driver_below_minimum(loaded_driver, min_driver):
        issues.append(f"{name}: loaded driver {loaded_driver!r} is below minimum NVIDIA {min_driver}")
        fixes.append(
            f"{name}: sudo apt-get update && sudo apt-get full-upgrade && "
            "sudo scripts/install-64k-kernel && scripts/install-memory-saver"
        )
    elif loaded_driver != policy["driver"]:
        issues.append(f"{name}: loaded driver differs from {policy['driver']}")
    if policy.get("rm_build_note") and data.get("rm_build_note") != policy["rm_build_note"]:
        issues.append(f"{name}: loaded NVIDIA RM build differs from the required qualification build")
    if data.get("errors"):
        issues.append(f"{name}: incomplete kernel inventory: " + "; ".join(data["errors"]))
    # Ubuntu's precompiled NVIDIA modules carry the kernel package version plus a
    # packaging suffix (+1, +2, ...) that a resync raises: match the kernel version.
    def matches(package, version):
        installed = data.get("packages", {}).get(package)
        return installed == version or (package.startswith("linux-modules-nvidia-")
                                        and bool(installed) and installed.startswith(version + "+"))
    missing = [p for p, version in policy["packages"].items() if not matches(p, version)]
    if missing:
        issues.append(f"{name}: 64 KiB package versions differ: {', '.join(missing)}")
        fixes.append(f"{name}: sudo apt-get install " + " ".join(
            p if p.startswith("linux-modules-nvidia-") else f"{p}={policy['packages'][p]}" for p in missing))
    for path in [f"/boot/{kind}-{release}" for release in (policy["fallback"], target)
                 for kind in ("vmlinuz", "initrd.img", "config")]:
        if not data.get("files", {}).get(path):
            issues.append(f"{name}: missing or empty {path}")
    if not data.get("headers") or not data.get("config_64k"):
        issues.append(f"{name}: candidate headers or CONFIG_ARM64_64K_PAGES=y missing")
    if not data.get("cpu_tools"):
        issues.append(f"{name}: candidate cpupower tool is missing; nv-cpu-governor.service cannot run on that kernel")
    if data.get("running_cpu_tools") is False:
        issues.append(f"{name}: running cpupower tool is missing for {running}; nv-cpu-governor.service cannot run")
    if data.get("governors") != ["performance"]:
        issues.append(f"{name}: CPU governors differ from performance: {data.get('governors')!r}")
        fixes.append(f"{name}: after installing matching linux-tools, sudo systemctl restart nv-cpu-governor.service")
    modules = ["nvidia", "nvidia_uvm", "nvidia_drm", "mlx5_core", "mlx5_ib"]
    if fan_control:
        modules.append("dgx_ec_fan_control")
    for module in modules:
        info = data.get("modules", {}).get(module, {})
        if info.get("vermagic", "").split()[:1] != [target]:
            issues.append(f"{name}: {module} is not prepared for {target}")
        if module.startswith("nvidia") and info.get("version") != policy["driver"]:
            issues.append(f"{name}: candidate {module} driver version differs from {policy['driver']}")
    if fan_control:
        if "installed" not in data.get("fan_dkms", ""):
            issues.append(f"{name}: fan-control DKMS is not installed for {target}")
            fixes.append(f"{name}: sudo dkms autoinstall -k {target}")
        if data.get("secure_boot") == "SecureBoot enabled" and (not data.get("fan_signer") or not data.get("fan_key_enrolled")):
            issues.append(f"{name}: Secure Boot is enabled but the candidate fan signature/enrolled key is unverified")
    grub = data.get("grub", {})
    if target not in grub.get("entries", {}).values():
        issues.append(f"{name}: candidate is missing from GRUB")
        fixes.append(f"{name}: sudo update-grub")
    default = policy.get("default", policy["fallback"])
    if grub.get("default_kernel") != default:
        issues.append(f"{name}: normal boot is not explicitly pinned to {default} (GRUB default {grub.get('default')!r})")
        fixes.append(f"{name}: restore the configured entry in /etc/default/grub.d/zz-spark-kernel-trial.cfg, then sudo update-grub")
    if grub.get("next_entry") or grub.get("initrdfail") or grub.get("prev_entry"):
        issues.append(f"{name}: a GRUB next-boot/recovery override is armed; kernel is not merely staged")
        fixes.append(f"{name}: inspect sudo grub-editenv list; cancel an unintended one-shot with sudo grub-editenv unset next_entry (review recovery state separately)")
    if data.get("page_size") == 4096 and "active_swap" in data and data.get("active_swap") != ["/swap.img"]:
        issues.append(f"{name}: 4 KiB swap (/swap.img) is not active")
    if data.get("page_size") == 65536:
        if "[never]" not in data.get("thp", "") or data.get("min_free_kbytes") != "45166":
            issues.append(f"{name}: 64 KiB THP/reserve policy differs from never/45166 KiB")
        if data.get("percpu_pagelist_high_fraction") != "768":
            issues.append(f"{name}: 64 KiB per-CPU page lists are not limited (vm.percpu_pagelist_high_fraction is not 768); "
                          "each CPU can hide 0.8 GiB from the memory guard. Install the current policy with "
                          "sudo scripts/configure-swap")
        if data.get("active_swap") != ["/swap-64k.img"] or data.get("memory_service") != "active":
            issues.append(f"{name}: 64 KiB swap or boot memory service is not active")
        elif data.get("memory_service_unit") == "spark3-kernel-memory.service":
            issues.append(
                f"{name}: boot memory service is still spark3-kernel-memory.service; "
                "the policy is the same, rename it with "
                "sudo scripts/configure-swap"
            )
        if any("64 KiB THP" in x or "64 KiB swap" in x or "64 KiB per-CPU" in x or "spark3-kernel-memory" in x for x in issues):
            unit = data.get("memory_service_unit") or "spark-ds41f-kernel-memory.service"
            fixes.append(
                f"{name}: inspect journalctl -u {unit}; after correcting its inputs, "
                f"sudo systemctl restart {unit}"
            )
    saver_issues = memory_saver_problems(name, data, policy)
    issues.extend(saver_issues)
    if saver_issues:
        saver = policy["memory_saver"]
        fixes.append(f"{name}: register the pinned source using docs/memory-profiles.md#install-memory-saver; "
                     f"then sudo dkms install -m {saver['package']} -v {saver['version']} -k {target}. "
                     "For a loaded-module mismatch, stop GPU clients and reboot into the configured kernel.")
    return issues, fixes


def memory_saver_problems(name, data, policy):
    """Preparation warnings apply to both profiles; loaded checks apply at 64 KiB."""
    policy = node_policy(data, policy)
    saver = policy.get("memory_saver")
    if not saver:
        return []
    issues = []
    expected = f"{saver['package']}/{saver['version']}, {policy['candidate']}, aarch64: installed"
    if not any(line == expected or line.startswith(expected + " (")
               for line in data.get("memory_saver_dkms", "").splitlines()):
        issues.append(f"{name}: memory-saver DKMS {saver['version']} is missing or not installed for {policy['candidate']}")
    disk = data.get("memory_saver_disk", {})
    if (disk.get("srcversion") != saver["srcversion"] or
            "/updates/dkms/" not in disk.get("filename", "")):
        issues.append(f"{name}: candidate UVM does not select the expected memory-saver DKMS module")
    if data.get("secure_boot") == "SecureBoot enabled" and not disk.get("signer"):
        issues.append(f"{name}: memory-saver module has no readable Secure Boot signer")
    if data.get("page_size") == 65536:
        if data.get("uvm_leaf_packing") != "Y":
            issues.append(f"{name}: memory-saver packing is not enabled in the loaded UVM module")
        if data.get("loaded_nvidia_sources", {}).get("nvidia_uvm") != saver["srcversion"]:
            issues.append(f"{name}: loaded UVM is not the expected memory-saver build; disk installation alone is insufficient")
    return issues


def profile_problems(name, data, profile, policy):
    """Recommendations for a memory budget tied to a particular kernel."""
    if not profile:
        return []
    issues = []
    policy = node_policy(data, policy)
    min_kernel = policy.get("minimum_kernel")
    min_driver = policy.get("minimum_driver") or policy["driver"]
    running = data.get("kernel")
    release = profile.get("release")
    if data.get("page_size") != profile["page_size"]:
        issues.append(f"{name}: serving profile recommends {release} / {profile['page_size']}-byte pages; "
                      f"running {running!r} / {data.get('page_size')!r}")
        if kernel_below_minimum(running, min_kernel):
            issues.append(f"{name}: running kernel {running!r} is below minimum {min_kernel}")
    elif kernel_below_minimum(running, min_kernel):
        issues.append(
            f"{name}: running kernel {running!r} is below minimum {min_kernel} "
            f"(serving profile qualified on {release})"
        )
    elif release and running != release:
        # The same page size on a newer release is a kernel nobody has qualified, not a
        # known fault: what the cluster needs is every node on the same one. Installing a
        # kernel would not change that, so doctor recommends no command for this line.
        issues.append(f"{name}: kernel {running} is not qualified here (the serving profile's is "
                      f"{release}), which is no fault while every node runs it")
    if policy.get("rm_build_note") and data.get("rm_build_note") != policy["rm_build_note"]:
        issues.append(f"{name}: serving profile recommends the qualified NVIDIA RM build")
    if policy.get("rm_system_memory_pools") is not None and data.get("rm_system_memory_pools") != str(policy["rm_system_memory_pools"]):
        issues.append(f"{name}: NVIDIA system memory pool setting differs from the serving profile")
    if driver_below_minimum(data.get("driver"), min_driver):
        issues.append(f"{name}: serving profile requires NVIDIA {min_driver} or newer (running {data.get('driver')!r})")
    if profile.get("memory_saver_required"):
        if not policy.get("memory_saver"):
            issues.append(f"{name}: serving profile recommends a pinned memory-saver policy")
        else:
            issues.extend(memory_saver_problems(name, data, policy))
        if not driver_below_minimum(data.get("driver"), min_driver) and data.get("driver") != policy["driver"]:
            issues.append(f"{name}: serving profile recommends NVIDIA {policy['driver']}")
    return issues


def alignment(inventories):
    issues = []
    for field in ("kernel", "page_size", "driver", "loaded_nvidia_sources", "uvm_leaf_packing", "thp", "min_free_kbytes", "percpu_pagelist_high_fraction", "secure_boot", "governors"):
        values = {name: data.get(field) for name, data in inventories.items()}
        if any(value in (None, "") for value in values.values()) or len({str(v) for v in values.values()}) > 1:
            issues.append("nodes differ or are unreadable for " + field + ": " + ", ".join(f"{n}={v!r}" for n, v in values.items()))
    return issues


if __name__ == "__main__":
    try:
        print(json.dumps(collect(json.loads(sys.argv[1]))))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"errors": [str(error)]}))
