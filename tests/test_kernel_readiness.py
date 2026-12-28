"""Readiness means staged artifacts, never automatic boot or qualification."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kernel_readiness", ROOT / "scripts/kernel_readiness.py")
kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)
POLICY = json.loads((ROOT / "config/kernel-trial.json").read_text())
OLD = POLICY["fallback"]
NEW = POLICY["candidate"]


def menu(uuid="node-a", default=None):
    default_id = f"gnulinux-advanced-{uuid}>gnulinux-{POLICY['default']}-advanced-{uuid}"
    return f'''if [ "${{next_entry}}" ]; then
 set default="${{next_entry}}"
else
 set default="{default_id if default is None else default}"
fi
submenu 'Advanced options' $menuentry_id_option 'gnulinux-advanced-{uuid}' {{
 menuentry 'old' $menuentry_id_option 'gnulinux-{OLD}-advanced-{uuid}' {{
  linux /boot/vmlinuz-{OLD} root=UUID={uuid}
 }}
 menuentry 'new' $menuentry_id_option 'gnulinux-{NEW}-advanced-{uuid}' {{
  linux /boot/vmlinuz-{NEW} root=UUID={uuid}
 }}
}}
'''


def ready(uuid="node-a"):
    return {"kernel": OLD, "page_size": 4096, "driver": POLICY["driver"],
            "loaded_nvidia_sources": {"nvidia": "stock-rm", "nvidia_uvm": "stock-uvm"},
            "uvm_leaf_packing": "stock",
            "memory_saver_dkms": f"dgx-spark-memory-saver/{POLICY['memory_saver']['version']}, {NEW}, aarch64: installed (Original modules exist)",
            "memory_saver_disk": {"srcversion": POLICY['memory_saver']['srcversion'],
                                  "filename": f"/lib/modules/{NEW}/updates/dkms/nvidia-uvm.ko.zst", "signer": "Fleet key"},
            "thp": "always [madvise] never", "min_free_kbytes": "45166", "percpu_pagelist_high_fraction": "768",
            "secure_boot": "SecureBoot enabled", "fan_signer": "Fleet key", "fan_key_enrolled": True,
            "errors": [], "packages": POLICY["packages"].copy(),
            "files": {f"/boot/{kind}-{release}": True for kind in ("config", "vmlinuz", "initrd.img") for release in (OLD, NEW)},
            "headers": True, "config_64k": True,
            "cpu_tools": True, "governors": ["performance"],
            "modules": {m: {"vermagic": NEW + " SMP", "version": POLICY["driver"]} for m in
                        ("nvidia", "nvidia_uvm", "nvidia_drm", "mlx5_core", "mlx5_ib", "dgx_ec_fan_control")},
            "fan_dkms": f"dgx-spark-fan-control/0.1.7, {NEW}, aarch64: installed",
            "grub": kernel.grub_inventory(menu(uuid), "")}


class ReadinessTest(unittest.TestCase):
    def test_staged_not_running_is_success(self):
        self.assertEqual(kernel.findings("dgx1", ready(), POLICY, fan_control=True), ([], []))

    def test_missing_package_is_not_installed(self):
        data = ready()
        package = next(iter(data["packages"]))
        data["packages"][package] = ""
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("package versions differ" in x for x in issues))
        self.assertIn(f"{package}={POLICY['packages'][package]}", fixes[0])

    def test_nvidia_modules_match_on_the_kernel_version(self):
        modules = next(p for p in POLICY["packages"] if p.startswith("linux-modules-nvidia-"))
        for suffix in ("+1", "+2", "+9"):
            data = ready()
            data["packages"][modules] = POLICY["packages"][modules] + suffix
            self.assertEqual(kernel.findings("dgx1", data, POLICY, fan_control=True), ([], []))
        data = ready()
        data["packages"][modules] = "7.0.0-1020.20~24.04.1+1"
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("package versions differ" in x for x in issues))
        self.assertTrue(fixes[0].endswith(f"install {modules}"))

    def test_wrong_driver_and_vermagic(self):
        data = ready()
        data["modules"]["nvidia"] = {"version": "wrong", "vermagic": OLD}
        issues, _ = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertEqual(sum("nvidia" in x for x in issues), 2)

    def test_missing_fan_and_initrd(self):
        data = ready()
        data["fan_dkms"] = "built"
        data["files"][f"/boot/initrd.img-{NEW}"] = False
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("initrd" in x for x in issues))
        self.assertTrue(any("dkms autoinstall" in x for x in fixes))

    def test_numeric_default_is_not_a_safe_pin(self):
        data = ready()
        data["grub"] = kernel.grub_inventory(menu(default="0"), "")
        self.assertTrue(any("normal boot" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_one_shot_and_recovery_overrides(self):
        for env in ("next_entry=trial", "initrdfail=1\nprev_entry=trial"):
            with self.subTest(env=env):
                data = ready()
                data["grub"] = kernel.grub_inventory(menu(), env)
                self.assertTrue(any("override is armed" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_node_specific_grub_ids_do_not_cause_drift(self):
        self.assertEqual(kernel.alignment({"dgx1": ready("a"), "dgx2": ready("b")}), [])

    def test_mixed_pages_and_kernels_are_reported(self):
        second = ready()
        second.update(kernel=NEW, page_size=65536)
        self.assertEqual(len(kernel.alignment({"dgx1": ready(), "dgx2": second})), 2)

    def test_failed_probe_never_passes_alignment(self):
        issues = kernel.alignment({"dgx1": ready(), "dgx2": {"errors": ["SSH failed"]}})
        self.assertTrue(any("page_size" in x for x in issues))

    def test_same_driver_version_does_not_hide_different_loaded_uvm(self):
        second = ready()
        second["loaded_nvidia_sources"]["nvidia_uvm"] = "trial-uvm"
        second["uvm_leaf_packing"] = "Y"
        issues = kernel.alignment({"dgx1": ready(), "dgx2": second})
        self.assertEqual(len(issues), 2)
        self.assertTrue(any("loaded_nvidia_sources" in x for x in issues))
        self.assertTrue(any("uvm_leaf_packing" in x for x in issues))

    def test_absent_module_is_reported(self):
        data = ready()
        del data["modules"]["mlx5_ib"]
        self.assertTrue(any("mlx5_ib" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_identically_wrong_live_driver_still_warns(self):
        data = ready()
        data["driver"] = "wrong"
        self.assertTrue(any("loaded driver" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_kernel_page_size_disagreement(self):
        data = ready()
        data["page_size"] = 65536
        self.assertTrue(any("kernel/page size" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_unsigned_fan_is_not_ready_under_secure_boot(self):
        data = ready()
        data["fan_signer"] = ""
        self.assertTrue(any("candidate fan signature" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_site_without_fan_control_is_not_asked_for_a_fan_module(self):
        # A 64 KiB node after `dkms remove dgx-spark-fan-control/0.1.7 --all` at a site
        # with host.fan_control false: no module, no DKMS build, no signer. None of that
        # is a kernel left unprepared.
        data = ready()
        data["modules"]["dgx_ec_fan_control"] = {"vermagic": "", "version": ""}
        data["fan_dkms"] = ""
        data["fan_signer"] = ""
        data["fan_key_enrolled"] = False
        self.assertEqual(kernel.findings("dgx2", data, POLICY, fan_control=False), ([], []))
        issues, fixes = kernel.findings("dgx2", data, POLICY, fan_control=True)
        self.assertEqual(issues, [
            f"dgx2: dgx_ec_fan_control is not prepared for {NEW}",
            f"dgx2: fan-control DKMS is not installed for {NEW}",
            "dgx2: Secure Boot is enabled but the candidate fan signature/enrolled key is unverified",
        ])
        self.assertEqual(fixes, [f"dgx2: sudo dkms autoinstall -k {NEW}"])

    def test_the_other_modules_are_checked_without_fan_control(self):
        data = ready()
        data["modules"]["mlx5_ib"]["vermagic"] = OLD + " SMP"
        issues, _ = kernel.findings("dgx2", data, POLICY, fan_control=False)
        self.assertEqual(issues, [f"dgx2: mlx5_ib is not prepared for {NEW}"])

    def test_mokutil_enrollment_exit_status_is_not_shell_success(self):
        self.assertTrue(kernel.key_enrolled(1, "/root/key.der is already enrolled\n"))
        self.assertFalse(kernel.key_enrolled(0, "/root/key.der is not enrolled"))
        self.assertFalse(kernel.key_enrolled(1, "Failed to read key"))

    def test_64k_boot_requires_its_swap_and_memory_policy(self):
        data = ready()
        data.update(kernel=NEW, page_size=65536)
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("64 KiB swap" in x for x in issues))
        # The service is spark-ds41f's since the release after spark-ds41f-1022 (host/kernel-memory).
        self.assertTrue(any("journalctl -u spark-ds41f-kernel-memory.service" in x for x in fixes))
        data.update(thp="always madvise [never]", active_swap=["/swap-64k.img"], memory_service="active",
                    memory_service_unit="spark-ds41f-kernel-memory.service")
        data["uvm_leaf_packing"] = "Y"
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        self.assertEqual(kernel.findings("dgx1", data, POLICY, fan_control=True), ([], []))

    def test_64k_limits_the_per_cpu_page_lists(self):
        data = ready()
        data.update(kernel=NEW, page_size=65536, thp="always madvise [never]", active_swap=["/swap-64k.img"],
                    memory_service="active", memory_service_unit="spark-ds41f-kernel-memory.service",
                    uvm_leaf_packing="Y", percpu_pagelist_high_fraction="0")
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertEqual(len(issues), 1)
        self.assertIn("per-CPU page lists are not limited", issues[0])
        self.assertTrue(any("systemctl restart spark-ds41f-kernel-memory.service" in x for x in fixes))
        policy = (ROOT / "host/kernel-memory/spark-ds41f-kernel-memory").read_text()
        only_64k = policy.split("65536)")[1].split(";;")[0]
        self.assertIn("echo 768 > /proc/sys/vm/percpu_pagelist_high_fraction", only_64k)
        self.assertEqual(policy.count("percpu_pagelist_high_fraction"), 1)
        data.update(kernel=OLD, page_size=4096, active_swap=["/swap.img"], thp="always [madvise] never", uvm_leaf_packing="stock")
        self.assertFalse(any("per-CPU" in x for x in kernel.findings("dgx1", data, POLICY, fan_control=True)[0]))

    def test_legacy_spark3_memory_service_is_the_same_policy(self):
        data = ready()
        data.update(kernel=NEW, page_size=65536, thp="always madvise [never]",
                    active_swap=["/swap-64k.img"], memory_service="active",
                    memory_service_unit="spark3-kernel-memory.service")
        data["uvm_leaf_packing"] = "Y"
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("still spark3-kernel-memory.service" in x for x in issues))
        self.assertFalse(any("is not active" in x for x in issues))
        self.assertTrue(any("journalctl -u spark3-kernel-memory.service" in x for x in fixes))

    def test_missing_memory_saver_warns_even_on_stock_kernel(self):
        data = ready()
        data["memory_saver_dkms"] = ""
        data["memory_saver_disk"]["srcversion"] = "stock"
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("memory-saver DKMS" in x and "missing" in x for x in issues))
        self.assertTrue(any("dkms install" in x for x in fixes))
        profile = {"release": OLD, "page_size": 4096, "memory_saver_required": False}
        self.assertEqual(kernel.profile_problems("dgx1", data, profile, POLICY), [])

    def test_large_profile_refuses_stock_kernel_even_with_installed_module(self):
        profile = {"release": NEW, "page_size": 65536, "memory_saver_required": True}
        self.assertTrue(kernel.profile_problems("dgx1", ready(), profile, POLICY))

    def test_disk_install_does_not_hide_unloaded_or_disabled_packing(self):
        profile = {"release": NEW, "page_size": 65536, "memory_saver_required": True}
        data = ready()
        data.update(kernel=NEW, page_size=65536)
        self.assertEqual(len(kernel.profile_problems("dgx1", data, profile, POLICY)), 2)
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        data["uvm_leaf_packing"] = "N"
        self.assertTrue(kernel.profile_problems("dgx1", data, profile, POLICY))
        data["uvm_leaf_packing"] = "Y"
        self.assertEqual(kernel.profile_problems("dgx1", data, profile, POLICY), [])

    def test_wrong_dkms_version_or_unsigned_module_is_reported(self):
        data = ready()
        data["memory_saver_dkms"] = data["memory_saver_dkms"].replace(POLICY["memory_saver"]["version"], "0.1.0")
        data["memory_saver_disk"]["signer"] = ""
        self.assertEqual(len(kernel.memory_saver_problems("dgx1", data, POLICY)), 2)

    def test_promoted_default_is_distinct_from_retained_fallback(self):
        data = ready()
        new_id = next(k for k,v in data["grub"]["entries"].items() if v == NEW)
        data["grub"] = kernel.grub_inventory(menu(default=new_id), "")
        self.assertEqual(kernel.findings("dgx1", data, dict(POLICY, default=NEW), fan_control=True), ([], []))


class MinimumFloorTest(unittest.TestCase):
    """NVIDIA 580.196.07 and kernel 7.0.0-1027 form the minimum host floor."""

    def test_baseline_policy_pins_580_196_07_and_1027(self):
        self.assertEqual(POLICY["driver"], "580.196.07")
        self.assertEqual(POLICY["minimum_driver"], "580.196.07")
        self.assertEqual(POLICY["minimum_kernel"], "7.0.0-1027")
        self.assertEqual(POLICY["candidate"], "7.0.0-1027-nvidia-64k")
        self.assertEqual(POLICY["fallback"], "7.0.0-1027-nvidia")
        self.assertEqual(POLICY["memory_saver"]["version"], "0.4.2")
        self.assertEqual(POLICY["memory_saver"]["srcversion"], "4AD25EAE1E4F8884887585E")

    def test_version_tuple_comparisons(self):
        self.assertTrue(kernel.driver_below_minimum("580.178.04", "580.196.07"))
        self.assertTrue(kernel.driver_below_minimum("580.142", "580.196.07"))
        self.assertFalse(kernel.driver_below_minimum("580.196.07", "580.196.07"))
        self.assertFalse(kernel.driver_below_minimum("580.210.01", "580.196.07"))
        self.assertFalse(kernel.driver_below_minimum("wrong", "580.196.07"))

        self.assertTrue(kernel.kernel_below_minimum("7.0.0-1019-nvidia-64k", "7.0.0-1027"))
        self.assertTrue(kernel.kernel_below_minimum("7.0.0-1025-nvidia-64k", "7.0.0-1027"))
        self.assertTrue(kernel.kernel_below_minimum("6.17.0-1032-nvidia", "7.0.0-1027"))
        self.assertFalse(kernel.kernel_below_minimum("7.0.0-1027-nvidia-64k", "7.0.0-1027"))
        self.assertFalse(kernel.kernel_below_minimum("7.0.0-1027-nvidia", "7.0.0-1027"))
        self.assertFalse(kernel.kernel_below_minimum("7.0.0-1029-nvidia-64k", "7.0.0-1027"))

    def test_older_driver_and_kernel_report_below_minimum_in_findings_and_profile(self):
        data = ready()
        data.update(
            kernel="7.0.0-1019-nvidia-64k",
            page_size=65536,
            driver="580.178.04",
            installed_driver="580.178.04",
            thp="always madvise [never]",
            active_swap=["/swap-64k.img"],
            memory_service="active",
            memory_service_unit="spark-ds41f-kernel-memory.service",
            uvm_leaf_packing="Y",
        )
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        issues, fixes = kernel.findings("dgx1", data, POLICY, fan_control=True)
        self.assertTrue(any("running kernel '7.0.0-1019-nvidia-64k'" in x and "below minimum 7.0.0-1027" in x for x in issues))
        self.assertTrue(any("loaded driver '580.178.04' is below minimum NVIDIA 580.196.07" in x for x in issues))
        self.assertTrue(any("apt-get full-upgrade" in x for x in fixes))

        profile_64k = {"release": NEW, "page_size": 65536, "memory_saver_required": True}
        p_issues = kernel.profile_problems("dgx1", data, profile_64k, POLICY)
        self.assertTrue(any("below minimum 7.0.0-1027" in x for x in p_issues))
        self.assertTrue(any("requires NVIDIA 580.196.07 or newer" in x for x in p_issues))

        # 4 KiB profile enforces the minimum driver and kernel floor as well.
        profile_4k = {"release": OLD, "page_size": 4096, "memory_saver_required": False}
        data_4k = dict(data, kernel="7.0.0-1019-nvidia", page_size=4096)
        p4_issues = kernel.profile_problems("dgx1", data_4k, profile_4k, POLICY)
        self.assertTrue(any("below minimum 7.0.0-1027" in x for x in p4_issues))
        self.assertTrue(any("requires NVIDIA 580.196.07 or newer" in x for x in p4_issues))

    def test_newer_kernel_above_minimum_only_notes_unqualified(self):
        profile = {"release": NEW, "page_size": 65536, "memory_saver_required": True}
        data = ready()
        data.update(
            kernel="7.0.0-1029-nvidia-64k",
            page_size=65536,
            thp="always madvise [never]",
            active_swap=["/swap-64k.img"],
            memory_service="active",
            memory_service_unit="spark-ds41f-kernel-memory.service",
            uvm_leaf_packing="Y",
        )
        data["loaded_nvidia_sources"]["nvidia_uvm"] = POLICY["memory_saver"]["srcversion"]
        issue, = kernel.profile_problems("dgx1", data, profile, POLICY)
        self.assertIn("kernel 7.0.0-1029-nvidia-64k is not qualified here", issue)
        self.assertNotIn("below minimum", issue)

    def test_installers_stop_on_below_minimum_or_missing_driver(self):
        path = ROOT / "config/kernel-trial.json"
        with mock.patch.object(kernel, "installed_driver", return_value=POLICY["driver"]):
            self.assertEqual(kernel.this_host_policy(path)["candidate"], NEW)
        for driver in ("580.178.04", "580.142", ""):
            with mock.patch.object(kernel, "installed_driver", return_value=driver):
                with self.assertRaisesRegex(SystemExit, "Update the node first"):
                    kernel.this_host_policy(path)

    def test_installed_driver_ignores_removed_packages(self):
        answers = {
            "installed 580.178.04-0ubuntu0.24.04.1\nconfig-files 610.57.04-0ubuntu0.24.04.3": "580.178.04",
            "not-installed \ninstalled 580.196.07-0ubuntu0.24.04.1": "580.196.07",
            "config-files 610.57.04-0ubuntu0.24.04.3": "",
        }
        for text, expected in answers.items():
            with mock.patch.object(kernel, "command", return_value=text):
                self.assertEqual(kernel.installed_driver(), expected)
        with mock.patch.object(kernel, "command", side_effect=RuntimeError("no packages found")):
            self.assertEqual(kernel.installed_driver(), "")


class RmQualificationTest(unittest.TestCase):
    def test_loaded_binary_identity_required_even_when_release_matches(self):
        policy = dict(POLICY, rm_build_note="candidate-build")
        profile = {"release": NEW, "page_size": 65536}
        data = {"kernel": NEW, "page_size": 65536, "driver": policy["driver"]}
        self.assertTrue(kernel.profile_problems("node", data, profile, policy))
        data["rm_build_note"] = "stock-build"
        self.assertTrue(kernel.profile_problems("node", data, profile, policy))
        data["rm_build_note"] = "candidate-build"
        self.assertEqual(kernel.profile_problems("node", data, profile, policy), [])

    def test_system_pool_policy_required(self):
        policy = dict(POLICY, rm_system_memory_pools="0")
        profile = {"release": NEW, "page_size": 65536}
        data = {"kernel": NEW, "page_size": 65536, "rm_system_memory_pools": "529"}
        self.assertTrue(kernel.profile_problems("node", data, profile, policy))
        data["rm_system_memory_pools"] = "0"
        self.assertEqual(kernel.profile_problems("node", data, profile, policy), [])


if __name__ == "__main__":
    unittest.main()
