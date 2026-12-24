"""Host-independent tests for doctor's node checks."""

from __future__ import annotations

import base64
import contextlib
import io
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# A recipe frozen for these tests, so a release does not move them.
FIXTURE = "tests/fixtures/cluster.json"
import spark_ds41f as spark


class DesktopTest(unittest.TestCase):
    def test_headless_node_passes(self) -> None:
        self.assertEqual(spark.desktop_problems("dgx1", "multi-user.target\ninactive\n"), [])

    def test_graphical_target_and_running_display_manager_are_reported(self) -> None:
        problems = spark.desktop_problems("dgx2", "graphical.target\nactive\n")
        self.assertEqual(len(problems), 2)
        self.assertIn("boots to graphical.target", problems[0])
        self.assertIn("display manager is active", problems[1])

    def test_display_manager_started_by_hand_is_reported(self) -> None:
        problems = spark.desktop_problems("dgx3", "multi-user.target\nactive\n")
        self.assertEqual(
            problems,
            ["dgx3: display manager is active; run sudo systemctl disable --now display-manager.service"],
        )

    def test_missing_output_is_reported(self) -> None:
        problems = spark.desktop_problems("dgx1", "")
        self.assertEqual(len(problems), 1)
        self.assertIn("unknown target", problems[0])


DGX1_BOOT = """BootCurrent: 0001
Timeout: 1 seconds
BootOrder: 0001,0003,0004,0005,0006
Boot0001* ubuntu\tHD(1,GPT,f9e7b4d5-76a3-46f4-8fbb-cea82cd05534,0x800,0x95000)/File(\\EFI\\ubuntu\\shimaa64.efi) File(.)
Boot0003* UEFI: PXE IPv4 Realtek PCIe 10 GBE Family Controller\tPcieRoot(0x7)/Pci(0x0,0x0)/Pci(0x0,0x0)/MAC(4cbb47e97f2a,0)
Boot0004* UEFI:CD/DVD Drive\tBBS(129,,0x0)
"""

# dgx3 after its 2026-06-12 firmware update, before the boot order was fixed.
DGX3_PXE_FIRST_BOOT = """BootCurrent: 0004
Timeout: 1 seconds
BootOrder: 0002,0004
Boot0002* UEFI: PXE IPv4 Realtek PCIe 10 GBE Family Controller\tPcieRoot(0x7)/Pci(0x0,0x0)/Pci(0x0,0x0)/MAC(4cbb47e97f2a,0)
Boot0004* ubuntu\tHD(1,GPT,88df73c8-497a-4b1d-be95-4e318905d1fb,0x800,0x95000)/File(\\EFI\\ubuntu\\shimaa64.efi) File(.)
"""


class BootOrderTest(unittest.TestCase):
    def test_installed_os_first_passes(self) -> None:
        self.assertEqual(spark.boot_order_problems("dgx1", DGX1_BOOT), [])

    def test_network_boot_first_is_reported(self) -> None:
        problems = spark.boot_order_problems("dgx3", DGX3_PXE_FIRST_BOOT)
        self.assertEqual(len(problems), 1)
        self.assertIn("UEFI: PXE IPv4 Realtek PCIe 10 GBE Family Controller", problems[0])
        self.assertIn("BootOrder 0002,0004", problems[0])
        self.assertIn("run sudo efibootmgr --bootorder 0004,0002", problems[0])

    def test_fixed_order_passes(self) -> None:
        fixed = DGX3_PXE_FIRST_BOOT.replace("BootOrder: 0002,0004", "BootOrder: 0004,0002")
        self.assertEqual(spark.boot_order_problems("dgx3", fixed), [])

    def test_unreadable_boot_order_is_reported(self) -> None:
        self.assertEqual(
            spark.boot_order_problems("dgx2", ""),
            ["dgx2: cannot read the UEFI boot order"],
        )


FAN_WORKING = (
    "modeset=Y\n"
    "fbdev=Y\n"
    "drm_card=0\n"
    "drm_masters=\n"
    "console=tty1:0\n"
    "cmdline_splash=0\n"
    "grub_splash=0\n"
    "idle_services=\n"
    "kernel=7.0.0-1019-nvidia\n"
    "fan_dkms=dgx-spark-fan-control/0.1.5, 7.0.0-1019-nvidia, aarch64: installed\n"
    "fan_module=1\n"
    "fan_cooling_device=1\n"
    "fan_service=installed\n"
)


def facts(**changes: str) -> dict[str, str]:
    values = spark.host_facts(FAN_WORKING)
    values.update(changes)
    return values


class ModesetTest(unittest.TestCase):
    def test_kernel_mode_setting_passes(self) -> None:
        self.assertEqual(spark.modeset_problems("dgx1", facts()), [])

    def test_disabled_mode_setting_is_reported(self) -> None:
        problems = spark.modeset_problems("dgx1", facts(modeset="N"))
        self.assertEqual(len(problems), 1)
        self.assertNotIsInstance(problems[0], spark.Warn)
        self.assertIn("modeset is N, expected Y", problems[0])

    def test_disabled_mode_setting_warns_when_carveout_weights_are_off(self) -> None:
        problems = spark.modeset_problems("dgx1", facts(modeset="N"), carveout_weights=False)
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("modeset is N, expected Y", problems[0])

    def test_unreadable_mode_setting_is_reported(self) -> None:
        problems = spark.modeset_problems("dgx1", facts(modeset=""))
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("modeset is unreadable", problems[0])


class ConsoleTest(unittest.TestCase):
    def test_working_console_passes(self) -> None:
        self.assertEqual(spark.fbdev_problems("dgx3", facts()), [])
        self.assertEqual(spark.drm_master_problems("dgx3", facts()), [])
        self.assertEqual(spark.console_mode_problems("dgx3", facts()), [])

    def test_fbdev_off_is_reported(self) -> None:
        problems = spark.fbdev_problems("dgx3", facts(fbdev="N"))
        self.assertEqual(len(problems), 1)
        self.assertIn("fbdev is N, expected Y", problems[0])

    def test_unreadable_fbdev_is_reported(self) -> None:
        problems = spark.fbdev_problems("dgx3", facts(fbdev=""))
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("fbdev is unreadable", problems[0])

    def test_drm_master_holder_is_reported(self) -> None:
        problems = spark.drm_master_problems(
            "dgx3", facts(drm_masters="VLLM::Worker_TP/2855221")
        )
        self.assertEqual(
            problems,
            [
                "dgx3: VLLM::Worker_TP/2855221 holds DRM master, so the text console cannot "
                "draw; stop or restart that process (the serving worker releases the device "
                "right after startup)"
            ],
        )

    def test_unreadable_drm_clients_are_reported(self) -> None:
        problems = spark.drm_master_problems("dgx3", facts(drm_masters="unreadable"))
        self.assertIn("cannot read the DRM clients", problems[0])
        missing = spark.host_facts("modeset=Y\n")
        self.assertIn("cannot read the DRM clients", spark.drm_master_problems("dgx3", missing)[0])

    def test_graphics_mode_console_is_reported(self) -> None:
        problems = spark.console_mode_problems("dgx3", facts(console="tty1:1"))
        self.assertEqual(len(problems), 1)
        self.assertIn("the active console (tty1) is in graphics mode", problems[0])

    def test_unreadable_console_mode_is_reported(self) -> None:
        problems = spark.console_mode_problems("dgx3", facts(console="tty1:"))
        self.assertEqual(problems, ["dgx3: cannot read the active console mode"])

    def test_splash_boot_is_reported_with_its_fix(self) -> None:
        problems = spark.splash_problems("dgx1", facts(cmdline_splash="1", grub_splash="1"))
        self.assertEqual(len(problems), 1)
        self.assertIn("scripts/host-recovery apply", problems[0])
        self.assertIn("zz-spark-console.cfg", problems[0])

    def test_configured_splash_removal_waits_for_a_reboot(self) -> None:
        problems = spark.splash_problems("dgx1", facts(cmdline_splash="1", grub_splash="0"))
        self.assertEqual(len(problems), 1)
        self.assertIn("reboot with the service stopped to apply", problems[0])

    def test_no_splash_passes(self) -> None:
        self.assertEqual(spark.splash_problems("dgx1", facts()), [])

    def test_every_console_problem_names_a_fix(self) -> None:
        for problems in (
            spark.fbdev_problems("dgx3", facts(fbdev="N")),
            spark.console_mode_problems("dgx3", facts(console="tty1:1")),
            spark.modeset_problems("dgx3", facts(modeset="N")),
        ):
            self.assertRegex(problems[0], r"; (run|remove) ")

    def test_modeset_message_names_the_carveout(self) -> None:
        problems = spark.modeset_problems("dgx1", facts(modeset="N"))
        self.assertIn("display carve-out cannot be allocated", problems[0])


class NvmeCoalescingTest(unittest.TestCase):
    def test_coalescing_off_and_service_masked_passes(self) -> None:
        self.assertEqual(spark.nvme_coalescing_warnings(
            "dgx1", facts(nvme_coalescing="nvme0:00000000", nvme_coalescing_service="masked")), [])

    def test_missing_facts_pass(self) -> None:
        self.assertEqual(spark.nvme_coalescing_warnings("dgx1", facts()), [])

    def test_coalescing_on_is_reported_with_its_fix(self) -> None:
        warnings = spark.nvme_coalescing_warnings(
            "dgx2", facts(nvme_coalescing="nvme0:0x00000107", nvme_coalescing_service="enabled"))
        self.assertEqual(len(warnings), 2)
        self.assertIn("nvme0=0x00000107", warnings[0])
        self.assertIn("systemctl mask --now nvidia-nvme-interrupt-coalescing.service", warnings[0])
        self.assertIn("next boot", warnings[1])
        self.assertTrue(all(isinstance(w, spark.Warn) for w in warnings))

    def test_enabled_service_alone_is_reported(self) -> None:
        warnings = spark.nvme_coalescing_warnings(
            "dgx3", facts(nvme_coalescing="nvme0:00000000", nvme_coalescing_service="enabled"))
        self.assertEqual(len(warnings), 1)
        self.assertIn("next boot", warnings[0])

    def test_unreadable_controller_is_reported(self) -> None:
        warnings = spark.nvme_coalescing_warnings(
            "dgx4", facts(nvme_coalescing="nvme0:", nvme_coalescing_service="masked"))
        self.assertEqual(len(warnings), 1)
        self.assertIn("cannot read", warnings[0])


class HardwareClockWriteTest(unittest.TestCase):
    def test_unsynchronised_kernel_passes(self) -> None:
        # chrony without rtcsync: time is kept, STA_UNSYNC stays set, no write.
        self.assertEqual(spark.hardware_clock_write_warnings(
            "dgx1", facts(kernel_clock="1|rtc-efi")), [])

    def test_missing_fact_passes(self) -> None:
        self.assertEqual(spark.hardware_clock_write_warnings("dgx1", facts()), [])

    def test_synchronised_kernel_is_reported_with_its_fix(self) -> None:
        warnings = spark.hardware_clock_write_warnings(
            "sp4", facts(kernel_clock="0|rtc-efi,acpi-tad"))
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("rtc-efi,acpi-tad", warnings[0])
        self.assertIn("docs/recovery.md", warnings[0])
        self.assertIn("sudo scripts/configure-time-sync", warnings[0])

    def test_no_hardware_clock_device_passes(self) -> None:
        # efi_rtc_driver_init and acpi_tad blacklisted: nothing to write to.
        self.assertEqual(spark.hardware_clock_write_warnings(
            "dgx1", facts(kernel_clock="0|")), [])

    def test_unreadable_status_is_reported(self) -> None:
        warnings = spark.hardware_clock_write_warnings("dgx2", facts(kernel_clock="|rtc-efi"))
        self.assertEqual(len(warnings), 1)
        self.assertIn("cannot read", warnings[0])

    def test_warning_becomes_a_recommendation(self) -> None:
        summary = spark.summarize_live_warnings(
            spark.hardware_clock_write_warnings("sp4", facts(kernel_clock="0|rtc-efi"))
            + spark.hardware_clock_write_warnings("dgx4", facts(kernel_clock="0|rtc-efi")))
        self.assertEqual(summary, [
            "recommend: stop hardware clock writes (sp4, dgx4) -> run: sudo scripts/configure-time-sync"])

    def test_script_is_executable(self) -> None:
        script = spark.ROOT / "scripts/configure-time-sync"
        self.assertTrue(os.access(script, os.X_OK))
        self.assertIn(script.name, spark.HARDWARE_CLOCK_FIX)

    def test_query_reads_no_hardware_clock(self) -> None:
        # A hardware clock read is an embedded-controller transaction; the query stays off it.
        query = spark.HOST_FACTS_QUERY
        self.assertIn("kernel_clock=", query)
        for word in ("hwclock", "timedatectl", "since_epoch", "/dev/rtc"):
            self.assertNotIn(word, query)


class NvmeApstTest(unittest.TestCase):
    EXITS = "0:1000 1:1000 2:1000 3:11000 4:46000"

    def apst(self, enabled: str, chain: str) -> dict[str, str]:
        return facts(nvme_apst=f"nvme0|en={enabled}|{chain}|{self.EXITS}")

    def test_kernel_defaults_are_reported_with_the_fix(self) -> None:
        # The fleet's drives under the kernel's apst_primary_timeout_ms=100.
        warnings = spark.nvme_apst_warnings(
            "dgx1", self.apst("1", "0>3@100 1>3@100 2>3@100 3>4@2000 "))
        self.assertEqual(len(warnings), 2)
        self.assertIn("PS3 (11 ms to wake) after 100 ms idle", warnings[0])
        self.assertIn("PS4 (46 ms to wake) after 2100 ms idle", warnings[1])
        self.assertIn("apst_primary_timeout_ms=2000", warnings[0])
        self.assertTrue(all(isinstance(w, spark.Warn) for w in warnings))

    def test_tuned_timeouts_pass(self) -> None:
        self.assertEqual(spark.nvme_apst_warnings(
            "dgx1", self.apst("1", "0>3@2000 1>3@2000 2>3@2000 3>4@60000 ")), [])

    def test_disabled_apst_and_missing_facts_pass(self) -> None:
        self.assertEqual(spark.nvme_apst_warnings("dgx1", self.apst("0", "")), [])
        self.assertEqual(spark.nvme_apst_warnings("dgx1", facts()), [])

    def test_unreadable_controller_is_reported(self) -> None:
        warnings = spark.nvme_apst_warnings("dgx4", facts(nvme_apst="nvme0|en=||"))
        self.assertEqual(len(warnings), 1)
        self.assertIn("cannot read NVMe APST", warnings[0])


class NvmePcieLinkTest(unittest.TestCase):
    def test_gen5_x4_passes(self) -> None:
        self.assertEqual(
            spark.nvme_pcie_link_warnings(
                "dgx1",
                facts(nvme_pcie_link="nvme0|32.0 GT/s PCIe|4|32.0 GT/s PCIe|SAMSUNG MZALC4T0HBL1-00B07"),
            ),
            [],
        )
        self.assertEqual(
            spark.nvme_pcie_link_warnings(
                "dgx1",
                facts(nvme_pcie_link="nvme0|32.0 GT/s|4|32.0 GT/s|"),
            ),
            [],
        )
        self.assertEqual(
            spark.nvme_pcie_link_warnings(
                "dgx1",
                facts(nvme_pcie_link="nvme0|64.0 GT/s PCIe|4|64.0 GT/s PCIe|GEN6-SSD"),
            ),
            [],
        )

    def test_gen4_drive_warns_non_fatally(self) -> None:
        warnings = spark.nvme_pcie_link_warnings(
            "dgx1",
            facts(nvme_pcie_link="nvme0|16.0 GT/s PCIe|4|16.0 GT/s PCIe|GEN4-1TB"),
        )
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        errors, split_warnings = spark.split_findings(warnings)
        self.assertEqual(errors, [])
        self.assertEqual(len(split_warnings), 1)
        msg = warnings[0]
        self.assertIn("nvme0 (GEN4-1TB)", msg)
        self.assertIn("PCIe Gen4 (16.0 GT/s x4)", msg)
        self.assertIn("below PCIe Gen5 (32.0 GT/s x4)", msg)
        self.assertIn("model loading", msg)
        self.assertIn("disk-resident Engram", msg)
        self.assertIn("TP1/TP2 expert/vision offloading", msg)
        self.assertIn("drive max is PCIe Gen4 (16.0 GT/s)", msg)
        self.assertIn("upgrading to a PCIe Gen5 x4 NVMe drive", msg)
        # Survives live warning summarization without being misclassified.
        summarized = spark.summarize_live_warnings(warnings)
        self.assertEqual(summarized, warnings)

    def test_gen5_drive_trained_down_to_gen4_warns(self) -> None:
        warnings = spark.nvme_pcie_link_warnings(
            "dgx2",
            facts(nvme_pcie_link="nvme0|16.0 GT/s PCIe|4|32.0 GT/s PCIe|SAMSUNG MZALC4T0HBL1-00B07"),
        )
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("PCIe Gen4 (16.0 GT/s x4)", warnings[0])
        self.assertIn("drive supports PCIe Gen5 (32.0 GT/s) but trained down", warnings[0])

    def test_gen3_link_warns(self) -> None:
        warnings = spark.nvme_pcie_link_warnings(
            "dgx3",
            facts(nvme_pcie_link="nvme0|8.0 GT/s PCIe|4|8.0 GT/s PCIe|OLD-NVME"),
        )
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("PCIe Gen3 (8.0 GT/s x4)", warnings[0])
        self.assertIn("below PCIe Gen5 (32.0 GT/s x4)", warnings[0])
        self.assertIn("drive max is PCIe Gen3 (8.0 GT/s)", warnings[0])

    def test_narrow_gen5_link_width_warns(self) -> None:
        warnings = spark.nvme_pcie_link_warnings(
            "dgx4",
            facts(nvme_pcie_link="nvme0|32.0 GT/s PCIe|2|32.0 GT/s PCIe|SAMSUNG MZALC4T0HBL1-00B07"),
        )
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("PCIe Gen5 (32.0 GT/s x2)", warnings[0])
        self.assertIn("narrower than PCIe Gen5 (32.0 GT/s x4)", warnings[0])

    def test_missing_and_non_nvme_sysfs_handled_gracefully(self) -> None:
        self.assertEqual(spark.nvme_pcie_link_warnings("dgx1", facts()), [])
        self.assertEqual(spark.nvme_pcie_link_warnings("dgx1", facts(nvme_pcie_link="")), [])
        self.assertEqual(
            spark.nvme_pcie_link_warnings("dgx1", facts(nvme_pcie_link="nvme0|Unknown speed|||")),
            [],
        )
        self.assertEqual(
            spark.nvme_pcie_link_warnings("dgx1", facts(nvme_pcie_link="nvme0||||")),
            [],
        )
        # Multiple controllers: only the slower controller warns.
        warnings = spark.nvme_pcie_link_warnings(
            "dgx1",
            facts(
                nvme_pcie_link=(
                    "nvme0|32.0 GT/s PCIe|4|32.0 GT/s PCIe|FAST-GEN5,"
                    "nvme1|16.0 GT/s PCIe|4|16.0 GT/s PCIe|SLOW-GEN4"
                )
            ),
        )
        self.assertEqual(len(warnings), 1)
        self.assertIn("nvme1 (SLOW-GEN4)", warnings[0])
        self.assertNotIn("nvme0", warnings[0])

    def test_query_reads_nvme_pcie_sysfs(self) -> None:
        query = spark.HOST_FACTS_QUERY
        for needle in (
            "nvme_pcie_link=",
            "/sys/class/nvme/nvme[0-9]*",
            "current_link_speed",
            "current_link_width",
            "max_link_speed",
            "transport",
        ):
            self.assertIn(needle, query)


class IdleServicesTest(unittest.TestCase):
    def test_idle_services_are_reported_with_their_fix(self) -> None:
        problems = spark.idle_service_warnings(
            "dgx2", facts(idle_services="bluetooth.service,snapd.socket")
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("bluetooth.service, snapd.socket enabled or running", problems[0])
        self.assertIn(
            "sudo systemctl disable --now bluetooth.service snapd.socket", problems[0]
        )
        self.assertIn("scripts/host-recovery apply", problems[0])

    def test_no_idle_services_pass(self) -> None:
        self.assertEqual(spark.idle_service_warnings("dgx2", facts()), [])
        self.assertEqual(
            spark.idle_service_warnings("dgx2", spark.host_facts("modeset=Y\n")), []
        )

    def test_warnings_do_not_fail_doctor(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = spark.report_doctor([], ["dgx2: snapd.service running"], live=True)
        self.assertEqual(status, 0)
        self.assertIn("WARN: dgx2: snapd.service running", output.getvalue())
        self.assertIn("configuration OK; live cluster matches with 1 warning", output.getvalue())

    def test_problems_fail_doctor_as_errors(self) -> None:
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = spark.report_doctor(["dgx1: container is not running"], [], live=True)
        self.assertEqual(status, 1)
        self.assertIn("ERROR: dgx1: container is not running", output.getvalue())

    def test_query_lists_every_idle_unit(self) -> None:
        for unit in spark.IDLE_SERVICES:
            self.assertIn(unit, spark.HOST_FACTS_QUERY)
        # fwupd.service itself runs legitimately after a manual fwupdmgr call.
        self.assertIn("fwupd-refresh.timer", spark.IDLE_SERVICES)
        self.assertNotIn("fwupd.service", spark.IDLE_SERVICES)


class SeverityTest(unittest.TestCase):
    """Required capabilities are errors; latent or minor findings are warnings."""

    def test_missing_nvidia_card_is_an_error_for_legacy_drm_and_warn_for_rm(self) -> None:
        self.assertEqual(spark.drm_card_problems("dgx3", facts()), [])
        self.assertEqual(spark.drm_card_problems("dgx3", facts(drm_card="1")), [])
        problems = spark.drm_card_problems("dgx3", facts(drm_card=""))
        self.assertEqual(len(problems), 1)
        self.assertNotIsInstance(problems[0], spark.Warn)
        self.assertIn("display carve-out cannot be allocated", problems[0])
        warn = spark.drm_card_problems("dgx3", facts(drm_card=""), carveout_weights=False)
        self.assertEqual(len(warn), 1)
        self.assertIsInstance(warn[0], spark.Warn)
        self.assertIn("/dev/dri/card0", warn[0])
        self.assertFalse(spark.drm_carveout_enabled(spark.read_cluster("config/cluster.json", "tp3-triangle")))
        self.assertTrue(spark.drm_carveout_enabled(
            spark.read_cluster("releases/spark-ds41f-1107/cluster.json", "tp3-triangle")))

    def test_required_display_pieces_are_errors(self) -> None:
        for problems in (
            spark.modeset_problems("dgx1", facts(modeset="N")),
            spark.fbdev_problems("dgx1", facts(fbdev="N")),
            spark.drm_master_problems("dgx1", facts(drm_masters="Xorg/123")),
        ):
            self.assertEqual(len(problems), 1)
            self.assertNotIsInstance(problems[0], spark.Warn)

    def test_latent_and_unreadable_findings_warn(self) -> None:
        for problems in (
            spark.splash_problems("dgx1", facts(cmdline_splash="1", grub_splash="1")),
            spark.splash_problems("dgx1", facts(cmdline_splash="1", grub_splash="0")),
            spark.drm_master_problems("dgx1", facts(drm_masters="unreadable")),
            spark.console_mode_problems("dgx1", facts(console="tty1:1")),
            spark.console_mode_problems("dgx1", facts(console="tty1:")),
            spark.idle_service_warnings("dgx1", facts(idle_services="cups.service")),
            spark.desktop_problems("dgx1", "graphical.target\ninactive\n"),
            spark.boot_order_problems("dgx1", ""),
            spark.modeset_problems("dgx1", facts(modeset="")),
            spark.modeset_problems("dgx1", facts(modeset="N"), carveout_weights=False),
            spark.fbdev_problems("dgx1", facts(fbdev="")),
            spark.fan_control_problems("dgx1", facts(fan_dkms="")),
        ):
            self.assertEqual(len(problems), 1)
            self.assertIsInstance(problems[0], spark.Warn)

    def test_running_display_manager_is_an_error(self) -> None:
        problems = spark.desktop_problems("dgx1", "multi-user.target\nactive\n")
        self.assertEqual(len(problems), 1)
        self.assertNotIsInstance(problems[0], spark.Warn)

    def test_split_findings_keeps_order(self) -> None:
        errors, warnings = spark.split_findings(
            ["a", spark.Warn("b"), "c", spark.Warn("d")]
        )
        self.assertEqual(errors, ["a", "c"])
        self.assertEqual(warnings, ["b", "d"])


class FanControlTest(unittest.TestCase):
    def test_working_fan_floor_passes(self) -> None:
        self.assertEqual(spark.fan_control_problems("dgx1", facts()), [])

    def test_missing_dkms_module_is_the_only_report(self) -> None:
        problems = spark.fan_control_problems(
            "dgx3", facts(fan_dkms="", fan_module="0", fan_cooling_device="0")
        )
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("DKMS dgx-spark-fan-control is not installed for 7.0.0-1019-nvidia", problems[0])
        self.assertIn("sudo dkms autoinstall -k 7.0.0-1019-nvidia", problems[0])

    def test_other_dkms_version_is_reported(self) -> None:
        problems = spark.fan_control_problems(
            "dgx3", facts(fan_dkms="dgx-spark-fan-control/0.1.3, 7.0.0-1019-nvidia, aarch64: installed")
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("is 0.1.3 for 7.0.0-1019-nvidia, and this recipe uses 0.1.5", problems[0])
        self.assertIn("upgrade with scripts/install-fan-control between jobs", problems[0])
        self.assertIn("blob/v0.1.5/docs/maintenance.md", problems[0])

    def test_unloaded_module_is_reported(self) -> None:
        problems = spark.fan_control_problems("dgx3", facts(fan_module="0"))
        self.assertIn("dgx_ec_fan_control is not loaded", problems[0])

    def test_refused_cooling_device_is_reported(self) -> None:
        # dgx3 on firmware 5.36_0ACUM027: the driver loads, then the EC rejects
        # its capability read and it refuses to register the cooling device.
        problems = spark.fan_control_problems("dgx3", facts(fan_cooling_device="0"))
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("the driver refused this unit at probe", problems[0])
        # The driver logs with hyphens: the module's name finds only the boot taint line.
        self.assertIn("sudo dmesg | grep -i dgx-ec", problems[0])
        self.assertIn("set host.fan_control to false under set in config/site.json", problems[0])

    def test_refused_unit_is_not_sent_back_to_the_installer(self) -> None:
        # Four units of another vendor's P4242: one line, and not the install recommendation.
        raw = [problem for node in ("dgx1", "dgx2", "dgx3", "dgx4")
               for problem in spark.fan_control_problems(node, facts(fan_cooling_device="0"))]
        summary = spark.summarize_live_warnings(raw)
        self.assertEqual(len(summary), 1)
        self.assertIn("read why the fan driver refused the unit, or set host.fan_control false in "
                      "config/site.json (dgx1, dgx2, dgx3, dgx4) -> run: sudo dmesg | grep -i dgx-ec",
                      summary[0])
        self.assertNotIn("scripts/install-fan-control", summary[0])

    def test_site_without_fan_control_reports_nothing(self) -> None:
        self.assertEqual(
            spark.fan_control_problems("dgx3", facts(fan_cooling_device="0"), fan_control=False), [])

    def test_missing_service_warns(self) -> None:
        # bench needs it; serving does not, so doctor must not fail a live cluster.
        problems = spark.fan_control_problems("dgx2", facts(fan_service="absent"))
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("dgx-fan-control.service is not installed", problems[0])
        self.assertIn("sudo systemctl daemon-reload", problems[0])

    def test_missing_driver_layer_is_reported_before_the_service(self) -> None:
        problems = spark.fan_control_problems("dgx2", facts(fan_module="0", fan_service="absent"))
        self.assertEqual(len(problems), 1)
        self.assertIsInstance(problems[0], spark.Warn)
        self.assertIn("dgx_ec_fan_control is not loaded", problems[0])


class FanCurveTest(unittest.TestCase):
    """bench runs the performance curve while it measures, then restores each node."""

    def run_curve(self, services: dict[str, str], start_fails: tuple[str, ...] = (),
                  stop_fails: tuple[str, ...] = ()):
        calls: list[tuple[str, ...]] = []

        def fake_ssh(nodes, node, *command):
            name = node["name"]
            calls.append((name, *command))
            state = services[name]
            if command[:3] == ("systemctl", "is-active", "--quiet"):
                return spark.subprocess.CompletedProcess(command, 0 if state == "active" else 3, "", "")
            if command[:2] == ("systemctl", "cat"):
                return spark.subprocess.CompletedProcess(command, 1 if state == "absent" else 0, "", "")
            if command[3:5] == ("start", spark.FAN_SERVICE) and name in start_fails:
                return spark.subprocess.CompletedProcess(command, 1, "", "start-limit-hit\n")
            if command[3:5] == ("stop", spark.FAN_SERVICE) and name in stop_fails:
                return spark.subprocess.CompletedProcess(command, 1, "", "")
            return spark.subprocess.CompletedProcess(command, 0, "", "")

        original = spark.run_ssh
        spark.run_ssh = fake_ssh
        try:
            nodes = {"ssh_user": "u", "nodes": [{"name": n} for n in services]}
            with contextlib.redirect_stdout(io.StringIO()):
                records = spark.start_fan_curve(nodes, nodes["nodes"])
                started_calls = list(calls)
                failures = spark.stop_fan_curve(nodes, nodes["nodes"], records)
        finally:
            spark.run_ssh = original
        return records, failures, started_calls, calls[len(started_calls):]

    def test_installed_service_runs_for_the_bench_and_stops_after(self) -> None:
        records, failures, started, stopped = self.run_curve({"dgx1": "inactive"})
        self.assertEqual(records, [{"node": "dgx1", "service": "inactive", "started": True, "stopped": True}])
        self.assertEqual(spark.fan_curve_problems(records), [])
        self.assertEqual(failures, [])
        self.assertIn(("dgx1", "sudo", "-n", "systemctl", "start", spark.FAN_SERVICE), started)
        self.assertEqual(stopped, [("dgx1", "sudo", "-n", "systemctl", "stop", spark.FAN_SERVICE)])

    def test_running_service_is_left_running(self) -> None:
        records, failures, started, stopped = self.run_curve({"dgx1": "active"})
        self.assertEqual(records, [{"node": "dgx1", "service": "active", "started": False}])
        self.assertEqual(spark.fan_curve_problems(records), [])
        self.assertFalse(any(call[1] == "sudo" for call in started))
        self.assertEqual((failures, stopped), ([], []))

    def test_node_without_the_service_stops_the_bench(self) -> None:
        records, failures, started, stopped = self.run_curve({"dgx1": "absent", "dgx2": "inactive"})
        self.assertEqual(records[0], {"node": "dgx1", "service": "absent", "started": False})
        self.assertEqual(
            spark.fan_curve_problems(records),
            ["dgx1: dgx-fan-control.service is not installed (see doctor --live)"],
        )
        # The node it did start is still returned to its own control.
        self.assertTrue(records[1]["started"])
        self.assertEqual(stopped, [("dgx2", "sudo", "-n", "systemctl", "stop", spark.FAN_SERVICE)])
        self.assertFalse(any(call[0] == "dgx1" and call[1] == "sudo" for call in started))
        self.assertEqual(failures, [])

    def test_failed_start_is_recorded_and_not_stopped(self) -> None:
        records, failures, _, stopped = self.run_curve({"dgx3": "inactive"}, start_fails=("dgx3",))
        self.assertFalse(records[0]["started"])
        self.assertEqual(records[0]["error"], "start-limit-hit")
        self.assertEqual(
            spark.fan_curve_problems(records),
            ["dgx3: dgx-fan-control.service did not start: start-limit-hit"],
        )
        self.assertEqual((failures, stopped), ([], []))

    def test_failed_stop_is_reported(self) -> None:
        _, failures, _, _ = self.run_curve({"dgx4": "inactive"}, stop_fails=("dgx4",))
        self.assertEqual(failures, [f"dgx4: cannot stop {spark.FAN_SERVICE}"])


HEALTHY_GIDS = """rocep1s0f0 0 IB/RoCEv1 fe80:0000:0000:0000:4ebb:47ff:fee9:7f2b enp1s0f0np0
rocep1s0f0 1 RoCEv2 fe80:0000:0000:0000:4ebb:47ff:fee9:7f2b enp1s0f0np0
rocep1s0f0 2 IB/RoCEv1 0000:0000:0000:0000:0000:ffff:c0a8:0202 enp1s0f0np0
rocep1s0f0 3 RoCEv2 0000:0000:0000:0000:0000:ffff:c0a8:0202 enp1s0f0np0
"""

# dgx3 after its peers rebooted while a starting service held RDMA resources.
SHIFTED_GIDS = """rocep1s0f0 0 IB/RoCEv1 fe80:0000:0000:0000:4ebb:47ff:fee9:7f2b enp1s0f0np0
rocep1s0f0 1 RoCEv2 fe80:0000:0000:0000:4ebb:47ff:fee9:7f2b enp1s0f0np0
rocep1s0f0 2 IB/RoCEv1 0000:0000:0000:0000:0000:ffff:c0a8:0202 enp1s0f0np0
rocep1s0f0 4 RoCEv2 0000:0000:0000:0000:0000:ffff:c0a8:0202 enp1s0f0np0
"""


class RoceGidTest(unittest.TestCase):
    def test_ipv4_roce_v2_at_the_configured_index_passes(self) -> None:
        self.assertEqual(spark.roce_gid_problems("dgx1", 3, ["rocep1s0f0"], HEALTHY_GIDS), [])

    def test_shifted_gid_names_the_slot_and_interface(self) -> None:
        problems = spark.roce_gid_problems("dgx3", 3, ["rocep1s0f0"], SHIFTED_GIDS)
        self.assertEqual(len(problems), 1)
        self.assertIn("rocep1s0f0 GID index 3 is empty", problems[0])
        self.assertIn("index 4; re-activate enp1s0f0np0", problems[0])

    def test_ipv6_roce_v2_at_the_index_is_reported(self) -> None:
        problems = spark.roce_gid_problems("dgx1", 1, ["rocep1s0f0"], HEALTHY_GIDS)
        self.assertIn("GID index 1 is RoCEv2 fe80", problems[0])
        self.assertIn("at index 3", problems[0])

    def test_the_fixing_settings_are_named(self) -> None:
        problems = spark.roce_gid_problems("dgx3", 3, ["rocep1s0f0"], SHIFTED_GIDS, ["SPARKNET_ROCE_GID_INDEX", "NCCL_IB_GID_INDEX"])
        self.assertIn("rocep1s0f0 GID index 3 (fixed by SPARKNET_ROCE_GID_INDEX, NCCL_IB_GID_INDEX) is empty", problems[0])

    def test_missing_device_and_missing_ipv4_are_reported(self) -> None:
        output = "rocep1s0f1 missing\nrocep1s0f0 1 RoCEv2 fe80:0000:0000:0000:4ebb:47ff:fee9:7f2b enp1s0f0np0\n"
        problems = spark.roce_gid_problems("dgx2", 3, ["rocep1s0f0", "rocep1s0f1"], output)
        self.assertEqual(
            problems,
            [
                "dgx2: rocep1s0f0 GID index 3 is empty; it has no IPv4 RoCE v2 GID",
                "dgx2: RDMA device rocep1s0f1 is missing",
            ],
        )


# /proc/buddyinfo summed over zones, 64 KiB pages, as dgx4 reported it on 2026-11-18:
# up ten days, and a minute after its reboot.
BUDDY_TEN_DAYS = "3354,5561,5949,5688,4717,3686,2913,2212,1649,829,104,15,0,0"
BUDDY_FRESH = "143,63,43,39,36,30,17,10,4,5,4,4,2,233"


class MemoryBlocksTest(unittest.TestCase):
    def test_free_memory_by_block_size(self) -> None:
        free_gib, share, block_mib = spark.free_memory_blocks(facts(buddy=BUDDY_FRESH, page_kb="64"))
        self.assertEqual(block_mib, 512)
        self.assertAlmostEqual(free_gib, 118.3, places=1)
        self.assertGreater(share, 0.94)
        self.assertEqual(spark.free_memory_blocks(facts(buddy=BUDDY_TEN_DAYS, page_kb="64"))[1], 0.0)

    def test_fresh_node_passes(self) -> None:
        self.assertEqual(
            spark.memory_block_warnings("dgx4", facts(buddy=BUDDY_FRESH, page_kb="64", gpu_apps="0")), []
        )

    def test_idle_node_without_large_blocks_warns(self) -> None:
        warnings = spark.memory_block_warnings("dgx1", facts(buddy=BUDDY_TEN_DAYS, page_kb="64", gpu_apps="0"))
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("dgx1: 0% of the 106 GiB free is in 512 MiB blocks", warnings[0])
        self.assertIn("--stream-rate", warnings[0])

    def test_node_whose_gpu_is_held_is_not_judged(self) -> None:
        # A serving engine holds most of the memory: what is left says nothing.
        self.assertEqual(
            spark.memory_block_warnings("dgx1", facts(buddy="900,400,90,20,4,0,0,0,0,0,0,0,0,0", page_kb="64", gpu_apps="1")),
            [],
        )

    def test_little_free_memory_is_not_judged(self) -> None:
        self.assertEqual(
            spark.memory_block_warnings("dgx1", facts(buddy="900,400,90,20,4,0,0,0,0,0,0,0,0,0", page_kb="64", gpu_apps="0")),
            [],
        )

    def test_unreadable_blocks_warn(self) -> None:
        for changes in ({"buddy": "", "page_kb": "64"}, {"buddy": "1,2,3", "page_kb": ""}, {"buddy": "0,0,0", "page_kb": "4"}):
            warnings = spark.memory_block_warnings("dgx2", facts(gpu_apps="0", **changes))
            self.assertEqual(warnings, ["dgx2: cannot read free memory by block size (/proc/buddyinfo)"])

    def test_query_reads_the_blocks_and_the_gpus_processes(self) -> None:
        for needle in ("/proc/buddyinfo", "getconf PAGESIZE", "--query-compute-apps=pid"):
            self.assertIn(needle, spark.HOST_FACTS_QUERY)


class StreamRateTest(unittest.TestCase):
    def test_fast_node_is_printed_without_a_warning(self) -> None:
        line, warnings = spark.stream_rate_findings("dgx4", 'noise\n{"stream_gbs": 253.6}\n')
        self.assertEqual(line, "dgx4: memory reads at 253.6 GB/s")
        self.assertEqual(warnings, [])

    def test_slow_node_warns(self) -> None:
        line, warnings = spark.stream_rate_findings("dgx1", '{"stream_gbs": 235.8}')
        self.assertEqual(line, "dgx1: memory reads at 235.8 GB/s")
        self.assertEqual(len(warnings), 1)
        self.assertIsInstance(warnings[0], spark.Warn)
        self.assertIn("below 245", warnings[0])

    def test_skipped_node_is_reported_without_a_warning(self) -> None:
        line, warnings = spark.stream_rate_findings("dgx2", '{"skipped": "a process holds the GPU"}')
        self.assertEqual(line, "dgx2: memory read not measured (a process holds the GPU)")
        self.assertEqual(warnings, [])

    def test_failed_probe_warns_with_its_last_line(self) -> None:
        line, warnings = spark.stream_rate_findings("dgx3", "", "docker: Error response from daemon: no such image")
        self.assertEqual(line, "dgx3: memory read not measured")
        self.assertEqual(len(warnings), 1)
        self.assertIn("no such image", warnings[0])

    def test_script_skips_a_held_gpu_and_runs_the_profiles_image(self) -> None:
        script = spark.stream_rate_script("spark-ds41f:candidate-60")
        self.assertIn("--query-compute-apps=pid", script)
        self.assertIn("flock -n 9", script)
        self.assertIn("/tmp/spark-lab-gpu.lock", script)
        self.assertIn("--entrypoint python3 spark-ds41f:candidate-60 -c", script)
        self.assertLess(script.index("flock -n 9"), script.index("docker run"))

    def test_stream_rate_needs_live(self) -> None:
        args = mock.Mock(live=False, stream_rate=True, fragmentation_commands=False, cluster_config=None)
        with mock.patch.object(spark.doctor, "configuration", return_value=({}, {}, {})), \
                mock.patch.object(spark.doctor, "cluster_config_path", return_value=("x", "x")):
            with self.assertRaises(SystemExit):
                spark.command_doctor(args)


class ClockLatchTest(unittest.TestCase):
    def test_serving_node_at_full_clock_passes(self) -> None:
        self.assertEqual(spark.clock_latch_problems("dgx1", facts(gpu="2411, 11.47"), True), [])

    def test_latched_serving_node_is_reported(self) -> None:
        # dgx3 on 2026-09-26: 520-565 MHz at about 10 W, ignoring nvidia-smi -lgc.
        problems = spark.clock_latch_problems("dgx3", facts(gpu="559, 9.90"), True)
        self.assertEqual(len(problems), 1)
        self.assertIn("GPU clock is 559 MHz at 9.90 W while serving", problems[0])

    def test_idle_node_without_the_service_is_not_judged(self) -> None:
        self.assertEqual(spark.clock_latch_problems("dgx2", facts(gpu="208, 4.1"), False), [])

    def test_unreadable_clock_is_reported(self) -> None:
        self.assertEqual(
            spark.clock_latch_problems("dgx2", facts(gpu=""), True),
            ["dgx2: cannot read the GPU clock"],
        )


# HostConfig.Binds of the TP4 production container, as dgx1-4 reported it on 2026-10-06.
# The production container's binds since r6u: the hub cache (1017's snapshot links into its
# shared blob store) and the JIT caches.
PRODUCTION_BINDS = [
    "/home/swank/.cache/huggingface/hub:/hub:ro",
    "/home/swank/projects/spark-ds41f/cache:/cache:rw",
]
SPARKNET_BIND = "/home/swank/sparknet-port/sparknet:/usr/local/lib/python3.12/dist-packages/sparknet:ro"


class LiveMountsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cluster = spark.read_cluster(FIXTURE, "tp4-ring")
        self.wanted = spark.expected_binds(self.cluster)

    def test_docker_run_is_given_the_compared_binds(self) -> None:
        node = spark.json.loads((ROOT / "config" / "nodes.example.json").read_text())["nodes"][0]
        command = spark.rendered_docker_command(self.cluster, node)
        volumes = [command[i + 1] for i, flag in enumerate(command) if flag == "--volume"]
        self.assertEqual(volumes, self.wanted)

    def test_production_container_passes_in_any_order(self) -> None:
        self.assertEqual(spark.mount_problems("dgx1", self.wanted, PRODUCTION_BINDS), [])
        self.assertEqual(spark.mount_problems("dgx1", self.wanted, PRODUCTION_BINDS[::-1]), [])

    def test_lab_arm_with_an_extra_mount_fails_the_live_match(self) -> None:
        # 2026-10-05: a measure bracket arm (cluster-tp4.json plus the sparknet
        # port) stayed serving because doctor --live matched it to production.
        problems = spark.mount_problems("dgx1", self.wanted, PRODUCTION_BINDS + [SPARKNET_BIND])
        self.assertEqual(problems, [f"dgx1: extra mount {SPARKNET_BIND!r}"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = spark.report_doctor(problems, [], live=True)
        self.assertEqual(status, 1)
        self.assertIn(f"ERROR: dgx1: extra mount {SPARKNET_BIND!r}", output.getvalue())
        self.assertNotIn("live cluster matches", output.getvalue())

    def test_missing_mount_is_reported(self) -> None:
        self.assertEqual(
            spark.mount_problems("dgx3", self.wanted, PRODUCTION_BINDS[:1]),
            [f"dgx3: missing mount {PRODUCTION_BINDS[1]!r}"],
        )

    def test_container_without_binds_misses_every_mount(self) -> None:
        problems = spark.mount_problems("dgx2", self.wanted, None)
        self.assertEqual(problems, [f"dgx2: missing mount {bind!r}" for bind in self.wanted])

    def test_different_source_or_mode_is_reported_against_the_wanted_mount(self) -> None:
        writable_hub = PRODUCTION_BINDS[0].replace(":/hub:ro", ":/hub:rw")
        other_cache = "/home/swank/projects/spark-ds41f-lab/cache:/cache:rw"
        problems = spark.mount_problems("dgx4", self.wanted, [writable_hub, other_cache])
        self.assertEqual(
            problems,
            [
                f"dgx4: mount {writable_hub!r}, expected {PRODUCTION_BINDS[0]!r}",
                f"dgx4: mount {other_cache!r}, expected {PRODUCTION_BINDS[1]!r}",
            ],
        )


class CheckoutPlaceholderTest(unittest.TestCase):
    """The JIT cache mount names {checkout}: it follows deployment.path, so a site that clones
    elsewhere mounts its own cache instead of one under our path, which a start refuses as an
    unavailable rw source."""

    def site(self, path: str) -> dict:
        base = spark.read_cluster(FIXTURE, "tp3-triangle")
        return spark.cluster_recipe.overlay({"extends": {}, "set": {"deployment": {"path": path}}}, base)

    def test_our_recipe_resolves_to_the_production_binds_at_every_shape(self) -> None:
        for shape in ("tp4-ring", "tp3-triangle", "tp3-triangle-4k"):
            cluster = spark.read_cluster(FIXTURE, shape)
            self.assertIn(["{checkout}/cache", "/cache", "rw"], cluster["container"]["mounts"])
            self.assertEqual(spark.expected_binds(cluster), PRODUCTION_BINDS)
            self.assertEqual(spark.repository_path(cluster), "/home/swank/projects/spark-ds41f")

    def test_a_site_checkout_elsewhere_mounts_its_own_cache(self) -> None:
        cluster = self.site("{home}/src/ds41f")
        cache = "/home/swank/src/ds41f/cache"
        self.assertEqual(spark.expected_binds(cluster),
                         ["/home/swank/.cache/huggingface/hub:/hub:ro", f"{cache}:/cache:rw"])
        self.assertIn(f"test -w {cache} || printf '%s %s\\n' rw {cache}", spark.mount_test_script(cluster))
        # The cache is still inside the checkout, so the checkout's cleanliness check skips it.
        self.assertIn("':(exclude)cache'", spark.remote_status_command(cluster))

    def test_an_absolute_checkout_needs_no_home(self) -> None:
        cluster = self.site("/srv/ds41f")
        self.assertEqual(spark.expected_binds(cluster)[1], "/srv/ds41f/cache:/cache:rw")

    def test_the_checkout_cannot_name_itself(self) -> None:
        with self.assertRaises(SystemExit):
            spark.repository_path(self.site("{checkout}/nested"))


# Config.Env of the r6 image (sha256:b5225c98...) as dgx1 reported it on 2026-10-06, abridged.
IMAGE_ENV = [
    "PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:"
    "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "CUDA_VERSION=13.0.2",
    "NVIDIA_VISIBLE_DEVICES=all",
    "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
    "PYTHONPATH=/opt/spark3/candidate/vllm",
    "SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce",
    "VLLM_USAGE_SOURCE=production-docker-image",
]


def container_env(wanted: dict[str, str]) -> list[str]:
    """Config.Env as docker run builds it: the --env values, then the image's other entries."""
    return [f"{key}={value}" for key, value in sorted(wanted.items())] + [
        item for item in IMAGE_ENV if item.partition("=")[0] not in wanted
    ]


class LiveEnvironmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cluster = spark.read_cluster(FIXTURE, "tp4-ring")
        site = spark.json.loads((ROOT / "config" / "examples" / "nodes-ring4.json").read_text())
        self.node = site["nodes"][0]
        self.wanted = spark.expected_environment(self.cluster, self.node)
        self.production = container_env(self.wanted)

    def test_docker_run_is_given_the_compared_environment(self) -> None:
        command = spark.rendered_docker_command(self.cluster, self.node)
        values = [command[i + 1] for i, flag in enumerate(command) if flag == "--env"]
        self.assertEqual(dict(value.split("=", 1) for value in values), self.wanted)

    def test_production_container_passes_in_any_order(self) -> None:
        self.assertEqual(spark.environment_problems("dgx1", self.wanted, self.production, IMAGE_ENV), [])
        self.assertEqual(
            spark.environment_problems("dgx1", self.wanted, self.production[::-1], IMAGE_ENV), []
        )

    def test_lab_arm_with_an_extra_variable_fails_the_live_match(self) -> None:
        # 2026-10-06: a prefetch arm (cluster-tp4.json plus one prefetch variable)
        # stayed serving because doctor --live matched it to production.
        self.assertNotIn("VLLM_DS41_L2_PREFETCH_FFN_MB", self.wanted)
        arm = spark.json.loads(spark.json.dumps(self.cluster))
        arm["environment"]["VLLM_DS41_L2_PREFETCH_FFN_MB"] = "8"
        live = container_env(spark.expected_environment(arm, self.node))
        problems = spark.environment_problems("dgx1", self.wanted, live, IMAGE_ENV)
        self.assertEqual(problems, ["dgx1: extra variable VLLM_DS41_L2_PREFETCH_FFN_MB='8'"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = spark.report_doctor(problems, [], live=True)
        self.assertEqual(status, 1)
        self.assertIn("ERROR: dgx1: extra variable VLLM_DS41_L2_PREFETCH_FFN_MB='8'", output.getvalue())
        self.assertNotIn("live cluster matches", output.getvalue())

    def test_changed_value_is_reported(self) -> None:
        live = container_env({**self.wanted, "VLLM_DS41_KERNEL_BACKEND": "triton"})
        self.assertEqual(
            spark.environment_problems("dgx2", self.wanted, live, IMAGE_ENV),
            ["dgx2: VLLM_DS41_KERNEL_BACKEND='triton', expected 'tilelang'"],
        )

    def test_missing_variable_is_reported(self) -> None:
        live = container_env({k: v for k, v in self.wanted.items() if k != "NCCL_PROTO"})
        self.assertEqual(
            spark.environment_problems("dgx3", self.wanted, live, IMAGE_ENV),
            ["dgx3: NCCL_PROTO=None, expected '^LL128'"],
        )

    def test_image_variables_are_ignored(self) -> None:
        # PYTHONPATH is set by both; the rest only by the image.
        image_only = [item for item in IMAGE_ENV if item.partition("=")[0] not in self.wanted]
        self.assertTrue(image_only)
        self.assertEqual(spark.environment_problems("dgx4", self.wanted, self.production, IMAGE_ENV), [])
        # Without the image's entries, the same variables are not the profile's.
        self.assertEqual(
            spark.environment_problems("dgx4", self.wanted, self.production, None),
            [f"dgx4: extra variable {item.partition('=')[0]}={item.partition('=')[2]!r}"
             for item in image_only],
        )

    def test_image_variable_set_to_another_value_is_reported(self) -> None:
        live = self.production + ["NVIDIA_VISIBLE_DEVICES=0"]
        live.remove("NVIDIA_VISIBLE_DEVICES=all")
        self.assertEqual(
            spark.environment_problems("dgx1", self.wanted, live, IMAGE_ENV),
            ["dgx1: NVIDIA_VISIBLE_DEVICES='0', expected the image's 'all'"],
        )


class SiteNodesTest(unittest.TestCase):
    def test_missing_site_file_points_at_the_example(self) -> None:
        import tempfile

        original = spark.ROOT
        with tempfile.TemporaryDirectory() as directory:
            spark.ROOT = Path(directory)
            try:
                with self.assertRaises(SystemExit) as raised:
                    spark.site_nodes()
            finally:
                spark.ROOT = original
        self.assertIn("config/nodes.example.json", str(raised.exception))

    def test_example_is_a_complete_site_file(self) -> None:
        example = spark.json.loads((ROOT / "config" / "nodes.example.json").read_text())
        self.assertEqual(sum(node["head"] for node in example["nodes"]), 1)
        for node in example["nodes"]:
            self.assertEqual(set(node), {"name", "rank", "management_ip", "head", "roce_peer_hcas", "roce_subnets"})


class CoolingTest(unittest.TestCase):
    """Benchmarks start with every node below the cooling threshold."""

    def setUp(self) -> None:
        # cool_nodes reports each cooling step; keep it out of the test output.
        progress = contextlib.redirect_stdout(io.StringIO())
        self.progress = progress.__enter__()
        self.addCleanup(progress.__exit__, None, None, None)

    def run_cooling(self, temps: dict[str, list[float]], service_active: bool = True,
                    timeout: float = 600.0):
        calls: list[tuple[str, ...]] = []
        readings = {name: list(values) for name, values in temps.items()}

        def fake_ssh(nodes, node, *command):
            calls.append((node["name"], *command))
            if command[:2] == ("sh", "-c"):
                values = readings[node["name"]]
                value = values.pop(0) if len(values) > 1 else values[0]
                return spark.subprocess.CompletedProcess(command, 0, f"{int(value * 1000)}\n", "")
            if command[:3] == ("systemctl", "is-active", "--quiet"):
                return spark.subprocess.CompletedProcess(command, 0 if service_active else 3, "", "")
            return spark.subprocess.CompletedProcess(command, 0, "", "")

        original = spark.run_ssh
        spark.run_ssh = fake_ssh
        try:
            nodes = {"ssh_user": "u", "nodes": [{"name": n} for n in temps]}
            records = spark.cool_nodes(nodes, nodes["nodes"], 55.0, timeout, poll_s=0)
        finally:
            spark.run_ssh = original
        return records, calls

    @staticmethod
    def fan_commands(calls, node: str) -> list[tuple[str, ...]]:
        return [call[1:] for call in calls if call[0] == node and call[1] == "sudo"]

    def test_all_cool_nodes_are_left_alone(self) -> None:
        records, calls = self.run_cooling({"dgx1": [48.0], "dgx2": [54.9]})
        self.assertEqual([r["cooled"] for r in records], [False, False])
        self.assertFalse(any(call[1] == "sudo" for call in calls))

    def test_one_hot_node_cools_every_node_until_all_are_below(self) -> None:
        records, calls = self.run_cooling({"dgx1": [58.0, 56.0, 54.5], "dgx2": [50.0]})
        expected = [
            ("sudo", "-n", "systemctl", "stop", "dgx-fan-control.service"),
            ("sudo", "-n", "dgx-fan-control", "set-state", "12"),
            ("sudo", "-n", "systemctl", "reset-failed", "dgx-fan-control.service"),
            ("sudo", "-n", "systemctl", "start", "dgx-fan-control.service"),
        ]
        self.assertEqual(self.fan_commands(calls, "dgx1"), expected)
        self.assertEqual(self.fan_commands(calls, "dgx2"), expected)
        self.assertEqual([r["cooled"] for r in records], [True, True])
        self.assertEqual(records[0]["final_c"], 54.5)
        self.assertEqual(records[0]["restored"], "dgx-fan-control.service")
        self.assertIn("fans restored", self.progress.getvalue())

    def test_without_the_service_fans_return_to_firmware_automatic(self) -> None:
        records, calls = self.run_cooling({"dgx3": [60.0, 50.0]}, service_active=False)
        self.assertIn(("sudo", "-n", "dgx-fan-control", "automatic"), self.fan_commands(calls, "dgx3"))
        self.assertEqual(records[0]["restored"], "automatic")

    def test_timeout_still_restores_every_node(self) -> None:
        calls: list[tuple[str, ...]] = []

        def fake_ssh(nodes, node, *command):
            calls.append((node["name"], *command))
            out = "70000\n" if command[:2] == ("sh", "-c") else ""
            return spark.subprocess.CompletedProcess(command, 0, out, "")

        original = spark.run_ssh
        spark.run_ssh = fake_ssh
        try:
            nodes = {"ssh_user": "u", "nodes": [{"name": "dgx1"}, {"name": "dgx4"}]}
            with self.assertRaises(RuntimeError):
                spark.cool_nodes(nodes, nodes["nodes"], 55.0, 0.0, poll_s=0)
        finally:
            spark.run_ssh = original
        for node in ("dgx1", "dgx4"):
            self.assertEqual(self.fan_commands(calls, node)[-1],
                             ("sudo", "-n", "systemctl", "start", "dgx-fan-control.service"))

    def test_unreadable_node_stops_before_touching_fans(self) -> None:
        def fake_ssh(nodes, node, *command):
            return spark.subprocess.CompletedProcess(command, 0, "", "")

        original = spark.run_ssh
        spark.run_ssh = fake_ssh
        try:
            nodes = {"ssh_user": "u", "nodes": [{"name": "dgx2"}]}
            with self.assertRaises(RuntimeError):
                spark.cool_nodes(nodes, nodes["nodes"], 55.0, 600.0, poll_s=0)
        finally:
            spark.run_ssh = original

class MountTestScriptTest(unittest.TestCase):
    def test_one_script_reports_exactly_the_unavailable_sources(self) -> None:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as home:
            Path(home, "ok").write_text("")
            cluster = {"host": {"home": home}, "container": {"mounts": [
                ["{home}/ok", "/a", "ro"],
                ["{home}/missing dir", "/b", "rw"],
                ["{home}/ok", "/c", "rw"],
            ]}}
            result = subprocess.run(["sh", "-c", spark.mount_test_script(cluster)],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines(), [f"rw {home}/missing dir"])


class ClusterReplaceTest(unittest.TestCase):
    """start --replace stops every node's old container (concurrently) and rolls back on failure."""

    def run_start(self, fail_rename_on=None, fail_launch_on=None, capture_error=None):
        import argparse
        from unittest import mock

        nodes = {"ssh_user": "u", "nodes": [
            {"name": "dgx1", "head": True, "rank": 0, "management_ip": "1", "roce_peer_hcas": []},
            {"name": "dgx2", "head": False, "rank": 1, "management_ip": "2", "roce_peer_hcas": []},
            {"name": "dgx3", "head": False, "rank": 2, "management_ip": "3", "roce_peer_hcas": []}]}
        cluster = {"deployment": {"launch_enabled": True}, "container": {"name": "c", "image": "i"}}
        calls = []
        guards = set()

        def run_ssh(_nodes, node, *command):
            calls.append((node["name"], command[:2]))
            code = 0
            if command[:2] == ("docker", "rename") and node["name"] == fail_rename_on:
                code = 1
            if command[:2] == ("docker", "run") and node["name"] == fail_launch_on:
                code = 1
            return subprocess.CompletedProcess(command, code, stdout="id\n", stderr="")

        import subprocess
        patches = [
            mock.patch.object(spark, "configuration", return_value=(cluster, nodes, {})),
            mock.patch.object(spark, "cluster_config_path", return_value=(None, "config/cluster.json")),
            mock.patch.object(spark, "rendered_docker_command", return_value=["docker", "run"]),
            mock.patch.object(spark, "expected_command", return_value=["--nnodes", "3"]),
            mock.patch.object(spark, "live_engine", return_value=None),
            mock.patch.object(spark, "start_findings", return_value=[]),
            mock.patch.object(spark, "stop_memguard",
                              side_effect=lambda c, n, node: guards.discard(node["name"])),
            mock.patch.object(spark, "start_memguard",
                              side_effect=lambda c, n, node, *rest, **kw: guards.add(node["name"])),
            mock.patch.object(spark, "start_memguards"),
            mock.patch.object(spark, "wait_for_api"),
            mock.patch.object(spark, "memguard_is_active",
                              side_effect=lambda c, n, node: node["name"] in guards),
            mock.patch.object(spark, "run_ssh", side_effect=run_ssh),
            mock.patch.object(spark, "preserve_failed_start_logs", return_value=None,
                              side_effect=capture_error),
            mock.patch.object(spark, "restore_containers"),
            mock.patch.object(spark, "wait_for_memory_recovery",
                              side_effect=lambda c, n, stopped: calls.append(
                                  ("recovery", tuple(node["name"] for node in stopped)))),
        ]
        for patch in patches:
            patch.start()
        try:
            args = argparse.Namespace(apply=True, replace=True, cluster_config="config/cluster.json")
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                code = spark.command_cluster_start(args)
            restore = spark.restore_containers
            return code, calls, restore
        finally:
            for patch in patches:
                patch.stop()

    def test_failed_log_capture_does_not_skip_rollback(self) -> None:
        code, _, restore = self.run_start(fail_launch_on="dgx1", capture_error=OSError("disk full"))
        self.assertEqual(code, 1)
        restore.assert_called_once()

    def test_every_old_container_is_stopped_and_its_backup_removed(self) -> None:
        code, calls, restore = self.run_start()
        self.assertEqual(code, 0)
        stopped = sorted(node for node, command in calls if command == ("docker", "stop"))
        self.assertEqual(stopped, ["dgx1", "dgx2", "dgx3"])
        removed = sorted(node for node, command in calls if command == ("docker", "rm"))
        self.assertEqual(removed, ["dgx1", "dgx2", "dgx3"])
        restore.assert_not_called()

    def test_memory_recovers_after_every_stop_and_before_any_launch(self) -> None:
        _, calls, _ = self.run_start()
        recovery = calls.index(("recovery", ("dgx1", "dgx2", "dgx3")))
        stops = [i for i, (_, command) in enumerate(calls) if command == ("docker", "stop")]
        launches = [i for i, (_, command) in enumerate(calls) if command == ("docker", "run")]
        self.assertLess(max(stops), recovery)
        self.assertLess(recovery, min(launches))

    def test_a_failed_rename_rolls_back_the_stopped_nodes(self) -> None:
        code, calls, restore = self.run_start(fail_rename_on="dgx2")
        self.assertEqual(code, 1)
        backups = restore.call_args.args[2]
        self.assertEqual(sorted(backups), ["dgx1", "dgx3"])
        self.assertNotIn(("dgx1", ("docker", "run")), calls)

    def test_followers_launch_before_head_and_roll_back_on_partial_failure(self) -> None:
        code, calls, _ = self.run_start()
        self.assertEqual(code, 0)
        launched = [node for node, command in calls if command == ("docker", "run")]
        self.assertEqual(sorted(launched[:2]), ["dgx2", "dgx3"])
        self.assertEqual(launched[2], "dgx1")

        code, calls, restore = self.run_start(fail_launch_on="dgx2")
        self.assertEqual(code, 1)
        started_nodes = [node["name"] for node in restore.call_args.args[3]]
        self.assertEqual(started_nodes, ["dgx3"])
        self.assertNotIn(("dgx1", ("docker", "run")), calls)


class MemoryRecoveryTest(unittest.TestCase):
    """After --replace stops the old engine, the start waits for MemAvailable to stop rising."""

    CLUSTER = {"host": {"startup_memguard_gib": 5}}
    NODES = {"ssh_user": "u", "nodes": [{"name": "dgx1", "management_ip": "1"},
                                        {"name": "dgx2", "management_ip": "2"}]}

    def wait(self, readings: dict[str, list[float]]):
        import subprocess
        from unittest import mock

        clock = [0.0]

        def run_ssh(_nodes, node, *command):
            kib = int(readings[node["name"]].pop(0) * 1048576)
            return subprocess.CompletedProcess(command, 0, stdout=f"{kib}\n", stderr="")

        def sleep(seconds):
            clock[0] += seconds

        out = io.StringIO()
        with mock.patch.object(spark, "run_ssh", side_effect=run_ssh), contextlib.redirect_stdout(out):
            spark.wait_for_memory_recovery(self.CLUSTER, self.NODES, self.NODES["nodes"],
                                           sleep=sleep, clock=lambda: clock[0])
        return clock[0], out.getvalue()

    def test_waits_until_each_node_stops_rising(self) -> None:
        waited, out = self.wait({"dgx1": [40.0, 90.0, 116.0, 116.2], "dgx2": [116.0, 116.1]})
        self.assertEqual(waited, 3 * spark.MEMORY_SETTLE_INTERVAL_SECONDS)
        self.assertIn("dgx1: MemAvailable 116.2 GiB", out)
        self.assertIn("dgx2: MemAvailable 116.1 GiB", out)

    def test_memory_settled_at_the_guard_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "dgx1: MemAvailable settled at 4.03 GiB"):
            self.wait({"dgx1": [4.0, 4.03], "dgx2": [116.0, 116.0]})

    def test_memory_still_rising_at_the_deadline_is_refused(self) -> None:
        rising = [10.0 + i for i in range(100)]
        with self.assertRaisesRegex(RuntimeError, "still rising 180s .*dgx1"):
            self.wait({"dgx1": rising, "dgx2": [116.0] * 100})


class KernelPolicyPathTest(unittest.TestCase):
    def test_default_and_experiment(self):
        self.assertEqual(spark.kernel_policy_path({}), ROOT / "config/kernel-trial.json")
        self.assertEqual(spark.kernel_policy_path({"host": {"kernel_policy": "experiments/policy.json"}}),
                         ROOT / "experiments/policy.json")

    def test_outside_repository_rejected(self):
        for path in ("../policy.json", "/tmp/policy.json"):
            with self.assertRaises(ValueError):
                spark.kernel_policy_path({"host": {"kernel_policy": path}})


class CpusetTest(unittest.TestCase):
    """A profile that pins serving to CPUs must run pinned, on exactly the fast cores."""

    CAPACITIES = {**{c: 718 for c in range(5)}, **{c: 997 for c in range(5, 10)},
                  **{c: 731 for c in range(10, 15)}, **{c: 1017 for c in range(15, 19)}, 19: 1024}

    def test_parsing(self):
        self.assertEqual(spark.cpu_list("5-9,15-19"), {5, 6, 7, 8, 9, 15, 16, 17, 18, 19})
        self.assertEqual(spark.cpu_list(""), set())
        text = "\n".join(f"/sys/devices/system/cpu/cpu{c}/cpu_capacity:{v}" for c, v in self.CAPACITIES.items())
        self.assertEqual(spark.cpu_capacities(text), self.CAPACITIES)
        self.assertEqual(spark.fast_cpus(self.CAPACITIES), spark.cpu_list("5-9,15-19"))
        cluster = {"container": {"docker_run_args": ["--gpus=all", "--cpuset-cpus=5-9,15-19"]}}
        self.assertEqual(spark.configured_cpuset(cluster), "5-9,15-19")
        self.assertIsNone(spark.configured_cpuset({"container": {"docker_run_args": []}}))

    def test_problems(self):
        self.assertEqual(spark.cpuset_problems("n", None, "", self.CAPACITIES), [])
        self.assertEqual(spark.cpuset_problems("n", "5-9,15-19", "15-19,5-9", self.CAPACITIES), [])
        self.assertIn("runs on CPUs all", spark.cpuset_problems("n", "5-9,15-19", "", self.CAPACITIES)[0])
        self.assertIn("not this node's fast cores", spark.cpuset_problems("n", "0-9", "0-9", self.CAPACITIES)[0])
        self.assertEqual(spark.cpuset_problems("n", "0-9,15-19", "0-9,15-19", self.CAPACITIES, extra_cpus="0-4"), [])
        self.assertIn("fast + proxy cores", spark.cpuset_problems("n", "0-9", "0-9", self.CAPACITIES, extra_cpus="0-4")[0])


class GLPTest(unittest.TestCase):
    """GLP steering in a profile: the dual-serving candidate's glp block, and its file on a node."""

    GLP = ("/home/swank/.cache/huggingface/hub/models--msuiche--DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75"
           "/snapshots/2715ffd51f59899115853e1118db080536966c44/glp.deepseek-v41-flash-1017-GLP-39-L1-39-a0.75.gguf")
    DOWNLOAD = ("hf download msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75 "
                "glp.deepseek-v41-flash-1017-GLP-39-L1-39-a0.75.gguf --revision 2715ffd51f59899115853e1118db080536966c44")
    SHA256 = "9c66d47701e0ceb42c33906f2d3789c0f1f16b21e7d97185f20f7f3f09fbf5cf"

    def cluster(self) -> dict:
        cluster = spark.read_cluster("experiments/2026-10-28-glp-dual-serving/rc-tp4.json")
        cluster["host"]["home"] = "/home/swank"
        return cluster

    def node(self, cluster: dict, returncode: int, stdout: str = "", stderr: str = "") -> list[str]:
        calls = []

        def run_ssh(nodes, node, *argv):
            calls.append(argv)
            return spark.subprocess.CompletedProcess(argv, returncode, stdout, stderr)

        original, spark.run_ssh = spark.run_ssh, run_ssh
        try:
            problems = spark.node_glp_problems(cluster, {}, {"name": "dgx2"})
        finally:
            spark.run_ssh = original
        self.assertEqual(calls, [("sha256sum", self.GLP)])
        return problems

    def test_the_candidate_passes(self) -> None:
        cluster = self.cluster()
        self.assertEqual(spark.served_model_names(cluster),
                         ["deepseek-v4.1-flash", "deepseek-v4.1-flash-weightless"])
        self.assertEqual(spark.glp_problems(cluster), [])

    def test_a_profile_without_steering_passes(self) -> None:
        self.assertEqual(spark.glp_problems(spark.read_cluster(FIXTURE, "tp4-ring")), [])

    def test_steering_by_hand_is_reported(self) -> None:
        cluster = spark.read_cluster(FIXTURE, "tp4-ring")
        cluster["environment"]["WEIGHTLESS_STEER_PATH"] = "/glp/vector.gguf"
        self.assertIn("without a glp block", spark.glp_problems(cluster)[0])

    def test_malformed_fields_are_reported(self) -> None:
        cluster = self.cluster()
        cluster["glp"].update(revision="main", sha256="9c66d477", repo="no-owner", file="vector.bin")
        problems = spark.glp_problems(cluster)
        self.assertEqual(sorted(problem.split(" ")[0] for problem in problems),
                         ["glp.file", "glp.repo", "glp.revision", "glp.sha256"])

    def test_the_steered_name_must_follow_the_stock_name(self) -> None:
        for names in (["deepseek-v4.1-flash"],
                      ["deepseek-v4.1-flash-weightless", "deepseek-v4.1-flash"],
                      ["deepseek-v4.1-flash", "deepseek-v4.1-flash-weightless", "deepseek-v4.1-flash-weightless"]):
            cluster = self.cluster()
            args = cluster["serve_args"]
            at = args.index("--served-model-name") + 1
            args[at:at + 2] = names
            with self.subTest(names=names):
                self.assertIn("after the stock name", spark.glp_problems(cluster)[0])

    def test_a_node_with_the_file_passes(self) -> None:
        self.assertEqual(self.node(self.cluster(), 0, f"{self.SHA256}  {self.GLP}\n"), [])

    def test_a_missing_file_names_its_download(self) -> None:
        problems = self.node(self.cluster(), 1, stderr="No such file or directory")
        self.assertEqual(len(problems), 1)
        self.assertIn("dgx2: GLP steering file is missing", problems[0])
        self.assertIn(self.DOWNLOAD, problems[0])

    def test_a_file_with_other_contents_is_reported(self) -> None:
        problems = self.node(self.cluster(), 0, f"{'0' * 64}  {self.GLP}\n")
        self.assertIn(f"not glp.sha256 {self.SHA256}", problems[0])
        self.assertIn(self.DOWNLOAD, problems[0])

    def test_an_unreachable_node_is_not_reported_as_missing_the_file(self) -> None:
        problems = self.node(self.cluster(), 255, stderr="ssh: connect to host dgx2 port 22: Connection refused\n")
        self.assertEqual(problems, ["dgx2: cannot check the GLP steering file: "
                                    "ssh: connect to host dgx2 port 22: Connection refused"])


class GLPReaderTest(unittest.TestCase):
    """On the head, the profile image's own GLP reader reads the file as the engine mounts it."""

    GLP, SHA256 = GLPTest.GLP, GLPTest.SHA256
    IMAGE = "spark-ds41f:1107"
    READER = ("docker", "run", "--rm", "--pull=never", "--network=none",
              "--entrypoint=/usr/bin/timeout", "--volume", f"{GLP}:/glp/vector.gguf:ro", IMAGE,
              "--signal=TERM", "--kill-after=10s", "120s",
              "python3", "-m", "vllm.models.deepseek_v4_1.glp", "/glp/vector.gguf")
    SPEC_V3 = {"glp.mode": "project", "glp.spec_version": 3, "glp.hook_point": "hc_fold_pre_engram"}
    REFUSAL = ("Traceback (most recent call last):\n"
               '  File "<frozen runpy>", line 198, in _run_module_as_main\n'
               "ValueError: /glp/vector.gguf: glp.spec_version is 3; this reader implements "
               "version 1 (rank 1, no alpha scaling keys)\n")

    @staticmethod
    def gguf(fields: dict) -> bytes:
        """A GGUF header with these keys (an int as uint32, a str as a string) and no tensors."""
        def string(text: str) -> bytes:
            return struct.pack("<Q", len(text.encode())) + text.encode()
        body = b"".join(string(key) + (struct.pack("<II", 4, value) if isinstance(value, int)
                                       else struct.pack("<I", 8) + string(value))
                        for key, value in fields.items())
        return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + body

    def head(self, returncode: int, stderr: str = "", header: bytes = b"",
             digest: str = SHA256) -> tuple[list[str], list[tuple]]:
        cluster = GLPTest().cluster()
        cluster["container"]["image"] = self.IMAGE
        calls = []

        def run_ssh(nodes, node, *argv):
            calls.append(argv)
            if argv[0] == "sha256sum":
                return subprocess.CompletedProcess(argv, 0, f"{digest}  {self.GLP}\n", "")
            if argv[0] == "docker":
                return subprocess.CompletedProcess(argv, returncode, "", stderr)
            return subprocess.CompletedProcess(argv, 0, base64.b64encode(header).decode(), "")

        with mock.patch.object(spark, "run_ssh", run_ssh):
            problems = spark.node_glp_problems(cluster, {}, {"name": "dgx1", "head": True})
        return problems, calls

    def test_a_vector_the_image_reads_passes(self) -> None:
        problems, calls = self.head(0)
        self.assertEqual(problems, [])
        self.assertEqual(calls, [("sha256sum", self.GLP), self.READER])
        self.assertFalse(any(argument.startswith("--gpus") for argument in calls[1]))

    def test_a_vector_the_image_refuses_is_reported_with_its_spec_and_hook(self) -> None:
        problems, calls = self.head(1, self.REFUSAL, self.gguf(self.SPEC_V3))
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith(
            f"dgx1: {self.IMAGE} cannot read the GLP steering file {self.GLP} "
            "(glp.spec_version 3, glp.hook_point 'hc_fold_pre_engram'): ValueError: "
            "/glp/vector.gguf: glp.spec_version is 3; this reader implements version 1"))
        self.assertIn("would not start, the stock model name included", problems[0])
        self.assertEqual(calls[2], ("sh", "-c", f"head -c 65536 {self.GLP} | base64 -w0"))

    def test_a_v4_vector_refusal_reports_v4_fields(self) -> None:
        v4 = {
            "glp.mode": "project",
            "glp.spec_version": 4,
            "glp.hook_point": "hc_fold_pre_engram",
            "glp.rank": 2,
            "glp.clamp": "relu",
            "glp.stream_convention": "mean",
        }
        problems, _ = self.head(1, self.REFUSAL, self.gguf(v4))
        self.assertEqual(len(problems), 1)
        self.assertIn(
            "(glp.spec_version 4, glp.hook_point 'hc_fold_pre_engram', "
            "glp.rank 2, glp.clamp 'relu', glp.stream_convention 'mean')",
            problems[0],
        )

    def test_a_refusal_without_readable_metadata_still_fails(self) -> None:
        problems, _ = self.head(1, "ValueError: /glp/vector.gguf: not a GGUF file\n", b"\0" * 64)
        self.assertIn("(its GGUF metadata is unreadable): ValueError", problems[0])
        problems, _ = self.head(1, "ValueError: boom\n", self.gguf({"glp.mode": "project"}))
        self.assertIn("(no glp.spec_version, no glp.hook_point): ValueError: boom", problems[0])

    def test_an_image_the_head_lacks_is_left_to_the_image_checks(self) -> None:
        problems, calls = self.head(125, f"docker: Error response from daemon: No such image: {self.IMAGE}.\n")
        self.assertEqual(problems, [])
        self.assertEqual(calls, [("sha256sum", self.GLP), self.READER])

    def test_a_reader_that_cannot_run_or_finish_is_reported(self) -> None:
        problems, _ = self.head(127, "/usr/bin/timeout: failed to run command 'python3': No such file or directory\n")
        self.assertEqual(problems, [f"dgx1: cannot run {self.IMAGE}'s GLP reader: /usr/bin/timeout: "
                                    "failed to run command 'python3': No such file or directory"])
        problems, _ = self.head(125, "docker: Error response from daemon: invalid mount config\n\n"
                                     "Run 'docker run --help' for more information\n")
        self.assertEqual(problems, [f"dgx1: cannot run {self.IMAGE}'s GLP reader: "
                                    "docker: Error response from daemon: invalid mount config"])
        problems, _ = self.head(124)
        self.assertEqual(problems, [f"dgx1: {self.IMAGE}'s GLP reader did not finish within 120s"])

    def test_only_the_head_runs_the_reader_and_only_on_the_pinned_file(self) -> None:
        problems, calls = self.head(1, self.REFUSAL, digest="0" * 64)
        self.assertIn("not glp.sha256", problems[0])
        self.assertEqual(calls, [("sha256sum", self.GLP)])

    def test_metadata_is_read_as_far_as_the_bytes_reach(self) -> None:
        header = self.gguf({"glp.spec_version": 1, "glp.hook_point": "residual_stream_post_layer"})
        self.assertEqual(spark.gguf_metadata(header),
                         {"glp.spec_version": 1, "glp.hook_point": "residual_stream_post_layer"})
        self.assertEqual(spark.gguf_metadata(header[:-4]), {"glp.spec_version": 1})
        array = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 10) + b"glp.layers"
                 + struct.pack("<IIQ", 9, 5, 2) + struct.pack("<ii", 11, 37))
        self.assertEqual(spark.gguf_metadata(array), {"glp.layers": [11, 37]})
        with self.assertRaisesRegex(ValueError, "not a GGUF file"):
            spark.gguf_metadata(b"GGML")


class NewUserOnboardingTest(unittest.TestCase):
    def test_missing_node_map_prints_setup_guidance_for_each_shape(self) -> None:
        general = spark.missing_nodes_message()
        self.assertIn("no site node map is configured", general)
        self.assertNotIn("is missing: run", general)
        self.assertIn("cp config/examples/nodes-switched.json config/nodes-switched.local.json", general)
        self.assertIn("cp config/examples/nodes-ring4.json config/nodes-ring4.local.json", general)
        self.assertIn("cp config/nodes.example.json config/nodes.json", general)
        self.assertIn("cp config/nodes.example.json config/nodes.json",
                      spark.missing_nodes_message("config/nodes.json"))
        self.assertIn("cp config/examples/nodes-ring4.json config/nodes-ring4.local.json",
                      spark.missing_nodes_message("config/nodes-ring4.local.json"))
        self.assertIn("cp config/examples/nodes-switched.json config/nodes-switched.local.json",
                      spark.missing_nodes_message("config/nodes-switched.local.json"))
        self.assertIn("docs/setup.md", spark.missing_nodes_message("config/nodes.json"))
        self.assertNotIn("docs/replicate.md", spark.missing_nodes_message("config/nodes.json"))
        self.assertNotIn("example_site.py", spark.missing_nodes_message("config/nodes.json"))

    def test_live_doctor_rejects_unedited_example_ips(self) -> None:
        cluster = {"nodes_config": "config/nodes-switched.local.json"}
        nodes = {"nodes": [{"name": "dgx1", "management_ip": "192.0.2.1"}]}
        findings = spark.live_doctor(cluster, nodes)
        self.assertEqual(len(findings), 1)
        self.assertIn("example placeholder addresses (192.0.2.x)", findings[0])
        args = spark.argparse.Namespace(cluster_config="config/cluster.json", shape=None, live=False, verbose=False)
        with (
            mock.patch.object(spark, "configuration", return_value=(cluster, nodes, {})),
            mock.patch.object(spark, "local_doctor", return_value=[]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(spark.command_doctor(args), 0)

    def test_ssh_resolution_problem_checks_ssh_config_or_dns(self) -> None:
        nodes = {"ssh_user": "ubuntu", "nodes": [{"name": "unresolvable-label-xyz", "management_ip": "192.168.20.10"}]}
        with mock.patch("subprocess.run") as run_mock, mock.patch("socket.getaddrinfo") as gai_mock:
            run_mock.return_value = subprocess.CompletedProcess(
                ["ssh", "-G", "ubuntu@unresolvable-label-xyz"], 0, "hostname unresolvable-label-xyz\n", ""
            )
            gai_mock.side_effect = spark.socket.gaierror("nodename nor servname provided")
            problem = spark.ssh_resolution_problem(nodes, nodes["nodes"][0])
            self.assertIsNotNone(problem)
            assert problem is not None
            self.assertIn("cannot resolve SSH target", problem)
            self.assertIn("Host unresolvable-label-xyz", problem)
            self.assertIn("192.168.20.10", problem)

        with mock.patch("subprocess.run") as run_mock, mock.patch("socket.getaddrinfo") as gai_mock:
            run_mock.return_value = subprocess.CompletedProcess(
                ["ssh", "-G", "ubuntu@unresolvable-label-xyz"], 0, "hostname 192.168.20.10\n", ""
            )
            gai_mock.return_value = [(spark.socket.AF_INET, spark.socket.SOCK_STREAM, 6, "", ("192.168.20.10", 0))]
            self.assertIsNone(spark.ssh_resolution_problem(nodes, nodes["nodes"][0]))
            gai_mock.assert_called_once_with("192.168.20.10", None)

    def test_topology_flags_deprecated_ssh_host_field(self) -> None:
        cluster = spark.read_cluster("config/cluster.json")
        nodes = spark.read_json("config/examples/nodes-ring4.json")
        nodes["nodes"][0]["ssh_host"] = "192.168.20.10"
        errors = spark.topology.problems(cluster, nodes)
        self.assertTrue(any("ssh_host is no longer used because name is now the SSH target" in e for e in errors))
        self.assertFalse(any("unknown fields" in e for e in errors))

    def test_local_tp1_topology_problems(self) -> None:
        import copy

        cluster = spark.read_cluster("experiments/2026-11-16-c61-decode/tp1.json")
        nodes = spark.read_json("config/examples/nodes-tp1.json")
        cluster["distributed"]["master_addr"] = nodes["nodes"][0]["management_ip"]
        self.assertEqual(spark.topology.problems(cluster, nodes), [])
        self.assertEqual(spark.topology.hcas(cluster, nodes["nodes"][0]), [])

        two_nodes = copy.deepcopy(nodes)
        two_nodes["nodes"].append({"name": "spark-2", "rank": 1, "management_ip": "192.0.2.2", "head": False})
        errors = spark.topology.problems(cluster, two_nodes)
        self.assertTrue(any("local deployment requires 1 node, got 2" in e for e in errors))

        with_sparknet = copy.deepcopy(cluster)
        with_sparknet["environment"]["SPARKNET_ROCE_TIMEOUT_MS"] = "10000"
        errors = spark.topology.problems(with_sparknet, nodes)
        self.assertTrue(any("local does not run sparknet; SPARKNET_ROCE_* settings do not apply" in e for e in errors))

    def test_docker_permission_denied_points_to_docker_group(self) -> None:
        stderr = (
            "permission denied while trying to connect to the Docker daemon socket at "
            "unix:///var/run/docker.sock: Get \"http://%2Fvar%2Frun%2Fdocker.sock/v1.45/info\": "
            "dial unix /var/run/docker.sock: connect: permission denied"
        )
        detail = spark.docker_error_detail("dgx1", stderr)
        self.assertIn("sudo usermod -aG docker", detail)

    def test_kernel_profile_mismatch_warns_instead_of_failing(self) -> None:
        policy = spark.read_json("config/kernel-trial.json")
        profile = {"release": policy["candidate"], "page_size": 65536, "memory_saver_required": True}
        data = {"kernel": "7.0.0-1024-nvidia", "page_size": 4096, "driver": "580.142"}
        findings = [spark.Warn(p) for p in spark.kernel_readiness.profile_problems("dgx1", data, profile, policy)]
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(errors, [])
        self.assertTrue(any("serving profile recommends" in w and "65536-byte pages" in w for w in warnings))

    def test_summarize_live_warnings_groups_into_user_recommendations(self) -> None:
        raw = [
            "sp1: 64 KiB package versions differ: linux-image-7.0.0-1019-nvidia-64k",
            "sp1: missing or empty /boot/vmlinuz-7.0.0-1019-nvidia-64k",
            "sp2: serving profile recommends 7.0.0-1019-nvidia-64k / 65536-byte pages; running '6.17.0-1019-nvidia' / 4096",
            "sp1: memory-saver DKMS 0.1.3 is missing or not installed for 7.0.0-1019-nvidia-64k",
            "sp2: candidate UVM does not select the expected memory-saver DKMS module",
            "sp1: 64 KiB swap or boot memory service is not active",
            "sp1: nvme0 sleeps in PS3 (11 ms to wake) after 100 ms idle",
            "sp1: NVMe interrupt coalescing is on (nvme0=0x00000107)",
            *spark.wireless_warnings("sp1", facts(wifi_radio="enabled")),
            "sp1: cannot inspect spark-ds41f: permission denied at /var/run/docker.sock; add the SSH user to the docker group on sp1 (sudo usermod -aG docker $USER) and reconnect",
            "sp1: DKMS dgx-spark-fan-control is not installed for 6.17.0-1019-nvidia",
            "sp1: CPU governors differ from performance: ['schedutil']",
            "sp1: bluetooth.service enabled or running, though unused on a headless inference node",
            "sp1: nvidia-drm modeset is N, expected Y",
            "sp1: runtime image local/spark-ds41f-runtime:latest is not present",
            "sp2: serving container spark-ds41f is not running",
            "Kernel corrections (not executed):\n  sp1: sudo apt-get install ...",
        ]
        summary = spark.summarize_live_warnings(raw, "config/switched.local.json")
        self.assertEqual(len(summary), 13)
        expected = [
            ("install 64kb page kernel (sp1, sp2)", "sudo scripts/install-64k-kernel"),
            ("install memory-saver (sp1, sp2)", "scripts/install-memory-saver"),
            ("configure swap (sp1)", "sudo scripts/configure-swap"),
            ("configure nvme sleep settings (sp1)", "sudo scripts/configure-nvme-sleep"),
            ("disable nvme interrupt coalescing (sp1)", "sudo scripts/disable-nvme-coalescing"),
            ("management port off wireless (sp1)", "sudo nmcli radio wifi off"),
            ("configure docker permissions (sp1)", "sudo usermod -aG docker $USER"),
            ("install fan-control (sp1)", "scripts/install-fan-control"),
            ("set cpu governor to performance (sp1)", "sudo systemctl restart nv-cpu-governor.service"),
            ("disable idle desktop services and boot splash (sp1)", "scripts/host-recovery apply"),
            ("enable nvidia-drm modeset (sp1)", "sudo apt-get purge -y nvidia-drm-options-modeset0"),
            (
                "build and distribute runtime image (sp1)",
                "bin/spark build prepare && bin/spark --cluster-config config/switched.local.json build image --apply && bin/spark --cluster-config config/switched.local.json build distribute --apply",
            ),
            (
                "start serving container (sp2)",
                "bin/spark --cluster-config config/switched.local.json cluster start --apply",
            ),
        ]
        for line, (label, command) in zip(summary, expected, strict=True):
            self.assertIn(f"recommend: {label} -> run: ", line)
            self.assertIn(command, line)

    def test_wireless_warnings_detect_control_plane_on_wireless_interface(self) -> None:
        node = {"name": "sp1", "management_ip": "192.168.1.10"}
        env = {"GLOO_SOCKET_IFNAME": "wlp1s0"}
        warnings = spark.wireless_warnings(
            "sp1",
            facts(wifi_radio="disabled", wireless_ifaces="wlp1s0:192.168.1.10"),
            node=node,
            env=env,
        )
        self.assertEqual(len(warnings), 1)
        self.assertIn("control plane uses wireless interface wlp1s0", warnings[0])
        self.assertEqual(
            spark.wireless_warnings(
                "sp1",
                facts(wifi_radio="disabled", wireless_ifaces="wlp1s0:192.168.1.10"),
                node={**node, "control_ip": "192.168.100.10"},
                env={"GLOO_SOCKET_IFNAME": "enp1s0f0np0"},
            ),
            [],
        )


class IdentifierAlignmentTest(unittest.TestCase):
    def test_arm_notes_and_lock_identifiers_are_checked_and_synced(self) -> None:
        import copy

        lock = copy.deepcopy(spark.read_json("upstreams.lock.json"))
        manifest = copy.deepcopy(spark.read_json(lock["source_manifest"]))
        arm = spark.read_cluster("config/cluster.json", "tp4-ring")
        self.assertEqual(spark.source_identifier_problems(lock, manifest), [])
        self.assertEqual(spark.arm_note_problems(arm, lock, manifest), [])

        expected_head = manifest["vllm"]["patch_head"][:8]
        expected_tree = manifest["vllm"]["expected_tree"][:8]
        patches = spark.active_series_patches(ROOT / lock["sources"]["vllm"]["patch_series"])
        last_num = patches[-1].split("-", 1)[0]
        wrong_end = "0001" if last_num != "0001" else "0002"

        stale_arm = copy.deepcopy(arm)
        stale_arm["notes"] = (
            f"test arm at tp4-ring: vLLM 0001..{wrong_end} (patch head deadbeef, tree cafebabe)."
        )
        problems = spark.arm_note_problems(stale_arm, lock, manifest)
        self.assertEqual(len(problems), 3)
        self.assertTrue(any(f"patch head deadbeef, expected {expected_head}" in p for p in problems))
        self.assertTrue(any(f"vllm tree cafebabe, expected {expected_tree}" in p for p in problems))
        self.assertTrue(any(f"vLLM 0001..{wrong_end}" in p and f"ends at {last_num}" in p for p in problems))

        synced_notes = spark.sync_arm_notes(stale_arm["notes"], lock, manifest)
        self.assertIn(
            f"vLLM 0001..{last_num} (patch head {expected_head}, tree {expected_tree})",
            synced_notes,
        )
        stale_arm["notes"] = synced_notes
        self.assertEqual(spark.arm_note_problems(stale_arm, lock, manifest), [])

        stale_lock = copy.deepcopy(lock)
        stale_lock["sources"]["vllm"]["expected_tree"] = "cafebabe" + "0" * 32
        stale_manifest = copy.deepcopy(manifest)
        stale_manifest["vllm"]["patch_count"] = 999
        lock_problems = spark.source_identifier_problems(stale_lock, stale_manifest)
        self.assertTrue(any("lock expected_tree" in p for p in lock_problems))
        self.assertTrue(any("patch_count is 999" in p for p in lock_problems))


class QualifiedRecipeProblemsTest(unittest.TestCase):
    def _nodes(self, shape: str) -> dict:
        example_by_shape = {
            "tp4-ring": "config/examples/nodes-ring4.json",
            "tp4-switched": "config/examples/nodes-switched.json",
            "tp3-triangle": "config/nodes.example.json",
            "tp3-triangle-4k": "config/nodes.example.json",
            "tp3-switched": "config/examples/nodes-switched3.json",
            "tp5-switched": "config/examples/nodes-switched5.json",
            "tp6-switched": "config/examples/nodes-switched6.json",
            "tp7-switched": "config/examples/nodes-switched7.json",
            "tp8-switched": "config/examples/nodes-switched8.json",
            "pp2-tp2-ring": "config/examples/nodes-pp2-tp2.json",
            "pp2-tp2-switched": "config/examples/nodes-switched.json",
            "pp2-tp3-switched": "config/examples/nodes-switched6.json",
            "pp2-tp4-switched": "config/examples/nodes-switched8.json",
        }
        return spark.read_json(example_by_shape[shape])

    def test_canonical_production_profiles_and_dev_overlays_pass_cleanly(self) -> None:
        prod_lock = spark.read_json("upstreams.lock.json")
        for shape in (
            "tp4-ring", "tp4-switched", "tp3-triangle", "tp3-switched",
            "tp3-triangle-4k", "tp5-switched", "tp6-switched", "tp7-switched", "tp8-switched",
            "pp2-tp2-ring", "pp2-tp2-switched", "pp2-tp3-switched", "pp2-tp4-switched",
        ):
            with self.subTest(config="production", shape=shape):
                cluster = spark.read_cluster("config/cluster.json", shape)
                nodes = self._nodes(shape)
                self.assertEqual(spark.qualified_recipe_problems(cluster, nodes, prod_lock), [])
                dev = spark.cluster_recipe.overlay(
                    {"extends": {}, "set": {"environment": {"VLLM_SERVER_DEV_MODE": "1"}}},
                    cluster,
                )
                self.assertEqual(spark.qualified_recipe_problems(dev, nodes, prod_lock), [])

        # A site without the GLP file serves stock names without config-drift warnings.
        for shape in ("tp4-ring", "tp3-triangle"):
            with self.subTest(config="production without optional steering file", shape=shape):
                cluster = spark.cluster_recipe.without_glp(spark.read_cluster("config/cluster.json", shape))
                self.assertEqual(spark.qualified_recipe_problems(cluster, self._nodes(shape), prod_lock), [])

    def test_unset_or_wrong_l2_prefetch_budgets_warn_without_15_12_12_overlay(self) -> None:
        import copy

        prod_lock = spark.read_json("releases/spark-ds41f-1209/upstreams.lock.json")
        base_tp4 = spark.read_cluster("releases/spark-ds41f-1209/cluster.json", "tp4-ring")
        for k, v in (("VLLM_DS41_L2_PREFETCH_WO_MB", "15"),
                     ("VLLM_DS41_L2_PREFETCH_FFN_MB", "12"),
                     ("VLLM_DS41_L2_PREFETCH_NEXT_MB", "12")):
            base_tp4["environment"][k] = v
        nodes = self._nodes("tp4-ring")

        def legacy_patches(_upstreams: dict, repo: str) -> list[str]:
            return ["0781-l2pf.patch"] if repo == "vllm" else []

        with unittest.mock.patch.object(spark, "_series_patch_names", side_effect=legacy_patches):
            unset_tp4 = copy.deepcopy(base_tp4)
            for key in ("VLLM_DS41_L2_PREFETCH_WO_MB", "VLLM_DS41_L2_PREFETCH_FFN_MB", "VLLM_DS41_L2_PREFETCH_NEXT_MB"):
                unset_tp4["environment"].pop(key, None)
            warnings = spark.qualified_recipe_problems(unset_tp4, nodes, prod_lock)
            self.assertEqual(len(warnings), 3)
            self.assertTrue(all(isinstance(w, spark.Warn) for w in warnings))
            self.assertTrue(any("VLLM_DS41_L2_PREFETCH_WO_MB is unset" in w for w in warnings))

            stale_tp4 = copy.deepcopy(base_tp4)
            stale_tp4["environment"]["VLLM_DS41_L2_PREFETCH_WO_MB"] = "20"
            stale_tp4["environment"]["VLLM_DS41_L2_PREFETCH_FFN_MB"] = "16"
            stale_tp4["environment"]["VLLM_DS41_L2_PREFETCH_NEXT_MB"] = "20"
            warnings = spark.qualified_recipe_problems(stale_tp4, nodes, prod_lock)
            self.assertEqual(len(warnings), 3)
            self.assertTrue(any("VLLM_DS41_L2_PREFETCH_WO_MB='20', expected qualified '15'" in w for w in warnings))

            with unittest.mock.patch.object(spark, "_overlay_has_sane_l2_defaults", return_value=True):
                self.assertEqual(spark.qualified_recipe_problems(unset_tp4, nodes, prod_lock), [])

    def test_missing_or_wrong_wo_bands_and_roce_cutoff_warn(self) -> None:
        import copy

        prod_lock = spark.read_json("releases/spark-ds41f-1209/upstreams.lock.json")

        def legacy_patches(_upstreams: dict, repo: str) -> list[str]:
            return ["0806-wo-bands.patch"] if repo == "vllm" else (["0002-roce-cutoff.patch"] if repo == "sparknet" else [])

        with unittest.mock.patch.object(spark, "_series_patch_names", side_effect=legacy_patches):
            noband = spark.read_cluster("releases/spark-ds41f-1209/cluster.json", "tp4-ring")
            noband["environment"].pop("VLLM_DS41_L2_PREFETCH_WO_BANDS", None)
            warnings = spark.qualified_recipe_problems(noband, self._nodes("tp4-ring"), prod_lock)
            self.assertEqual(len(warnings), 1)
            self.assertIn("VLLM_DS41_L2_PREFETCH_WO_BANDS=None, expected qualified '17-32=10'", warnings[0])

            wrong_tp3 = spark.read_cluster("releases/spark-ds41f-1209/cluster.json", "tp3-switched")
            wrong_tp3["environment"]["VLLM_DS41_L2_PREFETCH_WO_BANDS"] = "17-32=10"
            wrong_tp3["environment"].pop("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES", None)
            warnings = spark.qualified_recipe_problems(wrong_tp3, self._nodes("tp3-switched"), prod_lock)
            self.assertEqual(len(warnings), 2)
            self.assertTrue(any("WO_BANDS='17-32=10', expected qualified '17-32=12'" in w for w in warnings))
            self.assertTrue(any("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=None, expected qualified '4194304'" in w for w in warnings))

            cur_lock = spark.read_json("upstreams.lock.json")
            wrong_tp4 = copy.deepcopy(spark.read_cluster("config/cluster.json", "tp4-ring"))
            wrong_tp4["environment"]["SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"] = "4194304"
            wrong_tp4["serve_args"] = wrong_tp4["serve_args"] + ["--disable-log-requests"]
            warnings = spark.qualified_recipe_problems(wrong_tp4, self._nodes("tp4-ring"), cur_lock)
            self.assertEqual(len(warnings), 2)
            self.assertTrue(any("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES='4194304', expected qualified '16777216'" in w for w in warnings))
            self.assertTrue(any("serve_args differ from qualified profile" in w for w in warnings))

        # sparknet >= 0.7.0 upstreams the poll-busy cutoff with 0 local patches.
        v070_lock = copy.deepcopy(spark.read_json("upstreams.lock.json"))
        v070_lock["sources"]["sparknet"]["version"] = "0.7.0"
        v070_lock["sources"]["sparknet"]["patch_series"] = None
        v070_lock["sources"]["sparknet"]["patch_count"] = 0
        wrong_tp4_v070 = copy.deepcopy(spark.read_cluster("config/cluster.json", "tp4-ring"))
        wrong_tp4_v070["environment"]["SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"] = "4194304"
        warnings = spark.qualified_recipe_problems(wrong_tp4_v070, self._nodes("tp4-ring"), v070_lock)
        self.assertTrue(any("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES='4194304', expected qualified '16777216'" in w for w in warnings))

    def test_profiler_arm_is_not_serve_args_drift(self) -> None:
        import copy

        prod_lock = spark.read_json("upstreams.lock.json")
        tp4 = spark.read_cluster("config/cluster.json", "tp4-ring")
        nodes = self._nodes("tp4-ring")
        self.assertEqual(spark.qualified_recipe_problems(tp4, nodes, prod_lock), [])
        profiled = copy.deepcopy(tp4)
        profiled["serve_args"] = profiled["serve_args"] + ["--profiler-config", '{"profiler": "torch"}']
        self.assertEqual(spark.qualified_recipe_problems(profiled, nodes, prod_lock), [])
        # Another argument beside it is still drift.
        profiled["serve_args"] = profiled["serve_args"] + ["--disable-log-requests"]
        warnings = spark.qualified_recipe_problems(profiled, nodes, prod_lock)
        self.assertEqual(len(warnings), 1)
        self.assertIn("serve_args differ from qualified profile", warnings[0])

    def test_typed_l2_prefetch_and_display_carveout_weights_checks(self) -> None:
        import copy

        c82_lock = spark.read_json("experiments/2026-10-26-spark-ds41f-candidate/candidate-82/upstreams.lock.json")
        tp4 = spark.read_cluster("experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4.json")
        tp3 = spark.read_cluster("experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp3.json")
        self.assertFalse(spark.carveout_weights_enabled(tp4))
        self.assertTrue(spark.carveout_weights_enabled(tp3))

        self.assertEqual(spark.qualified_recipe_problems(tp4, self._nodes("tp4-ring"), c82_lock), [])
        self.assertEqual(spark.qualified_recipe_problems(tp3, self._nodes("tp3-triangle"), c82_lock), [])

        # Site CED override updates --additional-config without causing qualified config drift.
        sited_tp4 = spark.cluster_recipe.with_site_settings(
            tp4, {"ced": {"replay_window": 256, "prefix_extend": True}}
        )
        self.assertEqual(spark.qualified_recipe_problems(sited_tp4, self._nodes("tp4-ring"), c82_lock), [])

        bad_l2 = spark.cluster_recipe.overlay(
            {"extends": {}, "set": {"l2_prefetch": {"wo_mb": 20, "wo_bands": "17-32=12"}}},
            tp4,
        )
        warnings = spark.qualified_recipe_problems(bad_l2, self._nodes("tp4-ring"), c82_lock)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("l2_prefetch.wo_mb=20, expected qualified 15" in w for w in warnings))
        self.assertTrue(any("l2_prefetch.wo_bands='17-32=12', expected qualified '17-32=10'" in w for w in warnings))

        bad_host = copy.deepcopy(tp4)
        bad_host["host"]["display_carveout_weights"] = "0"
        bad_host["host"]["roce_aux_efficiency_cores"] = "1"
        bad_host["distributed"]["master_addr"] = self._nodes("tp4-ring")["nodes"][0]["management_ip"]
        with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
            problems = spark.local_doctor(bad_host, self._nodes("tp4-ring"), c82_lock)
        self.assertIn("host.display_carveout_weights must be a boolean", problems)
        self.assertIn("host.roce_aux_efficiency_cores must be a boolean", problems)

        # Ring profiles that omit VLLM_ENABLE_PCIE_ALLREDUCE (vLLM default 0) pass local_doctor,
        # while an explicit non-zero override is still rejected.
        ring_tp4 = copy.deepcopy(tp4)
        ring_tp4["distributed"]["master_addr"] = self._nodes("tp4-ring")["nodes"][0]["management_ip"]
        with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
            ring_errors = [p for p in spark.local_doctor(ring_tp4, self._nodes("tp4-ring"), c82_lock) if not isinstance(p, spark.Warn)]
        self.assertEqual(ring_errors, [])
        ring_tp4["environment"]["VLLM_ENABLE_PCIE_ALLREDUCE"] = "1"
        with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
            bad_pcie = spark.local_doctor(ring_tp4, self._nodes("tp4-ring"), c82_lock)
        self.assertIn("oneshot-ring4 requires VLLM_ENABLE_PCIE_ALLREDUCE=0", bad_pcie)


class ArtifactDownloadTest(unittest.TestCase):
    def test_download_pinned_artifacts(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        base_1221 = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), "tp4-ring")
        self.assertIn("glp", base_1221)
        self.assertIn("lora", base_1221)
        base_stock = spark.cluster_recipe.without_lora(spark.cluster_recipe.without_glp(base_1221))
        downloaded: list[tuple[str, list[str]]] = []
        state = {"model_ok": False, "glp_ok": False}

        def fake_model_probs(_c, _n, node):
            return [] if state["model_ok"] else [f"{node['name']}: the model snapshot is missing: /m"]

        def fake_glp_probs(_c, _n, node):
            return [] if state["glp_ok"] else [f"{node['name']}: GLP steering file is missing"]

        def fake_ssh(_nodes, _node, *cmd):
            if cmd[:2] in (("test", "-f"), ("test", "-e"), ("python3", "-c")):
                return subprocess.CompletedProcess(cmd, 0 if state["glp_ok"] else 2, "", "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        def fake_dl(_c, _n, node, hf_args, *, min_free_gib, label):
            downloaded.append((node["name"], list(hf_args)))
            joined = " ".join(hf_args)
            if "GLP-27" in joined:
                state["glp_ok"] = True
            elif "DeepSeek-V4.1-Flash-" in joined:
                state["model_ok"] = True
            return None

        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", side_effect=fake_model_probs),
            mock.patch.object(spark, "node_glp_problems", side_effect=fake_glp_probs),
            mock.patch.object(spark, "run_ssh", side_effect=fake_ssh),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
        ):
            problems = spark.download_pinned_artifacts(base_glp, single_node)
        self.assertEqual(problems, [])
        self.assertEqual(len(downloaded), 2)
        self.assertIn("deepseek-ai/DeepSeek-V4.1-Flash-1017", downloaded[0][1])
        self.assertIn("msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5", downloaded[1][1])

        # Without a ``glp`` block (config/cluster.json), only the configured 1214 snapshot is downloaded/verified.
        self.assertNotIn("glp", base_stock)
        downloaded.clear()
        state["model_ok"] = False
        state["glp_ok"] = False
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", side_effect=fake_model_probs),
            mock.patch.object(spark, "node_glp_problems", side_effect=fake_glp_probs),
            mock.patch.object(spark, "run_ssh", side_effect=fake_ssh),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
        ):
            problems = spark.download_pinned_artifacts(base_stock, single_node)
        self.assertEqual(problems, [])
        self.assertEqual(len(downloaded), 1)
        self.assertIn("deepseek-ai/DeepSeek-V4.1-Flash-1214", downloaded[0][1])

    def test_run_node_hf_download_container_fallback_sets_hf_entrypoint(self) -> None:
        import subprocess
        from unittest import mock

        cluster = {"container": {"image": "spark-ds41f:candidate-82"}, "host": {"home": "/home/swank"}}
        nodes = {"ssh_user": "swank", "nodes": [{"name": "dgx2", "rank": 1}]}
        captured_scripts: list[str] = []

        def fake_remote_shell(_nodes, _node, script):
            captured_scripts.append(script)
            return subprocess.CompletedProcess(["ssh"], 0, "", "")

        with (
            mock.patch.object(spark, "_node_free_gib", return_value=500.0),
            mock.patch.object(spark, "remote_shell", side_effect=fake_remote_shell),
        ):
            err = spark._run_node_hf_download(
                cluster,
                nodes,
                nodes["nodes"][0],
                ["hf", "download", "deepseek-ai/DeepSeek-V4.1-Flash-1214", "--revision", "deadbeef"],
                min_free_gib=220.0,
                label="model (v41-flash-1214)",
            )
        self.assertIsNone(err)
        self.assertEqual(len(captured_scripts), 1)
        self.assertIn(
            "--entrypoint hf spark-ds41f:candidate-82 download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision deadbeef",
            captured_scripts[0],
        )
        self.assertNotIn("spark-ds41f:candidate-82 hf download", captured_scripts[0])

    def test_download_pinned_artifacts_warns_when_optional_glp_download_fails(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp3-triangle")
        tp3_nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True},
                {"name": "dgx2", "rank": 1},
                {"name": "dgx3", "rank": 2},
            ],
        }
        model_ok: set[str] = set()

        def fake_dl(_c, _n, node, _hf_args, *, min_free_gib, label):
            if label.startswith("model"):
                model_ok.add(node["name"])
                return None
            return f"{node['name']}: failed to download {label}: 403 Access denied. This repository requires approval"

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(
                spark,
                "node_model_problems",
                side_effect=lambda _c, _n, node: [] if node["name"] in model_ok else [f"{node['name']}: missing model"],
            ),
            mock.patch.object(
                spark,
                "node_glp_problems",
                side_effect=lambda _c, _n, node: [f"{node['name']}: GLP steering file is missing or unreadable: /glp"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 2, "", ""),
            ),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
        ):
            findings = spark.download_pinned_artifacts(base_glp, tp3_nodes)
        self.assertEqual(model_ok, {"dgx1", "dgx2", "dgx3"})
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 3)
        for warning in warnings:
            self.assertIn("GLP steering is optional", warning)
            self.assertIn("Responsible Use Agreement", warning)
            self.assertIn("hf auth login", warning)
        self.assertEqual(spark.report_doctor(errors, warnings, live=False), 0)

    def test_run_node_hf_download_explains_gated_repo_traceback(self) -> None:
        import subprocess
        from unittest import mock

        cluster = {"container": {"image": "spark-ds41f:1221"}, "host": {"home": "/home/swank"}}
        nodes = {"ssh_user": "swank", "nodes": [{"name": "dgx2", "rank": 1}]}
        gated_stderr = (
            "Traceback (most recent call last):\n"
            "  File \"/usr/lib/hf.py\", line 10, in <module>\n"
            "huggingface_hub.errors.GatedRepoError: 401 Client Error.\n"
            "Cannot access gated repo for url https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/resolve/55159143/glp.gguf.\n"
            "Access to model msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40 is restricted. Please log in.\n"
            "  raise GatedRepoError(message, response)\n"
        )
        with (
            mock.patch.object(spark, "_node_free_gib", return_value=500.0),
            mock.patch.object(
                spark,
                "remote_shell",
                return_value=subprocess.CompletedProcess(["ssh"], 1, "", gated_stderr),
            ),
        ):
            err = spark._run_node_hf_download(
                cluster,
                nodes,
                nodes["nodes"][0],
                [
                    "hf",
                    "download",
                    "msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40",
                    "glp.dsv41-flash-1214-GLP-40-L1-39.gguf",
                    "--revision",
                    "551591433fca0920816fa1b7508518a468fa4f03",
                ],
                min_free_gib=1.0,
                label="GLP vector (glp.dsv41-flash-1214-GLP-40-L1-39.gguf)",
            )
        assert err is not None
        self.assertIn("GatedRepoError", err)
        self.assertIn("Responsible Use Agreement", err)
        self.assertIn("https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40", err)
        self.assertIn("hf auth login", err)

    def test_download_pinned_artifacts_copies_verified_glp_from_head_to_unauthenticated_peer(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), "tp4-ring")
        base_glp = spark.cluster_recipe.without_lora(base_glp)
        two_nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True},
                {"name": "dgx2", "rank": 1},
            ],
        }
        has_glp = {"dgx1"}

        def fake_glp_probs(_c, _n, node):
            if node["name"] in has_glp:
                return []
            return [f"{node['name']}: GLP steering file is missing or unreadable: /glp"]

        def fake_dl(_c, _n, node, _hf_args, *, min_free_gib, label):
            return f"{node['name']}: failed to download {label}: 401 Client Error: GatedRepo"

        def fake_copy(_c, _n, src, dst, _repo):
            if src["name"] == "dgx1":
                has_glp.add(dst["name"])
                return True
            return False

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_glp_problems", side_effect=fake_glp_probs),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 2, "", ""),
            ),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
            mock.patch.object(spark, "_copy_hf_repo_from_peer", side_effect=fake_copy),
        ):
            findings = spark.download_pinned_artifacts(base_glp, two_nodes)
        self.assertEqual(findings, [])
        self.assertEqual(has_glp, {"dgx1", "dgx2"})

    def test_hf_gate_checks_distinguish_unaccepted_agreement_no_token_and_authorized(self) -> None:
        import subprocess
        from unittest import mock

        cluster = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), "tp4-ring")
        nodes = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True, "management_ip": "10.0.1.71"}]}

        # 1. Logged in (has_token=True), Responsible Use Agreement NOT clicked (HTTP 403 GatedRepo):
        #    download_pinned_artifacts skips spawning hf download and warns to tick the agreement.
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_lora_problems", return_value=[]),
            mock.patch.object(
                spark,
                "node_glp_problems",
                return_value=["dgx1: GLP steering file is missing or unreadable: /glp"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 2, "", ""),
            ),
            mock.patch.object(
                spark,
                "probe_hf_repo_gate",
                return_value={
                    "status": "agreement_not_accepted",
                    "http_status": 403,
                    "has_token": True,
                    "error_code": "GatedRepo",
                },
            ),
            mock.patch.object(
                spark,
                "_run_node_hf_download",
                side_effect=AssertionError("hf download must not run when gate agreement is unaccepted"),
            ),
        ):
            findings = spark.download_pinned_artifacts(cluster, nodes)
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("logged in, but the gated agreement", warnings[0])
        self.assertIn("Responsible Use Agreement", warnings[0])
        self.assertIn("https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40", warnings[0])

        # 2. Explicit check_pinned_hf_gates (--check-gates) reports model+LoRA OK and warns on unclicked GLP gate.
        def fake_gate(_c, _n, _node, repo):
            if "msuiche" in repo:
                return {"status": "agreement_not_accepted", "http_status": 403, "has_token": True}
            return {"status": "authorized", "http_status": 200, "has_token": True}

        buf = io.StringIO()
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 0, "", ""),
            ),
            mock.patch.object(spark, "probe_hf_repo_gate", side_effect=fake_gate),
            contextlib.redirect_stdout(buf),
        ):
            gate_findings = spark.check_pinned_hf_gates(cluster, nodes)
        gate_errors, gate_warnings = spark.split_findings(gate_findings)
        self.assertEqual(gate_errors, [])
        self.assertEqual(len(gate_warnings), 1)
        self.assertIn("logged in, but the gated agreement", gate_warnings[0])
        self.assertIn("Hugging Face gate OK for model", buf.getvalue())
        self.assertIn("Hugging Face gate OK for LoRA adapter", buf.getvalue())

        # 3. Missing token (no_token) vs rejected token (invalid_token) messages.
        no_tok = spark.format_hf_gate_problem(
            "dgx1", "msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40", "GLP vector",
            {"status": "no_token", "http_status": 401, "has_token": False},
        )
        assert no_tok is not None
        self.assertIn("no Hugging Face token is configured on dgx1", no_tok)
        bad_tok = spark.format_hf_gate_problem(
            "dgx1", "msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40", "GLP vector",
            {"status": "invalid_token", "http_status": 401, "has_token": True},
        )
        assert bad_tok is not None
        self.assertIn("was rejected (HTTP 401)", bad_tok)

    def test_download_pinned_artifacts_errors_on_glp_sha256_mismatch(self) -> None:
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        downloaded: list[list[str]] = []

        def fake_dl(_c, _n, _node, hf_args, *, min_free_gib, label):
            downloaded.append(list(hf_args))
            return None

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(
                spark,
                "node_glp_problems",
                return_value=["dgx1: /glp has sha256 deadbeef, expected 24e97d41"],
            ),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
        ):
            findings = spark.download_pinned_artifacts(base_glp, single_node)
        self.assertEqual(downloaded, [])
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(len(errors), 1)
        self.assertEqual(warnings, [])
        self.assertEqual(spark.report_doctor(errors, warnings, live=False), 1)

    def test_download_pinned_artifacts_errors_on_glp_ssh_and_reader_failures(self) -> None:
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        for finding in (
            "dgx1: cannot check the GLP steering file: ssh timeout",
            "dgx1: img cannot read the GLP steering file /glp: bad header",
        ):
            downloaded: list[list[str]] = []
            with (
                mock.patch.object(spark, "site_node_problems", return_value=[]),
                mock.patch.object(spark, "node_model_problems", return_value=[]),
                mock.patch.object(spark, "node_glp_problems", return_value=[finding]),
                mock.patch.object(
                    spark,
                    "_run_node_hf_download",
                    side_effect=lambda *_a, **_kw: downloaded.append(["called"]) or None,
                ),
            ):
                findings = spark.download_pinned_artifacts(base_glp, single_node)
            self.assertEqual(downloaded, [])
            errors, warnings = spark.split_findings(findings)
            self.assertEqual(errors, [finding])
            self.assertEqual(warnings, [])

    def test_download_pinned_artifacts_errors_when_downloaded_glp_is_corrupt(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        state = {"downloaded": False}

        def fake_dl(_c, _n, _node, _hf_args, *, min_free_gib, label):
            state["downloaded"] = True
            return None

        def fake_glp_probs(_c, _n, _node):
            if not state["downloaded"]:
                return ["dgx1: GLP steering file is missing or unreadable: /glp; run hf"]
            return ["dgx1: GLP steering file /glp has sha256 deadbeef, not glp.sha256 24e97d41"]

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_glp_problems", side_effect=fake_glp_probs),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 2, "", ""),
            ),
            mock.patch.object(spark, "_run_node_hf_download", side_effect=fake_dl),
        ):
            findings = spark.download_pinned_artifacts(base_glp, single_node)
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(len(errors), 1)
        self.assertIn("has sha256 deadbeef", errors[0])
        self.assertEqual(warnings, [])

    def test_download_pinned_artifacts_errors_on_existing_unreadable_glp(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        downloaded: list[list[str]] = []

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(
                spark,
                "node_glp_problems",
                return_value=["dgx1: GLP steering file is missing or unreadable: /glp"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 0, "", ""),
            ),
            mock.patch.object(
                spark,
                "_run_node_hf_download",
                side_effect=lambda *_a, **_kw: downloaded.append(["called"]) or None,
            ),
        ):
            findings = spark.download_pinned_artifacts(base_glp, single_node)
        self.assertEqual(downloaded, [])
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(len(errors), 1)
        self.assertEqual(warnings, [])
        self.assertEqual(spark.report_doctor(errors, warnings, live=False), 1)

    def test_download_pinned_artifacts_errors_on_inaccessible_glp_parent(self) -> None:
        import subprocess
        from unittest import mock

        base_glp = spark.cluster_recipe.resolve(spark.read_json("releases/spark-ds41f-1209/cluster.json"), "tp4-ring")
        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        downloaded: list[list[str]] = []

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(
                spark,
                "node_glp_problems",
                return_value=["dgx1: GLP steering file is missing or unreadable: /glp"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                side_effect=lambda _n, _node, *cmd: subprocess.CompletedProcess(cmd, 3, "", ""),
            ),
            mock.patch.object(
                spark,
                "_run_node_hf_download",
                side_effect=lambda *_a, **_kw: downloaded.append(["called"]) or None,
            ),
        ):
            findings = spark.download_pinned_artifacts(base_glp, single_node)
        self.assertEqual(downloaded, [])
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(len(errors), 1)
        self.assertEqual(warnings, [])
        self.assertEqual(spark.report_doctor(errors, warnings, live=False), 1)


class LoRADoctorTest(unittest.TestCase):
    """LoRA / ultra block validation, container validator command, host checks, and --download."""

    REV = "51d564197d509291d07c404eba56d9143664ee7b"
    PINNED_SHA = "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1"
    IMAGE = "spark-ds41f:exp-ultra-model-selector-r1"

    def _cluster_with_lora(self, lora_cfg: dict, *, with_glp: bool = False, with_lite: bool = True) -> dict:
        base = spark.read_cluster("experiments/2026-12-20-ultra-model-selector/tp4.json")
        if not with_lite:
            base = spark.cluster_recipe.without_lite(base)
        sets: dict[str, object] = {"lora": lora_cfg}
        if with_glp:
            sets["glp"] = {
                "served_model_name": "deepseek-v4.1-flash-weightless",
                "repo": "example-org/ds41-glp",
                "revision": "a" * 40,
                "file": "vector.gguf",
                "sha256": "c" * 64,
            }
        cluster = spark.cluster_recipe.overlay({"extends": {}, "set": sets}, base)
        cluster["host"]["home"] = "/home/swank"
        return cluster

    def test_lora_problems_validates_fields_ordering_and_handwritten_env(self) -> None:
        import copy

        local = self._cluster_with_lora(
            {
                "served_model_name": "deepseek-v4.1-flash-ultra",
                "path": "{home}/adapters/clean",
                "generation_defaults": {"temperature": 0.5, "top_p": 0.9},
            },
            with_glp=True,
            with_lite=True,
        )
        self.assertEqual(spark.lora_problems(local), [])

        hf = self._cluster_with_lora(
            {
                "served_model_name": "deepseek-v4.1-flash-ultra",
                "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2",
                "revision": self.REV,
                "sha256": self.PINNED_SHA,
            }
        )
        self.assertEqual(spark.lora_problems(hf), [])

        # Without a lora block, stock profile passes, but hand-written env or /lora mount fails.
        stock = spark.cluster_recipe.without_lora(hf)
        self.assertEqual(spark.lora_problems(stock), [])
        stock["environment"]["VLLM_DS41_LORA_DIR"] = "/lora"
        self.assertIn("without a lora block", spark.lora_problems(stock)[0])
        stock["environment"].pop("VLLM_DS41_LORA_DIR")
        stock["container"]["mounts"].append(["/host/lora", "/lora", "ro"])
        self.assertIn("without a lora block", spark.lora_problems(stock)[0])

        # Wrong ordering relative to stock, glp, or lite is reported.
        bad_order = copy.deepcopy(local)
        args = bad_order["serve_args"]
        at = args.index("--served-model-name") + 1
        args[at : at + 4] = [
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-ultra",
            "deepseek-v4.1-flash-weightless",
            "deepseek-v4.1-flash-lite",
        ]
        self.assertIn("must follow glp.served_model_name", spark.lora_problems(bad_order)[0])

        args[at : at + 4] = [
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-weightless",
            "deepseek-v4.1-flash-ultra",
            "deepseek-v4.1-flash-lite",
        ]
        self.assertIn("must follow lite.served_model_name", spark.lora_problems(bad_order)[0])

        args[at : at + 4] = [
            "deepseek-v4.1-flash-ultra",
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash-weightless",
            "deepseek-v4.1-flash-lite",
        ]
        self.assertIn("after the stock name", spark.lora_problems(bad_order)[0])

        # Malformed repo/revision/sha256.
        bad_fields = copy.deepcopy(hf)
        bad_fields["lora"].update(repo="no-slash", revision="not-hex", sha256="bad-sha")
        problems = spark.lora_problems(bad_fields)
        self.assertTrue(any("lora.repo" in p for p in problems))
        self.assertTrue(any("lora.revision" in p for p in problems))
        self.assertTrue(any("lora.sha256" in p for p in problems))

    def test_node_lora_problems_verifies_pinned_sha256_and_downloads(self) -> None:
        import contextlib
        import io
        import subprocess
        from unittest import mock

        cluster = self._cluster_with_lora(
            {
                "served_model_name": "deepseek-v4.1-flash-ultra",
                "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2",
                "revision": self.REV,
                "sha256": self.PINNED_SHA,
            }
        )
        expected_hub = "/home/swank/.cache/huggingface/hub"
        expected_rel = f"models--JordiHugging--DeepSeek-V4.1-Flash-1214-TinyERC2/snapshots/{self.REV}"
        expected_dir = f"{expected_hub}/{expected_rel}"
        expected_weights = f"{expected_dir}/adapter_model.safetensors"
        cmd = spark.lora_reader_command(cluster, expected_dir)
        self.assertEqual(
            cmd,
            [
                "docker", "run", "--rm", "--pull=never", "--network=none",
                "--entrypoint=/usr/bin/timeout",
                "--volume", f"{expected_hub}:/lora:ro",
                self.IMAGE,
                "--signal=TERM", "--kill-after=10s", "120s",
                "python3", "-m", "spark_ds41.model.lora", f"/lora/{expected_rel}",
            ],
        )

        calls: list[tuple[str, ...]] = []

        def good_ssh(_nodes, _node, *argv):
            calls.append(argv)
            if argv[0] == "sha256sum":
                return subprocess.CompletedProcess(argv, 0, f"{self.PINNED_SHA}  {expected_weights}\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with mock.patch.object(spark, "run_ssh", good_ssh):
            self.assertEqual(spark.node_lora_problems(cluster, {}, {"name": "dgx1", "head": True}), [])
            self.assertEqual(
                calls,
                [("test", "-d", expected_dir), ("sha256sum", expected_weights), tuple(cmd)],
            )
            calls.clear()
            self.assertEqual(spark.node_lora_problems(cluster, {}, {"name": "dgx2", "head": False}), [])
            self.assertEqual(
                calls,
                [("test", "-d", expected_dir), ("sha256sum", expected_weights)],
            )

        # Mismatched sha256 on any rank is a hard error and download_pinned_artifacts refuses to overwrite it.
        wrong_sha = "0" * 64

        def mismatch_ssh(_nodes, _node, *argv):
            if argv[0] == "test":
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[0] == "sha256sum":
                return subprocess.CompletedProcess(argv, 0, f"{wrong_sha}  {expected_weights}\n", "")
            raise AssertionError("reader should not run after sha256 mismatch")

        with mock.patch.object(spark, "run_ssh", mismatch_ssh):
            probs = spark.node_lora_problems(cluster, {}, {"name": "dgx2", "head": False})
            self.assertEqual(len(probs), 1)
            self.assertIn(f"has sha256 {wrong_sha}, not lora.sha256 {self.PINNED_SHA}", probs[0])
            self.assertIn(f"remove {expected_dir} and run hf download", probs[0])

        single_node = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_glp_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", mismatch_ssh),
            mock.patch.object(
                spark, "_run_node_hf_download", side_effect=AssertionError("must not download on sha256 mismatch")
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            dl_probs = spark.download_pinned_artifacts(cluster, single_node)
        self.assertEqual(len(dl_probs), 1)
        self.assertIn(f"has sha256 {wrong_sha}", dl_probs[0])

        # Missing adapter directory triggers hf download and verifies cleanly afterward.
        state = {"present": False}
        downloaded: list[list[str]] = []

        def dl_ssh(_nodes, _node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 0 if state["present"] else 1, "", "")
            if argv[0] == "sha256sum":
                return subprocess.CompletedProcess(argv, 0, f"{self.PINNED_SHA}  {expected_weights}\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        def fake_dl(_c, _n, _node, hf_args, *, min_free_gib, label):
            downloaded.append(list(hf_args))
            state["present"] = True
            return None

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_glp_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", dl_ssh),
            mock.patch.object(spark, "_run_node_hf_download", fake_dl),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(spark.download_pinned_artifacts(cluster, single_node), [])
        self.assertEqual(
            downloaded,
            [["hf", "download", "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2", "--revision", self.REV]],
        )

        # Failed download of an absent optional LoRA downgrades to Warn (matching GLP).
        def absent_ssh(_nodes, _node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 1, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", return_value=[]),
            mock.patch.object(spark, "node_glp_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", absent_ssh),
            mock.patch.object(
                spark, "_run_node_hf_download", return_value="dgx1: failed to download LoRA adapter: offline"
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            warn_findings = spark.download_pinned_artifacts(cluster, single_node)
        self.assertEqual(len(warn_findings), 1)
        self.assertIsInstance(warn_findings[0], spark.Warn)
        self.assertIn("LoRA adapter is optional", warn_findings[0])

    def test_multi_lora_live_doctor_partial_degradation_and_both_missing(self) -> None:
        import json
        import subprocess
        from unittest import mock

        base = spark.read_cluster("experiments/2026-12-20-ultra-model-selector/tp4.json")
        cluster = spark.cluster_recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-ultra",
                            "path": "{home}/lora/ultra",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "{home}/lora/uncensored",
                        },
                    ]
                },
            },
            base,
        )
        nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True},
                {"name": "dgx2", "rank": 1, "head": False},
            ],
        }

        # Case 1: Only uncensored was loaded at startup (ultra was absent).
        degraded_env = json.dumps([
            "VLLM_DS41_LORAS=" + json.dumps([
                {"model": "deepseek-v4.1-flash-uncensored", "dir": "/lora/0"}
            ])
        ])

        def partial_inspect(_nodes, _node, *argv):
            return subprocess.CompletedProcess(argv, 0, f"true {degraded_env}\n", "")

        with mock.patch.object(spark, "run_ssh", partial_inspect):
            self.assertEqual(
                spark.engine_loaded_lora_names(cluster, nodes),
                {"deepseek-v4.1-flash-uncensored"},
            )

        # Case 1b: One rank fails inspection -> indeterminate (None), never fake consensus.
        def one_unreachable(_nodes, node, *argv):
            if node["name"] == "dgx2":
                return subprocess.CompletedProcess(argv, 255, "", "ssh failed")
            return subprocess.CompletedProcess(argv, 0, f"true {degraded_env}\n", "")

        with mock.patch.object(spark, "run_ssh", one_unreachable):
            self.assertIsNone(spark.engine_loaded_lora_names(cluster, nodes))

        # Distinct current vs next-start surviving endpoint lists in lora_without_dir.
        msg = spark.lora_without_dir(
            cluster,
            "/home/swank/lora/uncensored",
            ["dgx1"],
            entry=cluster["loras"][1],
            remaining_names=["deepseek-v4.1-flash", "deepseek-v4.1-flash-lite"],
            next_remaining_names=["deepseek-v4.1-flash"],
        )
        self.assertIn("served beside deepseek-v4.1-flash, deepseek-v4.1-flash-lite", msg)
        self.assertIn("next start would serve deepseek-v4.1-flash only", msg)

        # Case 2: Both adapters missing on disk -> neither warning claims the other is still served.
        def both_absent_ssh(_nodes, _node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 1, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with mock.patch.object(spark, "run_ssh", both_absent_ssh):
            served, warnings = spark.without_missing_lora(cluster, nodes)
        self.assertEqual(len(warnings), 2)
        self.assertEqual(
            spark.served_model_names(served),
            [
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-weightless",
                "deepseek-v4.1-flash-lite",
            ],
        )
        for warning in warnings:
            self.assertNotIn("deepseek-v4.1-flash-ultra, deepseek-v4.1-flash-uncensored", warning)
            self.assertIn(
                "the cluster serves deepseek-v4.1-flash, deepseek-v4.1-flash-weightless, deepseek-v4.1-flash-lite only",
                warning,
            )

        # Case 3: Malformed or contradictory VLLM_DS41_LORAS returns None (indeterminate), never empty set.
        for bad_vars in (
            ["VLLM_DS41_LORAS={not-json"],
            ["VLLM_DS41_LORAS=[]"],
            [
                "VLLM_DS41_LORAS=" + json.dumps([{"model": "deepseek-v4.1-flash-uncensored", "dir": "/lora/0"}]),
                "VLLM_DS41_LORA_MODEL=rogue",
            ],
            [
                "VLLM_DS41_LORAS=" + json.dumps([{"model": "deepseek-v4.1-flash-uncensored", "dir": "   "}]),
            ],
            [
                "VLLM_DS41_LORAS=" + json.dumps([{"model": "deepseek-v4.1-flash-uncensored", "dir": "/lora/0", "extra": 1}]),
            ],
            [
                "VLLM_DS41_LORAS=" + json.dumps(
                    [{"model": "deepseek-v4.1-flash-uncensored", "dir": "/lora/0", "generation_defaults": {"temperature": -1}}]
                ),
            ],
        ):
            bad_env = json.dumps(bad_vars)
            with mock.patch.object(
                spark,
                "run_ssh",
                lambda _nodes, _node, *argv, payload=bad_env: subprocess.CompletedProcess(
                    argv, 0, f"true {payload}\n", ""
                ),
            ):
                self.assertIsNone(spark.engine_loaded_lora_names(cluster, nodes), bad_vars)

    def test_local_doctor_binds_loras_list_to_multi_lora_image_capability(self) -> None:
        import copy

        base = spark.read_cluster("experiments/2026-12-20-ultra-model-selector/tp4.json")
        nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True, "address": "192.0.2.1", "roce_address": "198.51.100.1"},
                {"name": "dgx2", "rank": 1, "head": False, "address": "192.0.2.2", "roce_address": "198.51.100.2"},
                {"name": "dgx3", "rank": 2, "head": False, "address": "192.0.2.3", "roce_address": "198.51.100.3"},
                {"name": "dgx4", "rank": 3, "head": False, "address": "192.0.2.4", "roce_address": "198.51.100.4"},
            ],
        }
        base_upstreams = spark.read_json(base["upstreams_config"])
        list_on_legacy = spark.cluster_recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-ultra",
                            "path": "{home}/lora/ultra",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "{home}/lora/uncensored",
                        },
                    ]
                },
            },
            base,
        )
        legacy_problems = spark.local_doctor(list_on_legacy, nodes, base_upstreams)
        self.assertTrue(
            any(spark.MULTI_LORA_CAPABILITY in str(p) for p in legacy_problems),
            legacy_problems,
        )

        # Multi-LoRA profile with matching lock/manifest passes capability & tree checks,
        # while inheriting an older vllm.tree label fails closed.
        ml_tp4 = spark.read_cluster("experiments/2026-12-22-multi-lora/tp4.json")
        ml_upstreams = spark.read_json(ml_tp4["upstreams_config"])
        ml_problems = spark.local_doctor(ml_tp4, nodes, ml_upstreams)
        self.assertFalse(
            any(
                spark.MULTI_LORA_CAPABILITY in str(p)
                or "multi-LoRA source manifest" in str(p)
                for p in ml_problems
            ),
            ml_problems,
        )

        stale_label = copy.deepcopy(ml_tp4)
        stale_label["container"]["expected_labels"]["local.spark-ds41f.vllm.tree"] = "0" * 40
        stale_problems = spark.local_doctor(stale_label, nodes, ml_upstreams)
        self.assertTrue(
            any("vllm image tree does not match its multi-LoRA source manifest" in str(p) for p in stale_problems),
            stale_problems,
        )

    def test_live_doctor_multi_lora_restored_unloaded_and_transient_inspect_failure(self) -> None:
        import json
        import subprocess
        from unittest import mock

        base = spark.read_cluster("experiments/2026-12-22-multi-lora/tp4.json")
        profile = spark.cluster_recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-ultra",
                            "path": "{home}/lora/ultra",
                        },
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "{home}/lora/uncensored",
                        },
                    ]
                },
            },
            base,
        )
        nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True, "management_ip": "192.0.2.1", "roce_address": "198.51.100.1"},
                {"name": "dgx2", "rank": 1, "head": False, "management_ip": "192.0.2.2", "roce_address": "198.51.100.2"},
            ],
        }
        # Running engine started when ultra (A) was absent, so it runs uncensored (B) only.
        b_only = spark.cluster_recipe.without_lora(
            profile, drop_names={"deepseek-v4.1-flash-ultra"}
        )

        def make_inspection(node: dict) -> str:
            env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(b_only, node).items())]
            return json.dumps(
                [
                    {
                        "State": {"Running": True},
                        "Image": "sha256:img-ml",
                        "Config": {
                            "Image": profile["container"]["image"],
                            "Cmd": spark.expected_command(b_only, node),
                            "Env": env_list,
                        },
                        "HostConfig": {
                            "Binds": list(spark.expected_binds(b_only)),
                            "CpusetCpus": "",
                        },
                    }
                ]
            )

        def make_image_meta() -> dict:
            return {
                "Id": "sha256:img-ml",
                "Config": {
                    "Env": [],
                    "Labels": dict(profile["container"]["expected_labels"]),
                },
            }

        # Scenario A: A restored on disk while B went missing (engine still runs B only).
        # Doctor must drop A from `serving`, not claim B is served beside A, and report 0 drift errors.
        def scenario_a_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                # A exists (0), B missing (1).
                return subprocess.CompletedProcess(
                    argv, 1 if "uncensored" in argv[2] else 0, "", ""
                )
            if argv[:3] == ("docker", "inspect", "--format"):
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(b_only, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                return subprocess.CompletedProcess(argv, 0, make_inspection(node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_a_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_a = spark.live_doctor(profile, nodes)
        errors_a, warnings_a = spark.split_findings(findings_a)
        self.assertEqual(errors_a, [], f"unexpected drift errors: {errors_a}")
        b_warnings = [w for w in warnings_a if "deepseek-v4.1-flash-uncensored" in w]
        self.assertEqual(len(b_warnings), 1, warnings_a)
        self.assertNotIn("served beside deepseek-v4.1-flash, deepseek-v4.1-flash-weightless, deepseek-v4.1-flash-lite, deepseek-v4.1-flash-ultra", b_warnings[0])
        self.assertIn("next start would serve", b_warnings[0])
        self.assertIn("deepseek-v4.1-flash-ultra", b_warnings[0])

        # Scenario B: Initial engine_loaded_lora_names fails transiently on dgx2 (loaded_names=None),
        # while later docker inspect succeeds on B-only containers -> 0 false drift errors.
        inspect_calls = {"format": 0}

        def scenario_b_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                # A still absent on disk (matches running B-only cluster).
                return subprocess.CompletedProcess(
                    argv, 1 if "ultra" in argv[2] else 0, "", ""
                )
            if argv[:3] == ("docker", "inspect", "--format"):
                inspect_calls["format"] += 1
                if node["name"] == "dgx2":
                    return subprocess.CompletedProcess(argv, 255, "", "transient ssh error")
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(b_only, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                return subprocess.CompletedProcess(argv, 0, make_inspection(node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_b_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_b = spark.live_doctor(profile, nodes)
        errors_b, warnings_b = spark.split_findings(findings_b)
        self.assertEqual(errors_b, [], f"transient inspect failure caused false drift errors: {errors_b}")
        self.assertTrue(
            any("cannot verify which LoRA adapters are loaded" in w for w in warnings_b),
            warnings_b,
        )

        # Scenario C: Last missing adapter (A) is restored on disk while engine still runs B-only
        # without restarting -> 0 drift errors and 1 warning telling operator to restart.
        def scenario_c_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(b_only, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                return subprocess.CompletedProcess(argv, 0, make_inspection(node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_c_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_c = spark.live_doctor(profile, nodes)
        errors_c, warnings_c = spark.split_findings(findings_c)
        self.assertEqual(errors_c, [], f"restoring last adapter caused false drift: {errors_c}")
        self.assertTrue(
            any("deepseek-v4.1-flash-ultra" in w and "restart" in w for w in warnings_c),
            warnings_c,
        )

        # Scenario D: Rogue adapter inherited from image Config.Env when both configured adapters
        # are absent (even targeting the stock model name) MUST emit hard errors.
        none_loaded = spark.cluster_recipe.without_lora(
            profile,
            drop_names={"deepseek-v4.1-flash-ultra", "deepseek-v4.1-flash-uncensored"},
        )
        rogue_env_entry = "VLLM_DS41_LORAS=" + json.dumps(
            [{"model": "deepseek-v4.1-flash", "dir": "/rogue/0"}]
        )

        def make_rogue_inspection(node: dict) -> str:
            env_list = [
                f"{k}={v}" for k, v in sorted(spark.expected_environment(none_loaded, node).items())
            ] + [rogue_env_entry]
            return json.dumps(
                [
                    {
                        "State": {"Running": True},
                        "Image": "sha256:img-ml",
                        "Config": {
                            "Image": profile["container"]["image"],
                            "Cmd": spark.expected_command(none_loaded, node),
                            "Env": env_list,
                        },
                        "HostConfig": {
                            "Binds": list(spark.expected_binds(none_loaded)),
                            "CpusetCpus": "",
                        },
                    }
                ]
            )

        def make_rogue_image_meta() -> dict:
            meta = make_image_meta()
            meta["Config"]["Env"] = [rogue_env_entry]
            return meta

        def scenario_d_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 1, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                env_list = [
                    f"{k}={v}" for k, v in sorted(spark.expected_environment(none_loaded, node).items())
                ] + [rogue_env_entry]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                return subprocess.CompletedProcess(argv, 0, make_rogue_inspection(node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_d_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_rogue_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_d = spark.live_doctor(profile, nodes)
        errors_d, _ = spark.split_findings(findings_d)
        self.assertTrue(
            any("unconfigured LoRA adapter(s): deepseek-v4.1-flash" in e for e in errors_d),
            errors_d,
        )

        # Scenario E: First-pass disagreement or malformed JSON MUST survive even if the
        # offending rank's second docker inspect returns permission denied or no such object.
        a_only = spark.cluster_recipe.without_lora(
            profile, drop_names={"deepseek-v4.1-flash-uncensored"}
        )

        def scenario_e_disagree_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                cfg = a_only if node["name"] == "dgx1" else b_only
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(cfg, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                if node["name"] == "dgx2":
                    return subprocess.CompletedProcess(argv, 1, "", "Error: No such object: spark-ds41f")
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(a_only, node).items())]
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    json.dumps(
                        [
                            {
                                "State": {"Running": True},
                                "Image": "sha256:img-ml",
                                "Config": {
                                    "Image": profile["container"]["image"],
                                    "Cmd": spark.expected_command(a_only, node),
                                    "Env": env_list,
                                },
                                "HostConfig": {
                                    "Binds": list(spark.expected_binds(a_only)),
                                    "CpusetCpus": "",
                                },
                            }
                        ]
                    ),
                    "",
                )
            if argv[:3] == ("docker", "image", "inspect"):
                return subprocess.CompletedProcess(argv, 0, json.dumps([make_image_meta()]), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_e_disagree_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_e1 = spark.live_doctor(profile, nodes)
        errors_e1, _ = spark.split_findings(findings_e1)
        self.assertTrue(
            any("running ranks disagree on loaded LoRA adapters" in e for e in errors_e1),
            errors_e1,
        )

        def scenario_e_malformed_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                if node["name"] == "dgx2":
                    bad_env = json.dumps(["VLLM_DS41_LORAS={not-json"])
                    return subprocess.CompletedProcess(argv, 0, f"true {bad_env}\n", "")
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(b_only, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                if node["name"] == "dgx2":
                    return subprocess.CompletedProcess(
                        argv, 1, "", "permission denied while trying to connect to the Docker daemon socket"
                    )
                return subprocess.CompletedProcess(argv, 0, make_inspection(node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", scenario_e_malformed_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings_e2 = spark.live_doctor(profile, nodes)
        errors_e2, _ = spark.split_findings(findings_e2)
        self.assertTrue(
            any("dgx2: malformed VLLM_DS41_LORAS" in e for e in errors_e2),
            errors_e2,
        )

    def test_download_pinned_lora_failure_suggests_loras_unset_key(self) -> None:
        import subprocess
        from unittest import mock

        ml_tp4 = spark.read_cluster("experiments/2026-12-22-multi-lora/tp4.json")
        nodes = {"ssh_user": "swank", "nodes": [{"name": "dgx1", "rank": 0, "head": True}]}
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(
                spark,
                "_node_single_lora_problems",
                lambda *_a, **_kw: ["dgx1: LoRA adapter directory is missing"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                lambda _n, _node, *argv: subprocess.CompletedProcess(argv, 0, "", ""),
            ),
            mock.patch.object(
                spark,
                "_run_node_hf_download",
                lambda *_a, **_kw: "dgx1: failed to download LoRA adapter",
            ),
        ):
            findings = spark.download_pinned_artifacts(ml_tp4, nodes)
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(errors, [], f"missing optional adapters must not fail download: {errors}")
        self.assertTrue(
            any('"unset": ["loras"]' in w for w in warnings),
            warnings,
        )
        self.assertFalse(any('"unset": ["lora"]' in w for w in warnings), warnings)

        # Blocked / unreadable local adapter path must still fail closed with an error.
        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(
                spark,
                "_node_single_lora_problems",
                lambda *_a, **_kw: ["dgx1: LoRA adapter directory is missing"],
            ),
            mock.patch.object(
                spark,
                "run_ssh",
                lambda _n, _node, *argv: subprocess.CompletedProcess(argv, 3, "", ""),
            ),
            mock.patch.object(
                spark,
                "_run_node_hf_download",
                lambda *_a, **_kw: "dgx1: failed to download LoRA adapter",
            ),
        ):
            blocked_findings = spark.download_pinned_artifacts(ml_tp4, nodes)
        blocked_errors, _ = spark.split_findings(blocked_findings)
        self.assertTrue(blocked_errors, "blocked local adapter path must fail closed")

        # Non-directory parent (ENOTDIR, e.g. /dev/null/adapter) MUST fail closed via real probe.
        enotdir_profile = spark.cluster_recipe.overlay(
            {
                "extends": {},
                "set": {
                    "loras": [
                        {
                            "served_model_name": "deepseek-v4.1-flash-uncensored",
                            "path": "/dev/null/adapter",
                        }
                    ]
                },
            },
            ml_tp4,
        )

        def run_local_probe(_n, _node, *argv):
            if argv and argv[0] == "python3":
                return subprocess.run(argv, capture_output=True, text=True, check=False)
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(
                spark,
                "_node_single_lora_problems",
                lambda *_a, **_kw: ["dgx1: LoRA adapter directory is missing"],
            ),
            mock.patch.object(spark, "run_ssh", run_local_probe),
        ):
            enotdir_findings = spark.download_pinned_artifacts(enotdir_profile, nodes)
        enotdir_errors, enotdir_warnings = spark.split_findings(enotdir_findings)
        self.assertTrue(enotdir_errors, f"ENOTDIR parent must fail closed, got warnings={enotdir_warnings}")
        self.assertEqual(enotdir_warnings, [])

    def test_single_lora_transient_inspect_preserves_indeterminate_state_and_hf_gates_list_loras(self) -> None:
        import json
        import subprocess
        from unittest import mock

        profile = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), "tp4-ring")
        nodes = {
            "ssh_user": "swank",
            "nodes": [
                {"name": "dgx1", "rank": 0, "head": True, "management_ip": "192.0.2.1", "roce_address": "198.51.100.1"},
                {"name": "dgx2", "rank": 1, "head": False, "management_ip": "192.0.2.2", "roce_address": "198.51.100.2"},
            ],
        }
        no_lora = spark.cluster_recipe.without_lora(profile)

        def make_inspection(cfg: dict, node: dict) -> str:
            env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(cfg, node).items())]
            return json.dumps(
                [
                    {
                        "State": {"Running": True},
                        "Image": "sha256:img-single",
                        "Config": {
                            "Image": profile["container"]["image"],
                            "Cmd": spark.expected_command(cfg, node),
                            "Env": env_list,
                        },
                        "HostConfig": {
                            "Binds": list(spark.expected_binds(cfg)),
                            "CpusetCpus": "",
                        },
                    }
                ]
            )

        def make_image_meta() -> dict:
            return {
                "Id": "sha256:img-single",
                "Config": {
                    "Env": [],
                    "Labels": dict(profile["container"]["expected_labels"]),
                },
            }

        # 1. engine_lora keeps reachable-rank positive result when another rank fails transiently,
        #    and returns False when reachable ranks disagree.
        def one_rank_unreachable(_nodes, node, *argv):
            if node["name"] == "dgx2":
                return subprocess.CompletedProcess(argv, 255, "", "transient ssh failure")
            env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(profile, node).items())]
            return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")

        with mock.patch.object(spark, "run_ssh", one_rank_unreachable):
            self.assertTrue(spark.engine_lora(profile, nodes))

        def ranks_disagree(_nodes, node, *argv):
            cfg = profile if node["name"] == "dgx1" else no_lora
            env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(cfg, node).items())]
            return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")

        with mock.patch.object(spark, "run_ssh", ranks_disagree):
            self.assertFalse(spark.engine_lora(profile, nodes))

        # 2. live_doctor on single-lora profile: adapter dir disappears on disk, both containers
        #    loaded ultra, Pass 1 fails transiently on dgx2, Pass 2 succeeds on both -> 0 false drift
        #    errors and uncertainty warning (not false "requests for it are refused" warning).
        def single_transient_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 1, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                if node["name"] == "dgx2":
                    return subprocess.CompletedProcess(argv, 255, "", "transient ssh failure")
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(profile, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                return subprocess.CompletedProcess(argv, 0, make_inspection(profile, node), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", single_transient_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            findings = spark.live_doctor(profile, nodes)
        errors, warnings = spark.split_findings(findings)
        self.assertEqual(errors, [], f"transient single-lora inspect caused false drift: {errors}")
        self.assertTrue(
            any("cannot verify whether the LoRA adapter is loaded" in w for w in warnings),
            warnings,
        )
        self.assertFalse(
            any("deepseek-v4.1-flash-ultra" in w and ("refused" in w or "without it" in w) for w in warnings),
            warnings,
        )

        # 2b. Single-lora Pass 1 disagreement survives Pass 2 container inspect failure.
        def single_disagree_then_gone_ssh(_nodes, node, *argv):
            if argv[:2] == ("test", "-d"):
                return subprocess.CompletedProcess(argv, 1, "", "")
            if argv[:3] == ("docker", "inspect", "--format"):
                cfg = profile if node["name"] == "dgx1" else no_lora
                env_list = [f"{k}={v}" for k, v in sorted(spark.expected_environment(cfg, node).items())]
                return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
            if argv[:2] == ("docker", "inspect"):
                if node["name"] == "dgx2":
                    return subprocess.CompletedProcess(argv, 1, "", "Error: No such object: spark-ds41f")
                return subprocess.CompletedProcess(argv, 0, make_inspection(profile, node), "")
            if argv[:3] == ("docker", "image", "inspect"):
                return subprocess.CompletedProcess(argv, 0, json.dumps([make_image_meta()]), "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            mock.patch.object(spark, "site_node_problems", return_value=[]),
            mock.patch.object(spark, "run_ssh", single_disagree_then_gone_ssh),
            mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
            mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
            mock.patch.object(spark, "engine_steered", lambda *_a: False),
            mock.patch.object(spark, "node_model_problems", lambda *_a: []),
            mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
            mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
            mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
            mock.patch.object(spark, "running_image_problems", lambda *_a: []),
            mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
            mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
        ):
            disagree_findings = spark.live_doctor(profile, nodes)
        disagree_errors, _ = spark.split_findings(disagree_findings)
        self.assertTrue(
            any("running ranks disagree on loaded LoRA adapters" in e for e in disagree_errors),
            disagree_errors,
        )

        # 2c. Partial legacy env (missing VLLM_DS41_LORA_DIR or VLLM_DS41_LORA_MODEL) is rejected
        #     even when Pass 2 returns permission denied or no such object.
        for drop_key in ("VLLM_DS41_LORA_DIR", "VLLM_DS41_LORA_MODEL"):
            def partial_legacy_ssh(_nodes, node, *argv, dropped=drop_key):
                if argv[:2] == ("test", "-d"):
                    return subprocess.CompletedProcess(argv, 1, "", "")
                if argv[:3] == ("docker", "inspect", "--format"):
                    env_dict = dict(spark.expected_environment(profile, node))
                    if node["name"] == "dgx2":
                        env_dict.pop(dropped, None)
                    env_list = [f"{k}={v}" for k, v in sorted(env_dict.items())]
                    return subprocess.CompletedProcess(argv, 0, f"true {json.dumps(env_list)}\n", "")
                if argv[:2] == ("docker", "inspect"):
                    if node["name"] == "dgx2":
                        return subprocess.CompletedProcess(
                            argv, 1, "", "permission denied while trying to connect to the Docker daemon socket"
                        )
                    return subprocess.CompletedProcess(argv, 0, make_inspection(profile, node), "")
                return subprocess.CompletedProcess(argv, 0, "", "")

            with mock.patch.object(spark, "run_ssh", partial_legacy_ssh):
                self.assertFalse(spark.engine_lora(profile, nodes), drop_key)
            with (
                mock.patch.object(spark, "site_node_problems", return_value=[]),
                mock.patch.object(spark, "run_ssh", partial_legacy_ssh),
                mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
                mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
                mock.patch.object(spark, "engine_steered", lambda *_a: False),
                mock.patch.object(spark, "node_model_problems", lambda *_a: []),
                mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
                mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
                mock.patch.object(spark, "read_running_image", lambda *_a: make_image_meta()),
                mock.patch.object(spark, "running_image_problems", lambda *_a: []),
                mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
                mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
            ):
                partial_findings = spark.live_doctor(profile, nodes)
            partial_errors, _ = spark.split_findings(partial_findings)
            self.assertTrue(
                any("dgx2: malformed" in e for e in partial_errors),
                (drop_key, partial_errors),
            )

        # 2d. Installed single adapter (missing_lora=[]) MUST still reject image-inherited
        #     VLLM_DS41_LORAS=[], malformed JSON, or rogue list alongside legacy variables.
        for injected in (
            "VLLM_DS41_LORAS=[]",
            "VLLM_DS41_LORAS={not-json",
            "VLLM_DS41_LORAS=" + json.dumps([{"model": "rogue", "dir": "/rogue/0"}]),
        ):
            def installed_rogue_ssh(_nodes, node, *argv, extra_var=injected):
                if argv[:2] == ("test", "-d"):
                    return subprocess.CompletedProcess(argv, 0, "", "")
                if argv[:2] == ("docker", "inspect"):
                    env_list = [
                        f"{k}={v}" for k, v in sorted(spark.expected_environment(profile, node).items())
                    ] + [extra_var]
                    payload = json.dumps(
                        [
                            {
                                "State": {"Running": True},
                                "Image": "sha256:img-single",
                                "Config": {
                                    "Image": profile["container"]["image"],
                                    "Cmd": spark.expected_command(profile, node),
                                    "Env": env_list,
                                },
                                "HostConfig": {
                                    "Binds": list(spark.expected_binds(profile)),
                                    "CpusetCpus": "",
                                },
                            }
                        ]
                    )
                    return subprocess.CompletedProcess(argv, 0, payload, "")
                return subprocess.CompletedProcess(argv, 0, "", "")

            def installed_rogue_image(*_a, extra_var=injected):
                meta = make_image_meta()
                meta["Config"]["Env"] = [extra_var]
                return meta

            with (
                mock.patch.object(spark, "site_node_problems", return_value=[]),
                mock.patch.object(spark, "run_ssh", installed_rogue_ssh),
                mock.patch.object(spark, "remote_shell", lambda *_a, **_kw: subprocess.CompletedProcess((), 0, "", "")),
                mock.patch.object(spark, "glp_missing", lambda *_a: ("", [])),
                mock.patch.object(spark, "engine_steered", lambda *_a: False),
                mock.patch.object(spark, "node_model_problems", lambda *_a: []),
                mock.patch.object(spark, "node_glp_problems", lambda *_a: []),
                mock.patch.object(spark, "node_lora_problems", lambda *_a: []),
                mock.patch.object(spark, "read_running_image", installed_rogue_image),
                mock.patch.object(spark, "running_image_problems", lambda *_a: []),
                mock.patch.object(spark, "kernel_policy_path", lambda *_a: Path("/nonexistent-policy.json")),
                mock.patch.object(spark, "configured_cpuset", lambda *_a: None),
            ):
                rogue_findings = spark.live_doctor(profile, nodes)
            rogue_errors, _ = spark.split_findings(rogue_findings)
            self.assertTrue(
                any("malformed" in e for e in rogue_errors),
                (injected, rogue_errors),
            )

        # 3. _configured_hf_repos includes HF-backed loras entries and skips local path-only entries.
        ml_tp4 = spark.read_cluster("experiments/2026-12-22-multi-lora/tp4.json")
        repos = [repo for _, repo, _ in spark._configured_hf_repos(ml_tp4)]
        self.assertIn("JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2", repos)


if __name__ == "__main__":
    unittest.main()
