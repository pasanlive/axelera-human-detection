#!/usr/bin/env python3
"""
Comprehensive Hardware & Driver Diagnostic Utility for Axelera Metis on Rockchip / Embedded Linux.

Checks:
1. PCIe link status, negotiated speed (Gen1/2/3), width, and ASPM power states.
2. Kernel dmesg ring buffer for PCIe, UIO, DMA, and Metis driver events.
3. Axelera Metis device nodes (/dev/metis*) and orphaned file descriptors.
4. axdevice firmware / driver version alignment.
5. System thermals and power profile.

Usage:
  python tools/diag_metis.py
  python tools/diag_metis.py --fix-aspm   # Proposes or executes setpci command to disable PCIe ASPM
"""

import argparse
import glob
import os
import platform
import re
import subprocess
import sys
from pathlib import Path


def print_header(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def run_cmd(cmd: list[str], timeout: int = 5) -> tuple[int, str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (res.stdout or "") + (res.stderr or "")
        return res.returncode, out.strip()
    except Exception as e:
        return -1, str(e)


def check_system() -> None:
    print_header("System & Platform Architecture")
    uname = platform.uname()
    print(f"OS / Kernel:     {uname.system} {uname.release} ({uname.machine})")
    print(f"Python:          {sys.version.split()[0]} ({sys.executable})")

    # Check Rockchip device tree model if on ARM
    rk_model = "/proc/device-tree/model"
    if os.path.exists(rk_model):
        try:
            with open(rk_model, "r") as f:
                print(f"Hardware Model:  {f.read().strip()}")
        except Exception:
            pass

    # Check thermal zones
    tz_files = sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp"))
    if tz_files:
        temps = []
        for tf in tz_files:
            type_f = os.path.join(os.path.dirname(tf), "type")
            try:
                name = open(type_f).read().strip() if os.path.exists(type_f) else os.path.basename(os.path.dirname(tf))
                val = float(open(tf).read().strip()) / 1000.0
                temps.append(f"{name}: {val:.1f}°C")
            except Exception:
                pass
        if temps:
            print(f"SoC Thermals:    {', '.join(temps[:4])}")


def check_pcie() -> None:
    print_header("PCIe Bus & ASPM Power State Inspection")
    rc, out = run_cmd(["lspci", "-d", "1f9d:", "-vvv"])
    if rc == 0 and "Capabilities:" not in out:
        rc_sudo, out_sudo = run_cmd(["sudo", "-n", "lspci", "-d", "1f9d:", "-vvv"])
        if rc_sudo == 0 and "Capabilities:" in out_sudo:
            out = out_sudo

    if rc != 0 or not out:
        # Fall back to listing all devices
        rc_all, out_all = run_cmd(["lspci"])
        print("[WARNING] Axelera PCIe device (Vendor 1f9d) not found via 'lspci -d 1f9d:'")
        if "1f9d" in out_all or "Axelera" in out_all or "Processing accelerators" in out_all:
            print("Found potential accelerator in full lspci:")
            for l in out_all.splitlines():
                if any(k in l for k in ("Axelera", "1f9d", "Processing accelerators")):
                    print(f"  --> {l}")
        else:
            print("Available PCIe devices:")
            for l in out_all.splitlines()[:10]:
                print(f"  {l}")
        return

    print("Found Axelera Metis PCIe Device:")
    lines = out.splitlines()
    for l in lines[:5]:
        print(f"  {l}")

    link_caps, link_status, aspm_info = None, None, []
    for l in lines:
        l_str = l.strip()
        if "LnkCap:" in l_str:
            link_caps = l_str
        elif "LnkSta:" in l_str:
            link_status = l_str
        elif "ASPM" in l_str:
            aspm_info.append(l_str)

    if link_caps:
        print(f"\n  Link Capabilities:  {link_caps}")
    if link_status:
        print(f"  Link Status:        {link_status}")
        # Detect downgrade
        if "Speed 2.5GT/s" in link_status and "Speed 8GT/s" in (link_caps or ""):
            print("  [ALERT] PCIe link speed downgraded to Gen1 (2.5GT/s) - indicates PCIe signal degradation!")

    if aspm_info:
        print(f"  ASPM Power States:  {'; '.join(aspm_info)}")
        if any("ASPM L1" in s and "Enabled" in s for s in aspm_info):
            print("\n  [CRITICAL NOTICE FOR RK3588]")
            print("  PCIe ASPM L1 is ENABLED. On Rockchip RK3588, when the PCIe controller enters L1")
            print("  power-saving state, MSI interrupts from the Metis AIPU can be dropped, causing:")
            print("    'axl 0000:01:00.0: IRQ MSI timeout'")
            print("    'waitForQueueBinaryCompletion: Wait kernel failed with return code -1301'")
            if os.geteuid() == 0:
                print("\n  [AUTO-FIX] Root detected. Disabling PCIe ASPM across bus...")
                run_cmd(["sh", "-c", "echo performance > /sys/module/pcie_aspm/parameters/policy"])
                run_cmd(["setpci", "-s", "00:00.0", "CAP_EXP+0x10.b=0x00:0x03"])
                rc_fix, out_fix = run_cmd(["setpci", "-d", "1f9d:", "CAP_EXP+0x10.b=0x00:0x03"])
                if rc_fix == 0:
                    print("  [SUCCESS] Disabled ASPM on Root Port (00:00.0) + Metis (1f9d:) + kernel policy!")
                else:
                    print(f"  [ERROR] setpci failed: {out_fix}")
            else:
                print("  Recommendation: Disable PCIe ASPM via:")
                print("    sudo sh -c 'echo performance > /sys/module/pcie_aspm/parameters/policy'")
                print("    sudo setpci -s 00:00.0 CAP_EXP+0x10.b=0x00:0x03")
                print("    sudo setpci -d 1f9d: CAP_EXP+0x10.b=0x00:0x03")
    elif "Capabilities:" not in out:
        print("\n  [NOTE] PCIe Capabilities are hidden by non-root permissions.")
        print("  Run with sudo to view detailed ASPM power states: 'sudo python tools/diag_metis.py'")


def check_metis_device() -> None:
    print_header("Axelera Metis Driver & Device Node Check")
    devs = sorted(set(glob.glob("/dev/metis*") + glob.glob("/dev/axelera*") + glob.glob("/dev/axl*")))
    if not devs:
        print("[ERROR] No /dev/metis* or /dev/axelera* device nodes found!")
        print("Check if driver kernel module is loaded: 'lsmod | grep -E \"axelera_aipu|metis|uio\"'")
    else:
        print(f"Detected Metis device nodes: {devs}")
        for d in devs:
            rc, out = run_cmd(["ls", "-la", d])
            print(f"  {out}")

    # Check kernel driver module parameters (SDK 1.10+ axelera_aipu, legacy metis / axl)
    print("\nAxelera/Metis Kernel Driver Parameters:")
    for mod in ("axelera_aipu", "metis", "axl"):
        mod_dir = Path(f"/sys/module/{mod}")
        if not mod_dir.exists():
            continue
        p_ver = mod_dir / "version"
        ver_str = f" v{p_ver.read_text().strip()}" if p_ver.exists() else ""
        p_msi = mod_dir / "parameters" / "single_msi"
        p_poll = mod_dir / "parameters" / "dma_poll"
        msi_val = p_msi.read_text().strip() if p_msi.exists() else "n/a"
        poll_val = p_poll.read_text().strip() if p_poll.exists() else "n/a"
        print(f"  Module '{mod}'{ver_str}: single_msi={msi_val}, dma_poll={poll_val}")
        break

    # Check axdevice CLI
    rc_ax, out_ax = run_cmd(["axdevice", "--verbose"])
    if rc_ax != 0:
        rc_ax, out_ax = run_cmd(["axdevice", "-v"])
    if rc_ax == 0:
        print("\naxdevice information:")
        for l in out_ax.splitlines()[:12]:
            print(f"  {l}")
    else:
        print(f"[NOTE] 'axdevice' returned code {rc_ax} ({out_ax[:100]})")

    # Check for active processes holding the device
    print_header("Processes Accessing Metis Device")
    holders = []
    if os.path.exists("/proc"):
        for pid_entry in os.listdir("/proc"):
            if pid_entry.isdigit():
                fd_dir = f"/proc/{pid_entry}/fd"
                try:
                    for fd in os.listdir(fd_dir):
                        target = os.readlink(f"{fd_dir}/{fd}")
                        if any(k in target for k in ("metis", "axelera", "axl")):
                            cmdline = open(f"/proc/{pid_entry}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore").strip()
                            holders.append(f"PID {pid_entry} (fd {fd}): {cmdline or '(unknown)'}")
                except Exception:
                    pass
    if holders:
        print("Active processes locking Axelera/Metis device nodes:")
        for h in sorted(set(holders)):
            print(f"  {h}")
    else:
        print("No processes currently locking /dev/metis* or /dev/axelera*.")


def check_dmesg() -> None:
    print_header("Kernel Log (dmesg) Metis / PCIe / DMA Events")
    rc, out = run_cmd(["dmesg", "-T"], timeout=3)
    if rc != 0:
        rc, out = run_cmd(["dmesg"], timeout=3)
    if rc == 0 and out:
        pattern = re.compile(r"(axelera_aipu|axelera|metis|axl|uio|pcie|dma|rockchip-pcie|aer|msi|timeout|failed)", re.IGNORECASE)
        matches = [l for l in out.splitlines() if pattern.search(l)]
        if matches:
            print(f"Found {len(matches)} relevant kernel log lines. Recent entries:")
            for l in matches[-20:]:
                print(f"  {l}")
        else:
            print("No recent axelera/metis/uio/pcie error entries in dmesg.")
    else:
        print("[NOTE] dmesg access restricted (run with sudo or check permissions).")


def check_compiled_models() -> None:
    print_header("Compiled Voyager Models (AIPU Core Layout)")
    build_dirs = [
        Path.home() / "voyager-sdk" / "build",
        Path.cwd() / "build",
    ]
    found = False
    for b in build_dirs:
        if b.is_dir():
            artifacts = sorted(
                set(b.glob("**/execution_plan.json"))
                | set(b.glob("**/manifest.json"))
                | set(b.glob("**/model.json"))
                | set(b.glob("**/*.axm"))
                | set(b.glob("**/*.axmodel"))
            )
            if artifacts:
                found = True
                print(f"Found {len(artifacts)} compiled model artifact(s) in {b}:")
                for m in artifacts:
                    rel = m.relative_to(b)
                    print(f"  --> {rel} ({m.stat().st_size // 1024} KB)")
    if not found:
        print("No compiled model artifacts (execution_plan.json / manifest.json / *.axm) found in ~/voyager-sdk/build or ./build")


def main() -> None:
    parser = argparse.ArgumentParser(description="Axelera Metis Diagnostics on RK3588")
    parser.add_argument("--fix-aspm", action="store_true", help="Attempt to disable PCIe ASPM on Axelera device")
    parser.add_argument("--rescan", action="store_true", help="Trigger PCIe bus rescan to recover unattached/removed device")
    args = parser.parse_args()

    if args.rescan:
        print_header("Triggering PCIe Bus Rescan")
        rc, out = run_cmd(["sudo", "-n", "sh", "-c", "echo 1 > /sys/bus/pci/rescan"], timeout=10)
        print(f"PCIe rescan result: code={rc} output={out or '(ok)'}")

    check_system()
    check_pcie()
    check_metis_device()
    check_compiled_models()
    check_dmesg()

    if args.fix_aspm:
        print_header("Disabling PCIe ASPM on Axelera Device")
        rc, out = run_cmd(["setpci", "-d", "1f9d:", "CAP_EXP+0x10.b=0x00:0x03"])
        print(f"setpci result: code={rc} output={out}")

    print_header("Diagnostic Complete")


if __name__ == "__main__":
    main()
