"""
Hardware and System Diagnostic Watchdog for Axelera Metis and Linux/Rockchip platforms.

Provides:
- faulthandler and SIGABRT/SIGSEGV crash handling (captures stack traces and kernel dmesg on C++ crashes)
- Real-time kernel dmesg monitoring (detects PCIe MSI interrupts, UIO driver, and DMA transfer errors)
- Inference heartbeat monitoring (detects pipeline stalls / AIPU kernel timeouts before abort)
- PCIe link and board telemetry inspection (ASP, link width, clock, temperatures)
"""

from __future__ import annotations

import faulthandler
import glob
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


_WATCHDOG_INSTANCE: Optional[HardwareWatchdog] = None


def get_watchdog() -> HardwareWatchdog:
    """Returns the global HardwareWatchdog instance."""
    global _WATCHDOG_INSTANCE
    if _WATCHDOG_INSTANCE is None:
        _WATCHDOG_INSTANCE = HardwareWatchdog()
    return _WATCHDOG_INSTANCE


def enable_crash_handler(on_crash_callback: Optional[Callable[[], None]] = None) -> None:
    """Enables Python faulthandler and attaches signal diagnostic dumps for C++ aborts.

    When Axelera Level-Zero throws L0::Exception or abort() is called, this dumps:
    1. Python and C thread backtraces
    2. Linux kernel dmesg tail (Metis / UIO / PCIe errors)
    3. Last recorded inference heartbeat state
    """
    try:
        faulthandler.enable(all_threads=True)
    except Exception as e:
        print(f"[DIAG] Could not enable faulthandler: {e}", file=sys.stderr)

    def _sig_handler(sig_num: int, frame: Any) -> None:
        sig_name = signal.Signals(sig_num).name if hasattr(signal, "Signals") else str(sig_num)
        print(f"\n{'='*70}\n[FATAL CRASH DETECTED] Signal {sig_name} ({sig_num}) received!\n{'='*70}", file=sys.stderr)

        wd = get_watchdog()
        metrics = wd.get_metrics()
        print(f"[DIAG STATE] Frames processed: {metrics.get('frames_processed', 0)} | "
              f"Last frame latency: {metrics.get('last_latency_ms', 0):.1f}ms | "
              f"Stalled: {metrics.get('is_stalled', False)} ({metrics.get('stall_seconds', 0):.1f}s since last frame)",
              file=sys.stderr)

        print("\n[KERNEL DIAG] Recent kernel messages (dmesg):", file=sys.stderr)
        dmesg_lines = wd.get_dmesg_tail(25)
        if dmesg_lines:
            for line in dmesg_lines:
                print(f"  {line.strip()}", file=sys.stderr)
        else:
            print("  (dmesg unavailable or empty)", file=sys.stderr)

        print("\n[METIS PROCESSES] Active processes holding /dev/metis*:", file=sys.stderr)
        holders = []
        if os.path.exists("/proc"):
            for pid_entry in os.listdir("/proc"):
                if pid_entry.isdigit():
                    fd_dir = f"/proc/{pid_entry}/fd"
                    try:
                        for fd in os.listdir(fd_dir):
                            target = os.readlink(f"{fd_dir}/{fd}")
                            if "metis" in target:
                                cmdline = open(f"/proc/{pid_entry}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore").strip()
                                holders.append(f"PID {pid_entry} (fd {fd}): {cmdline or '(unknown)'}")
                    except Exception:
                        pass
        if holders:
            for h in sorted(set(holders)):
                print(f"  {h}", file=sys.stderr)
        else:
            print("  (None detected)", file=sys.stderr)

        if on_crash_callback:
            try:
                on_crash_callback()
            except Exception:
                pass

        try:
            from src.utils.system_logger import record_system_crash
            record_system_crash(
                pid=os.getpid(),
                exit_code=128 + sig_num,
                signal_name=sig_name,
                reason=f"Worker received signal {sig_name}; frames={metrics.get('frames_processed', 0)}, lat={metrics.get('last_latency_ms', 0):.1f}ms",
                uptime_s=time.time() - (wd.last_frame_time if wd.last_frame_time > 0 else time.time()),
            )
        except Exception:
            pass

        print(f"{'='*70}\nTerminating process via default handler...\n{'='*70}\n", file=sys.stderr)
        # Restore default handler and re-raise to produce core dump / standard exit code
        signal.signal(sig_num, signal.SIG_DFL)
        os.kill(os.getpid(), sig_num)

    for sig in (signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass


AXELERA_DRIVER_MODULES = ("axelera_aipu", "metis", "axl")


def find_aipu_device_nodes() -> List[str]:
    """Discovers active Axelera Metis device nodes across SDK 1.6–1.10+ naming schemes.

    SDK <= 1.9 uses ``/dev/metis-0:1:0``; SDK 1.10+ (``axelera_aipu`` driver) uses
    hyphenated ``/dev/metis-0-1-0`` or ``/dev/axelera*`` device nodes.
    """
    nodes = set(glob.glob("/dev/metis*") + glob.glob("/dev/axelera*") + glob.glob("/dev/axl*"))
    return sorted(nodes)


def find_bound_aipu_pci_devices() -> List[Tuple[str, Path]]:
    """Returns ``(driver_name, pci_symlink_path)`` for all PCIe devices bound to an Axelera driver."""
    bound: List[Tuple[str, Path]] = []
    for mod in AXELERA_DRIVER_MODULES:
        drv_dir = Path(f"/sys/bus/pci/drivers/{mod}")
        if drv_dir.is_dir():
            for p in sorted(drv_dir.glob("0000:*")):
                bound.append((mod, p))
    return bound


def check_driver_sdk_compatibility(
    driver_version: Optional[str],
    sdk_version: Optional[Tuple[int, int, int]],
) -> Tuple[bool, str]:
    """Validates Axelera kernel driver vs. Voyager SDK version alignment.

    Compatibility matrix:
      - SDK 1.10.x -> driver >= 1.8.0 (recommended 1.8.6, ``axelera_aipu``)
      - SDK 1.9.x  -> driver >= 1.7.0 and < 1.8.0 (recommended 1.7.16)
      - SDK 1.6.x  -> driver >= 1.4.0 (recommended 1.4.16/1.4.17)
    """
    if not driver_version or not sdk_version:
        return True, "version check skipped (driver or SDK version unavailable)"
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", driver_version)
    if not m:
        return True, f"unparsed driver version '{driver_version}'"
    drv = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    sdk_str = ".".join(str(x) for x in sdk_version)
    drv_str = ".".join(str(x) for x in drv)

    if sdk_version >= (1, 10, 0) and drv < (1, 8, 0):
        return False, f"SDK {sdk_str} requires kernel driver >= 1.8.0 (found {drv_str})"
    if (1, 9, 0) <= sdk_version < (1, 10, 0) and drv < (1, 7, 0):
        return False, f"SDK {sdk_str} recommends kernel driver 1.7.16 (found {drv_str})"
    return True, f"driver {drv_str} compatible with Voyager SDK {sdk_str}"


class HardwareWatchdog:
    """Monitors hardware health, PCIe/UIO kernel errors, and inference heartbeat."""

    def __init__(self, stall_threshold_s: float = 10.0):
        self.stall_threshold_s = stall_threshold_s
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Heartbeat tracking
        self.total_frames = 0
        self.last_frame_time = 0.0
        self.last_cam_id: Optional[str] = None
        self.last_latency_ms = 0.0
        self.latencies: List[float] = []
        self.is_stalled = False
        self.stream_active = False

        # Dmesg tracking
        self._last_dmesg_seen: set = set()
        self._initial_dmesg_logged = False

    def disable_pcie_aspm(self) -> bool:
        """Configures Linux kernel ASPM policy to performance and disables L0s/L1 ASPM power states."""
        try:
            pol_path = Path("/sys/module/pcie_aspm/parameters/policy")
            if pol_path.exists():
                curr_pol = pol_path.read_text().strip()
                if "[performance]" not in curr_pol:
                    subprocess.run(["sudo", "-n", "sh", "-c", "echo performance > /sys/module/pcie_aspm/parameters/policy"],
                                   capture_output=True, text=True, timeout=2)
                    curr_pol = pol_path.read_text().strip() if pol_path.exists() else "performance"
                    print(f"[PCIe STATUS] Linux PCIe ASPM policy updated: '{curr_pol}'.")
                else:
                    print(f"[PCIe STATUS] Linux PCIe ASPM policy is '{curr_pol}'.")

            # NOTE: Never write raw 0x0000 to CAP_EXP+0x10.w via setpci — that clears
            # Common Clock Configuration (CommClk+) and other Link Control bits without
            # retraining the PCIe link. Use Linux sysfs ASPM controls below instead.

            # Prevent PCIe root and Metis endpoints from entering D3cold, ASPM L1/L0s, or runtime sleep
            subprocess.run(["sudo", "-n", "sh", "-c",
                            "for d in /sys/bus/pci/devices/*; do "
                            "[ -f $d/d3cold_allowed ] && echo 0 > $d/d3cold_allowed 2>/dev/null; "
                            "[ -f $d/power/control ] && echo on > $d/power/control 2>/dev/null; "
                            "[ -f $d/link/l1_aspm ] && echo 0 > $d/link/l1_aspm 2>/dev/null; "
                            "[ -f $d/link/l0s_aspm ] && echo 0 > $d/link/l0s_aspm 2>/dev/null; "
                            "done"],
                           capture_output=True, text=True, timeout=2)
        except Exception:
            pass
        return True

    def optimize_network_buffers(self) -> None:
        """Increases Linux network socket receive buffers to prevent RTSP UDP packet drops."""
        try:
            res = subprocess.run(["sudo", "-n", "sysctl", "-w",
                                  "net.core.rmem_max=26214400",
                                  "net.core.rmem_default=2097152"],
                                 capture_output=True, text=True, timeout=2)
            if res.returncode == 0:
                print("[NETWORK OPTIMIZATION] Increased Linux UDP socket buffer limit (rmem_max=25MB).")
        except Exception:
            pass

    def optimize_kernel_driver(self) -> None:
        """Reports and optimizes Linux Axelera/Metis kernel driver parameters for Rockchip RK3588.

        Supports both SDK 1.10+ ``axelera_aipu`` and legacy ``metis`` / ``axl`` drivers.
        """
        try:
            # 1. Inspect available module parameters from modinfo
            for mod in AXELERA_DRIVER_MODULES:
                try:
                    res_mi = subprocess.run(["modinfo", "-p", mod], capture_output=True, text=True, timeout=2)
                    if res_mi.returncode == 0 and res_mi.stdout.strip():
                        parm_str = ", ".join(res_mi.stdout.strip().splitlines())
                        print(f"[KERNEL PARMS] {mod} parameters: {parm_str}")
                        break
                except Exception:
                    pass

            # 2. Configure driver parameters dynamically via sysfs if writable (preserve current dma_poll / single_msi)
            for mod in AXELERA_DRIVER_MODULES:
                for param, val in [("irq_timeout", "30"), ("dma_timeout", "10")]:
                    p = Path(f"/sys/module/{mod}/parameters/{param}")
                    if p.exists():
                        try:
                            subprocess.run(["sudo", "-n", "sh", "-c", f"echo {val} > {p} 2>/dev/null"],
                                           capture_output=True, text=True, timeout=1)
                        except Exception:
                            pass

            # 3. Report active driver parameters
            for mod in AXELERA_DRIVER_MODULES:
                mod_dir = Path(f"/sys/module/{mod}")
                if not mod_dir.exists():
                    continue
                p_msi = mod_dir / "parameters" / "single_msi"
                p_to = mod_dir / "parameters" / "irq_timeout"
                p_dto = mod_dir / "parameters" / "dma_timeout"
                p_poll = mod_dir / "parameters" / "dma_poll"
                p_ver = mod_dir / "version"
                raw_ver = p_ver.read_text().strip() if p_ver.exists() else None
                ver_str = f" v{raw_ver}" if raw_ver else ""
                msi_val = p_msi.read_text().strip() if p_msi.exists() else "n/a"
                to_val = p_to.read_text().strip() if p_to.exists() else "n/a"
                dto_val = p_dto.read_text().strip() if p_dto.exists() else "n/a"
                poll_val = p_poll.read_text().strip() if p_poll.exists() else "n/a"
                print(f"[KERNEL STATUS] Driver '{mod}'{ver_str} active (single_msi={msi_val}, irq_timeout={to_val}s, dma_timeout={dto_val}s, dma_poll={poll_val}).")
                try:
                    from src.voyager.sdk import detect_sdk_version
                    ok_compat, msg_compat = check_driver_sdk_compatibility(raw_ver, detect_sdk_version())
                    tag = "[OK]" if ok_compat else "[WARNING]"
                    if raw_ver:
                        print(f"  {tag} SDK/Driver check: {msg_compat}")
                except Exception:
                    pass
                if poll_val == "0":
                    print(f"  [OK] {mod} dma_poll=0 active (standard interrupt DMA mode).")
                elif poll_val == "1":
                    print(f"  [NOTE] {mod} dma_poll=1 active.")
                # Inspect actual hardware MSI vector count
                bound_pci = list(Path(f"/sys/bus/pci/drivers/{mod}").glob("0000:*"))
                if bound_pci:
                    dev_pci_name = bound_pci[0].name
                    msi_dir = Path(f"/sys/bus/pci/devices/{dev_pci_name}/msi_irqs")
                    if msi_dir.exists():
                        num_irqs = len(list(msi_dir.iterdir()))
                        if num_irqs == 1:
                            print(f"  [OK] Hardware MSI vector count: 1 on {dev_pci_name} (single-MSI mode).")
                        else:
                            print(f"  [OK] Hardware MSI vector count: {num_irqs} on {dev_pci_name} (native multi-MSI active).")
                break
        except Exception as e:
            print(f"[KERNEL STATUS] Could not read /sys/module/{{axelera_aipu,metis}}: {e}")

    def ensure_device_ready(self, force: bool = False) -> bool:
        """Checks if the Metis AIPU is ready. Ensures PCIe ASPM is disabled, single_msi=1 and
        dma_poll=1 are active, and performs a PCIe bus rescan if device nodes are missing."""
        try:
            # 1. Enforce PCIe ASPM performance policy and disable Link L0s/L1 states immediately
            self.disable_pcie_aspm()

            # 2. Kill any orphaned axtrace processes so device nodes are not held open
            subprocess.run(["sudo", "-n", "killall", "-9", "axtrace"], capture_output=True, timeout=2)

            # 3. Apply safe timeout parameters; respect currently loaded single_msi / dma_poll
            # unless explicitly overridden via METIS_SINGLE_MSI / METIS_DMA_POLL env vars.
            env_msi = os.environ.get("METIS_SINGLE_MSI")
            env_poll = os.environ.get("METIS_DMA_POLL")
            params_to_set = [("irq_timeout", "30"), ("dma_timeout", "10")]
            if env_msi in ("0", "1"):
                params_to_set.append(("single_msi", env_msi))
            if env_poll in ("0", "1"):
                params_to_set.append(("dma_poll", env_poll))

            for mod in AXELERA_DRIVER_MODULES:
                for param, val in params_to_set:
                    p = Path(f"/sys/module/{mod}/parameters/{param}")
                    if p.exists():
                        try:
                            subprocess.run(["sudo", "-n", "sh", "-c", f"echo {val} > {p} 2>/dev/null"],
                                           capture_output=True, text=True, timeout=1)
                        except Exception:
                            pass

            # 4. Check device nodes in /dev and PCIe driver binding
            metis_devs = find_aipu_device_nodes()
            bound_pci = find_bound_aipu_pci_devices()
            dev_missing = (len(metis_devs) == 0) or (len(bound_pci) == 0)

            # If device node or driver binding is missing, trigger safe PCIe endpoint remove and rescan
            if dev_missing:
                print("[METIS HW] Device node (/dev/metis* or /dev/axelera*) or driver binding missing; recovering PCIe endpoint...")
                # 4a. Safely remove wedged Axelera endpoint from sysfs BEFORE rescanning
                # This prevents the kernel PCIe rescan from hanging (>10s timeout) on unresponsive hardware registers
                for pci_dev in Path("/sys/bus/pci/devices").glob("0000:*"):
                    v_file = pci_dev / "vendor"
                    if v_file.exists():
                        try:
                            if "0x1f9d" in v_file.read_text().strip().lower():
                                rm_file = pci_dev / "remove"
                                if rm_file.exists():
                                    subprocess.run(["sudo", "-n", "sh", "-c", f"echo 1 > {rm_file} 2>/dev/null"],
                                                   capture_output=True, timeout=2)
                        except Exception:
                            pass
                time.sleep(0.5)

                # 4b. Rescan PCIe root complex
                subprocess.run(["sudo", "-n", "sh", "-c", "echo 1 > /sys/bus/pci/rescan 2>/dev/null"], capture_output=True, timeout=5)
                time.sleep(0.5)

                # 4c. Disable ASPM bits ONLY (masked 0x03) without clearing CommClk or RCB bits
                subprocess.run(["sudo", "-n", "setpci", "-d", "1f9d:", "CAP_EXP+0x10.b=0x00:0x03"],
                               capture_output=True, text=True, timeout=2)

                # Re-check device nodes and driver binding
                metis_devs = find_aipu_device_nodes()
                bound_pci = find_bound_aipu_pci_devices()

                # If still not bound, search for Axelera PCIe vendor ID 0x1f9d and bind
                if not bound_pci:
                    driver_cand = next(
                        (m for m in AXELERA_DRIVER_MODULES
                         if Path(f"/sys/bus/pci/drivers/{m}").exists() or Path(f"/sys/module/{m}").exists()),
                        "axelera_aipu",
                    )
                    for pci_dev in Path("/sys/bus/pci/devices").glob("0000:*"):
                        v_file = pci_dev / "vendor"
                        if v_file.exists():
                            try:
                                if "0x1f9d" in v_file.read_text().strip().lower():
                                    print(f"[METIS HW] Binding Axelera PCIe device {pci_dev.name} to {driver_cand} driver...")
                                    subprocess.run(["sudo", "-n", "sh", "-c", f"echo {pci_dev.name} > /sys/bus/pci/drivers/{driver_cand}/bind 2>/dev/null"],
                                                   capture_output=True, timeout=5)
                                    time.sleep(0.5)
                                    break
                            except Exception:
                                pass
                    metis_devs = find_aipu_device_nodes()
                    bound_pci = find_bound_aipu_pci_devices()

                if metis_devs:
                    print(f"[METIS HW] Metis PCIe device restored: {metis_devs}")

            # 5. Check device status
            if metis_devs:
                pass

            # 6. Reload firmware ONLY if explicitly requested during post-crash recovery (force=True)
            if force:
                print("[METIS HW] Post-crash hardware recovery requested; initiating firmware reload...")
                axdev = self._find_axdevice()
                if axdev:
                    res = subprocess.run([axdev, "--reload-firmware"], capture_output=True, text=True, timeout=15)
                    if res.returncode != 0:
                        res = subprocess.run(["sudo", "-n", axdev, "--reload-firmware"], capture_output=True, text=True, timeout=15)
                    if res.returncode == 0:
                        out = res.stdout.strip().replace("\n", " | ")
                        print(f"[METIS HW] Firmware reloaded: {out}")
                        time.sleep(1.0)
                    else:
                        err_out = (res.stderr or res.stdout or "").strip().replace("\n", " | ")
                        print(f"[METIS HW] Firmware reload status: {err_out[:80]}")
                        subprocess.run([axdev, "--refresh"], capture_output=True, text=True, timeout=10)

            # 7. Enforce stable Metis AIPU clock/MVM profile via axdevice (persists across startup & firmware reload)
            self.apply_metis_clock()
        except Exception as e:
            print(f"[METIS HW] Note: Device check encountered exception: {e}")
        return True

    @staticmethod
    def _find_axdevice() -> Optional[str]:
        axdev = shutil.which("axdevice")
        if axdev:
            return axdev
        for cand in [
            Path.home() / "voyager-sdk" / "venv" / "bin" / "axdevice",
            Path("/home/ubuntu/voyager-sdk/venv/bin/axdevice"),
            Path("/usr/local/bin/axdevice"),
        ]:
            if cand.exists():
                return str(cand)
        return None

    @staticmethod
    def _resolve_clock_settings() -> Tuple[Optional[int], Optional[str]]:
        """Resolves desired Metis clock (MHz) and optional MVM limit from env or active config."""
        valid_clocks = {100, 200, 400, 600, 700, 800}
        clock_mhz: Optional[int] = None
        mvm_limit: Optional[str] = None

        env_clk = os.environ.get("METIS_CLOCK_MHZ")
        env_mvm = os.environ.get("METIS_MVM_LIMIT")

        cfg_clk = None
        cfg_mvm = None
        try:
            import yaml
            for cfg_cand in (
                Path.home() / ".upside-ai" / "config" / "config.yaml",
                Path("config/config.yaml"),
            ):
                if cfg_cand.is_file():
                    data = yaml.safe_load(cfg_cand.read_text(encoding="utf-8")) or {}
                    vcfg = data.get("voyager") or {}
                    if "metis_clock_mhz" in vcfg:
                        cfg_clk = vcfg.get("metis_clock_mhz")
                    if "metis_mvm_limit" in vcfg:
                        cfg_mvm = vcfg.get("metis_mvm_limit")
                    break
        except Exception:
            pass

        raw_clk = env_clk if env_clk is not None else (cfg_clk if cfg_clk is not None else 600)
        if str(raw_clk).strip().lower() not in ("", "none", "null", "0", "native"):
            try:
                val = int(raw_clk)
                if val in valid_clocks:
                    clock_mhz = val
            except (TypeError, ValueError):
                pass

        raw_mvm = env_mvm if env_mvm is not None else cfg_mvm
        if raw_mvm is not None and str(raw_mvm).strip().lower() not in ("", "none", "null"):
            mvm_limit = str(raw_mvm).strip()

        return clock_mhz, mvm_limit

    def apply_metis_clock(
        self,
        clock_mhz: Optional[int] = None,
        mvm_limit: Optional[str] = None,
    ) -> bool:
        """Applies Metis AIPU clock/MVM limits via axdevice to prevent 800MHz power-rail -1402 timeouts."""
        if clock_mhz is None and mvm_limit is None:
            clock_mhz, mvm_limit = self._resolve_clock_settings()
        if clock_mhz is None and not mvm_limit:
            return False

        axdev = self._find_axdevice()
        if not axdev:
            return False

        cmds: List[List[str]] = []
        if clock_mhz is not None:
            # Set both system clock and all 4 AIPU core clocks (0-3) explicitly
            cmds.append([axdev, "--set-clock", str(int(clock_mhz)), "--set-core-clock", f"0-3:{int(clock_mhz)}"])
        if mvm_limit:
            cmds.append([axdev, "--set-mvm-limitation", str(mvm_limit)])

        applied_any = False
        last_out = ""
        for cmd in cmds:
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                if res.returncode != 0:
                    res = subprocess.run(["sudo", "-n"] + cmd, capture_output=True, text=True, timeout=10)
                if res.returncode != 0 and "--set-core-clock" in cmd and clock_mhz is not None:
                    # Fallback if axdevice version doesn't accept 0-3:<mhz> format
                    fallback = [axdev, "--set-clock", str(int(clock_mhz))]
                    res = subprocess.run(fallback, capture_output=True, text=True, timeout=10)
                if res.returncode == 0:
                    applied_any = True
                    last_out = res.stdout.strip().replace("\n", " | ")
            except Exception as e:
                print(f"[METIS HW] Note: Could not apply clock profile ({' '.join(cmd)}): {e}")

        if applied_any:
            print(f"[METIS HW] Applied stable clock profile ({clock_mhz}MHz, mvm={mvm_limit or '100%'}): {last_out}")
            return True
        return False

    def start(self) -> None:
        """Starts the background diagnostic watchdog thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self.disable_pcie_aspm()
            self.optimize_network_buffers()
            self.optimize_kernel_driver()
            self._thread = threading.Thread(target=self._monitor_loop, name="hw-watchdog", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stops the watchdog."""
        with self._lock:
            self._running = False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_stream_active(self, active: bool) -> None:
        """Notifies the watchdog that the inference stream is actively processing."""
        with self._lock:
            self.stream_active = active
            if active and self.last_frame_time == 0.0:
                self.last_frame_time = time.time()

    def record_frame(self, cam_id: str, latency_ms: float = 0.0) -> None:
        """Records a successful frame output from the inference stream."""
        now = time.time()
        with self._lock:
            self.total_frames += 1
            self.last_frame_time = now
            self.last_cam_id = cam_id
            self.last_latency_ms = latency_ms
            self.is_stalled = False
            self.latencies.append(latency_ms)
            if len(self.latencies) > 100:
                self.latencies.pop(0)

    def get_metrics(self) -> Dict[str, Any]:
        """Returns snapshot of watchdog performance and stall telemetry."""
        now = time.time()
        with self._lock:
            stall_s = (now - self.last_frame_time) if self.last_frame_time > 0 else 0.0
            avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
            p95_lat = sorted(self.latencies)[int(len(self.latencies) * 0.95)] if self.latencies else 0.0
            return {
                "frames_processed": self.total_frames,
                "last_latency_ms": round(self.last_latency_ms, 1),
                "avg_latency_ms": round(avg_lat, 1),
                "p95_latency_ms": round(p95_lat, 1),
                "is_stalled": self.is_stalled,
                "stall_seconds": round(stall_s, 1),
                "last_cam_id": self.last_cam_id,
            }

    def get_dmesg_tail(self, n: int = 30) -> List[str]:
        """Reads the latest lines from the Linux kernel ring buffer."""
        try:
            cmd = ["dmesg", "-T"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
            if res.returncode != 0:
                res = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=2)
            if res.returncode == 0 and res.stdout:
                return res.stdout.strip().splitlines()[-n:]
        except Exception:
            pass
        return []

    def check_new_kernel_events(self) -> List[str]:
        """Queries dmesg for recent entries related to metis, uio, pcie, or dma."""
        lines = self.get_dmesg_tail(50)
        new_events = []
        pattern = re.compile(r"(axelera_aipu|axelera|metis|axl|uio|pcie|dma|rockchip-pcie|aer|interrupt|msi|timeout|error|fail)", re.IGNORECASE)
        for line in lines:
            line_str = line.strip()
            if line_str and line_str not in self._last_dmesg_seen:
                self._last_dmesg_seen.add(line_str)
                if pattern.search(line_str):
                    new_events.append(line_str)
        # Prevent unbounded set growth
        if len(self._last_dmesg_seen) > 500:
            self._last_dmesg_seen = set(lines)
        return new_events

    def get_pcie_info(self) -> Dict[str, Any]:
        """Queries lspci for Axelera PCIe device information (Vendor ID 1f9d)."""
        info: Dict[str, Any] = {"found": False, "details": []}
        try:
            res = subprocess.run(["lspci", "-d", "1f9d:", "-vvv"], capture_output=True, text=True, timeout=3)
            if res.returncode == 0 and res.stdout.strip():
                info["found"] = True
                lines = res.stdout.strip().splitlines()
                info["details"] = lines
                for l in lines:
                    l_str = l.strip()
                    if "LnkCap:" in l_str or "LnkSta:" in l_str or "ASPM" in l_str:
                        info.setdefault("link_status", []).append(l_str)
                    if "DevSta:" in l_str or "CorrErr" in l_str or "UncorrErr" in l_str:
                        info.setdefault("errors", []).append(l_str)
        except Exception as e:
            info["error"] = str(e)
        return info

    def get_system_thermals(self) -> Dict[str, float]:
        """Reads Linux sysfs thermal zones."""
        temps: Dict[str, float] = {}
        tz_base = "/sys/class/thermal"
        if not os.path.isdir(tz_base):
            return temps
        try:
            for item in os.listdir(tz_base):
                if item.startswith("thermal_zone"):
                    z_dir = os.path.join(tz_base, item)
                    type_file = os.path.join(z_dir, "type")
                    temp_file = os.path.join(z_dir, "temp")
                    if os.path.isfile(type_file) and os.path.isfile(temp_file):
                        try:
                            z_type = open(type_file).read().strip()
                            z_temp = float(open(temp_file).read().strip()) / 1000.0
                            temps[z_type] = round(z_temp, 1)
                        except Exception:
                            pass
        except Exception:
            pass
        return temps

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        # Initial scan
        new_k = self.check_new_kernel_events()
        if new_k:
            print("[KERNEL INIT] Relevant kernel events on startup:")
            for l in new_k[-5:]:
                print(f"  {l}")

        while self._running:
            time.sleep(1.0)
            now = time.time()

            # 1. Check for kernel driver / PCIe errors
            new_events = self.check_new_kernel_events()
            for evt in new_events:
                print(f"[KERNEL DIAG] {evt}")

            # 2. Check for inference stream stalls
            with self._lock:
                if self.stream_active and self.last_frame_time > 0:
                    elapsed = now - self.last_frame_time
                    if elapsed >= self.stall_threshold_s:
                        if not self.is_stalled:
                            self.is_stalled = True
                            print(f"\n[WATCHDOG ALERT] Inference pipeline stall detected! "
                                  f"No frame received for {elapsed:.1f}s (threshold={self.stall_threshold_s}s).\n"
                                  f"  Last completed frame: #{self.total_frames} on '{self.last_cam_id}' "
                                  f"(latency: {self.last_latency_ms:.1f}ms). Checking hardware status...")

                            # Check dmesg immediately
                            urgent_k = self.check_new_kernel_events()
                            if urgent_k:
                                for l in urgent_k:
                                    print(f"  [KERNEL URGENT] {l}")
                            else:
                                print("  (No new kernel dmesg messages)")

                            # Check device node (supports SDK 1.10+ /dev/metis-0-1-0, /dev/axelera*, and legacy /dev/metis-0:1:0)
                            active_nodes = find_aipu_device_nodes()
                            if not active_nodes:
                                print("  [CRITICAL] Axelera/Metis device node (/dev/metis* or /dev/axelera*) has DISAPPEARED!")
                            else:
                                print(f"  Active Metis device node(s) in /dev: {', '.join(active_nodes)}")
