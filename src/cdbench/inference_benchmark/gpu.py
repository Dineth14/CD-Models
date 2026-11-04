"""GPU telemetry for the inference benchmark: NVML (preferred) with an ``nvidia-smi`` XML fallback.

Nothing in this module initialises CUDA, so the orchestrator can inspect and monitor GPUs without creating a CUDA context
(a context on a shared GPU is itself a workload).  Both providers return the same :class:`GpuSnapshot`.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

#: clocks-throttle reason names (NVML bit -> name); the "hard" ones indicate real clock reduction rather than idle/app settings
NVML_THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost",
    0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown", 0x100: "display_clocks_setting",
}
HARD_THROTTLE = frozenset({"hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown", "sw_thermal_slowdown"})


class GpuGone(RuntimeError):
    """The GPU can no longer be queried (removed, reset, driver error)."""


@dataclass
class GpuProc:
    pid: int
    mem_mib: float | None
    kind: str = "compute"            # compute | graphics
    name: str = ""


@dataclass
class GpuSnapshot:
    ts: float
    index: int
    uuid: str
    name: str
    util_gpu: float | None
    util_mem: float | None
    mem_used_mib: float
    mem_total_mib: float
    temp_c: float | None = None
    power_w: float | None = None
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    throttle: list[str] = field(default_factory=list)
    mig_enabled: bool | None = None
    procs: list[GpuProc] = field(default_factory=list)
    #: False when the driver could not list processes (containers / permissions): idle state cannot then be proven
    proc_visibility: bool = True
    compute_capability: str | None = None
    driver: str | None = None

    @property
    def compute_procs(self) -> list[GpuProc]:
        return [p for p in self.procs if p.kind == "compute"]

    @property
    def graphics_procs(self) -> list[GpuProc]:
        return [p for p in self.procs if p.kind == "graphics"]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VisibleGpu:
    cuda_index: int       # index torch would use under the current CUDA_VISIBLE_DEVICES
    physical_index: int   # NVML / nvidia-smi index
    uuid: str
    name: str = ""


# ------------------------------------------------------------------ helpers
def _num(text: str | None) -> float | None:
    """'9291 MiB' / '85 %' / '299.15 W' -> float; 'N/A' / None -> None."""
    if text is None:
        return None
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def process_tree(root_pid: int) -> set[int]:
    """root_pid plus every descendant (read from /proc).  Used to tell the benchmark's own GPU processes from others'."""
    children: dict[int, list[int]] = {}
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat", "rb") as fh:
                    stat = fh.read().decode("utf-8", "replace")
                ppid = int(stat[stat.rindex(")") + 2:].split()[1])
                children.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError):
                continue
    except OSError:
        return {root_pid}
    seen, stack = {root_pid}, [root_pid]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def resolve_visible_devices(gpus: list[tuple[int, str, str]], cvd: str | None) -> list[VisibleGpu]:
    """Map ``CUDA_VISIBLE_DEVICES`` onto physical GPUs.

    ``gpus`` = [(physical_index, uuid, name)].  Accepts indices and (unique prefixes of) ``GPU-...`` UUIDs.  An unset variable
    means all GPUs; an empty / "-1" value means none.  Anything else (MIG ids, unknown tokens) raises ValueError so callers fail
    closed instead of guessing which device torch would use.
    """
    if cvd is None:
        return [VisibleGpu(i, p, u, n) for i, (p, u, n) in enumerate(sorted(gpus))]
    out: list[VisibleGpu] = []
    for tok in [t.strip() for t in cvd.split(",") if t.strip()]:
        if tok == "-1":
            break
        if tok.isdigit():
            hit = [g for g in gpus if g[0] == int(tok)]
        elif tok.upper().startswith("GPU-"):
            hit = [g for g in gpus if g[1].upper().startswith(tok.upper())]
            if len(hit) > 1:
                raise ValueError(f"CUDA_VISIBLE_DEVICES token {tok!r} matches several GPUs")
        else:
            raise ValueError(f"unsupported CUDA_VISIBLE_DEVICES token {tok!r} (MIG ids are not supported)")
        if not hit:
            raise ValueError(f"CUDA_VISIBLE_DEVICES token {tok!r} matches no GPU")
        p, u, n = hit[0]
        out.append(VisibleGpu(len(out), p, u, n))
    return out


# ------------------------------------------------------------------ providers
class GpuProvider:
    name = "base"

    def snapshots(self) -> list[GpuSnapshot]:
        raise NotImplementedError

    def snapshot(self, uuid: str) -> GpuSnapshot:
        for s in self.snapshots():
            if s.uuid == uuid:
                return s
        raise GpuGone(f"GPU {uuid} not found")

    def gpus(self) -> list[tuple[int, str, str]]:
        return [(s.index, s.uuid, s.name) for s in self.snapshots()]


def _parse_smi_gpu(g: ET.Element, index: int, driver: str | None, ts: float) -> GpuSnapshot:
    def t(path: str) -> str | None:
        e = g.find(path)
        return None if e is None else e.text

    reasons_el = g.find("clocks_event_reasons")
    if reasons_el is None:
        reasons_el = g.find("clocks_throttle_reasons")
    throttle: list[str] = []
    if reasons_el is not None:
        for e in reasons_el:
            if (e.text or "").strip() == "Active":
                throttle.append(re.sub(r"^clocks_(event|throttle)_reason_", "", e.tag))
    mig = t("mig_mode/current_mig")
    procs_el = g.find("processes")
    procs: list[GpuProc] = []
    visible = procs_el is not None
    if procs_el is not None:
        for p in procs_el.findall("process_info"):
            ptype = (p.findtext("type") or "C").upper()
            pid = p.findtext("pid")
            if not pid or not pid.strip().isdigit():
                visible = False
                continue
            for kind, flag in (("compute", "C"), ("graphics", "G")):
                if flag in ptype:
                    procs.append(GpuProc(int(pid), _num(p.findtext("used_memory")), kind, (p.findtext("process_name") or "").strip()))
    power = _num(t("gpu_power_readings/instant_power_draw")) or _num(t("gpu_power_readings/average_power_draw")) \
        or _num(t("power_readings/power_draw"))
    return GpuSnapshot(
        ts=ts, index=index, uuid=(t("uuid") or "").strip(), name=(t("product_name") or "").strip(),
        util_gpu=_num(t("utilization/gpu_util")), util_mem=_num(t("utilization/memory_util")),
        mem_used_mib=_num(t("fb_memory_usage/used")) or 0.0, mem_total_mib=_num(t("fb_memory_usage/total")) or 0.0,
        temp_c=_num(t("temperature/gpu_temp")), power_w=power,
        sm_clock_mhz=_num(t("clocks/sm_clock")), mem_clock_mhz=_num(t("clocks/mem_clock")),
        throttle=throttle, mig_enabled=None if mig in (None, "N/A") else mig.strip().lower() == "enabled",
        procs=procs, proc_visibility=visible, compute_capability=t("cuda_compute_capability") if g.find("cuda_compute_capability") is not None else None,
        driver=driver)


class SmiProvider(GpuProvider):
    """Fallback provider: one ``nvidia-smi -q -x`` call per snapshot (documented, no extra dependency)."""
    name = "nvidia-smi"

    def __init__(self, exe: str = "nvidia-smi", timeout: float = 30.0):
        self.exe, self.timeout = exe, timeout

    def _query(self, uuid: str | None = None) -> ET.Element:
        cmd = [self.exe, "-q", "-x"] + (["-i", uuid] if uuid else [])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise GpuGone(f"nvidia-smi failed: {e}") from e
        if r.returncode != 0:
            raise GpuGone(f"nvidia-smi exited {r.returncode}: {(r.stderr or r.stdout).strip()[:200]}")
        try:
            return ET.fromstring(r.stdout)
        except ET.ParseError as e:
            raise GpuGone(f"unparseable nvidia-smi output: {e}") from e

    def _from_root(self, root: ET.Element) -> list[GpuSnapshot]:
        ts, driver = time.time(), root.findtext("driver_version")
        return [_parse_smi_gpu(g, i, driver, ts) for i, g in enumerate(root.findall("gpu"))]

    def snapshots(self) -> list[GpuSnapshot]:
        return self._from_root(self._query())

    def snapshot(self, uuid: str) -> GpuSnapshot:
        snaps = self._from_root(self._query(uuid))
        for s in snaps:
            if s.uuid == uuid:
                return s
        raise GpuGone(f"GPU {uuid} not found")


class NvmlProvider(GpuProvider):
    """NVML provider (``pynvml`` / ``nvidia-ml-py``).  The module is injectable so the logic is testable without hardware."""
    name = "nvml"

    def __init__(self, nvml=None):
        if nvml is None:
            import pynvml as nvml          # noqa: PLC0415 - optional dependency
        self.N = nvml
        self.N.nvmlInit()

    @staticmethod
    def _s(x):
        return x.decode() if isinstance(x, bytes) else x

    def _procs(self, handle, kind):
        N = self.N
        fn = N.nvmlDeviceGetComputeRunningProcesses if kind == "compute" else N.nvmlDeviceGetGraphicsRunningProcesses
        out = []
        for p in fn(handle):
            mem = getattr(p, "usedGpuMemory", None)
            out.append(GpuProc(int(p.pid), None if mem is None or mem >= 2 ** 62 else mem / 2 ** 20, kind))
        return out

    def _snap(self, handle, index) -> GpuSnapshot:
        N, ts = self.N, time.time()
        mem = N.nvmlDeviceGetMemoryInfo(handle)

        def safe(fn, *a):
            try:
                return fn(*a)
            except Exception:                  # NVMLError_NotSupported etc.
                return None
        util = safe(N.nvmlDeviceGetUtilizationRates, handle)
        reasons = safe(N.nvmlDeviceGetCurrentClocksThrottleReasons, handle) or 0
        mig = safe(N.nvmlDeviceGetMigMode, handle)
        visible, procs = True, []
        try:
            procs = self._procs(handle, "compute") + self._procs(handle, "graphics")
        except Exception:                      # NoPermission / NotSupported: cannot prove the GPU is idle
            visible = False
        power = safe(N.nvmlDeviceGetPowerUsage, handle)
        cc = safe(N.nvmlDeviceGetCudaComputeCapability, handle)
        drv = safe(N.nvmlSystemGetDriverVersion)
        return GpuSnapshot(
            ts=ts, index=index, uuid=self._s(N.nvmlDeviceGetUUID(handle)), name=self._s(N.nvmlDeviceGetName(handle)),
            util_gpu=None if util is None else float(util.gpu), util_mem=None if util is None else float(util.memory),
            mem_used_mib=mem.used / 2 ** 20, mem_total_mib=mem.total / 2 ** 20,
            temp_c=safe(N.nvmlDeviceGetTemperature, handle, getattr(N, "NVML_TEMPERATURE_GPU", 0)),
            power_w=None if power is None else power / 1000.0,
            sm_clock_mhz=safe(N.nvmlDeviceGetClockInfo, handle, getattr(N, "NVML_CLOCK_SM", 1)),
            mem_clock_mhz=safe(N.nvmlDeviceGetClockInfo, handle, getattr(N, "NVML_CLOCK_MEM", 2)),
            throttle=[n for bit, n in NVML_THROTTLE_BITS.items() if reasons & bit],
            mig_enabled=None if mig is None else bool(mig[0]), procs=procs, proc_visibility=visible,
            compute_capability=None if cc is None else f"{cc[0]}.{cc[1]}", driver=self._s(drv) if drv else None)

    def snapshots(self) -> list[GpuSnapshot]:
        try:
            return [self._snap(self.N.nvmlDeviceGetHandleByIndex(i), i) for i in range(self.N.nvmlDeviceGetCount())]
        except Exception as e:
            raise GpuGone(f"NVML error: {e}") from e

    def snapshot(self, uuid: str) -> GpuSnapshot:
        for s in self.snapshots():
            if s.uuid == uuid:
                return s
        raise GpuGone(f"GPU {uuid} not found")


def get_provider(prefer: str = "auto") -> GpuProvider:
    """NVML when importable and initialisable, else nvidia-smi.  ``prefer`` = auto | nvml | smi."""
    if prefer in ("auto", "nvml"):
        try:
            return NvmlProvider()
        except Exception:
            if prefer == "nvml":
                raise
    return SmiProvider()


def process_gpu_memory_mib(provider: GpuProvider, uuid: str, pid: int) -> float | None:
    """Device memory the given process holds on ``uuid`` according to the driver (None if the driver does not list it).
    Process-specific, as opposed to the device-wide ``mem_used_mib``."""
    try:
        for p in provider.snapshot(uuid).procs:
            if p.pid == pid and p.mem_mib is not None:
                return p.mem_mib
    except GpuGone:
        pass
    return None
