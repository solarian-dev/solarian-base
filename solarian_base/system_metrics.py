"""Machine metrics for a run's System charts, the ones wandb's system monitor records.

Every GPU on the machine is read through NVML, so the rank-0 process that
tracks a multi-GPU run reports all of them. A reading a GPU does not support
(power on some cards) is left out rather than failing the sample.
"""

from __future__ import annotations

import contextlib
from typing import Any

import psutil

#: Key prefix; the run page charts these against time, one line per GPU.
PREFIX = "system/"


def _nvml_handles() -> list[Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        return [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    except Exception:  # noqa: BLE001 - no NVIDIA driver (a laptop) or no pynvml: CPU metrics only
        return []


def _gpu_metrics(index: int, handle: Any) -> dict[str, float]:
    import pynvml

    key = f"{PREFIX}gpu.{index}."
    out: dict[str, float] = {}
    with contextlib.suppress(pynvml.NVMLError):
        rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
        # Percent of time a kernel ran, and percent of time memory was read or written.
        out[key + "gpu"] = float(rates.gpu)
        out[key + "memory"] = float(rates.memory)
    with contextlib.suppress(pynvml.NVMLError):
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        out[key + "memoryAllocated"] = 100 * memory.used / memory.total
        out[key + "memoryAllocatedBytes"] = float(memory.used)
    with contextlib.suppress(pynvml.NVMLError):
        out[key + "temp"] = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
    with contextlib.suppress(pynvml.NVMLError):
        # NVML reports milliwatts.
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
        out[key + "powerWatts"] = power
        limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000
        out[key + "enforcedPowerLimitWatts"] = limit
        out[key + "powerPercent"] = 100 * power / limit
    return out


class SystemMonitor:
    """Samples the machine; disk and network totals count from construction."""

    def __init__(self) -> None:
        self._gpus = _nvml_handles()
        self._process = psutil.Process()
        self._disk_start = psutil.disk_io_counters()
        self._net_start = psutil.net_io_counters()
        # psutil.cpu_percent keeps its last reading per calling thread, and any
        # other caller on that thread resets it; the monitor keeps its own.
        self._cpu_last = psutil.cpu_times()

    def _cpu_percent(self) -> float:
        """Busy share of all cores since the previous sample."""
        now = psutil.cpu_times()
        idle = now.idle + getattr(now, "iowait", 0.0) - self._cpu_last.idle - getattr(self._cpu_last, "iowait", 0.0)
        total = sum(now) - sum(self._cpu_last)
        self._cpu_last = now
        return 100 * (total - idle) / total if total > 0 else 0.0

    def sample(self) -> dict[str, float]:
        out = {
            f"{PREFIX}cpu": self._cpu_percent(),
            f"{PREFIX}memory": psutil.virtual_memory().percent,
            f"{PREFIX}proc.memory.rssBytes": float(self._process.memory_info().rss),
            f"{PREFIX}disk./.usagePercent": psutil.disk_usage("/").percent,
        }
        disk = psutil.disk_io_counters()
        if disk is not None and self._disk_start is not None:
            out[f"{PREFIX}disk.in"] = float(disk.read_bytes - self._disk_start.read_bytes)
            out[f"{PREFIX}disk.out"] = float(disk.write_bytes - self._disk_start.write_bytes)
        net = psutil.net_io_counters()
        out[f"{PREFIX}network.sent"] = float(net.bytes_sent - self._net_start.bytes_sent)
        out[f"{PREFIX}network.recv"] = float(net.bytes_recv - self._net_start.bytes_recv)
        for index, handle in enumerate(self._gpus):
            out.update(_gpu_metrics(index, handle))
        return out
