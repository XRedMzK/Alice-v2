"""Read-only GPU telemetry and conservative memory guards for short experiments.

Power is measured for the entire physical GPU, including other processes and idle
consumption. Energy is a trapezoidal estimate over intervals with valid readings;
it is never an estimate of Alice's exclusive electricity use.
"""
from __future__ import annotations

import importlib
import math
import os
import threading
import time
from typing import Any

import torch

_GIB = 1024**3


class MemoryBudgetError(RuntimeError):
    """An observed GPU allocation or free-memory requirement violates the budget."""


class ResourceMonitor:
    def __init__(
        self,
        device: torch.device | str,
        max_vram_gib: float = 28,
        min_free_vram_gib: float = 0.25,
        sample_interval_s: float = 0.05,
    ) -> None:
        self.device = torch.device(device)
        if (not all(math.isfinite(value) for value in (max_vram_gib, min_free_vram_gib, sample_interval_s))
                or max_vram_gib <= 0 or min_free_vram_gib < 0 or sample_interval_s <= 0):
            raise ValueError("Memory limits and sample interval must be positive (minimum free may be zero).")
        self.max_bytes = int(max_vram_gib * _GIB)
        self.min_free_bytes = int(min_free_vram_gib * _GIB)
        self.sample_interval_s = sample_interval_s
        self._lock = threading.RLock()
        self._event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._nvml_initialized = False
        self._started: float | None = None
        self._ended: float | None = None
        self._previous_power: tuple[float, float] | None = None
        self._energy_joules = 0.0
        self._coverage_s = 0.0
        self._power_samples = 0
        self._latest_power: float | None = None
        self._used: int | None = None
        self._free: int | None = None
        self._total: int | None = None
        self._peak_used: int | None = None
        self._peak_allocated: int | None = None
        self._peak_reserved: int | None = None
        self._memory_limit_exceeded = False
        self._errors: dict[str, str] = {}
        self._status = "cpu" if self.device.type != "cuda" else "not_started"
        self.gpu_info: dict[str, Any] | None = None

    def _connect(self) -> None:
        if self.device.type != "cuda" or self._status != "not_started":
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false.")
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        self.gpu_info = {
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "cuda_device_index": index,
            "uuid": str(getattr(props, "uuid", "")) or None,
        }
        try:
            self._nvml = importlib.import_module("pynvml")
            self._nvml.nvmlInit()
            self._nvml_initialized = True
            uuid = getattr(props, "uuid", None)
            if uuid:
                uuid_text = uuid.decode() if isinstance(uuid, bytes) else str(uuid)
                if not uuid_text.startswith(("GPU-", "MIG-")):
                    uuid_text = "GPU-" + uuid_text
                self._handle = self._nvml.nvmlDeviceGetHandleByUUID(uuid_text)
            else:
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                token = visible.split(",")[index].strip() if visible else str(index)
                if token.startswith(("GPU-", "MIG-")):
                    self._handle = self._nvml.nvmlDeviceGetHandleByUUID(token)
                elif token.isdigit():
                    self._handle = self._nvml.nvmlDeviceGetHandleByIndex(int(token))
                else:
                    raise RuntimeError("Cannot map CUDA device to physical NVML device.")
            self._status = "nvml"
            for key, function, divisor in (
                ("power_limit_w", "nvmlDeviceGetPowerManagementLimit", 1000),
            ):
                try:
                    self.gpu_info[key] = getattr(self._nvml, function)(self._handle) / divisor
                except Exception as exc:
                    self.gpu_info[key] = None
                    self._errors[key] = str(exc)
            try:
                driver = self._nvml.nvmlSystemGetDriverVersion()
                self.gpu_info["driver_version"] = driver.decode() if isinstance(driver, bytes) else driver
            except Exception as exc:
                self.gpu_info["driver_version"] = None
                self._errors["driver_version"] = str(exc)
        except Exception as exc:
            self._handle = None
            self._status = "nvml_unavailable"
            self._errors["nvml"] = str(exc)

    def _read_memory(self) -> None:
        try:
            if self._handle is not None:
                try:
                    info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    self._used, self._free, self._total = int(info.used), int(info.free), int(info.total)
                    self._errors.pop("nvml_memory", None)
                except Exception as exc:
                    self._errors["nvml_memory"] = str(exc)
                    free, total = torch.cuda.mem_get_info(self.device)
                    self._used, self._free, self._total = int(total - free), int(free), int(total)
            else:
                free, total = torch.cuda.mem_get_info(self.device)
                self._used, self._free, self._total = int(total - free), int(free), int(total)
            self._peak_used = max(self._used, self._peak_used or 0)
            self._errors.pop("memory", None)
        except Exception as exc:
            self._used, self._free, self._total = None, None, None
            self._errors["memory"] = str(exc)
        try:
            self._peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            self._peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
            self._errors.pop("torch_memory", None)
        except Exception as exc:
            self._errors["torch_memory"] = str(exc)
        observed = [self._used, self._peak_allocated, self._peak_reserved]
        if any(value is not None and value > self.max_bytes for value in observed):
            self._memory_limit_exceeded = True

    def preflight(self) -> None:
        """Reject impossible requests before model/tensor allocation; never reserve VRAM."""
        if self.device.type != "cuda":
            return
        with self._lock:
            self._connect()
            self._read_memory()
            if self._free is None or self._used is None:
                raise RuntimeError("Cannot establish available GPU memory for preflight.")
            if self._free < self.min_free_bytes:
                raise MemoryBudgetError(
                    f"Only {self._free / _GIB:.3f} GiB GPU memory free; "
                    f"{self.min_free_bytes / _GIB:.3f} GiB minimum requested."
                )
            if self._used + self.min_free_bytes > self.max_bytes:
                raise MemoryBudgetError(
                    f"Observed GPU use ({self._used / _GIB:.3f} GiB) plus minimum "
                    f"headroom ({self.min_free_bytes / _GIB:.3f} GiB) exceeds "
                    f"the {self.max_bytes / _GIB:.3f} GiB budget."
                )

    def _sample(self) -> None:
        with self._lock:
            if self.device.type != "cuda":
                return
            self._read_memory()
            now = time.perf_counter()
            if self._handle is None:
                self._previous_power = None
                return
            try:
                power = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000
                if not 0 <= power < float("inf"):
                    raise ValueError("Invalid NVML power reading.")
                self._latest_power = power
                self._power_samples += 1
                if self._previous_power is not None:
                    previous_time, previous_power = self._previous_power
                    elapsed = max(0.0, now - previous_time)
                    self._energy_joules += (previous_power + power) * 0.5 * elapsed
                    self._coverage_s += elapsed
                self._previous_power = (now, power)
                self._errors.pop("power", None)
            except Exception as exc:
                self._latest_power = None
                self._previous_power = None
                self._errors["power"] = str(exc)

    def _poll(self) -> None:
        while not self._event.wait(self.sample_interval_s):
            self._sample()

    def start(self) -> None:
        if self._started is not None:
            raise RuntimeError("ResourceMonitor can only be started once.")
        self.preflight()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            self._peak_allocated = None
            self._peak_reserved = None
            self._memory_limit_exceeded = self._used is not None and self._used > self.max_bytes
        self._started = time.perf_counter()
        self._sample()
        if self.device.type == "cuda":
            self._thread = threading.Thread(target=self._poll, name="alice-gpu-monitor", daemon=True)
            self._thread.start()

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-safe telemetry; unavailable measurements are None, never zero."""
        if self._started is not None and self._ended is None:
            self._sample()
        with self._lock:
            elapsed = (
                (self._ended if self._ended is not None else time.perf_counter()) - self._started
                if self._started is not None else 0.0
            )
            return {
                "wall_time_s": max(0.0, elapsed),
                "gpu_energy_wh": self._energy_joules / 3600 if self._coverage_s > 0 else None,
                "gpu_average_power_w": self._energy_joules / self._coverage_s if self._coverage_s > 0 else None,
                "gpu_power_w": self._latest_power,
                "gpu_power_samples": self._power_samples,
                "gpu_power_coverage_s": self._coverage_s,
                "gpu_memory_used_bytes": self._used,
                "gpu_memory_free_bytes": self._free,
                "gpu_memory_total_bytes": self._total,
                "gpu_peak_memory_used_bytes": self._peak_used,
                "cuda_peak_allocated_bytes": self._peak_allocated,
                "cuda_peak_reserved_bytes": self._peak_reserved,
                "memory_limit_exceeded": self._memory_limit_exceeded,
                "telemetry_status": self._status,
                "telemetry_errors": dict(self._errors),
            }

    def stop(self) -> dict[str, Any]:
        if self._ended is None:
            self._event.set()
            if self._thread is not None:
                self._thread.join()
            if self._started is not None:
                self._sample()
            self._ended = time.perf_counter()
            if self._nvml_initialized:
                try:
                    self._nvml.nvmlShutdown()
                except Exception as exc:
                    self._errors["nvml_shutdown"] = str(exc)
                self._nvml_initialized = False
        return self.snapshot()
