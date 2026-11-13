"""Telemetry contracts exercised without accessing a physical GPU."""
import pytest
import torch

from training.resources import ResourceMonitor


def test_cpu_monitor_reports_unavailable_gpu_measurements():
    monitor = ResourceMonitor("cpu")
    monitor.start()
    result = monitor.stop()
    assert result["telemetry_status"] == "cpu"
    assert result["gpu_energy_wh"] is None
    assert result["gpu_average_power_w"] is None
    assert result["gpu_memory_used_bytes"] is None
    assert result["wall_time_s"] >= 0
    with pytest.raises(RuntimeError, match="once"):
        monitor.start()


def test_energy_integrates_only_intervals_with_valid_power(monkeypatch):
    monitor = ResourceMonitor("cuda")
    monitor._read_memory = lambda: None
    monitor._handle = object()
    power = iter([100000, 200000, RuntimeError("unavailable"), 400000, 400000])
    class FakeNVML:
        def nvmlDeviceGetPowerUsage(self, handle):
            value = next(power)
            if isinstance(value, Exception):
                raise value
            return value
    monitor._nvml = FakeNVML()
    clock = iter([0., 2., 5., 9., 10.])
    monkeypatch.setattr("training.resources.time.perf_counter", lambda: next(clock))
    for _ in range(5):
        monitor._sample()
    assert monitor._energy_joules == 700.
    assert monitor._coverage_s == 3.
    assert monitor._power_samples == 4


def test_invalid_limits_fail_without_gpu_access():
    with pytest.raises(ValueError):
        ResourceMonitor(torch.device("cpu"), max_vram_gib=float("nan"))
