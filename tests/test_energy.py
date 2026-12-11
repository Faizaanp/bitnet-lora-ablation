"""Energy integration + graceful-degradation tests (spec §7; no GPU).

The trapezoid math is checked against hand-computed windows; the NVML sampler
must return ``None`` (with a warning, never an exception) when ``nvidia-smi``
is absent or its query fails.
"""
import time

import pytest

import energy


# ---------------------------------------------------------------------------
# Trapezoid integration
# ---------------------------------------------------------------------------

def test_integrate_power_known_readings():
    # 100->200 W over 1 s, then 200->100 W over 2 s:
    # 0.5*(100+200)*1 + 0.5*(200+100)*2 = 150 + 300 = 450 J
    joules = energy.integrate_power([100.0, 200.0, 100.0], [0.0, 1.0, 3.0])
    assert joules == pytest.approx(450.0)


def test_integrate_power_constant_power_is_p_times_duration():
    assert energy.integrate_power([42.0, 42.0], [2.0, 4.0]) == pytest.approx(84.0)


def test_integrate_power_needs_two_points():
    assert energy.integrate_power([], []) == 0.0
    assert energy.integrate_power([100.0], [1.0]) == 0.0


def test_integrate_power_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length mismatch"):
        energy.integrate_power([1.0, 2.0], [0.0])


def test_integrate_power_rejects_time_travel():
    with pytest.raises(ValueError, match="non-decreasing"):
        energy.integrate_power([1.0, 2.0], [2.0, 1.0])


# ---------------------------------------------------------------------------
# Derived units
# ---------------------------------------------------------------------------

def test_energy_per_prompt():
    assert energy.energy_per_prompt(450.0, 3) == pytest.approx(150.0)
    assert energy.energy_per_prompt(450.0, 0) is None
    assert energy.energy_per_prompt(None, 3) is None


def test_tokens_per_joule():
    assert energy.tokens_per_joule(300, 450.0) == pytest.approx(2.0 / 3.0)
    assert energy.tokens_per_joule(300, 0.0) is None
    assert energy.tokens_per_joule(300, None) is None


# ---------------------------------------------------------------------------
# Graceful degradation (must never raise)
# ---------------------------------------------------------------------------

def test_missing_nvidia_smi_returns_none_with_warning(monkeypatch, capsys):
    monkeypatch.setattr(energy.shutil, "which", lambda _name: None)
    sampler = energy.NvmlSampler(interval_ms=10)
    assert sampler.is_available() is False
    sampler.start()
    assert sampler.stop() is None
    out = capsys.readouterr().out
    assert "WARN" in out and "nvidia-smi not found" in out


def test_failing_query_returns_none_without_raising(capsys):
    def boom():
        raise RuntimeError("NVML is gone")

    sampler = energy.NvmlSampler(interval_ms=5, query_fn=boom).start()
    time.sleep(0.03)
    assert sampler.stop() is None
    out = capsys.readouterr().out
    assert "WARN" in out and "power query failed" in out


def test_stop_without_start_is_none(capsys):
    assert energy.NvmlSampler(interval_ms=10).stop() is None
    assert "only 0 power sample(s)" in capsys.readouterr().out


def test_sampler_integrates_injected_constant_power():
    sampler = energy.NvmlSampler(
        interval_ms=10, query_fn=lambda: 42.0
    ).start()
    time.sleep(0.12)
    sample = sampler.stop()
    assert isinstance(sample, energy.EnergySample)
    assert sample.samples >= 2
    assert sample.mean_watts == pytest.approx(42.0, rel=1e-3)
    assert sample.joules > 0
    assert sample.duration_s > 0
