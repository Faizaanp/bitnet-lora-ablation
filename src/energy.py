"""Contribution E — GPU energy sampling (spec §7).

GPU benchmark paths (C1/C2/C6/C7) are sampled at ~10 Hz through NVML's
``nvidia-smi --query-gpu=power.draw`` interface; energy per prompt (J) and
tokens/joule feed the accuracy–latency–memory–energy Pareto table.  The
Phase-0 pilot confirmed the query works on the Colab L4 (22 W idle,
findings-v2 §2 gate 1).

CPU ternary paths (C3–C5) expose no reliable power counters, so this module
never fabricates a CPU number: callers simply get ``None`` and report tok/s
only.  Likewise, if ``nvidia-smi``/NVML is unavailable the sampler degrades
to a warning and ``stop() -> None`` — it never raises into a benchmark run.

The integration math is a pure stdlib trapezoid, unit-testable without a GPU.
"""
from __future__ import annotations

import dataclasses
import shutil
import subprocess
import threading
import time

_POWER_CMD = [
    "nvidia-smi",
    "--query-gpu=power.draw",
    "--format=csv,noheader,nounits",
]


def _warn(message: str) -> None:
    """Repo-style warning (cf. stats.py ``[stats][WARN]``); never raises."""
    print(f"[energy][WARN] {message}")


@dataclasses.dataclass(frozen=True)
class EnergySample:
    """Result of one start()/stop() sampling window."""

    joules: float
    samples: int
    mean_watts: float
    duration_s: float


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------

def integrate_power(power_readings, timestamps) -> float:
    """Integrate instantaneous watts over seconds by the trapezoid rule.

    ``power_readings[i]`` is the GPU power (W) at ``timestamps[i]`` (s).
    Returns joules.  Requires matching lengths and non-decreasing times; a
    single reading carries no duration and therefore contributes 0 J.
    """
    if len(power_readings) != len(timestamps):
        raise ValueError(
            f"power/timestamp length mismatch: "
            f"{len(power_readings)} vs {len(timestamps)}"
        )
    if len(power_readings) < 2:
        return 0.0

    joules = 0.0
    for i in range(1, len(power_readings)):
        dt = float(timestamps[i]) - float(timestamps[i - 1])
        if dt < 0:
            raise ValueError(
                f"timestamps must be non-decreasing (index {i}: "
                f"{timestamps[i - 1]} -> {timestamps[i]})"
            )
        joules += 0.5 * (float(power_readings[i]) +
                         float(power_readings[i - 1])) * dt
    return joules


def energy_per_prompt(joules, n_prompts):
    """Joules per benchmark prompt; ``None`` when undefined (spec §7)."""
    if joules is None or n_prompts is None:
        return None
    if n_prompts <= 0:
        return None
    return float(joules) / float(n_prompts)


def tokens_per_joule(tokens, joules):
    """Generated tokens per joule; ``None`` when energy is unknown/zero."""
    if tokens is None or joules is None:
        return None
    if joules <= 0:
        return None
    return float(tokens) / float(joules)


# ---------------------------------------------------------------------------
# NVML sampler
# ---------------------------------------------------------------------------

def _default_power_query():
    """One ``nvidia-smi`` power draw reading in watts, or None on failure."""
    proc = subprocess.run(
        _POWER_CMD, capture_output=True, text=True, timeout=5
    )
    if proc.returncode != 0:
        return None
    for line in (proc.stdout or "").splitlines():
        token = line.strip().rstrip(",")
        if not token:
            continue
        try:
            return float(token.split()[0])
        except (ValueError, IndexError):
            continue          # e.g. "[N/A]" before the GPU is initialized
    return None


class NvmlSampler:
    """Background NVML power sampler using ``nvidia-smi`` (spec §7).

    Usage::

        sampler = NvmlSampler(interval_ms=100).start()
        ... benchmark ...
        sample = sampler.stop()          # EnergySample | None

    All runtime failures (missing binary, permission errors, transient
    queries) are swallowed: ``stop()`` returns ``None`` after one warning so a
    benchmark never dies because energy telemetry is unavailable.
    """

    def __init__(self, interval_ms: int = 100, query_fn=None):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        self.interval_s = float(interval_ms) / 1000.0
        self._query_fn = query_fn
        self._stop_event = threading.Event()
        self._thread = None
        self._readings = []
        self._times = []
        self._unavailable = False
        self._query_error_logged = False

    def is_available(self) -> bool:
        """True when a query function is injected or nvidia-smi is on PATH."""
        if self._query_fn is not None:
            return True
        return shutil.which("nvidia-smi") is not None

    def _sample_once(self):
        query = self._query_fn or _default_power_query
        try:
            value = query()
        except Exception as exc:  # noqa: BLE001 - telemetry must not kill runs
            if not self._query_error_logged:
                _warn(f"power query failed ({exc}); continuing without it")
                self._query_error_logged = True
            return None
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _loop(self):
        while True:
            watts = self._sample_once()
            if watts is not None:
                self._readings.append(watts)
                self._times.append(time.perf_counter())
            if self._stop_event.wait(self.interval_s):
                break

    def start(self):
        """Start sampling in a daemon thread; returns ``self`` for chaining."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._readings = []
        self._times = []
        self._query_error_logged = False
        self._stop_event.clear()

        if not self.is_available():
            self._unavailable = True
            _warn("nvidia-smi not found — GPU energy sampling disabled")
            return self

        self._unavailable = False
        self._thread = threading.Thread(
            target=self._loop, name="nvml-power-sampler", daemon=True
        )
        self._thread.start()
        return self

    def stop(self):
        """Stop sampling and integrate; ``EnergySample`` or ``None``."""
        try:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=max(2.0, 5.0 * self.interval_s))
            self._thread = None

            if self._unavailable:
                return None
            if len(self._readings) < 2:
                _warn(
                    f"only {len(self._readings)} power sample(s) — "
                    f"cannot integrate energy"
                )
                return None

            duration = self._times[-1] - self._times[0]
            if duration <= 0:
                _warn("zero sampling duration — cannot integrate energy")
                return None
            joules = integrate_power(self._readings, self._times)
            sample = EnergySample(
                joules=joules,
                samples=len(self._readings),
                mean_watts=joules / duration,
                duration_s=duration,
            )
            self._readings = []
            self._times = []
            return sample
        except Exception as exc:  # noqa: BLE001 - never raise into benchmarks
            _warn(f"energy sampling failed ({exc}); returning None")
            return None
