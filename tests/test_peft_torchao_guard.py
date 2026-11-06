"""Tests for the peft/torchao guard (findings-v2 E11).

The guard must never raise and must make peft's torchao probe return False
regardless of what the environment ships. Runs on CPU, no model download.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import peft_torchao_guard


def test_guard_is_idempotent():
    first = peft_torchao_guard.apply_guard()
    second = peft_torchao_guard.apply_guard()
    assert first == second
    assert isinstance(first, list)


def test_probe_returns_false_after_guard():
    peft_torchao_guard.apply_guard()
    assert peft_torchao_guard.probe_returns_false() is True


def test_probe_actually_does_not_raise():
    """Directly exercise the patched callable (the exact crash site)."""
    peft_torchao_guard.apply_guard()
    import peft.tuners.lora.torchao as dispatch_module
    result = dispatch_module.is_torchao_available()   # used to raise here
    assert result is False


def test_guard_active_on_import():
    """Importing the module applies the guard (defense in depth)."""
    import importlib
    importlib.reload(peft_torchao_guard)
    import peft.tuners.lora.torchao as dispatch_module
    assert dispatch_module.is_torchao_available() is False
