"""Typo-proof guard for the peft/torchao version conflict (findings-v2 E11).

Colab preinstalls torchao 0.10.0. peft >= 0.21's LoRA dispatcher calls
`is_torchao_available()`, which RAISES ImportError on incompatible versions
instead of returning False -- so `get_peft_model()` / `PeftModel.from_pretrained()`
crash on any model containing a Linear-like layer. This study never uses
torchao, so we force the probe to report "unavailable", which selects peft's
standard (non-torchao) dispatch path.

Why in-code and not just `pip uninstall`: the uninstall lives in the shell
preflight, where a one-character typo (e.g. `torcha`) silently leaves the
incompatible version installed and training crashes again. Importing this
module makes training correct regardless of what the environment ships.

Usage: `from peft_torchao_guard import apply_guard` (also applied on import).
"""
_PATCHED = []


def apply_guard():
    """Force peft's torchao availability probes to False. Idempotent.

    Returns the list of patched module names (empty means nothing to patch,
    which is fine -- e.g. a future peft that no longer probes torchao).
    """
    global _PATCHED
    patched = []
    # The dispatcher (peft/tuners/lora/torchao.py) resolves the name from its
    # own module namespace at call time -> patch it there.
    try:
        import peft.tuners.lora.torchao as dispatch_module
        dispatch_module.is_torchao_available = lambda: False
        patched.append("peft.tuners.lora.torchao")
    except Exception:  # noqa: BLE001 - module missing in other peft layouts
        pass
    # Anything importing it from the canonical location in the future.
    try:
        import peft.import_utils as import_utils
        import_utils.is_torchao_available = lambda: False
        patched.append("peft.import_utils")
    except Exception:  # noqa: BLE001
        pass
    _PATCHED = patched
    return patched


def probe_returns_false():
    """Self-check: after the guard, the probe must not raise and must be False."""
    try:
        import peft.tuners.lora.torchao as dispatch_module
        return dispatch_module.is_torchao_available() is False
    except Exception:  # noqa: BLE001
        # module itself unavailable -> nothing can raise from it
        return True


apply_guard()
