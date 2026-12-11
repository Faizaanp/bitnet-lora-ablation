import importlib
import sys

out = {}
try:
    import bitsandbytes as bnb
    out["version"] = getattr(bnb, "__version__", "?")
    out["module_file"] = bnb.__file__.split("site-packages/")[-1]
    # 0.50.x loads its CUDA backend lazily; importing cextension proves the wheel
    cext = importlib.import_module("bitsandbytes.cextension")
    out["cextension"] = cext.__name__
except Exception as exc:  # noqa: BLE001
    out["error"] = f"{type(exc).__name__}: {exc}"[:200]

try:
    from transformers import BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True)
    out["bnb_config_ok"] = cfg.load_in_4bit is True and cfg.bnb_4bit_quant_type == "nf4"
except Exception as exc:  # noqa: BLE001
    out["bnb_config_ok"] = False
    out["config_error"] = f"{type(exc).__name__}: {exc}"[:200]

import torch
out["cuda"] = torch.cuda.is_available()
print("RESULT_JSON:", out)
