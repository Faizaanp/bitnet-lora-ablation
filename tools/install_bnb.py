import subprocess
import sys

print("installing bitsandbytes (B2 stage D trains Qwen 4-bit)...")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"],
                   capture_output=True, text=True)
print("pip rc:", r.returncode)
print((r.stderr or r.stdout or "")[-300:])

try:
    import bitsandbytes
    print("RESULT_JSON:", {"bitsandbytes": bitsandbytes.__version__,
                           "cuda_ok": bitsandbytes.cuda.is_available()})
except Exception as exc:  # noqa: BLE001
    print("RESULT_JSON:", {"bitsandbytes": None, "error": f"{type(exc).__name__}: {exc}"[:200]})
