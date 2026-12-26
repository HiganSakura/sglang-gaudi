import sys, pathlib, importlib, traceback
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
d = pathlib.Path.home() / "Dev/sglang-gaudi/python/sglang/srt/hardware_backend/hpu/dsv4"
mods = sorted(p.stem for p in d.glob("*.py") if p.stem != "__init__")
ok, failed = [], []
for m in mods:
    try:
        importlib.import_module(f"sglang.srt.hardware_backend.hpu.dsv4.{m}")
        ok.append(m)
    except Exception as e:
        failed.append((m, f"{type(e).__name__}: {e}"))
print(f"imported {len(ok)}/{len(mods)} dsv4 modules")
for m, e in failed:
    print(f"  FAIL {m}: {e}")
if not failed:
    print("ALL DSV4 MODULES IMPORT CLEANLY")
