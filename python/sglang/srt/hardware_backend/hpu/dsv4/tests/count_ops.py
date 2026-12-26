import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4 import native_ops
attach_bridge(); native_ops.register_dsv41_ops()
import torch
allops = torch._C._dispatch_get_all_op_names()
dsv = sorted(n for n in allops if "custom_deepseek_v41" in n)
vg = sorted(n for n in allops if n.startswith("vllm_gaudi::"))
print(f"dsv41 registered: {len(dsv)}")
print(f"vllm_gaudi registered: {len(vg)}")
for n in dsv: print("  ", n)
