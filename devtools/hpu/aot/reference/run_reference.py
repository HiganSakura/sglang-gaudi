"""Run the reference's generate.py on CPU with its six tilelang kernels in torch.

Adaptations, none touching the vendor's source:

  * CUDA -> CPU. `DeviceContext.__torch_function__` is the mechanism that injects
    `device=cuda` into every tensor constructor; making it a pass-through removes it
    rather than pushing another context on top.
  * the vendor's one-file checkpoint -> 48 HF shards.
  * `copy_` has no CPU kernel for `Float4_e2m1fn_x2`, so every fp4 parameter would
    silently keep its uninitialised values; those are byte-copied instead.
  * **`kernel` is replaced in `sys.modules` with a torch implementation.** `model.py`
    does `from kernel import ...`, so the substitution has to be in place before
    `runpy` imports it. tilelang has no HPU backend and cannot JIT without a CUDA
    device, so this is the only way to run the model at all.
"""
import glob
import os
import runpy
import sys

import torch
import torch.utils._device as _dev
import safetensors.torch as st

torch.cuda.set_device = lambda *a, **k: None
torch.cuda.current_device = lambda: 0
torch.cuda.device_count = lambda: 1
torch.cuda.is_available = lambda: False
torch.cuda.synchronize = lambda *a, **k: None
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self

_dev.DeviceContext.__torch_function__ = (
    lambda self, func, types, args=(), kwargs=None: func(*args, **(kwargs or {}))
)
_dev.CURRENT_DEVICE = None
torch.set_default_device("cpu")

CKPT = "/data/DeepSeek-V4.1-Flash"

# --- the tilelang kernels, in torch ------------------------------------------
sys.path.insert(0, "/tmp")
import torch_kernels  # noqa: E402

sys.modules["kernel"] = torch_kernels
_want = ("act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm",
         "sparse_attn", "hc_split_sinkhorn")
_have = [n for n in _want if hasattr(torch_kernels, n)]
print("  kernel -> torch_kernels: " + ", ".join(_have), flush=True)

# --- the checkpoint is 48 shards ---------------------------------------------
_orig_load_file = st.load_file


def load_model_sharded(model, filename, *a, **k):
    if os.path.exists(filename):
        return None
    files = sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors")))
    print(f"  loading {len(files)} shards", flush=True)
    state = {}
    for i, f in enumerate(files):
        state.update(_orig_load_file(f))
        if (i + 1) % 12 == 0:
            print(f"    {i + 1}/{len(files)}", flush=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  loaded: missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    return model


st.load_model = load_model_sharded
sys.modules["safetensors.torch"].load_model = load_model_sharded

# --- fp4 parameters cannot be `copy_`d on cpu --------------------------------
FP4 = getattr(torch, "float4_e2m1fn_x2", None)
_orig_load_state_dict = torch.nn.Module.load_state_dict


def load_state_dict_fp4(self, state_dict, strict=True, **kw):
    own = dict(self.named_parameters())
    plain, fp4 = {}, {}
    for key, value in state_dict.items():
        param = own.get(key)
        if param is not None and FP4 is not None and param.dtype == FP4:
            fp4[key] = value
        else:
            plain[key] = value
    result = _orig_load_state_dict(self, plain, strict=False, **kw)
    fixed = 0
    for key, value in fp4.items():
        param = own[key]
        if param.shape != value.shape:
            continue
        param.data.view(torch.uint8).copy_(value.view(torch.uint8))
        fixed += 1
    print(f"  fp4 parameters byte-copied: {fixed}", flush=True)
    return result


torch.nn.Module.load_state_dict = load_state_dict_fp4

sys.path.insert(0, os.getcwd())

# --- hook the layers, so the reference can be compared with the recipe ---------
# `model` has to be imported here, while the kernel shim is in place, so that the
# same module object `generate.py` will import is the one being patched.
import model as _model  # noqa: E402

DUMP_DIR = os.environ.get("REF_DUMP_DIR")
DUMP_LAYERS = {int(v) for v in os.environ.get("REF_DUMP_LAYERS", "0").split(",") if v != ""}

if DUMP_DIR:
    os.makedirs(DUMP_DIR, exist_ok=True)
    _orig_layer_init = _model.Transformer.__init__

    def _init(self, *a, **k):
        _orig_layer_init(self, *a, **k)
        print(f"  hooked {len(self.layers)} layers -> {DUMP_DIR}", flush=True)
        for _i, _layer in enumerate(self.layers):
            if _i not in DUMP_LAYERS:
                continue
            _orig = _layer.forward

            def _forward(*args, _orig=_orig, _i=_i, **kw):
                out = _orig(*args, **kw)
                import numpy as _np
                import torch as _t
                # A layer returns (x, ...) or just x; keep the first tensor.
                first = out[0] if isinstance(out, (tuple, list)) else out
                _np.save(os.path.join(DUMP_DIR, f"layer{_i}.npy"),
                         first.detach().float().cpu().numpy())
                return out

            _layer.forward = _forward

    _model.Transformer.__init__ = _init

os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29511")

sys.argv = ["generate.py"] + sys.argv[1:]
runpy.run_path("generate.py", run_name="__main__")
