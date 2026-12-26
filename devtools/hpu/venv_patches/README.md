# Host patches for the Habana venv

Three edits to installed packages were needed before DeepSeek-V4.1 Flash would
load on `gaudi-host`. They live in `/opt/habana-venv`, not in this repository,
so a reprovision silently loses them — and every one of them fails in a way that
does not point at the package that caused it.

Reapply them with the venv's own interpreter:

```console
/opt/habana-venv/bin/python devtools/hpu/venv_patches/apply.py
/opt/habana-venv/bin/python devtools/hpu/venv_patches/apply.py --check
```

`--check` writes nothing and exits non-zero if anything is unpatched, so it
belongs in an image build's smoke test. Everything is idempotent. `--venv PATH`
targets a venv other than the running interpreter's, and
`--restore-torchaudio` puts that package back for bisecting.

The script patches by *transformation*, not by replaying a diff. A provision
will not necessarily carry the same torchvision or flashinfer build, and a
context-sensitive diff fails closed on a version bump while the transformation
still describes the intent. The diffs as they were actually applied are kept
beside it for the record.

## What each patch is

### torchvision 0.28.0+cu130 — `_meta_registrations.py`

The wheel's Python half registers fake implementations for `torchvision::nms`
and `torchvision::qnms` while its own `_C` extension on this host defines
neither, so `import torchvision` raises

```
RuntimeError: operator torchvision::nms does not exist
```

That takes down everything importing it, including transformers'
`AutoImageProcessor`, which is on the model-load path. Nothing can be
registered for an operator that does not exist, so the decorator becomes
tolerant of `RuntimeError` and the registrations stay for builds that do have
them.

### flashinfer-python 0.6.18 — `__init__.py`

flashinfer is CUDA-only and SGLang imports it behind `try/except ImportError`.
On a Gaudi host `torch.cuda.is_available()` is `False`, so the import got *past*
that guard and then died deeper inside a device query with

```
AssertionError: Torch not compiled with CUDA enabled
```

which the callers do not catch. Raising `ImportError` at the top of the module
is both the truth and the contract the callers already implement.

### torchaudio 2.11.0 — moved aside, not patched

torchaudio is built against an ABI this torch does not provide and importing it
aborts the process rather than raising, so `try/except ImportError` does not
contain it. The package and its `.dist-info` are moved to
`/opt/habana-venv/.disabled-pkgs/`; `import torchaudio` then fails with
`ModuleNotFoundError`, which callers do handle.

## Things that are *not* in here

- **`GC_KERNEL_PATH` and the recipe cache.** Those belong to the runtime
  configuration, not to the venv, and the platform and `native.py` set them.
  See `devtools/hpu/serve.sh` and the Gaudi page in `docs/`.
- **The triton 3.8.0 → 3.7.1 downgrade and the `orjson` install.** Those came
  from installing this checkout with `uv pip install -e .`, which is
  reproducible by definition, and they are not source edits.
- **Anything under `datasets/`.** Those files show a recent mtime because the
  package was installed then, not because it was modified.

## Verifying a reprovision

```console
/opt/habana-venv/bin/python devtools/hpu/venv_patches/apply.py --check
/opt/habana-venv/bin/python -c "import torchvision, transformers; print('ok')"
/opt/habana-venv/bin/python -c "
import importlib.util
assert importlib.util.find_spec('torchaudio') is None, 'torchaudio is importable'
print('torchaudio is disabled')
"
```

Then `devtools/hpu/serve.sh`, and expect the first request after the process
starts to take ~52 s while it warms and the next ones ~3.6 s.
