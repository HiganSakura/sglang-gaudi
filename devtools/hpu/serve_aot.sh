#!/bin/bash
# Serve DeepSeek-V4.1 Flash on the eight Gaudi2 cards of this host, decode step
# from the AOT recipes instead of from torch.compile.
#
# **This launcher has never produced a token, and it cannot as things stand.**
# The recipes load, the sections lay out, the const data transfers and
# `synLaunch` returns 0 -- and every output is zero, because the only `synLaunch`
# the complete runtime exports calls `allocateRecipeMemory` and writes to memory
# it owns. `ARCHIVE.md` has the measurements. **This file is kept as
# the shape the integration takes, not as something that works.**
#
# What it is: `serve.sh` plus the three variables the AOT seam reads, and nothing
# else. Everything load-bearing in `serve.sh` still applies:
#
#   * launch through `devtools/hpu/launch.py`, because the Habana runtime reads
#     its environment while the bridge library loads and the values have to belong
#     to the interpreter that imports it;
#   * `GC_KERNEL_PATH` names this build's kernel database as a **single path**;
#   * the recipe cache is required.
#
# What changes is the decode step's source. `deepseek_v4.py` routes decode to
#
#     hpu_dsv4_capture.aot_step_loop(self)      if aot_step_configured()
#     hpu_dsv4_capture.compiled_step_loop(self) otherwise
#
# and `aot_step_configured()` is `aot_step.stage_recipe_paths() is not None`,
# which is true exactly when all three of `SGLANG_HPU_DSV4_AOT_STAGE{1,2,3}_RECIPE`
# are set. **Setting them is the whole difference.** There is no flag, no
# fallback and no partial configuration: `aot_staged_layer_loop` raises
# `AotStepUnavailable` rather than degrading to the path it replaces.
#
# The three recipes are the layer's three launches, in order. `stage1.recipe` is
# the q/kv/attention-input half, `stage2.recipe` the attention and the residual
# write-back, `stage3.recipe` the MoE and the second write-back; sglang's own
# index path runs between 1 and 2 and its own routing between 2 and 3, because
# both are torch and neither is a kernel.
set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/opt/habana-venv/bin/python}"
[ -x "$PYTHON" ] || { echo "no python at $PYTHON; set PYTHON=" >&2; exit 2; }
MODEL_PATH="${MODEL_PATH:-/data/DeepSeek-V4.1-Flash}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-8031}"
RECIPE_CACHE="${RECIPE_CACHE:-$HOME/.cache/sglang/hpu_recipes}"

#: Where the three stage recipes were serialized. `devtools/hpu/aot` writes them
#: here; the files are `stage1.recipe`, `stage2.recipe`, `stage3.recipe`.
AOT_RECIPES="${AOT_RECIPES:-$HOME/aot_recipes}"
for n in 1 2 3; do
  f="$AOT_RECIPES/stage$n.recipe"
  [ -f "$f" ] || { echo "no stage$n recipe at $f; set AOT_RECIPES=" >&2; exit 2; }
done

# **`GC_KERNEL_PATH`, and it is one path, not a list.**
#
# `serve.sh` leaves this unset because the *native* loader names this build's
# database itself for the compiled path. The AOT recipes do not go through that
# loader: they talk to Synapse directly, and the recipe sections are full of
# `custom_deepseek_v41_*` operators that live only in this build's database.
#
# It has to be in the environment *before the process starts*: Synapse builds its
# kernel database during `import habana_frameworks.torch`, so setting it later --
# from the seam, or from `native.load` -- is too late.
#
# And it has to be exactly one path. `native._configure_kernel_database_path`
# records why: assigning `GC_KERNEL_PATH` replaces Synapse's built-in default
# rather than extending it, and a `custom.so:stock.so` list starts a server and
# then fails outright once the recipe cache is set --
# "Flag GC_KERNEL_PATH: Path is not a regular file".
#
# **The staged runtime this used to name has moved.** Every incomplete Synapse
# installation was moved to `/opt/trash-faulty-runtimes-20261010/`; the database
# itself is not a Synapse library: it is built from the tree (csrc/hpu/deepseek_v4) into the native library directory.
export GC_KERNEL_PATH="${GC_KERNEL_PATH:-/data/dsv41-1017/native/lib/libdeepseek_v4_gaudi2_kernels.so}"

# **The Synapse this names is the complete one, and it is named explicitly
# because it is the only choice left rather than the preferred one.**
#
# There were four installations. Three were 67 MB builds that export
# `synLaunchExt` and return `26` from `synGraphCompile` on driver
# `1.24.1-b336d5e`; all three are now in the trash. The remaining one,
# `/usr/lib/habanalabs/libSynapse.so`, is complete and matched to the driver and
# is the only runtime here that compiles -- and it has no `synLaunchExt`, which
# is why the outputs are zero.
#
# `aot_recipe` defaults to this same path, so the export states the fact rather
# than changing it.
# **Pinned, so every symbol resolves inside one installation.** Built by copying the
# `habanalabs-* 1.24.1-482` set to `/opt/habana-runtime-1.24.1-482/lib` and setting
# each ELF's `RPATH` to `$ORIGIN` with `patchelf`. Before that, this host had four
# installations and a process could bind `libSynapse.so` from one and
# `libSynapseMme.so` from another. `ldd` on the pinned copy now reports zero
# references to `/usr/lib/habanalabs`.
export SGLANG_HPU_SYNAPSE="${SGLANG_HPU_SYNAPSE:-/opt/habana-runtime-1.24.1-482/lib/libSynapse.so}"

export HABANA_VISIBLE_MODULES="${HABANA_VISIBLE_MODULES:-0,1,2,3,4,5,6,7}"
export PT_HPU_LAZY_MODE=0
export PT_HPU_RECIPE_CACHE_CONFIG="${PT_HPU_RECIPE_CACHE_CONFIG:-$RECIPE_CACHE,false,8192,false}"
export TRITON_GAUDI_BRIDGE_HELPER="${TRITON_GAUDI_BRIDGE_HELPER:-/opt/triton-bridge/host/libtriton_gaudi_bridge.so}"

# **The three variables, and they are the whole difference.**
export SGLANG_HPU_DSV4_AOT_STAGE1_RECIPE="$AOT_RECIPES/stage1.recipe"
export SGLANG_HPU_DSV4_AOT_STAGE2_RECIPE="$AOT_RECIPES/stage2.recipe"
export SGLANG_HPU_DSV4_AOT_STAGE3_RECIPE="$AOT_RECIPES/stage3.recipe"

cd "$REPO_ROOT"
exec "$PYTHON" "$REPO_ROOT/devtools/hpu/launch.py" --skip-runtime-check -- \
  --model-path "$MODEL_PATH" \
  --tp-size "$TP_SIZE" \
  --device hpu \
  --max-running-requests 1 \
  --ep-size "$TP_SIZE" \
  --moe-a2a-backend none \
  --cuda-graph-backend-decode=disabled \
  --cuda-graph-backend-prefill=disabled \
  --skip-server-warmup \
  --host 127.0.0.1 \
  --port "$PORT"
