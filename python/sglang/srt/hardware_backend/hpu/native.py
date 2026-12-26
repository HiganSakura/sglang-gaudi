"""Native Gaudi DeepSeek-V4.1 operator loader.

SGLang's Gaudi path calls the prebuilt Gaudi2 operators registered by the
DeepSeek-V4.1 extension (``hpu_dsv4_sparse_attn_pt2*.so``) instead of any
torch emulation.  This module locates, loads, and validates that extension
once per process so a partial or missing install fails at startup.

The extension path comes from, in order:

* ``SGLANG_HPU_DSV4_NATIVE_LIBRARY`` — an explicit ``.so`` path;
* ``SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR`` — a directory holding
  ``hpu_dsv4_sparse_attn_pt2*.so``;
* ``<this package>/dsv4/lib`` — where an installed build is expected to put it.

There is deliberately no fallback to another engine's environment variables or
install tree: this integration discovers its own extension, and a missing one
fails closed with an actionable message rather than silently picking up a
foreign build.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch

_ENV_LIBRARY = "SGLANG_HPU_DSV4_NATIVE_LIBRARY"
_ENV_DIR = "SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR"

_KERNELS_LIBRARY = "libdeepseek_v4_gaudi2_kernels.so"
_EXTENSION_GLOB = "hpu_dsv4_sparse_attn_pt2*.so"

# SynapseAI's own kernel database lives at /usr/lib/habanalabs/libtpc_kernels.so
# and is not named here on purpose. GC_KERNEL_PATH takes one path, and what it
# has to name is the *custom* database; Synapse reaches its own default without
# being told. Naming both produced a "Path is not a regular file" failure.

# Builds install the extension beside this module.
_DEFAULT_LIBRARY_DIR = Path(__file__).parent / "dsv4" / "lib"

# Operators the supported C1 prefill+decode path calls.  A missing op means
# the installed extension is older than this SGLang integration.
REQUIRED_OPS: tuple[str, ...] = (
    "custom_deepseek_v41_prefill_mla_mme_gaudi2",
    "custom_deepseek_v41_mla_mme_gaudi2",
    "custom_deepseek_v4_sparse_attn_bf16_gaudi2",
    "custom_deepseek_v41_q_norm_projection_rope_gaudi2",
    "custom_deepseek_v41_kv_norm_rope_bf16_gaudi2",
    "custom_deepseek_v41_attention_norm_bf16_gaudi2",
    "custom_deepseek_v41_compressor_pair_bf16_gaudi2",
    "custom_deepseek_v41_index_keys_gaudi2",
    "custom_deepseek_v41_prefill_index_scores_gaudi2",
)

# Operators of the optional profiles.  They are validated only when the profile
# is enabled, so a deployment that runs the static C1 path is not rejected for
# an operator only the runtime indexer or the decoded KV mirror would call.
RUNTIME_INDEXER_OPS: tuple[str, ...] = (
    "custom_deepseek_v41_index_reduce_bf16_gaudi2",
    "custom_deepseek_v41_index_scores_gaudi2",
    "custom_deepseek_v41_index_threshold_gaudi2",
    "custom_deepseek_v41_index_emit_gaudi2",
)

DECODED_KV_OPS: tuple[str, ...] = (
    "custom_deepseek_v41_prefix_layout_r1_i32_gaudi2",
    "custom_deepseek_v41_prefix_layout_r2_i32_gaudi2",
    "custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2",
    "custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2",
)

_loaded: bool = False
_loaded_extension: Optional[str] = None

# The materializing wrapper of each operator, keyed by name and built on first
# use.  A wrapper holds no per-call state, so one per name lasts the process.
_shims_registered = False
_materialized_ops: dict[str, Callable] = {}


class NativeGaudiUnavailable(RuntimeError):
    """Raised when the native Gaudi DeepSeek-V4.1 extension is unavailable."""


def resolve_extension_path() -> Optional[str]:
    """Return the path of the V4.1 extension, or None when it cannot be found."""
    explicit = os.environ.get(_ENV_LIBRARY)
    if explicit:
        return explicit if os.path.isfile(explicit) else None

    directories = [os.environ.get(_ENV_DIR), str(_DEFAULT_LIBRARY_DIR)]
    for directory in directories:
        if not directory or not os.path.isdir(directory):
            continue
        matches = sorted(glob.glob(os.path.join(directory, _EXTENSION_GLOB)))
        if matches:
            return matches[0]
    return None


def _registered(name: str) -> bool:
    """Return whether the loaded extension registers one operator."""
    return hasattr(torch.ops.custom_op, name)


def _configure_kernel_database_path(kernels: str) -> None:
    """Name this build's kernel database in ``GC_KERNEL_PATH``.

    Synapse locates the custom TPC kernels through ``GC_KERNEL_PATH``, and
    *assigning* that variable replaces its built-in default rather than
    extending it. So this cannot be a ``setdefault``: with the variable already
    set -- by the launch environment, or by the Triton driver -- a setdefault is
    a no-op and this build's operators never reach the KernelDB. Every graph
    that uses one then fails to compile with ``synStatus 26``, which names
    neither the library nor the operator.

    **It has to be one path, not a list.** This previously prepended to whatever
    was already there and appended ``/usr/lib/habanalabs/libtpc_kernels.so``,
    producing ``custom.so:stock.so``. That starts a server -- the plain
    initialisation path tolerates the list -- and then fails outright as soon as
    ``PT_HPU_RECIPE_CACHE_CONFIG`` is set, which is the configuration that makes
    the compiled path worth using:

        PT_SYNHELPER Flag GC_KERNEL_PATH: Path is not a regular file:
        .../libdeepseek_v4_gaudi2_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so

    The reference deployment never did this: its launcher sets
    ``GC_KERNEL_PATH`` to the single ``libdeepseek_v4_gaudi2_kernels.so``. The
    stock database stays reachable through Synapse's own default; it is the
    *custom* database that has to be named.
    """
    if os.environ.get("GC_KERNEL_PATH") == kernels:
        return
    os.environ["GC_KERNEL_PATH"] = kernels


def configure_kernel_database() -> None:
    """Put this build's kernel database in ``GC_KERNEL_PATH``, without loading.

    Safe to call before the Habana bridge is imported, and it must be: Synapse
    reads ``GC_KERNEL_PATH`` when it builds its kernel database, which happens
    during ``import habana_frameworks.torch``. Configuring it from
    :func:`load` is too late -- by then the database is built, the custom
    operators are not in it, and every graph that uses one fails to compile with
    ``synStatus 26``, a message that mentions neither the library nor the op.

    Silent when the extension (and so its kernel library) is not installed;
    :func:`load` is what fails closed.
    """
    extension = resolve_extension_path()
    if extension is None:
        return
    kernels = os.path.join(os.path.dirname(extension), _KERNELS_LIBRARY)
    if os.path.isfile(kernels):
        _configure_kernel_database_path(kernels)


def require_ops(names: Iterable[str], profile: str) -> None:
    """Fail closed when the extension lacks an enabled profile's operators."""
    if not _loaded:
        load()
    missing = [name for name in names if not _registered(name)]
    if missing:
        raise NativeGaudiUnavailable(
            f"the native Gaudi DeepSeek-V4.1 extension does not register the "
            f"{profile} operators: {', '.join(missing)}. Install a build that "
            "provides them, or disable the profile."
        )


def load() -> str:
    """Load the native extension once and return its path.

    Fails closed with :class:`NativeGaudiUnavailable` when the extension is not
    found or does not register every required operator.
    """
    global _loaded, _loaded_extension
    if _loaded:
        assert _loaded_extension is not None
        return _loaded_extension

    from sglang.srt.hardware_backend.hpu import synapse_compat

    synapse_compat.maybe_install_cat_workaround()

    extension = resolve_extension_path()
    if extension is None:
        raise NativeGaudiUnavailable(
            "the native Gaudi DeepSeek-V4.1 extension "
            f"({_EXTENSION_GLOB}) was not found; set {_ENV_LIBRARY} or "
            f"{_ENV_DIR} to the built native libraries."
        )

    directory = os.path.dirname(extension)
    kernels = os.path.join(directory, _KERNELS_LIBRARY)
    if os.path.isfile(kernels):
        _configure_kernel_database_path(kernels)
    torch.ops.load_library(extension)

    missing = [name for name in REQUIRED_OPS if not _registered(name)]
    if missing:
        raise NativeGaudiUnavailable(
            "the native Gaudi DeepSeek-V4.1 extension is missing required "
            f"operators: {', '.join(missing)}."
        )

    _loaded = True
    _loaded_extension = extension
    return extension


def is_loaded() -> bool:
    return _loaded


def _aliases_storage(value: torch.Tensor) -> bool:
    """Whether ``value`` is a view over storage it does not own.

    Habana's lazy frontend prepares the launch input stack through each
    argument's storage, so a view comes out of that as an empty tensor and the
    whole graph fails with ``Empty tensor optional ... Has value: 1``.
    ``Tensor._base`` alone is not enough to spot one: ``detach()`` returns a
    tensor that shares its source's storage while clearing ``_base`` and
    ``_is_view()``.  Comparing the storage size against the tensor size catches
    that case as well, at the cost of also flagging a view that spans its whole
    storage (already caught by ``_base``).
    """
    if value._base is not None:
        return True
    if value._is_view():
        return True
    return value.untyped_storage().nbytes() != value.numel() * value.element_size()


# Diagnostic: clone *every* read-only argument handed to a native operator,
# not just the ones ``_aliases_storage`` recognises.  A lazy launch stack built
# through storage that the tensor only partly owns comes out empty, and some
# aliases (a full-span ``detach``, a view the frontend re-based) are not
# detectable from Python; this proves whether the detector's blind spot is what
# breaks a lazy graph.  Never enable in serving - it copies every operand.
_CLONE_ALL = os.environ.get("SGLANG_HPU_DSV4_NATIVE_CLONE_ALL", "0") == "1"


def own_storage(value):
    """Return ``value`` with its own storage when it aliases someone else's."""
    # Inside a compiled graph the operand is a graph value, not caller storage, and ``_aliases_storage`` reads
    # ``untyped_storage()``, which Dynamo cannot trace: each call was a graph break that split every enclosing frame of
    # the decode MoE into its own region (643 region entries per stage per token).  The aliasing hazard is lazy-only.
    if torch.compiler.is_compiling():
        return value
    if isinstance(value, torch.Tensor) and (_CLONE_ALL or _aliases_storage(value)):
        return value.clone()
    return value


def _writable_arguments(operation) -> tuple[frozenset[int], frozenset[str]]:
    """Positions and names of the arguments the schema declares as mutated.

    Cloning those would turn an in-place cache write into a write to a
    discarded copy, so they keep the caller's tensor even when it aliases
    storage.
    """
    overload = getattr(operation, "default", operation)
    schema = getattr(overload, "_schema", None)
    if schema is None:
        return frozenset(), frozenset()
    positions: set[int] = set()
    names: set[str] = set()
    for index, argument in enumerate(schema.arguments):
        alias = argument.alias_info
        if alias is not None and alias.is_write:
            positions.add(index)
            names.add(argument.name)
    return frozenset(positions), frozenset(names)


_lazy_frontend: Optional[bool] = None


def _lazy_frontend_enabled() -> bool:
    """Whether this process runs the Habana lazy frontend (resolved once)."""
    global _lazy_frontend
    if _lazy_frontend is None:
        from sglang.srt.hardware_backend.hpu.lazy import lazy_mode_enabled

        _lazy_frontend = lazy_mode_enabled()
    return _lazy_frontend


def _materialized(operation):
    """Wrap an operator so every read-only tensor argument owns its storage.

    The rewrite exists for the Habana *lazy* frontend, which prepares a launch
    input stack through each argument's storage and turns a view into an empty
    tensor (``Empty tensor optional ... Has Value: 1``); see
    ``AUDIT_vs_habana_fork.md`` "Native ``custom_op`` operators reject *view*
    arguments".  Eager dispatch builds no such stack, so the rewrite buys
    nothing there and costs both ways.  It is three tensor queries per
    argument, and the eager DeepSeek-V4.1 path asks for these operators about a
    hundred times per decoder layer, forty layers per decoded token.  Worse,
    ``Tensor._is_view`` and ``untyped_storage().nbytes()`` are exactly the calls
    Dynamo cannot trace: measured on ``gaudi-host``, a chain of eight native
    ops compiled into a graph break per argument and ran at 1.090 ms against
    0.400 ms free-running eager (``~/probe_compile2.py``).  That is why the
    eager decode-branch capture bought nothing.  Gate the rewrite on the
    frontend that needs it, and hand Dynamo the operator itself.
    """
    if not _lazy_frontend_enabled():
        return operation

    writable_positions, writable_names = _writable_arguments(operation)

    def call(*args, **kwargs):
        materialized = [
            arg if index in writable_positions else own_storage(arg)
            for index, arg in enumerate(args)
        ]
        if not kwargs:
            # Every wrapper in the tree passes positionals; building the empty
            # dict and unpacking it again would cost that same amount on each
            # of the thousands of calls a decoded token makes.
            return operation(*materialized)
        return operation(
            *materialized,
            **{
                key: value if key in writable_names else own_storage(value)
                for key, value in kwargs.items()
            },
        )

    return call


def _ensure_python_shims() -> None:
    """Register the Python op shims once, ignoring a tree that does not have them."""
    global _shims_registered
    if _shims_registered:
        return
    _shims_registered = True
    try:
        from sglang.srt.hardware_backend.hpu.dsv4 import native_ops

        native_ops.register_dsv41_ops()
    except Exception:  # pragma: no cover - a partial install should not break every call
        pass


def materialize_all(prefix: str = "custom_deepseek_v4") -> int:
    """Build the wrapper of every registered ``custom_op`` operator named ``prefix*`` now; returns how many.

    :func:`op` caches wrappers in ``_materialized_ops``, and a compiled program that traced ``op(name)`` guards on
    whether that dict holds ``name``.  An operator first used after a program was compiled therefore changed the
    dict and failed every program's guard: the decode step recompiled mid-serving, for ~40-70 s, the first time a
    prefill reached a new operator (``index_scores`` at a 1024-row search; SERVING_PERFORMANCE.md 425).
    Materializing every operator before the first compile keeps the dict fixed while serving.  The prefix covers the
    V4 operators as well: ``custom_deepseek_v4_sparse_attn_bf16_gaudi2`` was missed by a V4.1-only prefix, and the
    eager prefill reaching it recompiled the decode step on every long request (SERVING_PERFORMANCE.md 440).
    """
    _ensure_python_shims()
    count = 0
    for name in dir(torch.ops.custom_op):
        if name.startswith(prefix) and name not in _materialized_ops:
            try:
                op(name)
                count += 1
            except Exception:  # an operator the extension does not provide keeps failing closed at its call site
                pass
    return count


def op(name: str):
    """Return a loaded operator, requiring the extension first.

    The wrapper is built once per operator name.  Building it walks the
    operator's schema for the arguments it mutates and allocates a closure,
    and the eager DeepSeek-V4.1 path asks for the same handful of operators
    about a hundred times per decoder layer, forty layers per decoded token.
    A name the extension does not register is not cached, so it keeps failing
    closed on every call.
    """
    wrapped = _materialized_ops.get(name)
    if wrapped is not None:
        return wrapped
    # Ensure the Python shims are registered before looking anything up.  This is the single
    # point every operator access passes through, and it is the only place where registration can
    # be guaranteed: it was previously done in ``attach_bridge()``, which the tree never calls,
    # so no shim was ever registered on the production path.  Doing it here means the question
    # "is this op available" is answered after the Python implementations have had their chance,
    # not before.
    _ensure_python_shims()
    # Look for the operator BEFORE requiring the prebuilt extension.  The shims register into the
    # same ``torch.ops.custom_op`` namespace, so an operator can be present without the .so;
    # calling ``load()`` first made them unreachable behind the very dependency they exist to
    # replace.
    operation = getattr(torch.ops.custom_op, name, None)
    if operation is None and not _loaded:
        load()
        operation = getattr(torch.ops.custom_op, name, None)
    if operation is None:
        raise NativeGaudiUnavailable(
            f"the native Gaudi DeepSeek-V4.1 extension does not register {name}. "
            "Install a build that provides it, or run without the Gaudi "
            "DeepSeek-V4.1 path."
        )
    wrapped = _materialized(operation)
    _materialized_ops[name] = wrapped
    return wrapped
