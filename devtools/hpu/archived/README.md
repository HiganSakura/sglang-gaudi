# Archived runtime modules

Modules that belonged to a topology the tree no longer serves, kept here rather than in the package: the package is
what a server imports, and a module nothing imports but that still sits beside the live ones reads as supported.

Moving a module here is the archival step of `EXPERT_RESIDENCY_PLAN.md` 5, and `test_archived_modules.py` enforces
it: no module in this directory may be imported from `python/`.  Restoring one is a `git mv` back plus removing its
name from that test's list.

| module | was | why it is here |
| --- | --- | --- |
| `prepared_tp4.py` | `hardware_backend/hpu/dsv4/` | composes a TP4 rank's weights from the TP2 x PP2 prepared directory. Nothing imports it: the TP4 layout was measured and withdrawn (SERVING_PERFORMANCE.md 37, 58, 92), and DP-X is now the only layout the launcher accepts. Its history is in `git log --follow`. |
| `pp_wire.py` (+ `tests/test_port_wire_and_verify.py`) | `hardware_backend/hpu/dsv4/` | the stage hand-off codec: BF16 hidden state plus the FP32 pre-mix statistics, encoded for the PP pair. Only its own test imported it - the runtime never did, because the hand-off goes through the shared state pool rather than this codec - so the test moved with it. Its history is in `git log --follow`. |

| `tp2_prepared.py` | `hardware_backend/hpu/` | the TP2 prepared-plan machinery: lowering the reductions into one native exchange, the plan cache, fixed replay and the fast-replay wrapper. What the live path used from it was four no-ops at the default flags (`forward_stream` was the identity, `forward_on_default_stream` false, `stream_wait_previous_step` did nothing, `fast_replay_enabled` false), so the call sites were deleted rather than replaced and the six `SGLANG_HPU_TP2_*` flags it read went with it. `capture.py`'s two program factories now trace every step, which is what they did with fast replay off. `SGLANG_HPU_TP2_BRIDGE` stays: `native_ops` binds through the bridge. |
| `scheduler_pp_mixin.py` | `managers/` | the pipeline-parallel scheduler: 75 methods covering the stage event loops, the ring hand-offs, PP+spec and PP2 streaming. The `Scheduler` inherited it, and its two call sites were both provably PP-only (`is_idle`'s drain check and the PP+spec verify rebuild, which needs `pp_size > 1`). Removing it also removed the base class and the import; a `pp_size > 1` layout now fails at the top of `Scheduler.__init__` with an explanation instead of an `AttributeError`. |

Still live, and deliberately so:

* `prepared_load` (formerly `prepared_tp4_load`, with `prepared_assign`, `prepared_assignment`, `prepared_loader`) is **the prepared-directory
  loader for the one-card path too**: `model_loader/loader.py` calls `load_rank` whenever
  `SGLANG_HPU_DSV41_PREPARED_DIR` is set, which is how a single card loads the whole model.  Archiving the module
  would archive the only way weights are loaded at all; what is removable is the *stage* logic inside it (`load_rank`
  for a `pp_size > 1` rank, `load_rank_by_layers`), which is a refactor of that module, not an archival.
* `csrc/hpu/tp2_bridge/` is the C++ side of the same path, with 26 references from Python; its Python binding is `hpu_bridge` (formerly `tp2_bridge`), which must not be confused with the archived `tp2_prepared`.

The PP flag registrations in `environ.py` are being audited next: the mixin was their main reader, so several are
expected to be dead now.
