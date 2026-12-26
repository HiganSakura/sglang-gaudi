# Development tooling moved out of the shipped package

These modules are the **validation harness** for the DeepSeek-V4.1 Gaudi port, not part of
the served runtime. Nothing reachable from the server imports them — checked by parsing the
import graph from `model_runner`, `deepseek_v4`, `scheduler`, `platforms/hpu` and
`layers/engram`, not by grepping for names, which counted the word "capture" in prose.

They are kept, not deleted, because `ARCHIVE.md` §4 makes them the only success
criterion the native rewrite has:

> "Run one prompt through the 1Cat engine and through this port and compare per-step logits
> and the emitted token sequence. This is the only oracle that matters … Without it,
> 'all-native' has no success criterion beyond 'does not garble'."

| moved from | to | lines |
| --- | --- | --- |
| `srt/hardware_backend/hpu/dsv4/parity.py` | `devtools/dsv4/` | 924 |
| `srt/hardware_backend/hpu/dsv4/gate_report.py` | `devtools/dsv4/` | 675 |
| `srt/hardware_backend/hpu/dsv4/sim_schedule.py` | `devtools/dsv4/` | 643 |
| `srt/hardware_backend/hpu/dsv4/simulate.py` | `devtools/dsv4/` | 318 |
| `srt/hardware_backend/hpu/dsv4/hook.py` | `devtools/dsv4/` | 232 |
| `srt/hardware_backend/hpu/dsv4/coherence_sweep.py` | `devtools/dsv4/` | 181 |
| `srt/hardware_backend/hpu/dsv4/logprob_probe.py` | `devtools/dsv4/` | 141 |
| `srt/hardware_backend/hpu/dsv4/sim_client.py` | `devtools/dsv4/` | 131 |
| `srt/hardware_backend/hpu/dsv4/itl_probe.py` | `devtools/dsv4/` | 92 |
| `srt/hardware_backend/hpu/launch.py` | `devtools/hpu/` | 158 |
| `srt/hardware_backend/hpu/runtime_check.py` | `devtools/hpu/` | 106 |

3,601 lines out of the shipped package, still runnable, still importable — they only ever
imported `sglang.srt.hardware_backend.hpu.dsv4.*` absolutely, and never each other, so no
path inside them changed.
