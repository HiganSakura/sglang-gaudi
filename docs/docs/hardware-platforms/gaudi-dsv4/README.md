# DeepSeek-V4.1 on Gaudi2: notes from the AOT investigation

This tree is the record of an attempt to serve DeepSeek-V4.1-Flash from pre-compiled Synapse `.recipe` files instead
of `torch.compile`, and of what that attempt settled.  Seven files:

| file | what it is |
| --- | --- |
| [FINDINGS.md](FINDINGS.md) | the authority for the investigation: every claim measured on `gaudi-host` |
| [SCOPE.md](SCOPE.md) | what the AOT declaration itself would still need |
| [PLAN_one_hpu_graph_per_step.md](PLAN_one_hpu_graph_per_step.md) | the route that was taken: one HPU graph per decode step |
| [PLAN_dspark_port.md](PLAN_dspark_port.md) | the DSpark port plan |
| [PORT_1CAT.md](PORT_1CAT.md) | the 1Cat port study, which the code cites by path |
| [WHERE_THE_SERVED_PATH_STANDS.md](WHERE_THE_SERVED_PATH_STANDS.md) | the short version of the served path's state |
| [ARCHIVE.md](ARCHIVE.md) | twenty working notes from the investigation, verbatim, with a one-line status each |

The served path's own record is in `python/sglang/srt/hardware_backend/hpu/dsv4/` - its `README.md` lists the five
authoritative files and the archive there.  The AOT build's per-finding notes are in
`devtools/hpu/aot/NOTES_ARCHIVE.md`, with `STATE.md` for its status.

Nothing new is created at this level: a finding that still matters goes into `FINDINGS.md` or into the served path's
`SERVING_PERFORMANCE.md` section, and a spent note is moved into `ARCHIVE.md` with a status line.
