# DeepSeek-V4.1 on Gaudi: the working record

Five documents, plus one archive.  Nothing else is created at this level.

| document | what it is |
| --- | --- |
| [SERVING_PERFORMANCE.md](SERVING_PERFORMANCE.md) | the measured record, one numbered section per round (519 as of 2026-11-02) |
| [STEP_LATENCY_NOTES.md](STEP_LATENCY_NOTES.md) | the host and latency record |
| [OP_INVENTORY.md](OP_INVENTORY.md) | the operator catalogue |
| [DEEPINFER_STUDY.md](DEEPINFER_STUDY.md) | the reference engine, read against this path |
| [EXPERT_RESIDENCY_PLAN.md](EXPERT_RESIDENCY_PLAN.md) | the design: expert residency, DP-X / DEP8, the tiered KV cache, metrics and UI |
| [ARCHIVE.md](ARCHIVE.md) | sixteen superseded working documents, verbatim, each with a one-line status |

## Monitoring

Two views of the same numbers, and both read the directory the cards publish into (`SGLANG_HPU_DSV41_STATUS_DIR`,
written by `host_tier.publish_card_status` on the runner's metrics tick):

- `GET /metrics` carries the `dsv41_*` families through `Dsv41StatusCollector`, registered in
  `utils/common.register_dsv41_metrics_collector`.  Scrape it as any other target.
- `GET /dsv41/` on the `hpu_state` proxy serves the status page: the card grid, the expert-residency heatmap
  (card x layer), and the live-request table, re-rendered every two seconds.  `GET /dsv41/status` is the JSON behind it
  and can be read on its own.

The page's Solid bundle is vendored beside it (`ui/vendor/*.mjs`, one shared reactive core) because an air-gapped Gaudi
host still has to render its own caches; `test_status_payload.py` fails if the page grows a network import or if the
three bundle files stop sharing one core.  A card that has not published, or whose file is stale, is named in `errors`
and shown rather than silently dropped - the page never invents a zero.

## Conventions

- A measurement goes into `SERVING_PERFORMANCE.md` as a new numbered section; a correction to an earlier one is its
  own section that names what it supersedes.  Numbers without a measurement are marked as estimates.
- Host, launch and latency work goes into `STEP_LATENCY_NOTES.md` with its section number.
- Design and plans live in `EXPERT_RESIDENCY_PLAN.md`.  A plan that is spent is moved into `ARCHIVE.md` with a status
  line rather than kept beside the live one.
- Scripts and probes stay in `tests/`; this directory holds documents only.

## Why the archive exists

The directory had twenty-two documents, most of them the working record of a layout that the served path had moved
past (TP8 eager, then TP2 x PP2 with a two-microbatch loop, then the split).  Their text is kept verbatim so that a
citation from a section or a code comment still resolves; the status column says what replaced each.
