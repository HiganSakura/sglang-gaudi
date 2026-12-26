"""Eager ops that are wrong or refused on a Gaudi2 card, each against the CPU result.

    HABANA_VISIBLE_MODULES=<free module> GC_KERNEL_PATH=... PT_HPU_EAGER_PIPELINE_ENABLE=0 \
        /opt/habana-venv/bin/python devtools/hpu/op_probe.py

The process acquires the card. With the eager pipeline on (the serving default) a refused op raises at a later read,
not where it is called: run with PT_HPU_EAGER_PIPELINE_ENABLE=0.

Findings on Habana torch 2.11 / Synapse 1.24.1 (2026-12-04), which the tree works around:
  * int64 tensors are stored in 64 bits (copies and cat keep them) but computed in the low 32: add, mul, index_put,
    xor, remainder, where and index_select of values past 2^31 are wrong, silently. Qwen4's n-gram hash (multipliers
    ~2^44) therefore runs on the host (NGramPool, Qwen4ExpNGramEmbedding._hash_tables).
  * gather of int64 data does not compile (synStatus 26).
  * torch._assert_async raises "RuntimeError: stoi" whatever the condition (sglang.srt.utils.async_probe.assert_on_device).
"""

import torch

import habana_frameworks.torch  # noqa: F401

BIG = [23703573157769, -5, 2**62 + 12345, 248044]


def _report(name: str, fn) -> None:
    expected = fn("cpu")
    try:
        actual = fn("hpu").cpu()
    except Exception as error:  # the probe's whole point is to print what the card refuses
        print(f"{name:28s} RAISED {type(error).__name__}: {str(error)[:120]!r}")
        return
    if torch.equal(actual, expected):
        print(f"{name:28s} equal")
    else:
        print(f"{name:28s} WRONG {actual.flatten()[:4].tolist()} expected {expected.flatten()[:4].tolist()}")


def _big(device: str) -> torch.Tensor:
    return torch.tensor(BIG, dtype=torch.long).to(device)


def _assert_async(device: str) -> torch.Tensor:
    torch._assert_async(torch.ones(2, device=device).ne(0).all())
    return torch.ones(1)


def main() -> None:
    order = torch.tensor([2, 0, 3, 1])
    _report("int64 round trip", lambda d: _big(d).clone())
    _report("int64 cat", lambda d: torch.cat([_big(d), _big(d)]))
    _report("int64 copy_ from the host", lambda d: torch.zeros(4, dtype=torch.long, device=d).copy_(torch.tensor(BIG)))
    _report("int64 indexed write", lambda d: torch.zeros(2, 4, dtype=torch.long, device=d).index_put((torch.tensor([1], device=d),), _big(d)))
    _report("int64 add", lambda d: _big(d) + 1)
    _report("int64 mul", lambda d: _big(d) * 3)
    _report("int64 xor", lambda d: torch.bitwise_xor(_big(d), _big(d).flip(0)))
    _report("int64 remainder", lambda d: torch.remainder(_big(d), 10000019))
    _report("int64 where", lambda d: torch.where(_big(d) > 0, _big(d), torch.zeros_like(_big(d))))
    _report("int64 index_select", lambda d: _big(d).index_select(0, order.to(d)))
    _report("int64 gather", lambda d: _big(d).unsqueeze(0).gather(1, order.to(d).unsqueeze(0)))
    _report("int64 small-value add", lambda d: torch.tensor([248044, 7], dtype=torch.long).to(d) + 1)
    _report("int32 gather", lambda d: _big(d).int().unsqueeze(0).gather(1, order.to(d).unsqueeze(0)))
    _report("torch._assert_async(True)", _assert_async)


if __name__ == "__main__":
    main()
