#!/usr/bin/env python3
"""Compare the kernel library's hard-coded dimensions against the model's.

The failure this exists for is the worst one found so far, because nothing else
here detects it: `custom_deepseek_v4_mhc_post_prepare_gaudi2` hard-codes
`kHiddenSize = 4096`, which is the DeepSeek-V4 dimension, while V4.1-Flash's
config says `hidden_size: 5120`. A declaration using it compiles, probes
`GLUE_SUCCESS` and launches -- because 4096 is a perfectly valid input for that
kernel. It is simply for the wrong model.

Every other check in this directory asks "is this declaration internally
consistent, and does the kernel accept it?". None asks "is this kernel the one
this model uses?". This does.

It reads the model config, scans each kernel's glue for the constants it
hard-codes, and reports where a constant disagrees with the corresponding
config value -- or where a kernel pins a dimension the config does not agree
with.

    python check_variant_dimensions.py <glue-dir> <config.json>

**What it cannot conclude.** Matching a constant to a config key by name
produces false positives when a kernel uses the name for its own dimension.
Two in this tree, both checked by hand and both correct:

* `deepseek_v41_engram_hash_gather_bf16_gaudi2`'s `kHeads = 12` is the engram
  weighting's own width, not the attention head count.
* `deepseek_v41_mxfp4_indexed_bf16_gaudi2`'s `kIntermediate = 1152` is the
  *half* width -- its own code computes `2 * kIntermediate` for the FC1 output
  -- and 2 * 1152 is exactly the config's `moe_intermediate_size`.

So a flagged constant is a question to answer, not a verdict. The verdicts
that matter are the v4-named kernels pinned to v4 dimensions, because those are
the ones a declaration can silently use.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# Config keys that name a model dimension, and the identifiers a kernel might
# use for the same thing. Matching is by name because that is all there is.
CONFIG_TO_IDENTIFIERS = {
    "hidden_size": ("kHiddenSize", "kHidden", "kHiddenDim"),
    "moe_intermediate_size": ("kIntermediate", "kIntermediateSize", "kN"),
    "num_attention_heads": ("kHeads", "kHeadCount"),
    "head_dim": ("kHeadDim",),
    "q_lora_rank": ("kQLora", "kQLoraRank"),
    "o_lora_rank": ("kOLora", "kOLoraRank"),
    "kv_lora_rank": ("kKvLora", "kKvLoraRank"),
    "n_routed_experts": ("kExperts", "kExpertCount"),
    "num_experts_per_tok": ("kTopK", "kExpertsPerToken"),
    "vocab_size": ("kVocab", "kVocabSize"),
    "hc_mult": ("kStreams", "kHcMult"),
}

CONSTANT = re.compile(
    r"constexpr\s+(?:uint64_t|unsigned|int|auto)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\d+)"
)


def load_config(path: str) -> dict:
    raw = json.loads(Path(path).read_text())
    return raw.get("text_config", raw)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    glue = Path(argv[1])
    config = load_config(argv[2])

    identifiers: dict[str, str] = {}
    for key, names in CONFIG_TO_IDENTIFIERS.items():
        for name in names:
            identifiers[name] = key

    found: list[tuple[str, str, int, str, int]] = []
    for source in sorted(glue.glob("*.cpp")):
        text = source.read_text(errors="replace")
        for name, value in CONSTANT.findall(text):
            key = identifiers.get(name)
            if key is None or key not in config:
                continue
            expected = int(config[key])
            found.append((source.name, name, int(value), key, expected))

    if not found:
        print("no comparable constants found")
        return 0

    print(f"{'kernel':<48} {'constant':<14} {'value':>7}  {'config':<22} {'expected':>8}")
    mismatches = 0
    for name, const, value, key, expected in found:
        flag = "" if value == expected else "  <-- MISMATCH"
        if value != expected:
            mismatches += 1
        print(f"{name:<48} {const:<14} {value:>7}  {key:<22} {expected:>8}{flag}")

    # A kernel's name says which model it was built for: `custom_deepseek_v4_`
    # is DeepSeek-V4 and `custom_deepseek_v41_` is V4.1. A constant that
    # disagrees in a v41-named kernel is a bug; in a v4-named kernel it usually
    # means the kernel is pinned to v4 dimensions and cannot serve this model.
    by_source: dict[str, list[tuple[str, int, str, int]]] = {}
    for name, const, value, key, expected in found:
        by_source.setdefault(name, []).append((const, value, key, expected))

    print("\n## verdict per kernel")
    unusable: list[str] = []
    for name, entries in sorted(by_source.items()):
        v41_named = "_v41_" in name
        wrong = [e for e in entries if e[1] != e[3]]
        if not wrong:
            verdict = "consistent with V4.1"
        elif v41_named:
            verdict = "V4.1-named BUT disagrees -- investigate"
            unusable.append(name)
        else:
            verdict = "V4-named and pinned to v4 dimensions -- NOT usable here"
            unusable.append(name)
        print(f"   {name:<48} {verdict}")

    print()
    print("## kernels not usable for this model")
    if not unusable:
        print("   none")
    for name in unusable:
        print(f"   {name}")

    print()
    if mismatches:
        print(f"{mismatches} of {len(found)} constant(s) disagree with the model config.")
        print("See the verdicts above: the v4-named ones are the trap, because a")
        print("declaration using them compiles, probes GLUE_SUCCESS and launches.")
        return 0
    print(f"OK: all {len(found)} comparable constants match the model config")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
