"""The engram's n-gram hash state, on the host.

Ported from `~/src/deepseek-v41-reference/inference/engram.py`, which is the
reference this port is validated against. Every constant here is derived rather
than tabulated, and the derived values are checked against that module's own
output -- the reference's `NgramHashState` is pure torch and runs on the host,
so it is an oracle rather than a description.
"""

from __future__ import annotations

import numpy as np

#: The reference's constants, from `config.json`'s `text_config`.
COMPRESSED_VOCAB_SIZE = 99092
MAX_NGRAM_SIZE = 4
N_HEADS = 8
HEAD_DIM = 256
LAYER_IDS = (1, 14)
NUM_EMBEDDINGS = (384006168, 384016682)
PAD_TOKEN_ID = 2
VOCAB_SIZE = 16000000

#: `NgramHashState.DEAD` -- a token that takes no part in an n-gram.
DEAD = -1

#: A private-use character, so a token that is exactly one space survives a strip
#: instead of collapsing to the empty string and merging with unrelated tokens.
_SENTINEL = "\ue000"


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def find_next_prime(start: int, seen: set) -> int:
    """The smallest prime above `start` that has not been handed out yet."""
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def engram_primes(layer_ids=LAYER_IDS, max_ngram_size=MAX_NGRAM_SIZE,
                  n_heads=N_HEADS, vocab_size=VOCAB_SIZE):
    """`EngramLayout.from_args`: prime bucket sizes, [layer][n-gram][head].

    The scan starts at `vocab_size - 1` for each n-gram size but `seen` is global
    across the whole layout, so an n-gram size's range begins above the previous
    one's -- which is what keeps the ranges disjoint.
    """
    primes, seen = [], set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(per_ngram))
    return tuple(primes)


def engram_offsets(primes) -> np.ndarray:
    """`cumsum([0, *sizes[:-1]])` over each layer's flattened primes."""
    rows = []
    for layer in primes:
        flat = [p for per_ngram in layer for p in per_ngram]
        rows.append(np.cumsum([0, *flat[:-1]]))
    return np.array(rows, dtype=np.int64)


def hash_multipliers(layer_ids=LAYER_IDS, max_ngram_size=MAX_NGRAM_SIZE,
                     vocab_size=COMPRESSED_VOCAB_SIZE) -> np.ndarray:
    """One odd multiplier per (layer, lookback), from a per-layer RNG.

    `np.random.default_rng(10007 * layer_id)` -- the seed is the reference's, and
    the bound keeps `token_id * multiplier` inside int64.

    **`vocab_size` here is the COMPRESSED size, not `engram_vocab_size`.** The
    reference passes the value `build_compressed_token_map` returns -- 99092 --
    into `compute_hash_multipliers`, so the bound is `(max_long // 99092) // 2`,
    not `(max_long // 16000000) // 2`. Using the larger number makes every
    multiplier about 160x too small, and every hash id wrong.
    """
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=bound, size=(max_ngram_size,),
                                    dtype=np.int64)
        rows.append(values * 2 + 1)
    return np.stack(rows)


def compressed_token_map(tokenizer) -> tuple:
    """`build_compressed_token_map`: token ids collapsed by a normalizer chain.

    Decodes every token with the raw backend (no cleanup), normalizes it, and
    gives each distinct result the next free id. Returns the lookup and the
    compressed size, which must be 99092 -- **every hash multiplier derives from
    that number**, so a mismatch silently rehashes the whole table.
    """
    from tokenizers import Regex, normalizers

    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), _SENTINEL),
        normalizers.Strip(),
        normalizers.Replace(_SENTINEL, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new: dict = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


class EngramHash:
    """`NgramHashState`, for one sequence on the host."""

    def __init__(self, tokenizer):
        self.primes = np.array(engram_primes(), dtype=np.int64)
        self.offsets = engram_offsets(engram_primes())
        # The map comes first: its size is what the multipliers are derived from.
        lookup, size = compressed_token_map(tokenizer)
        if size != COMPRESSED_VOCAB_SIZE:
            raise ValueError(
                f"compressed vocab is {size}, the config says "
                f"{COMPRESSED_VOCAB_SIZE}; every multiplier derives from it")
        self.multipliers = hash_multipliers(vocab_size=size)
        self.lookup = np.array(lookup, dtype=np.int64)
        self.pad_id = int(self.lookup[PAD_TOKEN_ID])
        # The reference keeps `max_seq_len` tokens of compressed history across the
        # prefill/decode split. The cache carries it.
        self.cache: list = []

    def ids(self, token_ids: list, start_pos: int) -> np.ndarray:
        """The hash ids for the tokens at `start_pos`, shaped [n_layers, 24]."""
        compressed = [int(self.lookup[t]) for t in token_ids]
        need = start_pos + len(compressed)
        if len(self.cache) < need:
            self.cache.extend([self.pad_id] * (need - len(self.cache)))
        for offset, value in enumerate(compressed):
            self.cache[start_pos + offset] = value

        positions = np.arange(start_pos, start_pos + len(compressed),
                              dtype=np.int64)
        tokens, blocked = [], np.zeros(len(positions), dtype=bool)
        for shift in range(MAX_NGRAM_SIZE):
            index = np.clip(positions - shift, 0, None)
            source = np.array([self.cache[i] for i in index], dtype=np.int64)
            blocked = blocked | (positions < shift) | (source == DEAD)
            tokens.append(np.where(blocked, self.pad_id, source))
        tokens = np.stack(tokens, axis=-1)              # [tokens, max_ngram]

        products = tokens[:, None, :] * self.multipliers[None, :, :]
        rolling = products[:, :, 0]
        hashes = []
        for i in range(1, MAX_NGRAM_SIZE):
            rolling = np.bitwise_xor(rolling, products[:, :, i])
            hashes.append(rolling[:, :, None] % self.primes[:, i - 1][None, :, :])
        return np.concatenate(hashes, axis=-1) + self.offsets[None, :, :]
