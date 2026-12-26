"""A recipe the bridge compiled, launched again from Rust with one synLaunch: the same output, and its per-call cost.

A compiled program over ~1400 input tensors (the decode step binds 1463) runs once through the bridge with its launch
recorder armed; ``_native_moe.RecipeReplay`` takes the recorded launch and launches it again at the same bindings.
Its output must equal the bridge's for new inputs written in place, bit for bit. The per-call host cost of both paths
is printed: the bridge walks every input each call, the replay does not. Skips without a card or the native libraries.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python test_recipe_replay.py
"""

import time

INPUTS = 1400
WIDTH = 256
CALLS = 50


def _program(x, weights):
    y = x
    for w in weights:
        y = y + w
    return y * 0.5


def _per_call(issue, synchronize) -> float:
    synchronize()
    start = time.perf_counter()
    for _ in range(CALLS):
        issue()
    synchronize()
    return (time.perf_counter() - start) / CALLS


def test_replay_matches_the_bridge():
    try:
        from sglang.srt.hardware_backend.hpu import native
        from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay
    except ImportError as error:
        print(f"skip: {error}")
        return
    native.load()
    import torch
    import habana_frameworks.torch  # noqa: F401

    device = torch.device("hpu")
    address = torch.ops.custom_op.dsv41_fixed_address
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(WIDTH, generator=generator).to(device)
    weights = [torch.randn(WIDTH, generator=generator).to(device) for _ in range(INPUTS)]
    compiled = torch.compile(_program, backend="hpu_backend", dynamic=False)
    for _ in range(2):
        compiled(x, weights)
    torch.hpu.synchronize()

    RecipeReplay.arm("fused")
    out = compiled(x, weights)
    torch.hpu.synchronize()
    assert RecipeReplay.disarm() == 1, "the program is not one recipe launch"
    replay = RecipeReplay.take(0, 0)
    assert replay is not None, "the bridge recorded no launch matching 'fused'"
    bindings = replay.bindings()
    bound = {binding[1] for binding in bindings}
    inputs = [address(x)] + [address(w) for w in weights]
    assert all(a in bound for a in inputs), f"{sum(a not in bound for a in inputs)} inputs not bound at their address"
    assert address(out) in bound, "the output is not bound at its address"
    print(f"{replay.recipe_name}: {len(bindings)} bindings, workspace {replay.workspace_size} bytes")

    for trial in range(3):
        x.copy_(torch.randn(WIDTH, generator=generator).to(device))
        weights[trial].mul_(-1.5)
        expected = compiled(x, weights)
        out.zero_()
        torch.hpu.synchronize()
        replay.launch()
        replay.synchronize()
        assert torch.equal(out.cpu(), expected.cpu()), f"trial {trial}: the replay's output differs from the bridge's"

    bridge = _per_call(lambda: compiled(x, weights), torch.hpu.synchronize)
    native_call = _per_call(replay.launch, replay.synchronize)
    launch_host = replay.time_launches(CALLS)
    print(
        f"per call: bridge {bridge * 1e3:.3f} ms, replay {native_call * 1e3:.3f} ms "
        f"(synLaunch host {launch_host * 1e6:.0f} us) for {len(bindings)} bindings"
    )


if __name__ == "__main__":
    test_replay_matches_the_bridge()
