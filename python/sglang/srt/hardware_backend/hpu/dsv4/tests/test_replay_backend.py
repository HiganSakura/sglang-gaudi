"""The replay backend on a program with a graph break, per-call inputs and a view output: equal to the bridge.

Each of the program's two graphs (split by the break) is recorded twice through the bridge, then launched from Rust
(step_replay.py); the outputs and the in-place state must equal the same program compiled by plain ``hpu_backend``
(the same recipes) bit for bit on every call, with a new input tensor each call. Skips without a card or the native libraries.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python test_replay_backend.py
"""

WIDTH = 256
CALLS = 12


def _program(x, weights, state):
    y = x
    for w in weights[:8]:
        y = y * 0.5 + w
    state.add_(y)  # an in-place write: right only if each call runs it exactly once
    print("graph break")  # noqa: T201 - splits the program into two graphs
    z = y
    for w in weights[8:]:
        z = z + w * 0.25
    wide = torch.cat([z.reshape(4, -1), y.reshape(4, -1)], dim=1)
    return z, wide[:, : WIDTH // 4]  # the second output is a strided view of a wider buffer


def test_replay_backend_matches_the_bridge():
    global torch
    try:
        from sglang.srt.hardware_backend.hpu import native
        from sglang.srt.hardware_backend.hpu.dsv4.step_replay import GraphReplay, replay_backend
    except ImportError as error:
        print(f"skip: {error}")
        return
    native.load()
    import torch
    import habana_frameworks.torch  # noqa: F401

    device = torch.device("hpu")
    generator = torch.Generator().manual_seed(0)
    weights = [torch.randn(WIDTH, generator=generator).to(device) for _ in range(16)]
    backend = replay_backend("test")
    graphs = []

    def recording_backend(graph_module, example_inputs):
        graph = backend(graph_module, example_inputs)
        graphs.append(graph)
        return graph

    compiled = torch.compile(_program, backend=recording_backend, dynamic=False)
    reference = torch.compile(_program, backend="hpu_backend", dynamic=False)
    state = torch.zeros(WIDTH, device=device)
    expected_state = torch.zeros(WIDTH, device=device)
    for call in range(CALLS):
        x = torch.randn(WIDTH, generator=generator).to(device)  # a new tensor every call
        z, view = compiled(x, weights, state)
        want_z, want_view = reference(x, weights, expected_state)
        assert torch.equal(z.cpu(), want_z.cpu()), f"call {call}: z differs"
        assert torch.equal(view.cpu(), want_view.cpu()), f"call {call}: the view output differs"
        assert torch.equal(state.cpu(), expected_state.cpu()), f"call {call}: the in-place state differs"
    assert len(graphs) == 2, f"expected two graphs around the break, got {len(graphs)}"
    assert all(isinstance(graph, GraphReplay) and graph.replays for graph in graphs), "a graph never replayed"
    print(f"{len(graphs)} graphs replayed over {CALLS} calls")


if __name__ == "__main__":
    test_replay_backend_matches_the_bridge()
