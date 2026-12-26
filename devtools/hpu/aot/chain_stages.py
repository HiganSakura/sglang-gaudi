"""Launch the three stages in sequence, feeding each the previous one's output.

The seam would run the model's index path between stages 1 and 2 to build `cache`
and `indices` from `qr`. Here they are left zeroed, which is enough to show the
chain carries data stage to stage -- it is a wiring check, not a numeric one.
"""

import glob
import sys

import torch

sys.path.insert(0, "python")
from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner  # noqa: E402


def recipe(directory: str) -> str:
    return sorted(glob.glob(f"/tmp/{directory}/*.recipe"))[0]


def main() -> int:
    s1, s2, s3 = (RecipeRunner(recipe(d)) for d in ("s1_out", "s2_out", "s3_out"))
    h = torch.zeros(1, 4, 5120, dtype=torch.bfloat16).view(torch.int16).numpy().tobytes()
    positions = torch.zeros(1, dtype=torch.int32).numpy().tobytes()

    o1 = s1.launch({"h": h, "positions": positions}, want={"a_qr", "a_query"})
    print(f"  stage 1 -> qr {len(o1['a_qr'])} bytes, query {len(o1['a_query'])} bytes")
    o2 = s2.launch({"query": o1["a_query"], "positions": positions}, want={"n2"})
    print(f"  stage 2 -> n2 {len(o2['n2'])} bytes")
    o3 = s3.launch({"n2": o2["n2"], "h2": h}, want={"qf_h_out"})
    print(f"  stage 3 -> h3 {len(o3['qf_h_out'])} bytes")
    for runner in (s1, s2, s3):
        runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
