"""The packed-sequence rows of a MiniMax-H3 t2va request, from the pipeline's own shape and packing code: the AOT
row buckets to compile (devtools/hpu/minimax_h3_aot.sh --rows).

  minimax_h3_rows.py [--short-edge 768] [--seconds 4 5] [--prompt TEXT] [--text-headroom 512]

Prints, per duration, the padded rows of the prompt (the t2va text is the verbatim prompt's tokens) and of a prompt
of --text-headroom tokens, a bucket that covers any prompt up to that length.
"""

import argparse

from transformers import AutoTokenizer

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SUPPORTED_FPS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
    minimax_h3_text_only_ids,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_resolve_spatial_shape,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_align_frame_count,
    minimax_h3_audio_latent_t,
    minimax_h3_video_latent_t,
)

# The request tool's default prompt (devtools/hpu/minimax_h3_request.py).
_PROMPT = "A fox walks through fresh snow in a quiet forest, footsteps crunching, soft winter wind."
# Pixels per video latent (`MiniMaxH3LatentPreparationStage`: height // 16).
_LATENT_STRIDE = 16


def _rows(*, text_len: int, short_edge: int, seconds: float) -> int:
    shape = minimax_h3_resolve_spatial_shape(width=16, height=9, base_short_edge=short_edge)
    frames = minimax_h3_align_frame_count(int(round(seconds * MINIMAX_H3_SUPPORTED_FPS)))
    packed = minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=minimax_h3_video_latent_t(frames),
        latent_h=shape["height"] // _LATENT_STRIDE,
        latent_w=shape["width"] // _LATENT_STRIDE,
        audio_t=minimax_h3_audio_latent_t(frames / MINIMAX_H3_SUPPORTED_FPS),
        include_keyframe_cond=False,
    )
    return int(packed["seq_len"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/data/MiniMax-H3/FL2VA")
    parser.add_argument("--short-edge", type=int, default=768)
    parser.add_argument("--seconds", type=float, nargs="+", default=[4.0, 5.0])
    parser.add_argument("--prompt", default=_PROMPT)
    parser.add_argument("--text-headroom", type=int, default=512)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer")
    text_len = int(minimax_h3_text_only_ids(tokenizer, args.prompt).shape[0])
    print(f"prompt: {text_len} tokens; rows are padded to {MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT}")
    for seconds in args.seconds:
        prompt_rows = _rows(text_len=text_len, short_edge=args.short_edge, seconds=seconds)
        headroom_rows = _rows(text_len=args.text_headroom, short_edge=args.short_edge, seconds=seconds)
        print(f"{args.short_edge}p {seconds:g} s: {prompt_rows} rows (prompt), {headroom_rows} rows "
              f"({args.text_headroom}-token prompt)")


if __name__ == "__main__":
    main()
