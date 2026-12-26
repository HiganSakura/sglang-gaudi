#!/bin/bash
# SeedVR2-3B trial on the H3 cards. Needs modules 2-7 free (H3 scaled to 0); never touches Qwen's 0-1.
#
#   devtools/hpu/seedvr2/trial.sh single   # one clip per card in parallel, two runs each (cold, warm)
#   devtools/hpu/seedvr2/trial.sh multi    # temporal parallelism: one clip split over 3 and 6 cards
#   devtools/hpu/seedvr2/trial.sh solo     # the 5 s portrait alone on module 2 (no host-CPU contention)
#   devtools/hpu/seedvr2/trial.sh lazy     # the 5 s portrait in lazy (graph) mode instead of eager, module 2
#
# Outputs: $OUT/<name>.{mp4,json,log,raw.npy} (OUT=/data/seedvr2/runs). Inputs: the H3 Spectrum-compare clips.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
py=${PYTHON:-$HOME/Dev/sglang-venv/bin/python}
src=${SRC:-/data/minimax-h3/spectrum-compare/runs}
out=${OUT:-/data/seedvr2/runs}
up="$repo/devtools/hpu/seedvr2/upscale.py"
mkdir -p "$out"
. "$repo/devtools/hpu/seedvr2/env.sh"

one() {  # one MODULE NAME SOURCE [upscale args]
    local mod=$1 name=$2 clip=$3
    shift 3
    echo "$(date -u +%FT%TZ) start $name on module $mod"
    HABANA_VISIBLE_MODULES=$mod "$py" "$up" "$src/$clip" "$out/$name.mp4" --json "$out/$name.json" \
        --raw-out "$out/$name.raw.npy" --repeat 2 "$@" > "$out/$name.log" 2>&1 \
        && echo "$(date -u +%FT%TZ) done $name" || echo "$(date -u +%FT%TZ) FAILED $name"
}

case ${1:?single or multi} in
single)
    one 2 lipsync_5s b_lipsync_5s_exact.mp4 --bicubic "$out/lipsync_5s_bicubic.mp4" &
    one 3 wolf_5s a_wolf_5s_exact.mp4 --bicubic "$out/wolf_5s_bicubic.mp4" &
    one 4 text_5s f_texttexture_5s_exact.mp4 --bicubic "$out/text_5s_bicubic.mp4" &
    # The whole 10 s clip (245 frames) in one batch runs out of the 96 GB in the DiT: temporal chunks.
    one 5 wolf_10s d_wolf_10s_exact.mp4 --chunk 125 --overlap 8 --bicubic "$out/wolf_10s_bicubic.mp4" &
    one 6 wolf_10s_chunk61 d_wolf_10s_exact.mp4 --chunk 61 --overlap 8 &
    one 7 lipsync_5s_conv2g b_lipsync_5s_exact.mp4 --vae-conv-max-mem 2 &
    wait
    ;;
multi)
    for mods in ${MULTI:-2,3,4 2,3,4,5,6,7}; do
        n=$(tr -cd , <<< "$mods" | wc -c)
        name=wolf_10s_cards$((n + 1))
        echo "$(date -u +%FT%TZ) start $name"
        "$py" "$up" "$src/d_wolf_10s_exact.mp4" "$out/$name.mp4" --json "$out/$name.json" --modules "$mods" \
            --overlap 8 --repeat 2 > "$out/$name.log" 2>&1 && echo "$(date -u +%FT%TZ) done $name" \
            || echo "$(date -u +%FT%TZ) FAILED $name"
    done
    ;;
solo)
    one 2 lipsync_5s_solo b_lipsync_5s_exact.mp4
    ;;
lazy)
    (export PT_HPU_LAZY_MODE=1; one 2 lipsync_5s_lazy b_lipsync_5s_exact.mp4)
    ;;
esac
