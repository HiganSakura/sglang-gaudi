#!/bin/bash
# Six-row kernel checks on free cards after the long tap: the TP2 fused AR+norm bridge at 1,2,4,5,6 identical rows
# (tests/tp2_rows.py, two cards) and the native attention norm at 1..6-row batches (one card).
cd ~; P=/opt/habana-venv/bin/python

export PT_HPU_LAZY_MODE=0 GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so LD_LIBRARY_PATH=/tmp/habana-shadow:/opt/habana-venv/lib/python3.12/site-packages/habana_frameworks/torch/lib: LD_PRELOAD=$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libSynapse.so:$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libhcl.so HOME=/tmp/home PT_HPU_RECIPE_CACHE_CONFIG=/data/dsv41-1017/recipe-test,true,1024,false
T=/opt/sglang/python/sglang/srt/hardware_backend/hpu/dsv4/tests
echo "== fused AR+norm bridge, identical rows, m rows vs 1 (row 0 of the m-row output against the 1-row output; both ranks)"
rm -f /data/dsv41-1017/tp2rows_m*_r*.pt
port=29700; for m in 1 2 4 5 6; do port=$((port+1)); HABANA_VISIBLE_MODULES=4,5 ROWS=$m timeout 600 $P -m torch.distributed.run --nproc_per_node 2 --master_port $port $T/tp2_rows.py > /tmp/home/tp2rows_$m.log 2>&1 || { echo "m=$m rc=$?"; grep -aE "Error|error" /tmp/home/tp2rows_$m.log | tail -2 | cut -c1-200; }; done
$P - <<'PY'
import torch
ref = {r: torch.load(f"/data/dsv41-1017/tp2rows_m1_r{r}.pt") for r in (0, 1)}
for m in (2, 4, 5, 6):
    for r in (0, 1):
        try: n, res = torch.load(f"/data/dsv41-1017/tp2rows_m{m}_r{r}.pt")
        except Exception as e: print(f"m={m} rank{r}: missing ({e})"); continue
        n1, res1 = ref[r]
        badn = [i for i in range(m) if not torch.equal(n[i], n1[0])]; badr = [i for i in range(m) if not torch.equal(res[i], res1[0])]
        print(f"m={m} rank{r}: normalized rows differing {len(badn)}/{m} {badn} max {float((n.float()-n1.float()).abs().max()):.3g}; residual rows differing {len(badr)}/{m}")
PY
echo "== native attention norm, 1..6-row batches vs one row (one card)"
cd /opt/sglang/python && HABANA_VISIBLE_MODULES=0 timeout 900 $P ~/probe/norm_rows6.py 2>&1 | grep -E "attention_norm|Error" | cut -c1-200
echo KERN6C_DONE
