#!/bin/bash
# Layer taps at six rows (6-slot boot): the W0 placement probe with six copies, then the per-request origin analysis.
P=/opt/habana-venv/bin/python; cd ~
for i in $(seq 1 600); do grep -q "^TRACE2_DONE" ~/w0_trace2.out 2>/dev/null && break; sleep 10; done
D=/data/dsv41-1017/layer-tap; Q=/data/dsv41-1017/proxy-dump
rm -rf $D $Q; mkdir -p $D $Q
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|ENABLE_EXPERIMENTAL_FLAGS/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_LAYER_TAP=$D SGLANG_HPU_DSV41_PROXY_DUMP=$Q SGLANG_HPU_PP_DECODE_PULL=0\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (tap, 6 slots)"; /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
rm -f $D/* $Q/*
timeout 900 $P -I probe/w0_proxy6.py 30001 2>&1 | grep -E "alone|mixed"
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|ENABLE_EXPERIMENTAL_FLAGS/d" ~/boot_pd_decode_pp.sh
grep -a "Scheduler hit" -A40 ~/boot_pd_decode.log | grep -aE "File \"/home|Error" | tail -4 | cut -c1-160
echo "== origins (ana3)"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana3.py $D 2>&1 | grep -v "^Calling" | tail -14 | cut -c1-200
echo "== ana2"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana2.py $D 2>&1 | grep -E "^rows [0-9]+: first|steps;" | head -8 | cut -c1-200
echo TAP6_DONE
