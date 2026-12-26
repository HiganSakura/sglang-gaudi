#!/bin/bash
# Boot the split with the layer tap (decode pull off), run the W0 placement probe, analyse, stop.
P=/opt/habana-venv/bin/python; cd ~
D=/data/dsv41-1017/layer-tap; Q=/data/dsv41-1017/proxy-dump
for A in "$@"; do
echo "=== ablate $A"
rm -rf $D $Q; mkdir -p $D $Q
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|ENABLE_EXPERIMENTAL_FLAGS/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_LAYER_TAP=$D SGLANG_HPU_DSV41_PROXY_DUMP=$Q SGLANG_HPU_PP_DECODE_PULL=0 SGLANG_HPU_DSV4_ABLATE=$A $EXTRA\nexec #" ~/boot_pd_decode_pp.sh
/home/user/pd_up_pp2.sh; tail -1 ~/pd_up_pp2.log
rm -f $D/* $Q/*
timeout 900 $P -I probe/w0_proxy.py 30001 2>&1 | grep -E "alone|mixed"
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|ENABLE_EXPERIMENTAL_FLAGS/d" ~/boot_pd_decode_pp.sh
grep -a "Scheduler hit" -A40 ~/boot_pd_decode.log | grep -aE "File \"/home|Error" | tail -4
PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana2.py $D 2>&1 | grep -E "^rows [0-9]+: first|steps;"
PYTHONPATH=/opt/sglang/python $P probe/w0_proxy_ana.py $Q 2>&1 | grep -E "steps;|^rows"
sleep 60
done
echo DONE
