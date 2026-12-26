#!/bin/bash
# Layer taps at six rows: six slots for this boot (restored after), warmup limited to two rows so the tapped boot comes
# up inside pd_up's wait; the six-copy placement probe captures the six-row plan on first use, then the origin analysis.
P=/opt/habana-venv/bin/python; cd ~
D=/data/dsv41-1017/layer-tap; Q=/data/dsv41-1017/proxy-dump
for i in $(seq 1 900); do grep -q "^TAP6D_DONE" ~/w0_tap6d.out 2>/dev/null && break; sleep 10; done
rm -rf $D $Q; mkdir -p $D $Q
cp ~/boot_pd_decode_pp.sh ~/boot_pd_decode_pp.sh.bak4
sed -i "s/--max-running-requests 4/--max-running-requests 6/; s/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=4/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=6/" ~/boot_pd_decode_pp.sh
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|VLLM_HPU_DSV41_BATCH_DECODE\|SGLANG_HPU_DSV41_WARMUP_ROWS/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_LAYER_TAP=$D SGLANG_HPU_DSV41_PROXY_DUMP=$Q SGLANG_HPU_PP_DECODE_PULL=0 VLLM_HPU_DSV41_BATCH_DECODE=1 SGLANG_HPU_DSV41_WARMUP_ROWS=2\nexec #" ~/boot_pd_decode_pp.sh
grep -c "max-running-requests 6\|ROUTER_ROWS=6\|WARMUP_ROWS=2" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (tap, 6 slots, warmup 2 rows)"; /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY\|after .* s:" | tail -2
echo "warmup rows: $(grep -ac "Warmup decode_rows" ~/boot_pd_decode.log); crashes: $(grep -ac "Scheduler hit" ~/boot_pd_decode.log)"
rm -f $D/* $Q/*
echo "[$(date +%T)] warm pass (captures the 2..4-row plans)"; timeout 2400 $P -I probe/w0_proxy4long.py 30001 96 2>&1 | grep -E "mixed|Error" | cut -c1-160
rm -f $D/* $Q/*
echo "[$(date +%T)] measured probe (four rows x 600 tokens)"
timeout 2400 $P -I probe/w0_proxy4long.py 30001 600 2>&1 | grep -E "req|mixed|Error" | cut -c1-160
echo "[$(date +%T)] probe done; tap files: $(ls $D | wc -l)"
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
grep -a "Scheduler hit" -A40 ~/boot_pd_decode.log | grep -aE "File \"/home|Error" | tail -4 | cut -c1-160
echo "== origins (ana3)"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana3.py $D 2>&1 | grep -v "^Calling" | tail -24 | cut -c1-220
echo "== ana2"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana2.py $D 2>&1 | grep -E "^rows [0-9]+: first|steps;" | head -10 | cut -c1-220
echo TAP4L_DONE
