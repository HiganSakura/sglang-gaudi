#!/bin/bash
# Layer taps, four slots, device pull on, FULL warmup (every row count captured before serving, so no plan captures at
# a relaunch), the fed token tapped from the device buffer (slot 9): four streams x 600 tokens, then the fed-token
# keyed origin analysis (w0_tap_ana8.py).
P=/opt/habana-venv/bin/python; cd ~
D=/data/dsv41-1017/layer-tap; Q=/data/dsv41-1017/proxy-dump
rm -rf $D $Q; mkdir -p $D $Q
cp ~/boot_pd_decode_pp.sh ~/boot_pd_decode_pp.sh.bak4
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|SGLANG_HPU_DSV41_WARMUP_ROWS\|VLLM_HPU_DSV41_BATCH_DECODE/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_LAYER_TAP=$D SGLANG_HPU_DSV41_PROXY_DUMP=$Q\nexec #" ~/boot_pd_decode_pp.sh
grep -oE "max-running-requests [0-9]|ROUTER_ROWS=[0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]*|DECODE_PULL=[01]|LAYER_TAP" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (tap, 4 slots, decode pull ON, full warmup)"; /home/user/pd_up_long.sh 2>&1 | grep -a "PD READY\|after .* s:" | tail -2
echo "warmup rows: $(grep -ac "Warmup decode_rows" ~/boot_pd_decode.log); crashes: $(grep -ac "Scheduler hit" ~/boot_pd_decode.log)"
rm -f $D/* $Q/*
echo "[$(date +%T)] measured probe (four rows x 600 tokens)"
timeout 2400 $P -I probe/w0_proxy4long.py 30001 600 2>&1 | grep -E "req|mixed|Error" | cut -c1-160
echo "[$(date +%T)] probe done; tap files: $(ls $D | wc -l)"
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
grep -a "Scheduler hit" -A40 ~/boot_pd_decode.log | grep -aE "File \"/home|Error" | tail -4 | cut -c1-160
echo "== origins (ana8, drop-aligned by row count)"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana8.py $D 2>&1 | grep -v "^Calling" | tail -14 | cut -c1-230
echo TAP4X_DONE
