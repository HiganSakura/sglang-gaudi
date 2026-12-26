#!/bin/bash
# Layer taps on the LAST stage (where the stage split put the fault), served configuration otherwise (4 slots, pull on,
# 2-row warmup), the staggered four-stream probe (second pair after K tokens of the first) at 600 tokens, then the
# drop-aligned origin analysis on the stage-1 dumps.
P=/opt/habana-venv/bin/python; cd ~; W=${1:-500,530}
for i in $(seq 1 900); do grep -q "^FIX6_DONE" ~/w0_fix6.out 2>/dev/null && break; sleep 10; done
D=/data/dsv41-1017/layer-tap; rm -rf $D; mkdir -p $D
cp ~/boot_pd_decode_pp.sh ~/boot_pd_decode_pp.sh.bak4
sed -i "/SGLANG_HPU_DSV41_PROXY_DUMP\|SGLANG_HPU_DSV41_LAYER_TAP\|SGLANG_HPU_DSV41_WARMUP_ROWS\|SGLANG_HPU_DSV41_LOGIT_RECORD/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_LAYER_TAP=$D SGLANG_HPU_DSV41_LAYER_TAP_LAST=1 SGLANG_HPU_DSV41_LAYER_TAP_WINDOW=$W SGLANG_HPU_DSV41_WARMUP_ROWS=2\nexec #" ~/boot_pd_decode_pp.sh
grep -oE "max-running-requests [0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]|LAYER_TAP_LAST=1|DECODE_PULL=[01]" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (last-stage tap, 4 slots, pull on, warmup 2 rows)"; : > ~/boot_pd_decode.log; : > ~/boot_pd_prefill.log
(timeout 1800 /home/user/pd_up_pp2.sh > /tmp/home/pd_up_tap1.log 2>&1 &)
sleep 60
for i in $(seq 1 400); do [ "$(grep -ac "fired up" ~/boot_pd_decode.log)" -ge 1 ] && [ "$(grep -ac "fired up" ~/boot_pd_prefill.log)" -ge 1 ] && break; sleep 5; done; sleep 30; echo "[$(date +%T)] ready"
echo "crashes: $(grep -ac "Scheduler hit" ~/boot_pd_decode.log)"
$P -I probe/probe_decode_conc.py 30001 4 200 60 > /dev/null 2>&1; rm -f $D/*; touch $D/armed
echo "[$(date +%T)] two streams, 600 tokens, window $W"; timeout 3000 $P -I probe/probe_decode_conc.py 30001 2 200 600 2>&1 | LC_ALL=C grep -aE "^N=2: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-140
echo "[$(date +%T)] probe done; tap files: $(ls $D | wc -l)"
[ "$KEEP" = 1 ] || { /home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; }
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
grep -a "Scheduler hit" -A40 ~/boot_pd_decode.log | grep -aE "File \"/home|Error" | tail -3 | cut -c1-160
echo "== selection set-diff"; $P -I ~/probe/tap1_setdiff.py $D 2>&1 | grep -v "^Calling" | cut -c1-300; echo "== first diffs"; $P -I ~/probe/tap1_detail.py $D 2>&1 | grep -v "^Calling" | grep -E "first diff|dumps" | cut -c1-260; echo "== origins on stage 1 (ana8, pp1 files)"; PYTHONPATH=/opt/sglang/python $P probe/w0_tap_ana9.py $D pp1_tp0 2>&1 | grep -v "^Calling" | tail -12 | cut -c1-230
echo TAP2_DONE
