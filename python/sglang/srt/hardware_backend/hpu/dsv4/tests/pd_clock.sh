#!/bin/bash
# Both stages' device events on one clock at four sustained streams (SGLANG_HPU_DSV41_DEVICE_CLOCK, journal 500), no
# host tracing; files kept under /data/dsv41-1017/clock516.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log; C=/data/dsv41-1017/clock516
for i in $(seq 1 600); do grep -q "^TAP6_DONE" ~/w0_tap6.out 2>/dev/null && break; sleep 10; done
rm -rf $C; mkdir -p $C
sed -i "/SGLANG_HPU_DSV41_DEVICE_CLOCK/d" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_HPU_DSV41_DEVICE_CLOCK=$C/clock_{rank}.txt\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (device clock)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
echo "[$(date +%T)] N=4"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 600 2>&1 | LC_ALL=C grep -aE "^N=4: " | cut -c1-110
echo "[$(date +%T)] N=1"; timeout 900 $P -I probe/probe_decode_conc.py 30001 1 200 300 2>&1 | LC_ALL=C grep -aE "^N=1 req" | cut -c1-110
sed -i "/SGLANG_HPU_DSV41_DEVICE_CLOCK/d" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
ls -la $C | cut -c24-120; head -3 $C/clock_0.txt 2>/dev/null | cut -c1-120
echo CLOCK_DONE
