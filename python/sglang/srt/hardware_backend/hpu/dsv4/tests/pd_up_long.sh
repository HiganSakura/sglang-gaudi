#!/bin/bash
# Bring up the DSV4.1 prefill/decode split: prefill on modules 0-3 (port 30011), decode on modules 4-7 (port 30012),
# the proxy on 30001 (New API channel), then the decode-bucket warm.  Log: ~/pd_up_pp2.log.
cd /home/user; P=/opt/habana-venv/bin/python; L=/home/user/pd_up_pp2.log
PRE=/home/user/boot_pd_prefill.log; DEC=/home/user/boot_pd_decode.log
PROXY=/opt/sglang/python/sglang/srt/disaggregation/hpu_state/proxy.py
: > $L
for p in $(pgrep -f "hpu_state/prox[y].py|pd_prox[y].py"); do kill $p; done
/home/user/probe/stop_server.sh > /dev/null
for i in $(seq 1 40); do sleep 10; busy=$(hl-smi -Q module_id,memory.used -f csv,noheader | awk -F", " '$2+0>1000' | wc -l); [ "$busy" = 0 ] && break; done
t0=$(date +%s)
(setsid nohup /home/user/boot_pd_prefill.sh > $PRE 2>&1 < /dev/null &)
(setsid nohup /home/user/boot_pd_decode_pp.sh > $DEC 2>&1 < /dev/null &)
for i in $(seq 1 1200); do
  a=$(grep -cE "fired up and ready|Scheduler hit an exception" $PRE); b=$(grep -cE "fired up and ready|Scheduler hit an exception" $DEC)
  [ "$a" -ge 1 ] && [ "$b" -ge 1 ] && break; sleep 5
done
echo "[$(date +%T)] after $(( $(date +%s) - t0 )) s: prefill ready $(grep -c "fired up" $PRE), decode ready $(grep -c "fired up" $DEC)" >> $L
(setsid nohup $P -I $PROXY 30001 http://127.0.0.1:30011 http://127.0.0.1:30012 8998 > /home/user/pd_proxy.log 2>&1 < /dev/null &)
sleep 5
echo "[$(date +%T)] PD READY on 30001" >> $L
