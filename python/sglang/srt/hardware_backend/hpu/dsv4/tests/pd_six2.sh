#!/bin/bash
# Six decode slots, second try: the bridge's prepared-plan width limit lifted with VLLM_HPU_DSV41_BATCH_DECODE=1
# (tp2_prepared_plan.h: 32768 -> 64*5120), --max-running-requests 6, native router up to 6 rows.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 600); do grep -q "^AB_DONE" ~/w0_ab.out 2>/dev/null && break; sleep 10; done
cp ~/boot_pd_decode_pp.sh ~/boot_pd_decode_pp.sh.bak4
sed -i "s/--max-running-requests 4/--max-running-requests 6/; s/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=4/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=6/; /VLLM_HPU_DSV41_BATCH_DECODE/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export VLLM_HPU_DSV41_BATCH_DECODE=1\nexec #" ~/boot_pd_decode_pp.sh
grep -c "max-running-requests 6\|ROUTER_ROWS=6\|BATCH_DECODE=1" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (6 slots, BATCH_DECODE)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
echo "warmup rows done: $(grep -ac "Warmup decode_rows" $LOG); crashes: $(grep -ac "Scheduler hit" $LOG)"; grep -aE "^[A-Za-z]*Error:" $LOG | tail -2 | cut -c1-200
$P -I probe/probe_decode_conc.py 30001 6 200 100 > /dev/null 2>&1
for n in 4 6; do
  before=$(wc -l < $LOG)
  echo "[$(date +%T)] N=$n"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $n 200 600 2>&1 | LC_ALL=C grep -aE "^N=$n" | cut -c1-110
  echo "  multi-row phase lines (wall > 18):"
  tail -n +$((before+1)) $LOG | grep -aE "\[pp-phase\]" | sed "s/pp_commit_send_output_work_and_preprocess_output_tensors/commit_send/; s/pp_recv_proxy_tensors/recv_proxy/; s/ingest_requests/ingest/; s/pp_send_proxy_to_next_stage/send_proxy/; s/pp_send_pyobj_to_next_stage/send_pyobj/; s/pp_take_deferred_result/take_deferred/; s/pp_process_batch_result/process_result/; s/pp_commit_comm_work/commit_comm/; s/pp_commit_proxy_send_work/commit_proxy/; s/pp_drain_device_token/drain_tok/; s/pp_recv_outputs_for/recv_outputs/; s/pp_wait_forward_dependencies/wait_fwd/; s/pp_send_dict_to_next_stage/send_dict/; s/pp_launch_batch/launch/; s/pp_recv_dict_from_prev_stage/recv_dict/" | awk "match(\$0, /wall=([0-9.]+)/, m) && m[1] > 18" | head -6 | cut -c1-360
  tail -n +$((before+1)) $LOG | grep -aE "\[pp-device\]" | awk "match(\$0, /span=([0-9.]+)/, m) && m[1] > 15" | head -4 | cut -c1-160
done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo SIX2_DONE
