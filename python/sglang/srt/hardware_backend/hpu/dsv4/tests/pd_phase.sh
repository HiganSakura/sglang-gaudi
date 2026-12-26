#!/bin/bash
# Host phase timers of the decode stages at four and six sustained streams (long outputs so the streams overlap),
# plus the six-stream aggregate.  Prints the [pp-phase]/[pp-device] lines logged during each window.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
echo "[$(date +%T)] bring-up"; timeout 1500 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
for n in 1 4 6; do
  before=$(wc -l < $LOG)
  echo "[$(date +%T)] N=$n"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $n 200 600 2>&1 | LC_ALL=C grep -aE "^N=$n" | cut -c1-110
  tail -n +$((before+1)) $LOG | grep -aE "\[pp-phase\]|\[pp-device\]" | sed "s/pp_commit_send_output_work_and_preprocess_output_tensors/commit_send/; s/pp_recv_proxy_tensors/recv_proxy/; s/ingest_requests/ingest/; s/pp_send_proxy_to_next_stage/send_proxy/; s/pp_send_pyobj_to_next_stage/send_pyobj/; s/pp_take_deferred_result/take_deferred/; s/pp_process_batch_result/process_result/; s/pp_commit_comm_work/commit_comm/; s/pp_commit_proxy_send_work/commit_proxy/; s/pp_drain_device_token/drain_tok/; s/pp_recv_outputs_for/recv_outputs/; s/pp_wait_forward_dependencies/wait_fwd/; s/pp_send_dict_to_next_stage/send_dict/; s/pp_launch_batch/launch/" | tail -8 | cut -c1-400
done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo PHASE_DONE
