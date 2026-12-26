#!/bin/bash
cd /home/user; P=/opt/habana-venv/bin/python
for i in $(seq 1 900); do grep -q "^TAP4S_DONE" ~/w0_tap4s.out 2>/dev/null && break; sleep 10; done
export SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=/data/dsv41-1017/native-lib PT_HPU_LAZY_MODE=0 GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so LD_LIBRARY_PATH=/tmp/habana-shadow:/opt/habana-venv/lib/python3.12/site-packages/habana_frameworks/torch/lib: LD_PRELOAD=$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libSynapse.so:$HOME/Dev/sglang-gaudi/3rdparty/synapse-1.24.1/usr/lib/habanalabs/libhcl.so HOME=/tmp/home PT_HPU_RECIPE_CACHE_CONFIG=/data/dsv41-1017/recipe-test,true,1024,false
cd /opt/sglang/python
for t in norm_rows6 mhc_rows6; do echo "== $t"; HABANA_VISIBLE_MODULES=0 timeout 1500 $P /home/user/probe/$t.py > /tmp/home/$t.log 2>&1; echo "rc=$?"; grep -aE "^attention_norm|^hc_|Error" /tmp/home/$t.log | head -14 | cut -c1-220; done
echo KERN6I_DONE
