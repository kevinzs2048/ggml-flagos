#!/bin/bash
# W4A16 (Q4_K_M) through the provider, and FlagMega standalone on the same v81 build, for comparison.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q4-18k; T=$W/tut/transport; G=$W/q4km/Qwen3.5-4B-Q4_K_M.gguf
R=$P/w4.result; : > $R
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
prov() {  # tag, llama-completion args...
  local tag=$1; shift
  sleep 180
  ( cd $P/ggml-flagos/build/bin
    export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1
    export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
    export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
    for try in 1 2; do
      timeout 1800 flock /tmp/qwen3-qcs9075-probe.lock ./llama-completion -m $G -ngl 99 -ub 512 -b 512 -fa on -c 18432 \
        --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 -no-cnv --temp 0 -t 6 "$@" > $P/w4-$tag.log 2>&1
      rc=$?
      grep -q "session open failed\|dmabuf allocation\|rdata dmabuf" $P/w4-$tag.log && [ $try = 1 ] && { sleep 180; continue; }; break
    done
    echo "== provider $tag exit $rc" >> $R
    grep -aE "prompt eval time|       eval time|launch failed|position" $P/w4-$tag.log >> $R )
}
prov text -p "The capital of France is" -n 24
python3 -c "
import re
s=open('$P/w4-text.log','rb').read().decode('utf-8','replace')
i=s.rfind('The capital of France is'); print('provider text', repr(s[i:i+140]))" >> $R
for n in 4096 8192 16384; do prov long$n -f $P/prompt$n.txt -n 64; done
sleep 180
cd $W/tut81; source $W/arm-pytorch-r1362/venv/bin/activate
export PYTHONPATH=$W/tut81:$W/tut81/pylib:$W/fm-pylib
echo "== FlagMega standalone (same build)" >> $R
timeout 900 flock /tmp/qwen3-qcs9075-probe.lock python $P/fm_greedy.py $B 24 760,6511,314,9338,369 2>&1 | grep -E "^ids|^text|rror" >> $R
sleep 180
timeout 3600 flock /tmp/qwen3-qcs9075-probe.lock python long_context.py $B --out $P/w4-standalone-long.json 2>&1 | tail -4 >> $R
echo W4_DONE >> $R
