#!/bin/bash
# long-context chat (~4K-token document) on llama-server + FlagOS Hexagon provider: cache off (reset each request) vs prefix cache with state views.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k; T=$W/tut/transport; R=$P/longturn.result
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
for mode in 0 1; do
  sleep 180
  exec 9>/tmp/qwen3-qcs9075-probe.lock; flock 9
  FLAGOS_HEXAGON_STATE_VIEWS=$mode ./llama-server -m $W/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf -ngl 99 -ub 512 -b 512 -fa on -c 18432 \
    --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 --host 127.0.0.1 --port 8099 -np 1 -t 6 --reasoning-budget 0 \
    > $P/longturn-$mode.log 2>&1 &
  SP=$!
  for i in $(seq 1 150); do grep -aq "server is listening" $P/longturn-$mode.log && curl -s 127.0.0.1:8099/health | grep -q "status":"ok" && break; sleep 2; done
  python3 $P/longturn.py 8099 $mode >> $R 2>&1
  kill $SP; wait $SP 2>/dev/null
  exec 9>&-
  grep -aE "launch failed|position|Compute error|restored context checkpoint" $P/longturn-$mode.log | cut -c1-160 >> $R
done
echo MT_DONE >> $R
