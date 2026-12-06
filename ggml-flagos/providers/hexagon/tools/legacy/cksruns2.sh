#!/bin/bash
# W4A16 single-copy token_embd, long multi-turn chat N times with per-launch checksums (FLAGOS_HEXAGON_CHECKSUM=${CKS:-2}):
# diff the CKS lines of a good and a bad run to the first differing launch. Kernel DSP messages: kernel-dsp.log.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/${BUILD:-v81-q4-18k-mid0}; T=$W/tut/transport; R=$P/cks-${TAG:-x}.result; : > $R
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1 FLAGOS_HEXAGON_CHECKSUM=${CKS:-2} FLAGOS_HEXAGON_TRACE=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
for k in $(seq 1 ${1:-3}); do
  sleep ${GAP:-420}
  exec 9>/tmp/qwen3-qcs9075-probe.lock; flock 9
  L=$P/cks-$TAG-$k.log; export FLAGOS_HEXAGON_CHECKSUM_FILE=$P/cks-$TAG-$k.cks
  ./llama-server -m ${MODEL:-$W/q4km/Qwen3.5-4B-Q4_K_M.gguf} -ngl 99 -ub 512 -b 512 -fa on -c 18432 --tensor-split 9.5,11.7,11.8 \
    -ot token_embd=FlagOS:Hexagon:0 --host 127.0.0.1 --port 8099 -np 1 -t 6 --reasoning-budget 0 > $L 2>&1 &
  SP=$!
  ok=0
  for i in $(seq 1 120); do curl -s 127.0.0.1:8099/health | grep -q '"ok"' && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 2; done
  if [ $ok = 0 ] && grep -aq "dmabuf of" $L; then  # DSP mapping failed: wait and retry once
    echo "run $k map failure, retry" >> $R; kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep ${GAP:-420}
    ./llama-server -m ${MODEL:-$W/q4km/Qwen3.5-4B-Q4_K_M.gguf} -ngl 99 -ub 512 -b 512 -fa on -c 18432 --tensor-split 9.5,11.7,11.8 \
      -ot token_embd=FlagOS:Hexagon:0 --host 127.0.0.1 --port 8099 -np 1 -t 6 --reasoning-budget 0 > $L 2>&1 &
    SP=$!
    for i in $(seq 1 120); do curl -s 127.0.0.1:8099/health | grep -q "ok" && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 2; done
  fi
  echo "== run $k server_ready=$ok" >> $R
  [ $ok = 1 ] && timeout 600 python3 $P/longturn.py 8099 1 >> $R 2>&1
  echo "client exit $?" >> $R
  kill $SP 2>/dev/null; sleep 3; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null
  exec 9>&-
  grep -c "^CKS" $P/cks-$TAG-$k.cks >> $R; tail -1 $P/cks-$TAG-$k.cks >> $R
done
echo CKS_DONE >> $R
