#!/bin/bash
# In-process repeatability: each device's first real chunk (a 320-row prefill of the 4K prompt, no llama warmup)
# launched 5 extra times from a state snapshot; two processes, to compare within and across processes.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k; T=$W/tut/transport; R=$P/self.result; : > $R
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1 FLAGOS_HEXAGON_CHECKSUM=1 FLAGOS_HEXAGON_SELFTEST=5
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
for k in 1 2; do
  for try in 1 2; do
    sleep 420
    export FLAGOS_HEXAGON_CHECKSUM_FILE=$P/self-$k.cks
    timeout 600 flock /tmp/qwen3-qcs9075-probe.lock ./llama-completion -m $W/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf \
      -f $P/prompt4096.txt -n 2 -ngl 99 -ub 512 -b 512 -fa on -c 18432 --tensor-split 9.5,11.7,11.8 \
      -ot token_embd=FlagOS:Hexagon:0 -no-cnv --temp 0 -t 6 --no-warmup > $P/self-$k.log 2>&1
    rc=$?
    grep -q "dmabuf of" $P/self-$k.log && { echo "run $k try $try map failure" >> $R; continue; }
    echo "run $k exit $rc" >> $R; break
  done
  grep SELF $P/self-$k.cks >> $R
  grep -m3 "^CKS" $P/self-$k.cks | cut -c1-120 >> $R
done
echo SELF_DONE >> $R
