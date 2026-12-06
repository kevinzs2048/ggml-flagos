#!/bin/bash
# PoC stage B: llama-completion runs Qwen3.5-4B Q8_0 as FlagMega programs through the Hexagon provider.

P=/mnt/nvme/qwen3-work/poc; B=/mnt/nvme/qwen3-work/tut81/v81-q8-18k; T=/mnt/nvme/qwen3-work/tut/transport
R=$P/stageB.result; : > $R
sleep 180
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_TRACE=1 FLAGOS_HEXAGON_EXEC=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
for try in 1 2; do
  timeout 400 flock /tmp/qwen3-qcs9075-probe.lock ./llama-completion -m /mnt/nvme/qwen3-work/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf \
    -p "The capital of France is" -n 24 -ngl 99 -ub 320 -b 320 -fa on -c 4096 --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 \
    -no-cnv --temp 0 -t 6 -v > $P/stageB.log 2>&1
  rc=$?; echo "try $try exit $rc" >> $R
  grep -q "session open failed\|dmabuf allocation\|rdata dmabuf" $P/stageB.log && [ $try = 1 ] && { sleep 180; continue; }; break
done
L=$P/stageB.log
grep -E "FlagOS Hexagon:[0-9]: ([0-9]+ FlagMega programs|part)|launch failed|position|not a part|memory_breakdown.*FlagOS" $L | cut -c1-220 >> $R
grep -E "FlagOS Hexagon:[0-9]: program" $L | head -6 >> $R
grep -v "^[0-9]*\.[0-9]*\.[0-9]* [A-Z] " $L | grep -v "^ *$" | grep -v "^#\|^\[\|^warning\|^Using\|^0x" | head -6 >> $R
grep -E "eval time" $L >> $R
echo STAGEB_DONE >> $R
