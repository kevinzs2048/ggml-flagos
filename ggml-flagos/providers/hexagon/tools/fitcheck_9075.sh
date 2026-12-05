#!/bin/bash
# Cache tensors that do not fit FlagMega's one-sequence state must be refused: -np 2, -c 32768 (18K build); then normal.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k; T=$W/tut/transport; R=$P/fitcheck.result; : > $R
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
M=$W/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf
COMMON="-ngl 99 -ub 512 -b 512 -fa on --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 -t 6"
run() {  # name, args...
  local n=$1; shift
  sleep 180
  timeout 300 flock /tmp/qwen3-qcs9075-probe.lock "$@" > $P/fit-$n.log 2>&1
  echo "== $n exit $?" >> $R
  grep -aE "FlagMega holds|GGML_ASSERT|ABORT|error" $P/fit-$n.log | head -3 | cut -c1-300 >> $R
}
run np2 ./llama-server -m $M $COMMON -c 18432 -np 2 --kv-unified --port 8099 --host 127.0.0.1
run c32k ./llama-completion -m $M $COMMON -c 32768 -p "The capital of France is" -n 8 -no-cnv --temp 0
run ok ./llama-completion -m $M $COMMON -c 18432 -p "The capital of France is" -n 24 -no-cnv --temp 0
python3 - >> $R <<'PY'
import re;s=open("/mnt/nvme/qwen3-work/poc/fit-ok.log",errors="replace").read();i=s.rfind("The capital of France is")
print(repr(re.sub(r"\d+\.\d+\.\d+\.\d+ [A-Z] [^\n]*\n?","",s[i:])[:120]))
PY
echo FIT_DONE >> $R
