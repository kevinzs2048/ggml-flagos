#!/bin/bash
# PoC P3: long prompts through llama-completion + FlagOS Hexagon provider (FlagMega programs), 4K/8K/16K, 64 decode.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k; T=$W/tut/transport; R=$P/longB.result; : > $R
source $W/arm-pytorch-r1362/venv/bin/activate
python3 - <<'PY'
import re
from tokenizers import Tokenizer
tk = Tokenizer.from_file("/mnt/nvme/qwen3-work/tut/tokenizer/tokenizer.json")
ids = [int(t) for t in re.findall(r"\d+", open("/mnt/nvme/qwen3-work/tut/natural_ids.txt").read())]
for n in (4096, 8192, 16384):
    seq = (ids * (n // len(ids) + 1))[:n]
    open(f"/mnt/nvme/qwen3-work/poc/prompt{n}.txt", "w").write(tk.decode(seq))
PY
deactivate
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
for n in 4096 8192 16384; do
  sleep 180
  for try in 1 2; do
    timeout 1800 flock /tmp/qwen3-qcs9075-probe.lock ./llama-completion -m $W/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf \
      -f $P/prompt$n.txt -n 64 -ngl 99 -ub 320 -b 320 -fa on -c 18432 --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 \
      -no-cnv --temp 0 -t 6 > $P/longB-$n.log 2>&1
    rc=$?
    grep -q "session open failed\|dmabuf allocation\|rdata dmabuf" $P/longB-$n.log && [ $try = 1 ] && { sleep 180; continue; }; break
  done
  echo "== $n exit $rc" >> $R
  grep -aE "prompt eval time|       eval time|launch failed|position" $P/longB-$n.log >> $R
done
echo LONGB_DONE >> $R
