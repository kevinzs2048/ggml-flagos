#!/bin/bash
# W4A16: part 0 built with hidden input (token_embd Q6_K only in part 2's rdata, read back from the K-quant panel
# layout): greedy + long multi-turn, against the two-copy results (w4.result, longturn-q4.result).
W=/mnt/nvme/qwen3-work; P=$W/poc; R=$P/mid0q4.result; : > $R
TOOLS=$P/ggml-flagos/ggml-flagos/providers/hexagon/tools
sed -e "s#tut81/v81-q8-18k;#tut81/v81-q4-18k-mid0;#; s#qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf#q4km/Qwen3.5-4B-Q4_K_M.gguf#; s#stageB.result#mid0q4B.result#; s#stageB.log#mid0q4B.log#g" $TOOLS/run_stage_b_9075.sh > /tmp/mid0q4B.sh
sed -e "s#tut81/v81-q4-18k;#tut81/v81-q4-18k-mid0;#; s#longturn-q4.result#mid0q4-long.result#; s#longturn-q4-\$mode.log#mid0q4-long-\$mode.log#g; s#^for mode in 0 1; do#for mode in 1; do#" $TOOLS/longturn_w4a16_9075.sh > /tmp/mid0q4L.sh
grep -c "v81-q4-18k-mid0" /tmp/mid0q4B.sh /tmp/mid0q4L.sh >> $R; grep -c Q4_K_M /tmp/mid0q4B.sh >> $R
bash /tmp/mid0q4B.sh
grep -E "exit|eval time|memory_breakdown" $P/mid0q4B.result >> $R
python3 - >> $R <<'PY'
import re;s=open("/mnt/nvme/qwen3-work/poc/mid0q4B.log",errors="replace").read();i=s.rfind("The capital of France is")
print(repr(re.sub(r"\d+\.\d+\.\d+\.\d+ [A-Z] [^\n]*\n?","",s[i:])[:130]))
PY
grep -a "embed token" $P/mid0q4B.log | head -3 | cut -c1-200 >> $R
: > $P/mid0q4-long.result
bash /tmp/mid0q4L.sh
cat $P/mid0q4-long.result >> $R
echo MID0Q4_DONE >> $R
