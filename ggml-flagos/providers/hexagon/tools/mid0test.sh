#!/bin/bash
# Part 0 built with hidden input (token_embd only in part 2's rdata; the provider embeds): greedy + long multi-turn.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k-mid0; T=$W/tut/transport; R=$P/mid0.result; : > $R
TOOLS=$P/ggml-flagos/ggml-flagos/providers/hexagon/tools
sed -e "s#tut81/v81-q8-18k;#tut81/v81-q8-18k-mid0;#; s#stageB.result#mid0B.result#; s#stageB.log#mid0B.log#g" $TOOLS/run_stage_b_9075.sh > /tmp/mid0B.sh
sed -e "s#tut81/v81-q8-18k;#tut81/v81-q8-18k-mid0;#; s#longturn.result#mid0-long.result#; s#longturn-\$mode.log#mid0-long-\$mode.log#g; s#^for mode in 0 1; do#for mode in 1; do#" $TOOLS/longturn.sh > /tmp/mid0L.sh
grep -c "v81-q8-18k-mid0" /tmp/mid0B.sh /tmp/mid0L.sh >> $R
bash /tmp/mid0B.sh
cat $P/mid0B.result >> $R
python3 - >> $R <<'PY'
import re;s=open("/mnt/nvme/qwen3-work/poc/mid0B.log",errors="replace").read();i=s.rfind("The capital of France is")
print(repr(re.sub(r"\d+\.\d+\.\d+\.\d+ [A-Z] [^\n]*\n?","",s[i:])[:120]))
PY
: > $P/mid0-long.result
bash /tmp/mid0L.sh
cat $P/mid0-long.result >> $R
echo MID0_DONE >> $R
