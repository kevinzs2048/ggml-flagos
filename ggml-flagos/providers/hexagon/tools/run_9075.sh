#!/bin/bash
# One llama-completion run on the FlagOS Hexagon provider (QCS9075): prints the output's md5 (greedy) and the speeds.
#   run_9075.sh PARTS_DIR MODEL.gguf PROMPT_FILE [N_PREDICT]
# PARTS_DIR: a FlagMega build exported for ggml (python -m flagmega.export.ggml_hexagon): <dir>/decode-s<i>, the
# library in <dir>/prefill320-s<i>/libflagmega_programs.so. Part 0 must be the prefix part (its own embedding).
# Env: W (work root), DSP_DIR (the SoC's cDSP libraries), FLAGMEGA_HEXAGON_HOST_LIBRARY / FLAGMEGA_RT_LIBRARY
# (FlagMega's host transport and runtime C API v3), BIN (llama.cpp bin dir with libggml-flagos.so). No --tensor-split:
# the provider reports the parts' split.
set -euo pipefail
B=$1 M=$2 PROMPT=$3 N=${4:-64}
W=${W:-/mnt/nvme/qwen3-work}; T=${T:-$W/tut/transport}; BIN=${BIN:-$W/poc/ggml-kv/build/bin}
export FLAGMEGA_HEXAGON_HOST_LIBRARY=${FLAGMEGA_HEXAGON_HOST_LIBRARY:-$T/libflagmega_hexagon_host.so}
export FLAGMEGA_RT_LIBRARY=${FLAGMEGA_RT_LIBRARY:?set FLAGMEGA_RT_LIBRARY (libflagmega_rt.so, API 3)}
DSP_DIR=${DSP_DIR:-/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp}  # the SoC's cDSP libraries (this is QCS9075's)
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;$DSP_DIR"
export GGML_BACKEND_PATH=$BIN/libggml-flagos.so
n=$(ls -d $B/decode-s* | wc -l); libs=; parts=
for ((i = 0; i < n; i++)); do
  libs+=${libs:+,}$B/prefill320-s$i/libflagmega_programs.so; parts+=${parts:+,}$B/decode-s$i
done
export FLAGOS_HEXAGON_LIBS=$libs FLAGOS_HEXAGON_PARTS=$parts
LOG=$(mktemp /tmp/flagos-run-XXXX.log)
cd $BIN
./llama-completion -m $M -f $PROMPT -n $N -ngl 99 -ub 512 -b 1024 -fa on -c 18432 \
  -ot token_embd=FlagOS:Hexagon:0 -no-cnv --temp 0 -t 6 > $LOG 2>&1 || { tail -5 $LOG; exit 1; }
echo "out $(sed -n '/^<think>/,/common_perf_print/p' $LOG | grep -av common_perf | md5sum | cut -c1-8)" \
     "prefill $(grep -a 'prompt eval time' $LOG | grep -o '[0-9.]* tokens per second')" \
     "decode $(grep -a '       eval time' $LOG | grep -o '[0-9.]* tokens per second')  log $LOG"
