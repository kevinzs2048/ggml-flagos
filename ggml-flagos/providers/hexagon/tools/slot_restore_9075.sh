#!/bin/bash
# llama-server slot save -> restore into a fresh server (a jump forward in FlagMega's KV position, set through
# libflagmega_rt fmr_kv_set_length): the restored turn 2 must equal the same-process turn 2.
#   slot_restore_9075.sh PARTS_DIR MODEL.gguf PROMPT_FILE     (env as run_9075.sh; GAP: seconds between DSP processes)
set -euo pipefail
B=$1 M=$2 PROMPT=$3; HERE=$(cd "$(dirname "$0")" && pwd)
W=${W:-/mnt/nvme/qwen3-work}; T=${T:-$W/tut/transport}; BIN=${BIN:-$W/poc/ggml-kv/build/bin}; GAP=${GAP:-90}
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
SLOTS=$(mktemp -d /tmp/flagos-slots-XXXX)
cd $BIN
for mode in save restore; do
  ./llama-server -m $M -ngl 99 -ub 512 -b 1024 -fa on -c 18432 -ot token_embd=FlagOS:Hexagon:0 -t 6 -np 1 \
    --port 18080 --slot-save-path $SLOTS/ > $SLOTS/$mode.log 2>&1 &
  pid=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:18080/health > /dev/null && break; sleep 5; done
  python3 $HERE/slot_restore.py 18080 $PROMPT $mode $SLOTS || true
  kill $pid; wait $pid 2>/dev/null || true
  [ $mode = save ] && sleep $GAP
done
