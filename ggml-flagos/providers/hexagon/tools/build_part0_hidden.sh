#!/bin/bash
# Run on the build host (.4). Copy the result next to the original build with s1/s2 symlinked, then run fm_relocmap.py
# and fm_abi.py on the s0 artifacts. rdata images of the same part are hard-linked (the build host disk is small).
# Part 0 (layers 0-9) of the 18K W8A16 build as a "middle" part: hidden input, no token_embd in its rdata.
source ~/qb/env.sh
cd ~/megakernel/FlagMega-v81 && export PYTHONPATH=$PWD/src:/home/kevin/llamacpp-hexagon/gguf-py
BP=examples/04-qwen3.5-4b-gguf/qualcomm-qcs9075/build.py
O=~/qb/mid0-q8-18k; mkdir -p $O
L=0:1:2:3:4:5:6:7:8:9
job() { $FMPY $BP --gguf $G --out $O --one $L $O/$1 middle $2 72 > $O/$1.log 2>&1; echo "$1 exit $?" >> $O/status; }
job decode-s0 0 &
job prefill320-s0 320 &
wait
for n in 256 64; do job prefill$n-s0 $n & done; wait
for n in 32 8 2; do job prefill$n-s0 $n & done; wait
$FMPY - <<PY >> $O/status 2>&1
import sys; sys.path.insert(0, "src")
from flagmega.codegen.cpp.build import build_hexagon_program_library
o = "$O"
src = [f"{o}/decode-s0/generated_kernels.cpp"] + [f"{o}/prefill{n}-s0/generated_kernels.cpp" for n in (320, 256, 64, 32, 8, 2)]
print("lib", build_hexagon_program_library(src, f"{o}/prefill320-s0/libflagmega_programs.so"))
PY
echo BUILD_DONE >> $O/status
