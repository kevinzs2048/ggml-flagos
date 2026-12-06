#!/bin/bash
# llama-server (OpenAI API) on the FlagOS Hexagon provider: two chat turns, then stop the server by PID.
W=/mnt/nvme/qwen3-work; P=$W/poc; B=$W/tut81/v81-q8-18k; T=$W/tut/transport; R=$P/server3.result; : > $R
sleep 180
cd $P/ggml-flagos/build/bin
export GGML_BACKEND_PATH=$PWD/libggml-flagos.so FLAGOS_HEXAGON_EXEC=1 FLAGOS_HEXAGON_STATE_VIEWS=1 FLAGOS_HEXAGON_TRACE=1
export FLAGOS_HEXAGON_LIBS=$B/prefill320-s0/libflagmega_programs.so,$B/prefill320-s1/libflagmega_programs.so,$B/prefill320-s2/libflagmega_programs.so
export FLAGOS_HEXAGON_PARTS=$B/decode-s0,$B/decode-s1,$B/decode-s2
export FLAGMEGA_HEXAGON_HOST_LIBRARY=$T/libflagmega_hexagon_host.so
export ADSP_LIBRARY_PATH="$T;/usr/lib/rfsa/adsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp"
exec 9>/tmp/qwen3-qcs9075-probe.lock; flock 9
./llama-server -m $W/qwen3.5-4b-20261115/llama/Qwen3.5-4B-Q8_0.gguf -ngl 99 -ub 512 -b 512 -fa on -c 18432 \
  --tensor-split 9.5,11.7,11.8 -ot token_embd=FlagOS:Hexagon:0 --host 127.0.0.1 --port 8099 -np 1 -t 6 \
  --reasoning-budget 0 > $P/server3.log 2>&1 &
SP=$!
echo "server pid $SP" >> $R
for i in $(seq 1 120); do curl -s 127.0.0.1:8099/health | grep -q ok && break; sleep 2; done
curl -s 127.0.0.1:8099/health >> $R; echo >> $R
q1='{"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"temperature":0,"max_tokens":48}'
curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d "$q1" > $P/server3-r1.json
python3 -c "
import json; r=json.load(open('$P/server3-r1.json')); m=r['choices'][0]['message']; t=r.get('timings',{})
print('turn1:', repr(m.get('content')), '| reasoning chars', len(m.get('reasoning_content') or ''), '| prompt', t.get('prompt_n'), t.get('prompt_per_second'), 'tok/s | gen', t.get('predicted_n'), t.get('predicted_per_token_ms'), 'ms/token')" >> $R
a1=$(python3 -c "import json; print(json.dumps(json.load(open('$P/server3-r1.json'))['choices'][0]['message']['content']))")
q2='{"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."},{"role":"assistant","content":'"$a1"'},{"role":"user","content":"And of Germany? Answer in one short sentence."}],"temperature":0,"max_tokens":48}'
curl -s 127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d "$q2" > $P/server3-r2.json
python3 -c "
import json; r=json.load(open('$P/server3-r2.json')); m=r['choices'][0]['message']; t=r.get('timings',{})
print('turn2:', repr(m.get('content')), '| prompt', t.get('prompt_n'), t.get('prompt_per_second'), 'tok/s | gen', t.get('predicted_n'), t.get('predicted_per_token_ms'), 'ms/token')" >> $R
kill $SP; wait $SP 2>/dev/null
grep -aE "launch failed|position|error|rewind|checkpoint" $P/server3.log | head -12 >> $R
echo SERVER_DONE >> $R
