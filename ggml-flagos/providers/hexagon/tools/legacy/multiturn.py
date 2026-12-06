"""Four chat turns against a llama-server; prints each answer and prompt/generation counts."""
import json, sys, urllib.request
port, cache = sys.argv[1], sys.argv[2] == "1"
qs = ["Name three rivers in Europe. One short line.",
      "Which of them is the longest? One short sentence.",
      "Which countries does it flow through? One short line.",
      "Summarize our conversation in one sentence."]
msgs = []
for q in qs:
    msgs.append({"role": "user", "content": q})
    body = json.dumps({"messages": msgs, "temperature": 0, "max_tokens": 40, "cache_prompt": cache}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                                                 {"Content-Type": "application/json"})))
    a = r["choices"][0]["message"]["content"]; t = r.get("timings", {})
    print(f"cache={int(cache)} prompt_n={t.get('prompt_n')} gen={t.get('predicted_n')} answer={a!r}", flush=True)
    msgs.append({"role": "assistant", "content": a})
