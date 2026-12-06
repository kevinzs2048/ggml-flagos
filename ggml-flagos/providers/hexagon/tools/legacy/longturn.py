"""Long-context prefix-cache check: a ~4K-token document, three follow-up turns, then a new conversation that
shares only the document (rewind into the attention KV region), then a repeat of the first request."""
import json, sys, urllib.request
port, cache = sys.argv[1], sys.argv[2] == "1"
doc = open("/mnt/nvme/qwen3-work/poc/prompt4096.txt").read()
def ask(msgs, tag):
    body = json.dumps({"messages": msgs, "temperature": 0, "max_tokens": 40, "cache_prompt": cache}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                                                 {"Content-Type": "application/json"})))
    a = r["choices"][0]["message"]["content"]; t = r.get("timings", {})
    print(f"{tag} cache={int(cache)} prompt_n={t.get('prompt_n')} prompt_ms={t.get('prompt_ms', 0):.0f} "
          f"gen={t.get('predicted_n')} answer={a!r}", flush=True)
    return a
first = {"role": "user", "content": doc + "\n\nWhat project is this document about? One short line."}
msgs = [first]
for i, q in enumerate(["Which hardware vendors does it mention? One short line.",
                       "Name one component of the stack. One short line.", None]):
    msgs.append({"role": "assistant", "content": ask(msgs, f"A{len(msgs)//2+1}")})
    if q: msgs.append({"role": "user", "content": q})
ask([{"role": "user", "content": doc + "\n\nWhat license is mentioned? One short line."}], "B1")
ask([first], "C1")
