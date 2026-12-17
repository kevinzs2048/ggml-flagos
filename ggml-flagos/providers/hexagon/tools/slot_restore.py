# Slot save/restore across processes, with an in-process reference. usage: slot_restore.py PORT PROMPTFILE save|restore STATE_DIR
#  save:    turn 1, save slot 0 to t2.bin, then turn 2 in this process (the reference)
#  restore: restore slot 0 from t2.bin into this (fresh) server (a jump forward), then turn 2
import json, sys, urllib.request, hashlib, pathlib
port, pf, mode = sys.argv[1], sys.argv[2], sys.argv[3]
state = pathlib.Path(sys.argv[4]) / "turns.json"
def post(path, obj):
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(obj).encode(),
                                                      {"Content-Type": "application/json"}), timeout=900)
    return json.loads(r.read())
def complete(prompt):
    return post("/completion", {"prompt": prompt, "n_predict": 32, "temperature": 0, "cache_prompt": True, "seed": 1,
                                "id_slot": 0})
def turn2(tag, s):
    b = complete(s["p1"] + s["c1"] + "\n\nQuestion: and what is its main limitation?\nAnswer:")
    t = b["timings"]
    print(f"turn2[{tag}] prompt_n", t.get("prompt_n"), "cache_n", t.get("cache_n"), "out",
          hashlib.md5(b["content"].encode()).hexdigest()[:8], repr(b["content"][:60]), flush=True)
if mode == "save":
    p1 = pathlib.Path(pf).read_text() + "\n\nQuestion: summarize the text above in one sentence.\nAnswer:"
    a = complete(p1)
    s = {"p1": p1, "c1": a["content"]}
    state.write_text(json.dumps(s))
    print("turn1 prompt_n", a["timings"]["prompt_n"], "out", hashlib.md5(a["content"].encode()).hexdigest()[:8], flush=True)
    print("save", post("/slots/0?action=save", {"filename": "t2.bin"})["n_saved"], flush=True)
    turn2("same process", s)
else:
    print("restore", post("/slots/0?action=restore", {"filename": "t2.bin"})["n_restored"], flush=True)
    turn2("restored", json.loads(state.read_text()))
