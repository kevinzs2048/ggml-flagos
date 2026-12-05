"""Standalone FlagMega in-process repeatability: decode 8 tokens, snapshot every part's states, then decode the
9th token 5 times, each from the restored snapshot; compare logits (and each part's result) bitwise."""
import hashlib, re, sys
import numpy as np, torch
sys.path.insert(0, "/mnt/nvme/qwen3-work/tut81")
from pipeline import open_build
from flagmega.serving.hexagon_backend import _run_pipeline_chain
tokens = [int(t) for t in re.findall(r"\d+", open("/mnt/nvme/qwen3-work/tut/natural_ids.txt").read())][:9]
b = open_build(sys.argv[1], prefill=False)
for t in tokens[:8]:
    b.append(t)
def states():
    out = []
    for p in b.parts:
        bufs = {name: buf for (buf, _), name in zip(p.arguments, p._signature)}
        for name in p._initial:
            p.session.set_host_access(bufs[name], True)
            out.append((p, name, bufs[name], p.views[name].clone()))
            p.session.set_host_access(bufs[name], False)
    return out
snap = states()
print("snapshot of", len(snap), "state tensors")
h = lambda x: hashlib.md5(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
for k in range(5):
    for p, name, buf, val in snap:
        p.session.set_host_access(buf, True); p.views[name].copy_(val); p.session.set_host_access(buf, False)
    value = torch.tensor([tokens[8]], dtype=torch.int32)
    hid = []
    for run in b._decode_runs:  # one part at a time, to see each part's result
        value, *rest = run[0].run(value, b._keep_vtcm_flag)
        hid.append(h(value))
    print("try", k, "part results", " ".join(hid))
b.close()
