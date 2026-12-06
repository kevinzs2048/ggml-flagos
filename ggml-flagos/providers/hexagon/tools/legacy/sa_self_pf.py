"""Standalone FlagMega in-process repeatability of a prefill chunk: from the initial (empty) states, the 256-row
prefill of the first 256 natural tokens, 5 times (states reset before each), each part's result hashed."""
import hashlib, re, sys
import torch
sys.path.insert(0, "/mnt/nvme/qwen3-work/tut81")
from pipeline import open_build
tokens = [int(t) for t in re.findall(r"\d+", open("/mnt/nvme/qwen3-work/tut/natural_ids.txt").read())][:256]
b = open_build(sys.argv[1], prefill=True)
h = lambda x: hashlib.md5(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
print("prefill sizes", sorted(b._prefill_runs))
for k in range(5):
    b.reset()
    value = torch.tensor(tokens, dtype=torch.int32)
    hid = []
    for run in b._prefill_runs[256]:
        value, *rest = run[0].run(value, 1 | b._keep_vtcm_flag)  # skip-head, as the provider's prompt chunks
        hid.append(h(value))
    print("try", k, "part results", " ".join(hid), flush=True)
b.close()
