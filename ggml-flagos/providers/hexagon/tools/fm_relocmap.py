"""Map every rdata entry of a FlagMega Hexagon build to the GGUF tensor whose bytes it holds (PoC P2a).

    python fm_relocmap.py MODEL.gguf BUILD_DIR

Writes BUILD_DIR/<part>/assets/reloc.json for every decode-s*/prefill*-s* artifact:
  [{"offset": K, "nbytes": n, "gguf": "blk.3.attn_qkv.weight"} | {"offset": K, "nbytes": n, "derived": true}, ...]
A derived entry is a constant the compiler computed from the checkpoint (not a GGUF tensor's bytes); the provider
copies it from rdata.bin into a small side buffer."""
import hashlib
import json
import sys
from pathlib import Path

import gguf

model, build = sys.argv[1], Path(sys.argv[2])
reader = gguf.GGUFReader(model)
by_hash = {}
for t in reader.tensors:
    by_hash.setdefault(hashlib.sha256(bytes(t.data.tobytes())).hexdigest(), t.name)

done = {}
for part in sorted(p for p in build.iterdir() if (p / "assets" / "rdata.index.json").is_file()):
    index = json.loads((part / "assets" / "rdata.index.json").read_text())
    image = (part / "assets" / "rdata.bin").resolve()
    key = (str(image), image.stat().st_size)
    if key not in done:
        out = []
        with open(image, "rb") as f:
            for e in sorted(index["entries"], key=lambda e: e["offset"]):
                f.seek(e["offset"])
                name = by_hash.get(hashlib.sha256(f.read(e["nbytes"])).hexdigest())
                rec = {"offset": e["offset"], "nbytes": e["nbytes"], "key": e["key"]}
                rec.update({"gguf": name} if name else {"derived": True})
                out.append(rec)
        done[key] = out
    entries = done[key]
    (part / "assets" / "reloc.json").write_text(json.dumps(entries))
    # one line per entry for the provider: "offset nbytes name" (name "-" for a derived constant)
    (part / "assets" / "reloc.txt").write_text(
        "".join(f"{e['offset']} {e['nbytes']} {e.get('gguf') or '-'}\n" for e in entries))
    n_derived = sum(1 for e in entries if e.get("derived"))
    print(f"{part.name}: {len(entries)} entries, {len(entries) - n_derived} GGUF tensors, {n_derived} derived "
          f"({sum(e['nbytes'] for e in entries if e.get('derived'))} bytes)")
