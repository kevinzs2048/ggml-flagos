"""Pairs of CKS logs: launches whose input hash is equal but output differs (device-side non-determinism), by
device/program; and launches whose input already differs. Also state lines that differ."""
import re, sys, collections
def load(p):
    out = []
    for l in open(p):
        if l.startswith("CKS"):
            out.append(l.split(" ", 2)[2].strip())
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
same_in_diff_out = collections.Counter(); diff_in = collections.Counter(); total = collections.Counter(); states = 0
first = {}
for i, (x, y) in enumerate(zip(a, b)):
    if " states " in x:
        if x != y: states += 1
        continue
    mx = re.match(r"dev (\d+) prog (\d+) .* in (\w+) out (\w+)", x); my = re.match(r"dev (\d+) prog (\d+) .* in (\w+) out (\w+)", y)
    key = f"dev{mx.group(1)} prog{mx.group(2)}"; total[key] += 1
    if mx.group(3) == my.group(3) and mx.group(4) != my.group(4):
        same_in_diff_out[key] += 1; first.setdefault(key, i)
    elif mx.group(3) != my.group(3):
        diff_in[key] += 1
print("lines", len(a), len(b), "state lines differing", states)
for k in sorted(total):
    print(f"{k:14s} launches {total[k]:4d}  same-in/diff-out {same_in_diff_out[k]:4d}  diff-in {diff_in[k]:4d}  first same-in/diff-out at {first.get(k)}")
