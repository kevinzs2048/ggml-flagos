#!/usr/bin/env python3
"""Write <part>/assets/manifest.txt: what the ggml-flagos Hexagon provider checks a FlagMega part against at load.

    fm_manifest.py --gguf model.gguf --part <artifact dir decode-sN> --library <libflagmega_programs.so> [--kv-layout llama]

The manifest binds three things that are built separately and must agree:
  - the GGUF llama.cpp loads: every weight the part reads, by name, size and a CRC-32 over sampled bytes (the first
    and last 4 KiB, then the size as 8 bytes little endian); the provider recomputes it over the bytes llama.cpp wrote;
  - the program library: CRC-32 and size of the whole file (the provider recomputes it at probe);
  - the GGUF's block_count (llama.cpp splits layers over n_layer + 1, so the provider derives the default split).
Before writing, every weight of the part (assets/reloc.txt) is compared byte for byte with the GGUF tensor of the same
name (when assets/rdata.bin is present): a part built from another model or quantization is refused here already.

Format (text, one record per line):
    flagmega-hexagon-manifest 1
    kv_layout <llama|paged>
    block_count <n>
    library <crc32 hex> <bytes> <basename>
    weight <name> <bytes> <crc32 hex>
"""

import argparse
import os
import struct
import sys
import zlib

SAMPLE = 4096


def sample_crc(data_at, nbytes):
    head = data_at(0, min(SAMPLE, nbytes))
    tail = data_at(nbytes - min(SAMPLE, nbytes), min(SAMPLE, nbytes))
    return zlib.crc32(struct.pack("<Q", nbytes), zlib.crc32(tail, zlib.crc32(head))) & 0xFFFFFFFF


def file_crc(path):
    crc, size = 0, 0
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            crc = zlib.crc32(block, crc)
            size += len(block)
    return crc & 0xFFFFFFFF, size


class Gguf:
    """The GGUF header: key/values and tensor infos (name -> absolute offset); the data is read on demand."""

    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        if version < 2:
            raise SystemExit(f"{path}: GGUF version {version} unsupported")
        self.kv = {}
        for _ in range(n_kv):
            key = self._str()
            self.kv[key] = self._value(struct.unpack("<I", self.f.read(4))[0])
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            n_dims = struct.unpack("<I", self.f.read(4))[0]
            self.f.read(8 * n_dims)
            _, offset = struct.unpack("<IQ", self.f.read(12))
            infos.append((name, offset))
        align = int(self.kv.get("general.alignment", 32))
        start = (self.f.tell() + align - 1) // align * align
        self.offset = {name: start + off for name, off in infos}

    def _str(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _value(self, kind):
        if kind == 8:
            return self._str()
        if kind == 9:
            item, n = struct.unpack("<IQ", self.f.read(12))
            return [self._value(item) for _ in range(n)]
        fmt = self.SCALAR[kind]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def read(self, name, off, n):
        self.f.seek(self.offset[name] + off)
        return self.f.read(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--kv-layout", default=None, help="default: assets/kv_layout.txt, else paged")
    args = ap.parse_args()

    assets = os.path.join(args.part, "assets")
    gguf = Gguf(args.gguf)
    arch = gguf.kv.get("general.architecture")
    block_count = gguf.kv.get(f"{arch}.block_count")
    if block_count is None:
        raise SystemExit(f"{args.gguf}: no {arch}.block_count")

    slots = []
    with open(os.path.join(assets, "reloc.txt")) as f:
        for line in f:
            off, n, name = line.split()
            if name != "-":
                slots.append((name, int(off), int(n)))
    image_path = os.path.join(assets, "rdata.bin")
    image = open(image_path, "rb") if os.path.exists(image_path) else None
    lines = []
    for name, off, n in sorted(slots):
        if name not in gguf.offset:
            raise SystemExit(f"{name}: the part reads it but {args.gguf} has no such tensor")
        if image is not None:  # the part's bytes are the GGUF's bytes (FlagMega keeps GGUF blocks raw)
            for lo in range(0, n, 64 << 20):
                k = min(64 << 20, n - lo)
                image.seek(off + lo)
                if image.read(k) != gguf.read(name, lo, k):
                    raise SystemExit(f"{name}: the part's bytes differ from {args.gguf} at +{lo}: another model or "
                                     "quantization")
        crc = sample_crc(lambda o, k, name=name: gguf.read(name, o, k), n)
        lines.append(f"weight {name} {n} {crc:08x}")

    kv_layout = args.kv_layout
    if kv_layout is None:
        p = os.path.join(assets, "kv_layout.txt")
        kv_layout = open(p).read().split()[0] if os.path.exists(p) else "paged"
    lib_crc, lib_size = file_crc(args.library)
    out = os.path.join(assets, "manifest.txt")
    with open(out + ".tmp", "w") as f:
        f.write("flagmega-hexagon-manifest 1\n")
        f.write(f"kv_layout {kv_layout}\n")
        f.write(f"block_count {block_count}\n")
        f.write(f"library {lib_crc:08x} {lib_size} {os.path.basename(args.library)}\n")
        f.write("\n".join(lines) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{out}: {len(lines)} weights, block_count {block_count}, kv_layout {kv_layout}, library {lib_crc:08x} "
          f"{lib_size} B{'' if image is not None else ' (no rdata.bin: bytes not cross-checked)'}")


if __name__ == "__main__":
    sys.exit(main())
