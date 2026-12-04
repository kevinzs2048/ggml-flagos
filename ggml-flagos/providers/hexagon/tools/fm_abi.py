"""Export a FlagMega Hexagon artifact's launch interface for the ggml-flagos Hexagon provider (PoC stage B).

    python fm_abi.py ARTIFACT_DIR [ARTIFACT_DIR ...]

Writes ARTIFACT_DIR/assets/abi.txt, one line per launch argument in signature order:
    <name> <kind> <nbytes> <init_offset>
kind: input (the part's first argument), state (kept across calls, reset to its initial bytes), result,
param (another host-set parameter, e.g. last_row: initial bytes given), pool.rdata / pool.workspace / pool.<name>.
init_offset: byte offset of the argument's initial bytes in assets/abi_init.bin (-1: none, zero-filled).
Uses FlagMega's own artifact loader and state construction (serving/hexagon_backend.HexagonPart)."""
import sys
from pathlib import Path

import torch
from flagmega.artifacts import load_artifact
from flagmega.ir import RefType
from flagmega.ir.ops.nn._paged_attention_state import (create_paged_attention_state,
                                                        paged_attention_state_config_from_type)
from flagmega.serving.hexagon_backend import _local_type, _state_tensors

for artifact in map(Path, sys.argv[1:]):
    manifest, module = load_artifact(artifact, verify_rdata_payload=False)
    binding = manifest["codegen"]["runtime_binding"]
    signature = list(binding["signature"])
    pools = {pool["name"]: pool for pool in binding["pools"]}
    entry = module.function_map[module.entry]
    host, kinds, position = {}, {}, 0
    for value_type in (_local_type(module.node_map[p].type) for p in entry.parameters):
        if isinstance(value_type, RefType):
            paged = None
            if value_type.name == "paged_attention_kv_cache":
                paged = create_paged_attention_state(paged_attention_state_config_from_type(value_type))
            tensors = _state_tensors(value_type, paged)
            kind = "state"
        else:
            tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                   dtype=getattr(torch, value_type.dtype.value))]
            kind = "input" if position == 0 else "param"
        for tensor in tensors:
            host[signature[position]], kinds[signature[position]] = tensor, kind
            position += 1
    outputs = [t for t in (_local_type(module.node_map[v].type) for v in entry.outputs) if not isinstance(t, RefType)]
    results = [name for name in signature[position:] if name not in pools]
    assert len(results) == len(outputs), (artifact, signature)
    for name, value_type in zip(results, outputs):
        host[name] = torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                 dtype=getattr(torch, value_type.dtype.value))
        kinds[name] = "result"
    if "last_row" in host:
        host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
    lines, init = [], bytearray()
    for name in signature:
        if name in pools:
            lines.append(f"{name} pool.{pools[name]['storage']} {int(pools[name]['nbytes'])} -1")
            continue
        t = host[name].contiguous()
        raw = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
        offset = -1
        if kinds[name] in ("state", "param") and any(raw):
            offset = len(init)
            init += raw
        lines.append(f"{name} {kinds[name]} {len(raw)} {offset}")
    (artifact / "assets" / "abi.txt").write_text("\n".join(lines) + "\n")
    (artifact / "assets" / "abi_init.bin").write_bytes(bytes(init))
    print(f"== {artifact.name} (tokens_per_call {module.metadata.get('tokens_per_call')}, "
          f"launch flags {manifest['codegen'].get('hexagon_launch_flags')})")
    print("   " + "\n   ".join(lines))
