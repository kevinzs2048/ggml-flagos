# Hexagon provider tools (QCS9075)

Current (FlagMega parts exported with `python -m flagmega.export.ggml_hexagon`, part 0 = the prefix part, runtime C
API v2 `libflagmega_rt.so`):

- `run_9075.sh PARTS MODEL PROMPT [N]`: one greedy llama-completion run; prints the output md5 and the speeds.
- `slot_restore_9075.sh PARTS MODEL PROMPT` (+ `slot_restore.py`): llama-server slot saved, restored into a fresh
  server; the restored turn 2 must equal the same-process turn 2.
- `fm_abi.py`, `fm_relocmap.py`: inspect a FlagMega artifact's launch ABI / rdata relocations (debugging).

Reference outputs (Qwen3.5-4B, 64 greedy tokens, poc prompts): 4K 75539b03 (Q4_K_M and Q8_0), 16K 287538e1 (Q4_K_M),
1c2cecf3 (Q8_0); slot turn 2 5314d390.

`legacy/`: scripts of earlier PoC stages (hidden-input part 0 with the provider's host embedding, state views,
`--tensor-split`, v81 builds). They document how those results were produced and do not run on the current provider.
