# Hexagon provider tools (QCS9075)

Current (FlagMega parts exported with `python -m flagmega.export.ggml_hexagon`, part 0 = the prefix part, runtime C
API v3 `libflagmega_rt.so`):

- `run_9075.sh PARTS MODEL PROMPT [N]`: one greedy llama-completion run; prints the output md5 and the speeds.
- `slot_restore_9075.sh PARTS MODEL PROMPT` (+ `slot_restore.py`): llama-server slot saved, restored into a fresh
  server; the restored turn 2 must equal the same-process turn 2.
- `fm_abi.py`, `fm_relocmap.py`: inspect a FlagMega artifact's launch ABI / rdata relocations (debugging).

Export (on the board, FlagMega's Python and llama.cpp's gguf-py on `PYTHONPATH`; writes `decode-s<part>/assets/ggml/`,
each file replaced by rename, so a hard-linked copy of a build (cp -al) can be re-exported without touching the original):

    PYTHONPATH=FLAGMEGA_SRC:LLAMA_CPP/gguf-py python -m flagmega.export.ggml_hexagon --gguf MODEL.gguf --build BUILD \
        [--libs LIBDIR] [--kv-layout llama]

`--kv-layout llama` is needed for a part compiled with paged KV blocks whose sources were rewritten for llama.cpp's KV
layout (the 9075 prefix builds' parts 1 and 2); a part with one KV block of the whole context is llama's by default.

Other SoCs: the scripts take the cDSP library directory from `DSP_DIR` (default QCS9075's SA8775P path); the provider
reports `FLAGOS_HEXAGON_SESSION_MB` (default 3500, the v73 32-bit session space) as each device's memory, and its
device identity carries the kernel's SoC id (`/sys/devices/soc0/soc_id`).

Reference outputs (Qwen3.5-4B, 64 greedy tokens, poc prompts): 4K 75539b03 (Q4_K_M and Q8_0), 16K 287538e1 (Q4_K_M),
1c2cecf3 (Q8_0); slot turn 2 5314d390.

`legacy/`: scripts of earlier PoC stages (hidden-input part 0 with the provider's host embedding, state views,
`--tensor-split`, v81 builds). They document how those results were produced and do not run on the current provider.
