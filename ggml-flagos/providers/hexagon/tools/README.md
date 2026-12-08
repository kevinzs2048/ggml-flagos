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

Weights: a build packed from FlagMega's GGUFCheckpoint (rdata index v5) declares, per weight, the GGUF tensor whose
bytes it is; the export takes the names from there (and checks the GGUF's SHA-256 against the one FlagMega recorded).
Older builds (index v3) are named by matching bytes. Constants the compiler computed (also norm weights it folds) are
`derived`: written from derived.bin, never read from llama.cpp's tensors.

Chunks: the rdata chunk list is compiled into the library by chunkgen, together with a table of it
(`flagmega_rdata_chunk_table`). The export takes the chunks from that table, and FlagMega's runtime library check
(the provider calls it when it loads a part) refuses a manifest whose chunks differ from the library's. For a library
built before the table: put chunkgen's `chunks-s<i>.txt` beside it as `chunks.txt` (`LIBDIR/prefill320-s<i>/`), or
add the table to its chunked sources (`chunkgen.py table CHUNKS SRC...`) and rebuild; without either the export
recomputes the list from the weights' names, which only matches if they are named as chunkgen named them.

Other SoCs: the scripts take the cDSP library directory from `DSP_DIR` (default QCS9075's SA8775P path); the provider
reports `FLAGOS_HEXAGON_SESSION_MB` (default 3500, the v73 32-bit session space) as each device's memory, and its
device identity carries the kernel's SoC id (`/sys/devices/soc0/soc_id`).

Reference outputs (Qwen3.5-4B, 64 greedy tokens, poc prompts): 4K 75539b03 (Q4_K_M and Q8_0), 16K 287538e1 (Q4_K_M),
1c2cecf3 (Q8_0); slot turn 2 5314d390.

`legacy/`: scripts of earlier PoC stages (hidden-input part 0 with the provider's host embedding, state views,
`--tensor-split`, v81 builds). They document how those results were produced and do not run on the current provider.

## Accuracy (llama-perplexity, Qwen3.5-4B Q4_K_M)

Reference: the same Q4_K_M weights dequantized to F32 (`llama-quantize --allow-requantize MODEL.gguf F32.gguf F32`)
on llama.cpp's CPU backend. llama.cpp's CPU backend on the Q4_K_M GGUF itself is no accuracy reference: it quantizes
the activations to Q8_K, which costs more than the Hexagon programs' numerics.

Provider runs need a FlagMega build with `--all-logits` (every prefill row's logits) and small prefill sizes, e.g.
`build_ggml.py --all-logits --prefill-sizes 64,32,8,2 --context 4096`; flash attention on (`-fa on` or the default
`auto`; `-fa off` is refused at bind). Command (base file from the F32 run, then each candidate against it):

    llama-perplexity -m MODEL -f TEXT -c 4096 -b 1024 -ub 512 -ngl 99 -fa on -ot token_embd=FlagOS:Hexagon:0 \
        --chunks 2 --kl-divergence-base F32.kld --kl-divergence

QCS9075, 2 chunks of 4096 tokens of the poc 16K prompt (KLD against the F32 base, per chunk's scored half):

| run | PPL | mean KLD chunk 1 / 2 |
|---|---|---|
| F32 (dequantized Q4_K_M, CPU) | 13.9947 | reference |
| FlagOS Hexagon provider (prefill programs) | 14.0005 | 0.0087 / 0.0005 |
| FlagOS Hexagon, decode programs only (one row per call) | - | 0.0032 / 0.0000 |
| llama.cpp CPU, Q4_K_M GGUF | 13.9018 | 0.2268 / 0.0066 |

The CPU backend's lower PPL is not higher accuracy: its KLD to the F32 reference is about 26x the provider's (the
first chunk, repetitive README text, carries its tail). An FP32-softmax prefill build gave PPL 13.9860 and no lower KLD.
`--no-warmup` runs give logits byte-identical to warmed runs.
