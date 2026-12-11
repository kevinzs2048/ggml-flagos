// FlagOS Hexagon provider, the core's side.
//
// One ggml device per cDSP session, each running one FlagMega part. Buffers the DSP reads are dmabufs from
// FlagMega's host library (libflagmega_hexagon_host.so, dlopen'd: the only piece that talks FastRPC), CPU-mapped and
// mapped into the device's session, so the model's weights exist once and are already where a FlagMega program reads
// them. Each planned graph runs as the part's FlagMega programs; a graph they do not cover is refused at plan time.
//
// Environment:
//   FLAGOS_HEXAGON_DISABLE=1        do not register the provider
//   FLAGOS_HEXAGON_DEVICES=N        number of devices (default 3, the 4B pipeline's sessions)
//   FLAGOS_HEXAGON_LIBS=a,b,c       one FlagMega program library per device (required with PARTS)
//   FLAGMEGA_HEXAGON_HOST_LIBRARY   path of libflagmega_hexagon_host.so (default: the loader's search path)
//   FLAGOS_HEXAGON_TRACE=1          print each plan (node count, ops, n_tokens)
//   FLAGOS_HEXAGON_PARTS=a,b,c      one FlagMega part directory per device (decode-sN; needs LIBS): each part's graph
//                                   runs as its FlagMega programs. The provider reads only the part's export for ggml,
//                                   assets/ggml/{manifest.txt, init.bin, derived.bin} (python -m
//                                   flagmega.export.ggml_hexagon): the library's programs and launch arguments, the
//                                   rdata chunks, every weight's offset and sampled CRC, the KV layout, block_count.
//                                   ggml allocates and owns everything, FlagMega lays it out: every weight at its rdata
//                                   offset in its chunk (one dmabuf per chunk, passed to the programs as launch
//                                   arguments), llama.cpp's cache_k/v as the KV in llama.cpp's layout (programs built
//                                   with FTT_KV_LLAMA_LAYOUT), cache_r/s as the GDN states. Only the derived-constant
//                                   chunks are the provider's. Checked: the library at probe, the weights llama.cpp
//                                   loaded at the first plan, each graph's weights, each call's positions and KV
//                                   cells. Without --tensor-split the reported device memory gives llama.cpp the
//                                   parts' layer split.
//   FLAGOS_HEXAGON_VERIFY_RDATA=1   debug: compare the placed rdata with the artifact's rdata.bin at the first plan

#include "flagos-hexagon.h"

#include "../../../core/flagos-core-backend.h"
#include "../../../flagos-provider.h"

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#if defined(__has_include)
#    if __has_include(<flagmega_rt.h>)
#        include <flagmega_rt.h>  // FlagMega's runtime C API: its types, and the entry points' signatures checked below
#        define FLAGOS_HEXAGON_HAVE_FMR_H 1
#    endif
#endif

#include <dlfcn.h>
#include <strings.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr uint64_t HEXAGON_PROVIDER_ID      = 0x48455841474f4e31ull;  // "HEXAGON1"
constexpr uint64_t HEXAGON_UUID_TAG         = 0x4851ull << 48;        // "HQ"; the SoC id goes in the low bits
constexpr uint64_t HEXAGON_MEMORY_DOMAIN_ID = 0x4c50444452ull;        // one LPDDR pool
constexpr size_t   HEXAGON_ALIGNMENT        = 128;                    // HVX vector
constexpr int      HEXAGON_MAX_DEVICES      = 4;
constexpr unsigned HEXAGON_STACK_BYTES      = 0x4000000;  // FlagMega DEFAULT_STACK_BYTES (64 MiB DSP stack)
constexpr ggml_guid k_backend_guid = { 0x9a, 0x51, 0x3c, 0x07, 0x6e, 0x41, 0x4b, 0x0f,
                                       0x83, 0x2d, 0x5e, 0x61, 0x9b, 0x70, 0x75, 0x01 };

// libflagmega_hexagon_host.so
struct fmh_api {
    void * handle = nullptr;
    int (*open)(int, const char *, unsigned, int *)        = nullptr;
    int (*loader_error)(int, char *, int)                   = nullptr;
    int (*alloc)(int, size_t, int *, void **)               = nullptr;
    int (*free)(int, void *)                                = nullptr;
    int (*close)(int)                                       = nullptr;
    int (*set_host_access)(int, void *, int)                = nullptr;
    int (*import)(int, int, void *, size_t)                 = nullptr;  // map another session's buffer into a session
    int (*launch_program)(int, unsigned, int, const int *, const unsigned long long *, int *, unsigned long long *,
                          double *)                         = nullptr;
    // Optional (FLAGOS_HEXAGON_KERNEL_PROFILE): a one-segment chained launch whose reply carries the library's
    // kernel profile table (FTT_KERNEL_PROFILE builds).
    int (*launch_chain_reply)(int, int, const unsigned *, const int *, const int *, const unsigned long long *, int *,
                              unsigned long long *, double *, unsigned char *, int) = nullptr;
};

// libflagmega_rt.so (FlagMega's runtime C API, flagmega_rt.h): FlagMega's runtime policies and the reader of its
// ggml export, one implementation that FlagMega's own backend uses too. Version 1: the prefill chunk planner; 2: the
// KV position fields; 3: the export (manifest) reader, the weight CRC, the library check. Types from the header when
// it is on the include path (FLAGMEGA_RT_INCLUDE_DIR), the entry points checked against it at compile time.
#ifdef FLAGOS_HEXAGON_HAVE_FMR_H
using ::fmr_arg;
using ::fmr_chunk;
using ::fmr_derived;
using ::fmr_manifest;
using ::fmr_manifest_info;
using ::fmr_prefill_program;
using ::fmr_program;
using ::fmr_weight;
constexpr int FMR_API = FMR_API_VERSION;
#else
// Without the header (FLAGMEGA_RT_INCLUDE_DIR unset): a copy of its version 3 types. Build with the header to have
// the compiler check them.
struct fmr_prefill_program {
    int    rows;
    double cost;
};
struct fmr_chunk {
    int     program;  // index into the programs given, -1: a decode step
    int64_t valid;
};
constexpr unsigned FMR_PLAN_MEASURED = 1u, FMR_PLAN_PADDING = 2u, FMR_PLAN_LOGITS = 4u;
struct fmr_manifest;
struct fmr_manifest_info {
    const char * target, * kv_layout, * artifact_version, * semantic_hash, * library_name;
    uint32_t     library_crc;
    uint64_t     library_bytes, rdata_bytes;
    int64_t      capacity;
    int          block_count, n_chunks, n_weights, n_derived, n_programs;
    const void * init_bin;
    uint64_t     init_bytes;
    const void * derived_bin;
    uint64_t     derived_bytes;
};
struct fmr_weight {
    const char * name;
    uint64_t     offset, nbytes;
    uint32_t     crc;
};
struct fmr_derived {
    uint64_t offset, nbytes, blob_offset;
};
struct fmr_program {
    int          id, rows;
    const char * artifact, * flags;
    int          n_args;
};
struct fmr_arg {
    const char * name, * kind, * role;
    uint64_t     nbytes;
    int64_t      init_offset;
};
constexpr int FMR_API = 3;
#endif
struct fmr_api {
    void * handle = nullptr;
    int (*api_version)(void) = nullptr;
    int (*plan_prefill)(int64_t, int64_t, const fmr_prefill_program *, int, double, unsigned, fmr_chunk *, int) = nullptr;
    int (*kv_set_length)(int64_t, int64_t, const int32_t *, int, int32_t *, int64_t *) = nullptr;  // version 2
    fmr_manifest * (*manifest_open)(const char *, char *, size_t) = nullptr;                           // version 3
    void (*manifest_close)(fmr_manifest *)                                       = nullptr;
    void (*manifest_get_info)(const fmr_manifest *, fmr_manifest_info *)         = nullptr;
    int (*manifest_chunk)(const fmr_manifest *, int, uint64_t *, uint64_t *)     = nullptr;
    int (*manifest_weight)(const fmr_manifest *, int, fmr_weight *)              = nullptr;
    int (*manifest_derived)(const fmr_manifest *, int, fmr_derived *)            = nullptr;
    int (*manifest_program)(const fmr_manifest *, int, fmr_program *)            = nullptr;
    int (*manifest_arg)(const fmr_manifest *, int, int, fmr_arg *)               = nullptr;
    uint32_t (*weight_crc)(const void *, uint64_t)                               = nullptr;
    int (*manifest_check_library)(const fmr_manifest *, const char *, char *, size_t) = nullptr;
};
#ifdef FLAGOS_HEXAGON_HAVE_FMR_H
#    define FMR_SAME(field, fn)                                                                    \
        static_assert(std::is_same<decltype(fmr_api::field), decltype(&::fn)>::value,             \
                      "flagmega_rt.h: " #fn " has another signature than the provider's fmr_api::" #field)
FMR_SAME(api_version, fmr_api_version);
FMR_SAME(plan_prefill, fmr_plan_prefill);
FMR_SAME(kv_set_length, fmr_kv_set_length);
FMR_SAME(manifest_open, fmr_manifest_open);
FMR_SAME(manifest_close, fmr_manifest_close);
FMR_SAME(manifest_get_info, fmr_manifest_get_info);
FMR_SAME(manifest_chunk, fmr_manifest_chunk);
FMR_SAME(manifest_weight, fmr_manifest_weight);
FMR_SAME(manifest_derived, fmr_manifest_derived);
FMR_SAME(manifest_program, fmr_manifest_program);
FMR_SAME(manifest_arg, fmr_manifest_arg);
FMR_SAME(weight_crc, fmr_weight_crc);
FMR_SAME(manifest_check_library, fmr_manifest_check_library);
#    undef FMR_SAME
static_assert(FMR_PLAN_MEASURED == 1u && FMR_PLAN_PADDING == 2u && FMR_PLAN_LOGITS == 4u, "flagmega_rt.h plan flags");
#endif

struct hexagon_buffer {
    void * base    = nullptr;
    size_t size    = 0;
    int    fd      = -1;  // -1: host memory
    int    session = -1;  // the session it is allocated in when not the allocating device's (a placed chunk)
    int    owner   = -1;  // the session that allocated a dmabuf (rt_buffer_alloc)
    bool   shared  = false;  // FLAGOS_HEXAGON_PLACE_KV: ggml's KV buffer, a FlagMega state too (device-only between CPU accesses)
};

struct hexagon_device;

// llama.cpp's tensor names the provider binds by (TODO A9). They appear only here: a llama.cpp rename shows up as a
// refused bind or placement (logged with the name), never as a wrong result, and load_part checks every name a part
// declares against this table. Where llama.cpp makes them:
//   weights           GGUF names (llama-arch.cpp LLM_TENSOR_NAMES)
//   cache_k/v_l<il>   llama-kv-cache.cpp; cache_r/s_l<il> llama-memory-recurrent.cpp
//   result_output, inp_pos, out_ids   llama-graph.cpp
namespace llama_name {
constexpr const char * TOKEN_EMBD    = "token_embd.weight";  // also the tied LM head (Qwen3.5)
constexpr const char * OUTPUT        = "output";             // prefix of the LM head's weights
constexpr const char * OUTPUT_NORM   = "output_norm.weight";
constexpr const char * LAYER_PREFIX  = "blk.";               // blk.<il>.<kind>
constexpr const char * ATTN_Q        = "attn_q.weight";      // marks a full-attention layer
constexpr const char * SSM_CONV1D    = "ssm_conv1d.weight";  // marks a Gated DeltaNet layer
constexpr const char * CACHE_K       = "cache_k_l";          // cache_<k|v|r|s>_l<il>
constexpr const char * CACHE_V       = "cache_v_l";
constexpr const char * RESULT_OUTPUT = "result_output";
constexpr const char * INP_POS       = "inp_pos";
constexpr const char * OUT_IDS       = "out_ids";
}  // namespace llama_name

// blk.<il>.*: il, else -1 (kind: the rest of the name)
int layer_of(const char * name, std::string * kind = nullptr) {
    int il = -1, n = 0;
    if (std::sscanf(name, "blk.%d.%n", &il, &n) != 1 || n == 0) {
        return -1;
    }
    if (kind != nullptr) {
        *kind = name + n;
    }
    return il;
}

int layer_of(const std::string & name, std::string * kind = nullptr) {
    return layer_of(name.c_str(), kind);
}

// cache_<c>_l<il>: c ('k', 'v', 'r', 's') and il, else 0
char cache_of(const char * name, int * il) {
    char c = 0;
    return std::sscanf(name, "cache_%c_l%d", &c, il) == 2 ? c : 0;
}

// output*.weight: a weight of the LM head
bool is_output_weight(const char * name) {
    const size_t n = std::strlen(name);
    return std::strncmp(name, llama_name::OUTPUT, 6) == 0 && n > 7 && std::strcmp(name + n - 7, ".weight") == 0;
}

// FLAGOS_HEXAGON_OPLIB: a FlagMega op library (FlagMega's scripts/hexagon_provider/build_oplib.py): single-op programs
// compiled ahead of time, each for one ggml op at one shape (FlagMega bakes shapes into its kernels). oplib.txt, one
// record per program: "program <id> <ggml op> <types> <ne...> <eps|-> <dir>", then its launch arguments in order,
// "arg <name> <kind> <bytes|-> [<initial bytes file>]": kinds x/z/t/ids/w/y are the op's tensors, g an all-ones RMS
// weight (ggml's RMS_NORM has none), rdata/scratch the program's own pools. The device claims exactly these ops.
struct oplib_arg {
    std::string    name, kind, file;
    size_t         bytes = 0;
    hexagon_buffer buf;  // g, rdata, scratch
};
struct oplib_prog {
    unsigned               id = 0;
    std::string            op;
    std::vector<std::string> types;
    std::vector<int64_t>   ne;
    bool                   has_eps = false;
    float                  eps     = 0.0f;
    std::vector<oplib_arg> args;
};

struct hexagon_plan {
    ggml_cgraph *    graph   = nullptr;
    int              n_nodes = 0;
    hexagon_device * device  = nullptr;
    // stage B: the llama.cpp tensors a FlagMega launch reads and writes
    bool          fm     = false;
    bool          lm_tail = false;  // the tied LM head's graph (result_output on token_embd's device): cached logits
    ggml_tensor * input  = nullptr;  // token ids (I32 [n]) of the first part, else the hidden rows (F32 [hidden, n])
    ggml_tensor * output = nullptr;  // the part's last node: hidden rows, or the logits of the output rows
    ggml_tensor * pos    = nullptr;  // inp_pos (I32 [n])
    ggml_tensor * out_ids = nullptr;  // out_ids (I32 [n_outputs]): the call's rows whose logits llama.cpp wants
    ggml_tensor * embd   = nullptr;  // token_embd when the graph starts at the token ids (GET_ROWS)
    int64_t       n_tokens = 0;
    std::vector<const ggml_tensor *> kv_idx;  // the KV write indices (SET_ROWS into cache_k/v): checked per call
    std::vector<std::pair<const oplib_prog *, ggml_tensor *>> oplib_steps;  // op library: one launch per node
};

// One launch argument of a FlagMega program (the manifest's arg records).
struct fm_arg {
    std::string    name, kind;
    size_t         nbytes   = 0;
    long           init_off = -1;
    hexagon_buffer buf;  // own buffer (input, result, param, pools); states and rdata point at shared ones
};

struct fm_program {
    unsigned            id   = 0;  // program index in the part's multi-program library
    int                 rows = 1;  // tokens per call
    std::vector<fm_arg> args;
    int                 input = -1, result = -1;  // argument indices
    double              cost_ms = 0;  // a warm launch (measured at the warmup), for planning a ubatch's chunks
    bool                embedding_panels = false;  // honors embedding-panels/v1 (launch flag bit 2)
};

// A weight of the device's FlagMega part: where its GGUF bytes sit in the part's rdata image.
struct rdata_slot {
    size_t offset = 0;
    size_t nbytes = 0;
    size_t filled = 0;  // bytes written by llama.cpp's loader
};

struct hexagon_device {
    int                        index   = 0;
    bool                       dsp     = false;  // buffers are dmabufs of a cDSP session
    std::string                library;
    size_t                     allocated = 0;
    // P2a: the FlagMega part this device runs (FLAGOS_HEXAGON_PARTS). Its weights live once, in FlagMega's rdata
    // layout, in rdata (a dmabuf of the session); llama.cpp's weight tensors get only a placeholder address.
    std::string                part;
    std::map<std::string, rdata_slot> slots;  // GGUF tensor name -> rdata slot
    hexagon_buffer             rdata;   // the whole image, or with FLAGOS_HEXAGON_CHUNKS the head chunk only
    // FLAGOS_HEXAGON_CHUNKS: rdata in pieces cut at layer starts ([0, first layer), one per layer, the tail); a
    // weight never straddles two. The programs get chunks[1..] as launch arguments after their own.
    struct rdata_chunk {
        size_t         lo = 0, hi = 0;
        hexagon_buffer buf;
        bool           weights = false;  // holds GGUF weights: with FLAGOS_HEXAGON_PLACE allocated by ggml
    };
    std::vector<rdata_chunk>   chunks;
    size_t                     rdata_total = 0;  // bytes of the whole rdata image
    struct derived_const {
        size_t offset = 0, nbytes = 0, blob = 0;  // rdata offset, bytes, offset in derived.bin
    };
    std::vector<derived_const> derived;       // the compiler's derived constants (written once their chunk exists)
    std::vector<char>          derived_blob;  // assets/ggml/derived.bin
    // stage B: the part's FlagMega programs (decode = program 0, then the prefill chunk programs) and its states,
    // shared by all of them (one sequence)
    std::vector<fm_program>    programs;
    std::map<std::string, hexagon_buffer> states;
    std::vector<char>          state_init;  // init.bin: the decode program's states' initial bytes
    int64_t                    length = 0;  // tokens the part's state holds
    std::vector<int>           gdn_layers, attn_layers;  // the part's model layers of each kind, in FlagMega order
    bool                       warmed = false;
    // A weight this part shares with another part (the tied token_embd: this part's embedding, the other's LM head):
    // one ggml buffer mapped into both sessions; the LM head keeps it in FlagMega's panel layout, so this part's
    // programs read the panels (launch flag bit 2, embedding-panels/v1) and the other part warms first.
    bool                       embedding_reader = false;
    // From the manifest: the GGUF weights the part was built from (name -> bytes, sampled CRC-32, checked against the
    // bytes llama.cpp wrote at the first plan), the GGUF's block_count (the default layer split).
    std::map<std::string, std::pair<size_t, uint32_t>> wsig;
    int                        block_count     = 0;
    int64_t                    capacity        = 0;  // the programs' KV capacity: no (padded) chunk passes it
    int                        kv_blocks       = 0;  // block_table entries (its buffer may be page-rounded)
    bool                       weights_checked = false;
    // llama.cpp's weight buffer selection asked this device about one of its part's weights: the model is being
    // loaded onto it (a dry run without allocation too: common_fit's memory probe). Kept for the process.
    bool                       model_seen      = false;
    bool incomplete_logged = false;  // part_incomplete() reported
    bool                       oplib           = false;  // an op library device (FLAGOS_HEXAGON_OPLIB), no model
    std::vector<oplib_prog>    oplib_progs;
    struct manifest_arg {
        std::string name, kind, role;  // role: a state's <state type>.<field> (FlagMega's), else -
        size_t      nbytes   = 0;
        long        init_off = -1;  // in init.bin
    };
    struct manifest_program {
        unsigned                  id   = 0;
        int                       rows = 1;
        std::string               name;
        std::vector<manifest_arg> args;
        std::set<std::string>     flags;  // the launch-flag features it honors (skip-head/v1, valid-rows/v1, ...)
    };
    std::vector<manifest_program> mprograms;  // the library's programs (decode first) and their launch arguments
    std::vector<char>          init_blob;     // assets/ggml/init.bin: initial bytes of states and parameters
    flagos_core_device_context core_dev;
};

// The address of byte `off` of the device's rdata image (whole buffer or the chunk holding it).
char * rdata_at(const hexagon_device & d, size_t off) {
    if (d.chunks.empty()) {
        return static_cast<char *>(d.rdata.base) + off;
    }
    auto it = std::upper_bound(d.chunks.begin(), d.chunks.end(), off,
                               [](size_t o, const hexagon_device::rdata_chunk & c) { return o < c.lo; });
    --it;
    return it->buf.base != nullptr ? static_cast<char *>(it->buf.base) + (off - it->lo) : nullptr;
}

// The rdata buffer holding byte `off` (for host-access changes).
const hexagon_buffer & rdata_buffer_at(const hexagon_device & d, size_t off) {
    if (d.chunks.empty()) {
        return d.rdata;
    }
    auto it = std::upper_bound(d.chunks.begin(), d.chunks.end(), off,
                               [](size_t o, const hexagon_device::rdata_chunk & c) { return o < c.lo; });
    return (--it)->buf;
}

std::mutex     g_mutex;
bool           g_probed  = false;
int            g_count   = 0;
fmh_api        g_fmh;
fmr_api        g_fmr;
hexagon_device g_devices[HEXAGON_MAX_DEVICES];
// FLAGOS_HEXAGON_OPLIB together with FLAGOS_HEXAGON_PARTS: the op library in a session of its own (index = the number
// of model devices; not a ggml device). A model device no model uses yet runs its single ops there
// (test-backend-ops), its tensors' dmabufs mapped into that session on first use (g_oplib_imported).
hexagon_device *       g_oplib_dev = nullptr;
std::set<const char *> g_oplib_imported;
bool           g_trace   = false;
bool           g_verify  = false;
// FlagMega parts are loaded (FLAGOS_HEXAGON_PARTS): ggml allocates the weights and the sequence state.
// llama.cpp's cache_k/v tensors are FlagMega's KV: one buffer per device holding the part's attention layers' K and V
// in llama.cpp's layout ([layer][K/V][cell][kv][d]), the KV state's kv_caches argument. cache_r/s are the GDN states
// (convolution / recurrent): cache_s has FlagMega's layout already (plain bytes); cache_r keeps FlagMega's conv layout
// ([c/8][h][c%8]) and is a custom-layout tensor whose reads and writes the provider converts (state_xfer). Whatever
// llama.cpp restores is the state, at any position (a session loaded into a fresh process, a checkpoint).
bool           g_place   = false;
// The FlagMega states ggml allocates: index k of a placed state (pending entries are SIZE_MAX - k).
// Their launch-argument names come from the manifest's roles (FlagMega's state type and field), the same on every part.
const char * const PLACED_ROLES[3] = { "paged_attention_kv_cache.kv_caches", "qwen3_5_gated_delta_net_state.convolution",
                                       "qwen3_5_gated_delta_net_state.recurrent" };
std::string        g_placed[3];               // the arguments holding them
std::string        g_seq_lens, g_slot_mapping, g_block_table;  // the KV state's position fields (fmr_kv_set_length)
#define PLACED_STATES_NAME(k) g_placed[k].c_str()
// The last part's logits (its FlagMega program computes the LM head) for the tied LM head's separate graph: the
// logits of llama.cpp's output rows of the last call, in output order (g_logits_rows rows of g_logits_row_bytes).
std::vector<char> g_logits;
int64_t           g_logits_rows = 0;
// The provider's own ggml buffers by base address: an op library launch passes a tensor as (its buffer's dmabuf fd,
// the tensor's offset in it).
std::map<const char *, hexagon_buffer *> g_live;
size_t            g_logits_row_bytes = 0;

// A program's logits rows: 1 (the head reads the chunk's last valid row: a decode program or a last_logits prefill
// chunk) or all its rows (a prefill chunk built with --all-logits, for llama-perplexity); 0 when it returns no logits.
// One row's size is the logits result of the part's one-row (decode) program; -1 when the part has none (fm_bind
// refuses such a part: its prefill results could not be told apart).
int64_t logits_rows(const std::vector<fm_program> & programs, const fm_program & prog) {
    const fm_arg & res = prog.args[prog.result];
    if (res.name != "logits") {
        return 0;
    }
    size_t row = 0;
    for (const fm_program & q : programs) {
        if (q.rows == 1 && q.args[q.result].name == "logits") {
            row = q.args[q.result].nbytes;
        }
    }
    if (row == 0) {
        return -1;
    }
    return prog.rows > 1 && res.nbytes == size_t(prog.rows) * row ? prog.rows : 1;
}

bool env_on(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

// The device identity's high word: a tag plus the SoC id the kernel reports (/sys/devices/soc0/soc_id, e.g. 676 on
// QCS9075), 0 if it cannot be read.
uint64_t uuid_hi() {
    static const uint64_t value = [] {
        unsigned long id = 0;
        if (FILE * f = std::fopen("/sys/devices/soc0/soc_id", "r")) {
            if (std::fscanf(f, "%lu", &id) != 1) {
                id = 0;
            }
            std::fclose(f);
        }
        return HEXAGON_UUID_TAG | (uint64_t(id) & 0xffffffffull);
    }();
    return value;
}

// What one DSP session can map: its addresses are 32-bit (v73), and what is left after the DSP's own image is ~3.5 GB.
// FLAGOS_HEXAGON_SESSION_MB overrides it for a target with another limit.
size_t session_limit() {
    static const size_t value = [] {
        const char * e = std::getenv("FLAGOS_HEXAGON_SESSION_MB");
        const long   mb = e != nullptr ? std::atol(e) : 0;
        return size_t(mb > 0 ? mb : 3500) << 20;
    }();
    return value;
}

std::vector<std::string> split_list(const char * text) {
    std::vector<std::string> out;
    if (text == nullptr) {
        return out;
    }
    std::string s(text), cur;
    for (char c : s) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

template <class F> bool bind_sym(void * h, const char * name, F & fn) {
    void * p = dlsym(h, name);
    if (p == nullptr) {
        return false;
    }
    static_assert(sizeof(fn) == sizeof(p), "function pointer size");
    std::memcpy(&fn, &p, sizeof(p));
    return true;
}

bool fmh_load() {
    const char * path = std::getenv("FLAGMEGA_HEXAGON_HOST_LIBRARY");
    g_fmh.handle      = dlopen(path != nullptr ? path : "libflagmega_hexagon_host.so", RTLD_NOW | RTLD_LOCAL);
    if (g_fmh.handle == nullptr) {
        GGML_LOG_WARN("FlagOS Hexagon: cannot load the FlagMega host library: %s\n", dlerror());
        return false;
    }
    return bind_sym(g_fmh.handle, "fmh_open", g_fmh.open) && bind_sym(g_fmh.handle, "fmh_loader_error", g_fmh.loader_error) &&
           bind_sym(g_fmh.handle, "fmh_alloc", g_fmh.alloc) && bind_sym(g_fmh.handle, "fmh_free", g_fmh.free) &&
           bind_sym(g_fmh.handle, "fmh_close", g_fmh.close) &&
           bind_sym(g_fmh.handle, "fmh_set_host_access", g_fmh.set_host_access) &&
           bind_sym(g_fmh.handle, "fmh_import", g_fmh.import) &&
           bind_sym(g_fmh.handle, "fmh_launch_program", g_fmh.launch_program) &&
           (g_fmh.launch_chain_reply = reinterpret_cast<decltype(g_fmh.launch_chain_reply)>(
                dlsym(g_fmh.handle, "fmh_launch_chain_reply")), true);
}

// FLAGMEGA_RT_LIBRARY, else libflagmega_rt.so beside the FlagMega host library, else the loader's search path.
bool fmr_load() {
    std::vector<std::string> paths;
    if (const char * e = std::getenv("FLAGMEGA_RT_LIBRARY")) {
        paths.push_back(e);
    } else {
        if (const char * h = std::getenv("FLAGMEGA_HEXAGON_HOST_LIBRARY")) {
            const std::string host = h;
            const size_t      cut  = host.rfind('/');
            if (cut != std::string::npos) {
                paths.push_back(host.substr(0, cut + 1) + "libflagmega_rt.so");
            }
        }
        paths.push_back("libflagmega_rt.so");
    }
    for (const std::string & path : paths) {
        g_fmr.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (g_fmr.handle != nullptr) {
            break;
        }
    }
    if (g_fmr.handle == nullptr || !bind_sym(g_fmr.handle, "fmr_api_version", g_fmr.api_version) ||
        !bind_sym(g_fmr.handle, "fmr_plan_prefill", g_fmr.plan_prefill) ||
        !bind_sym(g_fmr.handle, "fmr_kv_set_length", g_fmr.kv_set_length) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_open", g_fmr.manifest_open) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_close", g_fmr.manifest_close) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_get_info", g_fmr.manifest_get_info) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_chunk", g_fmr.manifest_chunk) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_weight", g_fmr.manifest_weight) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_derived", g_fmr.manifest_derived) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_program", g_fmr.manifest_program) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_arg", g_fmr.manifest_arg) ||
        !bind_sym(g_fmr.handle, "fmr_weight_crc", g_fmr.weight_crc) ||
        !bind_sym(g_fmr.handle, "fmr_manifest_check_library", g_fmr.manifest_check_library)) {
        GGML_LOG_ERROR("FlagOS Hexagon: FlagMega's runtime library (libflagmega_rt.so: FLAGMEGA_RT_LIBRARY, or beside "
                       "the host library) is missing or incomplete: %s\n", dlerror());
        return false;
    }
    if (g_fmr.api_version() != FMR_API) {
        GGML_LOG_ERROR("FlagOS Hexagon: libflagmega_rt.so implements runtime API %d, the provider needs %d\n",
                       g_fmr.api_version(), FMR_API);
        return false;
    }
    return true;
}

// One dmabuf of the session, no retries (159275d retried 7 times over 126 s and still failed: the failure is not
// transient). fastrpc maps a session's buffers into a 32-bit IOVA space and places each size-aligned (power of two),
// so a buffer over 1 GB has a single legal place; the chunked rdata (FLAGOS_HEXAGON_PLACE / _CHUNKS) avoids that.
int fmh_alloc_once(int index, size_t bytes, int * fd, void ** base) {
    const int rc = g_fmh.alloc(index, bytes, fd, base);
    if (rc != 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: dmabuf of %zu MiB failed (%d)%s\n", index, bytes >> 20, rc,
                       bytes > (size_t(512) << 20) ? ": a session places buffers size-aligned in a 32-bit address "
                       "space, one over 1 GB has a single possible place; use FLAGOS_HEXAGON_PLACE=1 (rdata in chunks)" : "");
    }
    return rc;
}

hexagon_device * dev_of(void * p) {
    return static_cast<hexagon_device *>(p);
}

//
// flagos_core_runtime_ops
//

enum flagos_core_status rt_device_memory(void * p, void *, size_t * free, size_t * total) {
    // Report the session limit (session_limit) so llama.cpp's fit logic sees it.
    const size_t limit = session_limit();
    hexagon_device * d = dev_of(p);
    *total             = limit;
    *free              = d->allocated < limit ? limit - d->allocated : 0;
    // With FlagMega parts, the free memory reported is the layer split instead: without --tensor-split llama.cpp
    // splits by free memory, layer il (of block_count + 1, the output counted) going to the first device whose
    // cumulative share exceeds il / (block_count + 1). Shares whose cumulative ends fall 3/4 into a part's last layer
    // put every part's layers on its own device (scaled to the session limit, the largest share = the limit).
    if (g_place && g_count > 0) {
        std::vector<double> cum;
        const double        a = double(g_devices[0].block_count + 1);
        for (int i = 0; i < g_count; ++i) {
            int hi = -1;
            for (const auto & kv : g_devices[i].slots) {
                hi = std::max(hi, layer_of(kv.first));
            }
            cum.push_back(i + 1 == g_count ? 1.0 : (hi + 0.75) / a);
            if (hi < 0 || g_devices[i].block_count != g_devices[0].block_count || (i > 0 && cum[i] <= cum[i - 1])) {
                return FLAGOS_CORE_STATUS_SUCCESS;  // not a layer pipeline: report memory
            }
        }
        double top = 0;
        for (int i = 0; i < g_count; ++i) {
            top = std::max(top, cum[i] - (i ? cum[i - 1] : 0.0));
        }
        const double share = cum[d->index] - (d->index ? cum[d->index - 1] : 0.0);
        *free              = size_t(double(limit) * share / top);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

int index_of(const std::vector<int> & v, int x) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] == x) {
            return int(i);
        }
    }
    return -1;
}

const hexagon_buffer * state_buffer(const hexagon_device & d, const char * name) {
    auto it = d.states.find(name);
    return it != d.states.end() ? &it->second : nullptr;
}

// A cache tensor of a placed state: the state's index k (PLACED_STATES), the tensor's offset in that state and the
// bytes it may take (a layer's slot: K or V of an attention layer, the conv or recurrent state of a GDN layer); -1:
// not a placed state.
int state_tensor(const hexagon_device * d, const ggml_tensor * t, size_t * offset = nullptr, size_t * slot = nullptr) {
    if (d->programs.empty() || t == nullptr) {
        return -1;
    }
    int        il   = -1;
    const char kind = cache_of(t->name, &il);
    if (kind == 0) {
        return -1;
    }
    const int k = kind == 'k' || kind == 'v' ? 0 : kind == 'r' ? 1 : kind == 's' ? 2 : -1;
    if (k < 0 || !g_place) {
        return -1;
    }
    const auto & layers = k == 0 ? d->attn_layers : d->gdn_layers;
    const int    idx    = index_of(layers, il);
    const hexagon_buffer * b = state_buffer(*d, PLACED_STATES_NAME(k));
    if (idx < 0 || b == nullptr) {
        return -1;
    }
    const size_t per = b->size / (layers.size() * (k == 0 ? 2 : 1));
    const size_t pos = k == 0 ? size_t(idx) * 2 + (kind == 'v' ? 1 : 0) : size_t(idx);
    if (offset != nullptr) {
        *offset = pos * per;
    }
    if (slot != nullptr) {
        *slot = per;
    }
    return k;
}

// The programs' state argument `name` (and the state map) now is `b` (or the unplaced placeholder).
void state_bind(hexagon_device & d, const char * name, const hexagon_buffer & b) {
    d.states[name] = b;
    for (fm_program & prog : d.programs) {
        for (fm_arg & a : prog.args) {
            if (a.kind == "state" && a.name == name) {
                a.buf = b;
            }
        }
    }
}

// CPU access to a shared (KV) buffer: open it for the CPU around the access, device-only otherwise.
struct host_window {
    int    dev  = -1;
    void * base = nullptr;
    host_window(const hexagon_buffer * b, int owner) {
        if (b != nullptr && b->shared && b->fd >= 0) {
            dev  = b->session >= 0 ? b->session : owner;
            base = b->base;
            g_fmh.set_host_access(dev, base, 1);
        }
    }
    ~host_window() {
        if (base != nullptr) {
            g_fmh.set_host_access(dev, base, 0);
        }
    }
};

// The layer ranges the parts hold and the --tensor-split that gives llama.cpp the same ranges. llama.cpp puts layer
// il on the first device whose cumulative split share exceeds il / (n_layer_all + 1), n_layer_all counting layers
// FlagMega does not run (Qwen3.5's MTP layer, when the GGUF keeps it: Q8_0 33, Q4_K_M 32 here); with the shares in layer units summing to n_layer_all + 1, device k
// ends at its last layer + 0.5 and the last device takes the rest.
std::string tensor_split_hint() {
    std::string ranges, split;
    std::vector<std::pair<int, int>> r;
    for (int i = 0; i < g_count; ++i) {
        int lo = 1 << 30, hi = -1;
        for (const auto & kv : g_devices[i].slots) {
            const int il = layer_of(kv.first);
            if (il >= 0) {
                lo = std::min(lo, il);
                hi = std::max(hi, il);
            }
        }
        r.emplace_back(lo, hi);
    }
    double prev = 0;
    char   buf[192];  // the last piece is ~110 characters
    for (size_t k = 0; k < r.size(); ++k) {
        std::snprintf(buf, sizeof(buf), "%s[%d..%d]", k ? " " : "", r[k].first, r[k].second);
        ranges += buf;
        if (k + 1 < r.size()) {
            const double b = r[k].second + 0.5;
            std::snprintf(buf, sizeof(buf), "%s%g", k ? "," : "", b - prev);
            prev = b;
        } else {
            std::snprintf(buf, sizeof(buf), ",<n_layer_all - %g> (n_layer_all as the loader's print_info shows it: "
                          "a GGUF that keeps the MTP layer counts it)", prev - 1);
        }
        split += buf;
    }
    return "the FlagMega parts hold layers " + ranges + "; run without --tensor-split (the default split is the "
           "parts') or with --tensor-split " + split;
}

// FLAGOS_HEXAGON_PLACE: the chunks of the last rt_place_tensors, in placement order (device, chunk index). The core
// allocates them right after placing, in this order; each goes into the session of the part that reads it.
std::vector<std::pair<hexagon_device *, size_t>> g_pending;
size_t                                           g_pending_next = 0;
// For a pending chunk holding a weight several parts share: the same chunk of the other parts (mapped too).
std::map<size_t, std::vector<std::pair<hexagon_device *, size_t>>> g_pending_alias;

bool model_bound(const hexagon_device & d);

enum flagos_core_status rt_buffer_alloc(void * p, void *, size_t size, void ** out) {
    hexagon_device * d = dev_of(p);
    if (g_pending_next < g_pending.size() && g_pending[g_pending_next].second >= SIZE_MAX - 2 &&
        state_buffer(*g_pending[g_pending_next].first, PLACED_STATES_NAME(SIZE_MAX - g_pending[g_pending_next].second))->size ==
            size) {  // a state
        hexagon_device * o = g_pending[g_pending_next++].first;
        auto *           b = new hexagon_buffer();
        b->size            = size;
        b->session         = o->index;
        b->shared          = true;
        const int rc       = fmh_alloc_once(o->index, size, &b->fd, &b->base);
        if (rc != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: state buffer of %zu bytes failed (%d)\n", o->index, size, rc);
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        o->allocated += size;
        *out = b;
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (g_place && g_pending_next < g_pending.size() && g_pending[g_pending_next].second < SIZE_MAX - 2 &&
        g_pending[g_pending_next].first->chunks[g_pending[g_pending_next].second].buf.size == size) {
        hexagon_device * o = g_pending[g_pending_next++].first;
        auto *           b = new hexagon_buffer();
        b->size            = size;
        b->session         = o->index;
        const int rc       = fmh_alloc_once(o->index, size, &b->fd, &b->base);
        if (rc != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: weight chunk of %zu bytes failed (%d)\n", o->index, size, rc);
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        o->allocated += size;
        *out = b;
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    auto *           b = new hexagon_buffer();
    b->size            = size;
    // With FlagMega parts the DSP reads only the placed buffers above (weight chunks, states) and the programs' own
    // arguments: llama.cpp's other buffers (the graphs' compute buffers, among them the tied LM head's ~500 MB logits
    // graph on token_embd's device) are host-only, so they take no space in the session's 32-bit IOVA range, where
    // a large size-aligned mapping can fail. Zero-filled like a fresh dmabuf. FLAGOS_HEXAGON_DMABUF_COMPUTE=1: dmabuf.
    static const bool dmabuf_compute = env_on("FLAGOS_HEXAGON_DMABUF_COMPUTE");
    // A model device no model uses, with the op library in its own session: the buffer is a dmabuf of that session,
    // so the op library's programs read the tensors in it (test-backend-ops).
    const bool for_oplib = g_oplib_dev != nullptr && !d->oplib && !d->model_seen && !model_bound(*d);
    if (d->dsp && g_place && !dmabuf_compute && !for_oplib) {
        if (posix_memalign(&b->base, 4096, size) != 0) {
            b->base = nullptr;
        }
        if (b->base == nullptr) {
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        std::memset(b->base, 0, size);
    } else if (d->dsp) {
        int       fd   = -1;
        void *    addr = nullptr;
        const int sess = for_oplib ? g_oplib_dev->index : d->index;
        const int rc   = fmh_alloc_once(sess, size, &fd, &addr);
        if (rc != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: dmabuf allocation of %zu bytes failed (%d)\n", d->index, size, rc);
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        b->fd    = fd;
        b->base  = addr;
        b->owner = sess;
        if (sess != d->index) {
            b->session = sess;  // freed in that session (rt_buffer_free)
        }
    } else {
        // page-aligned like a dmabuf mapping (the buffer type promises HEXAGON_ALIGNMENT for every tensor)
        if (posix_memalign(&b->base, 4096, size) != 0) {
            b->base = nullptr;
        }
        if (b->base == nullptr) {
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
    }
    (b->session >= 0 ? g_devices[b->session] : *d).allocated += size;  // the session it is in (rt_buffer_free)
    g_live[static_cast<const char *>(b->base)] = b;
    if (g_trace) {
        GGML_LOG_INFO("FlagOS Hexagon:%d: buffer %zu MiB (%s), device total %zu MiB\n", d->index, size >> 20,
                      b->fd >= 0 ? "dmabuf" : "host", d->allocated >> 20);
    }
    *out = b;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void rt_buffer_free(void * p, void * buf) {
    hexagon_device * d = dev_of(p);
    auto *           b = static_cast<hexagon_buffer *>(buf);
    if (b == nullptr) {
        return;
    }
    g_live.erase(static_cast<const char *>(b->base));
    if (g_oplib_dev != nullptr && g_oplib_imported.erase(static_cast<const char *>(b->base)) != 0) {
        g_fmh.free(g_oplib_dev->index, b->base);  // an import: unmaps it from the op library's session only
    }
    for (int i = 0; i < g_count; ++i) {  // a placed weight chunk: the part no longer has it
        for (auto & c : g_devices[i].chunks) {
            if (c.weights && c.buf.base == b->base) {
                c.buf = hexagon_buffer();
                c.buf.size = c.hi - c.lo;
            }
        }
    }
    if (b->shared) {
        for (int i = 0; i < g_count; ++i) {
            for (const std::string & placed : g_placed) {
                const char * name = placed.c_str();
                const hexagon_buffer * k = state_buffer(g_devices[i], name);
                if (k != nullptr && k->base == b->base) {
                    hexagon_buffer none;
                    none.size = k->size;
                    state_bind(g_devices[i], name, none);
                }
            }
        }
    }
    hexagon_device * owner = b->session >= 0 ? &g_devices[b->session] : d;
    if (b->fd >= 0) {
        g_fmh.free(owner->index, b->base);
    } else {
        std::free(b->base);
    }
    owner->allocated -= b->size;
    delete b;
}

void * rt_buffer_base(void *, void * buf) {
    return static_cast<hexagon_buffer *>(buf)->base;
}

enum flagos_core_status rt_buffer_clear(void * p, void * buf, uint8_t value, size_t size) {
    auto *      b = static_cast<hexagon_buffer *>(buf);
    host_window w(b, dev_of(p)->index);
    std::memset(b->base, value, size < b->size ? size : b->size);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// Plain layout: GGUF bytes stay as they are (FlagMega reads them unrepacked).
enum flagos_core_status rt_mem_write(void * p, void * buf, size_t off, const void * src, size_t sz) {
    host_window w(static_cast<hexagon_buffer *>(buf), dev_of(p)->index);
    std::memcpy(static_cast<char *>(static_cast<hexagon_buffer *>(buf)->base) + off, src, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_read(void * p, void * buf, size_t off, void * dst, size_t sz) {
    host_window w(static_cast<hexagon_buffer *>(buf), dev_of(p)->index);
    std::memcpy(dst, static_cast<const char *>(static_cast<hexagon_buffer *>(buf)->base) + off, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_fill(void * p, void * buf, size_t off, uint8_t val, size_t sz) {
    host_window w(static_cast<hexagon_buffer *>(buf), dev_of(p)->index);
    std::memset(static_cast<char *>(static_cast<hexagon_buffer *>(buf)->base) + off, val, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_copy_d2d(void * p, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    host_window wd(static_cast<hexagon_buffer *>(dst), dev_of(p)->index);
    host_window ws(static_cast<hexagon_buffer *>(src) != static_cast<hexagon_buffer *>(dst) ?
                       static_cast<hexagon_buffer *>(src) : nullptr, dev_of(p)->index);
    std::memmove(static_cast<char *>(static_cast<hexagon_buffer *>(dst)->base) + doff,
                 static_cast<const char *>(static_cast<hexagon_buffer *>(src)->base) + soff, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

//
// P2a: weights in the FlagMega part's rdata layout (ggml-flagos custom-layout path)
//

const rdata_slot * own_slot(const hexagon_device * d, const ggml_tensor * t) {
    if (d->slots.empty() || t == nullptr) {
        return nullptr;
    }
    auto it = d->slots.find(t->name);
    return it != d->slots.end() && it->second.nbytes == ggml_nbytes(t) ? &it->second : nullptr;
}

// The rdata slot holding a weight: the device's own part, else another part's (an alias: llama.cpp placed the
// weight on this device but only another part reads it). *owner: the device whose rdata holds the slot.
const rdata_slot * slot_of(const hexagon_device * d, const ggml_tensor * t, const hexagon_device ** owner = nullptr) {
    if (const rdata_slot * s = own_slot(d, t)) {
        if (owner != nullptr) {
            *owner = d;
        }
        return s;
    }
    if (d->slots.empty()) {  // not a FlagMega part device
        return nullptr;
    }
    for (int i = 0; i < g_count; ++i) {
        if (&g_devices[i] != d) {
            if (const rdata_slot * s = own_slot(&g_devices[i], t)) {
                if (owner != nullptr) {
                    *owner = &g_devices[i];
                }
                return s;
            }
        }
    }
    return nullptr;
}

// Layout 1: a weight of a FlagMega part (GGUF bytes at its rdata offset until the part's first launch lays it out for
// the programs in place: reads and writes go through the provider, which refuses them from then on). Layout 2: cache_r
// in FlagMega's conv layout (reads and writes converted, state_xfer). 0: plain bytes (cache_s/k/v have FlagMega's
// layout already). A view answers for its storage.
uint32_t rt_tensor_layout(void * p, const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    const hexagon_device * d = dev_of(p);
    if (state_tensor(d, t) == 1) {
        return 2u;
    }
    return slot_of(d, t) != nullptr ? 1u : 0u;
}

// A FlagMega state tensor takes the whole per-layer slot of FlagMega's state.
// Why llama.cpp's KV or GDN state tensor t (state kind k, FlagMega's bytes per layer `slot`) cannot be FlagMega's
// state; empty when it can.
std::string state_refusal(const hexagon_device * d, const ggml_tensor * t, int k, size_t slot) {
    char msg[512] = {};
    if ((k == 1 || k == 2) && ggml_nbytes(t) != slot) {
        std::snprintf(msg, sizeof(msg), "FlagOS Hexagon:%d: %s is %zu bytes but FlagMega holds %zu per layer: FlagMega "
                      "keeps one sequence; run with -np 1 (n_seq_max 1)", d->index, t->name, ggml_nbytes(t), slot);
    } else if (k == 0 && ggml_nbytes(t) > slot) {
        std::snprintf(msg, sizeof(msg), "FlagOS Hexagon:%d: %s is %zu bytes but FlagMega's KV holds %zu per layer: at "
                      "most %zu cells (the build's context); run with -c <= %zu", d->index, t->name, ggml_nbytes(t),
                      slot, slot / size_t(t->nb[1]), slot / size_t(t->nb[1]));
    } else if (k == 0 && (t->ne[2] != 1 || t->type != GGML_TYPE_F16)) {
        std::snprintf(msg, sizeof(msg), "FlagOS Hexagon:%d: %s is %s with %lld stream(s): FlagMega's KV is one F16 "
                      "stream (-ctk f16 -ctv f16, one sequence)", d->index, t->name, ggml_type_name(t->type),
                      (long long) t->ne[2]);
    }
    return msg;
}

// A state tensor FlagMega cannot hold (state_refusal) keeps its plain size here: this callback has no error path,
// and placement (rt_place_tensors) refuses it with the reason, which fails llama.cpp's allocation cleanly.
size_t rt_tensor_alloc_size(void * p, const ggml_tensor * t) {
    const hexagon_device * d = dev_of(p);
    size_t     slot = 0;
    const int  k    = state_tensor(d, t, nullptr, &slot);
    if (k >= 0 && k <= 2 && state_refusal(d, t, k, slot).empty()) {
        return slot;
    }
    return ggml_nbytes(t);
}

// Copy [soff, soff + sz) of llama.cpp's cache_r tensor to (to_state) or from FlagMega's conv state (gdn_state_0, layer
// slice idx at ((c >> 3) * 3 + h) * 8 + (c & 7) for llama.cpp's [c][h]). False: not a cache_r of this part.
bool state_xfer(hexagon_device & d, const ggml_tensor * t, size_t soff, size_t sz, char * host, bool to_state) {
    int il = -1;
    if (cache_of(t->name, &il) != 'r') {
        return false;
    }
    const int              idx = index_of(d.gdn_layers, il);
    const hexagon_buffer * b   = state_buffer(d, PLACED_STATES_NAME(1));
    if (idx < 0 || b == nullptr || b->base == nullptr) {
        return false;
    }
    host_window w(b, d.index);
    float * slice = static_cast<float *>(b->base) + size_t(idx) * size_t(ggml_nelements(t));
    auto *  h     = reinterpret_cast<float *>(host);
    for (size_t e = soff / 4; e < (soff + sz) / 4; ++e) {
        const size_t c = e / 3, k = e % 3, f = ((c >> 3) * 3 + k) * 8 + (c & 7);
        to_state ? (slice[f] = h[e - soff / 4]) : (h[e - soff / 4] = slice[f]);
    }
    return true;
}

// A weight's GGUF bytes exist only until its part's first launch: the programs then lay the weights out for
// themselves in place (and the rdata is device-only from then on). Reads or writes after that are refused rather than
// served from the program's layout.
bool weight_frozen(hexagon_device * d, const ggml_tensor * storage) {
    const hexagon_device * owner = nullptr;
    if (slot_of(d, storage, &owner) == nullptr || owner == nullptr || !owner->warmed) {
        return false;
    }
    GGML_LOG_ERROR("FlagOS Hexagon:%d: %s: FlagMega part %d has laid this weight out for its programs (first launch); "
                   "its GGUF bytes can no longer be read or written\n", d->index, storage->name, owner->index);
    return true;
}

char * tensor_bytes(hexagon_device * d, const ggml_tensor * storage, size_t soff, size_t sz, rdata_slot ** slot_out) {
    const hexagon_device * owner = d;
    rdata_slot * s = const_cast<rdata_slot *>(slot_of(d, storage, &owner));
    *slot_out      = s;
    if (s != nullptr) {
        if (soff + sz > s->nbytes) {
            return nullptr;
        }
        return rdata_at(*owner, s->offset) + soff;
    }
    return static_cast<char *>(storage->data) + soff;
}

enum flagos_core_status rt_tensor_set(void * p, ggml_tensor * storage, const void * data, size_t soff, size_t sz) {
    if (const int k = state_tensor(dev_of(p), storage); k >= 0) {
        if (k == 1) {  // FlagMega's conv layout
            return state_xfer(*dev_of(p), storage, soff, sz, const_cast<char *>(static_cast<const char *>(data)), true) ? FLAGOS_CORE_STATUS_SUCCESS : FLAGOS_CORE_STATUS_FAILED;
        }
        host_window w(state_buffer(*dev_of(p), PLACED_STATES_NAME(k)), dev_of(p)->index);
        std::memcpy(static_cast<char *>(storage->data) + soff, data, sz);
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (weight_frozen(dev_of(p), storage)) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    rdata_slot * s   = nullptr;
    char *       dst = tensor_bytes(dev_of(p), storage, soff, sz, &s);
    if (dst == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::memcpy(dst, data, sz);
    if (s != nullptr) {
        s->filled += sz;
    }
    // A weight two parts read (the tied token_embd: the embedding of part 0, the LM head of the last part) is one
    // ggml tensor on one device: fill the other parts' slots of the same name too (each session maps its own rdata).
    for (int i = 0; i < g_count; ++i) {
        hexagon_device & o = g_devices[i];
        if (&o == dev_of(p)) {
            continue;
        }
        auto it = o.slots.find(storage->name);
        if (it != o.slots.end() && &it->second != s && it->second.nbytes == ggml_nbytes(storage) &&
            soff + sz <= it->second.nbytes) {
            char * od = rdata_at(o, it->second.offset);
            if (od != nullptr && od + soff != dst) {  // one buffer for both: written once
                std::memcpy(od + soff, data, sz);
            }
            it->second.filled += sz;
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_tensor_get(void * p, const ggml_tensor * storage, void * data, size_t soff, size_t sz) {
    if (const int k = state_tensor(dev_of(p), storage); k >= 0) {
        if (k == 1) {  // FlagMega's conv layout
            return state_xfer(*dev_of(p), storage, soff, sz, static_cast<char *>(data), false) ? FLAGOS_CORE_STATUS_SUCCESS : FLAGOS_CORE_STATUS_FAILED;
        }
        host_window w(state_buffer(*dev_of(p), PLACED_STATES_NAME(k)), dev_of(p)->index);
        std::memcpy(data, static_cast<const char *>(storage->data) + soff, sz);
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (weight_frozen(dev_of(p), storage)) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    rdata_slot * s   = nullptr;
    char *       src = tensor_bytes(dev_of(p), storage, soff, sz, &s);
    if (src == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::memcpy(data, src, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_tensor_fill(void * p, ggml_tensor * storage, uint8_t val, size_t soff, size_t sz) {
    if (const int k = state_tensor(dev_of(p), storage); k >= 0) {
        host_window w(state_buffer(*dev_of(p), PLACED_STATES_NAME(k)), dev_of(p)->index);
        std::memset(static_cast<char *>(storage->data) + soff, val, sz);  // a uniform byte: the same in any layout
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (weight_frozen(dev_of(p), storage)) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    rdata_slot * s   = nullptr;
    char *       dst = tensor_bytes(dev_of(p), storage, soff, sz, &s);
    if (dst == nullptr) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    std::memset(dst, val, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// The part's rdata: one buffer of the session, its GGUF slots filled by llama.cpp's loader through rt_tensor_set,
// its derived constants (computed by the FlagMega compiler, a few KB) copied from the artifact's rdata.bin.
// FLAGOS_HEXAGON_PLACE (ggml allocates, FlagMega lays out): every weight of a FlagMega part goes to its rdata offset
// in its chunk; the chunk is sized as the manifest says and allocated in that part's session (a tensor this device
// holds may be read by another part: the tied token_embd). Other tensors are left to core.
enum flagos_core_status rt_place_tensors(void * p, ggml_tensor * const * tensors, int n, flagos_core_placement * out) {
    hexagon_device * d = dev_of(p);
    // A placement for an allocation replaces any earlier one; a sizing call (get_alloc_size_n) leaves no state: the
    // chunks to allocate are published only when core allocates them next (out->for_allocation), and only on success.
    if (out->for_allocation) {
        g_pending.clear();
        g_pending_next = 0;
        g_pending_alias.clear();
    }
    std::vector<std::pair<hexagon_device *, size_t>>                   pending;
    std::map<size_t, std::vector<std::pair<hexagon_device *, size_t>>> pending_alias;
    std::map<std::pair<hexagon_device *, size_t>, int> local;
    out->chunk_of.assign(size_t(n), -1);
    out->offset_of.assign(size_t(n), 0);
    int state_chunk[3] = { -1, -1, -1 };
    for (int i = 0; i < n; ++i) {
        size_t    off  = 0;
        size_t    slot = 0;
        const int sk   = state_tensor(d, tensors[i], &off, &slot);
        if (sk >= 0) {
            std::string why = state_refusal(d, tensors[i], sk, slot);
            if (why.empty() && out->for_allocation && g_place) {
                // the KV and states are allocated after the weights: a weight chunk ggml did not place means
                // llama.cpp keeps (part of) this part's layers on another backend (-ngl 0, a smaller -ngl)
                size_t missing = 0, total = 0;
                for (const auto & c : d->chunks) {
                    total += c.weights ? 1 : 0;
                    missing += (c.weights && c.buf.base == nullptr) ? 1 : 0;
                }
                if (missing > 0) {
                    why = "FlagOS Hexagon:" + std::to_string(d->index) + ": " + tensors[i]->name + ": " +
                          std::to_string(missing) + " of " + std::to_string(total) + " weight chunks of FlagMega part " +
                          d->part + " are not on this device (llama.cpp keeps their layers elsewhere: -ngl 0 or a "
                          "smaller -ngl); the part runs only with all its layers here: use -ngl 99";
                }
            }
            if (!why.empty()) {
                if (out->for_allocation) {
                    GGML_LOG_ERROR("%s\n", why.c_str());
                }
                return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
            }
            const hexagon_buffer * b = state_buffer(*d, PLACED_STATES_NAME(sk));
            if (b->base != nullptr) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: %s: %s placed already\n", d->index, tensors[i]->name, PLACED_STATES_NAME(sk));
                return FLAGOS_CORE_STATUS_FAILED;
            }
            if (state_chunk[sk] < 0) {
                state_chunk[sk] = int(pending.size());
                pending.emplace_back(d, SIZE_MAX - size_t(sk));
                out->chunk_sizes.push_back(b->size);
            }
            out->chunk_of[size_t(i)]  = state_chunk[sk];
            out->offset_of[size_t(i)] = off;
            continue;
        }
        for (int k = 0; k < g_count; ++k) {  // a weight of a part by name but not by size: another model
            auto it = g_devices[k].slots.find(tensors[i]->name);
            if (it != g_devices[k].slots.end() && it->second.nbytes != ggml_nbytes(tensors[i])) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: %s is %zu bytes, FlagMega part %d was built from a GGUF where it is %zu: "
                               "another model or quantization\n", d->index, tensors[i]->name, ggml_nbytes(tensors[i]), k,
                               it->second.nbytes);
                return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
            }
        }
        const hexagon_device * owner = nullptr;
        const rdata_slot *     s     = slot_of(d, tensors[i], &owner);
        const int              il    = layer_of(tensors[i]->name);
        if (s != nullptr && owner != d && il >= 0) {
            // a layer of another part: llama.cpp's layer split does not match the FlagMega build's
            GGML_LOG_ERROR("FlagOS Hexagon:%d: %s was given to this device but layer %d belongs to FlagMega part %d: %s\n",
                           d->index, tensors[i]->name, il, owner->index, tensor_split_hint().c_str());
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        if (s == nullptr || owner->chunks.empty()) {
            continue;
        }
        if (s->nbytes != ggml_nbytes(tensors[i])) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: %s is %zu bytes, its rdata slot %zu\n", d->index, tensors[i]->name,
                           ggml_nbytes(tensors[i]), s->nbytes);
            return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
        }
        auto * o  = const_cast<hexagon_device *>(owner);
        auto   it = std::upper_bound(o->chunks.begin(), o->chunks.end(), s->offset,
                                     [](size_t x, const hexagon_device::rdata_chunk & c) { return x < c.lo; });
        const size_t k = size_t(it - o->chunks.begin()) - 1;
        if (o->chunks[k].buf.base != nullptr) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: rdata chunk %zu of part %d is placed already\n", d->index, k, o->index);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        auto ins = local.emplace(std::make_pair(o, k), int(pending.size()));
        if (ins.second) {
            pending.emplace_back(o, k);
            out->chunk_sizes.push_back(o->chunks[k].hi - o->chunks[k].lo);
            for (int q = 0; q < g_count; ++q) {  // the other parts built with this weight: the same buffer
                hexagon_device & od = g_devices[q];
                auto             os = od.slots.find(tensors[i]->name);
                if (&od == o || os == od.slots.end()) {
                    continue;
                }
                auto oit = std::upper_bound(od.chunks.begin(), od.chunks.end(), os->second.offset,
                                            [](size_t x, const hexagon_device::rdata_chunk & c) { return x < c.lo; });
                const size_t ok_ = size_t(oit - od.chunks.begin()) - 1;
                const auto & a = o->chunks[k];
                const auto & b = od.chunks[ok_];
                if (a.lo != s->offset || a.hi - a.lo != s->nbytes || b.lo != os->second.offset ||
                    b.hi - b.lo != os->second.nbytes) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: %s, shared by parts %d and %d, is not a chunk of its own in both\n",
                                   d->index, tensors[i]->name, o->index, od.index);
                    return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
                }
                pending_alias[pending.size() - 1].emplace_back(&od, ok_);
            }
        }
        out->chunk_of[size_t(i)]  = ins.first->second;
        out->offset_of[size_t(i)] = s->offset - o->chunks[k].lo;
    }
    if (out->chunk_sizes.empty()) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    if (out->for_allocation) {
        g_pending       = std::move(pending);
        g_pending_alias = std::move(pending_alias);
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// The placed chunks now exist: record them in their parts and write the derived constants they hold.
enum flagos_core_status rt_tensors_placed(void *, ggml_tensor * const *, int, void * const * chunks, int n_chunks) {
    if (size_t(n_chunks) != g_pending.size() || g_pending_next != g_pending.size()) {
        GGML_LOG_ERROR("FlagOS Hexagon: %d placed chunks, %zu pending, %zu of them allocated\n", n_chunks,
                       g_pending.size(), g_pending_next);
        g_pending.clear();
        g_pending_next = 0;
        g_pending_alias.clear();
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    for (int j = 0; j < n_chunks; ++j) {
        hexagon_device & o = *g_pending[size_t(j)].first;
        if (g_pending[size_t(j)].second >= SIZE_MAX - 2) {  // a state buffer: the FlagMega state from now on
            const char * name = PLACED_STATES_NAME(SIZE_MAX - g_pending[size_t(j)].second);
            const auto * b    = static_cast<const hexagon_buffer *>(chunks[j]);
            state_bind(o, name, *b);
            {
                host_window w(b, o.index);
                std::memset(b->base, 0, b->size);
            }
            if (g_trace) {
                GGML_LOG_INFO("FlagOS Hexagon:%d: %s is ggml's buffer (%zu KiB)\n", o.index, name, b->size >> 10);
            }
            continue;
        }
        auto &           c = o.chunks[g_pending[size_t(j)].second];
        c.buf              = *static_cast<const hexagon_buffer *>(chunks[j]);
        auto al = g_pending_alias.find(size_t(j));
        if (al != g_pending_alias.end()) {
            for (const auto & oa : al->second) {  // the same buffer in the other parts' sessions
                if (oa.first->dsp && g_fmh.import(oa.first->index, c.buf.fd, c.buf.base, c.buf.size) != 0) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: mapping part %d's chunk into session %d failed\n", o.index,
                                   o.index, oa.first->index);
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                oa.first->chunks[oa.second].buf = c.buf;
            }
        }
        for (const auto & e : o.derived) {
            if (e.offset >= c.lo && e.offset < c.hi) {
                std::memcpy(static_cast<char *>(c.buf.base) + (e.offset - c.lo), o.derived_blob.data() + e.blob, e.nbytes);
            }
        }
    }
    g_pending.clear();
    g_pending_next = 0;
    g_pending_alias.clear();
    return FLAGOS_CORE_STATUS_SUCCESS;
}

size_t rt_buffer_max_size(void *) {
    static const size_t mb = [] {
        const char * e = std::getenv("FLAGOS_HEXAGON_MAX_BUFFER_MB");
        return size_t(e != nullptr ? std::atoi(e) : 512);
    }();
    return mb << 20;
}

// <part>/assets/ggml (manifest.txt, init.bin, derived.bin): FlagMega's export of the part for ggml (python -m
// flagmega.export.ggml_hexagon), the only FlagMega files the provider reads, through FlagMega's reader
// (libflagmega_rt, fmr_manifest_*: it refuses a malformed export). It gives the rdata layout (its chunks, every GGUF
// weight's offset with a sampled CRC, the derived constants), the library's programs and their launch arguments, the
// KV layout, the GGUF's block_count and the library's identity. Refused here: a target other than hexagon-v73, a KV
// layout other than llama.cpp's, a library other than the one exported. The weights' bytes are checked once
// llama.cpp has written them (check_weights).
bool load_manifest(hexagon_device & d) {
    const std::string dir = d.part + "/assets/ggml";
    char              err[512] = "";
    fmr_manifest *    m        = g_fmr.manifest_open(dir.c_str(), err, sizeof(err));
    if (m == nullptr) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s\n", d.index, err);
        return false;
    }
    struct closer {
        fmr_manifest * m;
        ~closer() { g_fmr.manifest_close(m); }
    } close_at_exit{ m };
    fmr_manifest_info info;
    g_fmr.manifest_get_info(m, &info);
    if (std::strcmp(info.target, "hexagon-v73") != 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s targets %s, the provider runs hexagon-v73 programs\n", d.index,
                       d.part.c_str(), info.target);
        return false;
    }
    // The programs must read the KV in llama.cpp's layout (FTT_KV_LLAMA_LAYOUT): llama.cpp's cache_k/v are the KV. A
    // paged build would read and write the wrong cells without any error.
    if (std::strcmp(info.kv_layout, "llama") != 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s was built for the %s KV layout; llama.cpp's cache_k/v are the KV, so the "
                       "programs must be built with FTT_KV_LLAMA_LAYOUT\n", d.index, d.part.c_str(), info.kv_layout);
        return false;
    }
    if (g_fmr.manifest_check_library(m, d.library.c_str(), err, sizeof(err)) != 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s\n", d.index, err);
        return false;
    }
    d.block_count = info.block_count;
    d.capacity    = info.capacity;
    for (int i = 0; i < info.n_weights; ++i) {
        fmr_weight w;
        g_fmr.manifest_weight(m, i, &w);
        d.slots[w.name] = { size_t(w.offset), size_t(w.nbytes), 0 };
        d.wsig[w.name]  = { size_t(w.nbytes), w.crc };
    }
    for (int i = 0; i < info.n_derived; ++i) {
        fmr_derived e;
        g_fmr.manifest_derived(m, i, &e);
        d.derived.push_back({ size_t(e.offset), size_t(e.nbytes), size_t(e.blob_offset) });
    }
    for (int i = 0; i < info.n_programs; ++i) {
        fmr_program p;
        g_fmr.manifest_program(m, i, &p);
        hexagon_device::manifest_program mp;
        mp.id   = unsigned(p.id);
        mp.rows = p.rows;
        mp.name = p.artifact;
        for (std::string f = p.flags; !f.empty();) {
            const size_t cut = f.find(',');
            mp.flags.insert(f.substr(0, cut));
            f = cut == std::string::npos ? std::string() : f.substr(cut + 1);
        }
        for (int j = 0; j < p.n_args; ++j) {
            fmr_arg a;
            g_fmr.manifest_arg(m, i, j, &a);
            mp.args.push_back({ a.name, a.kind, *a.role != '\0' ? a.role : "-", size_t(a.nbytes), long(a.init_offset) });
        }
        d.mprograms.push_back(mp);
    }
    const char * init = static_cast<const char *>(info.init_bin);
    const char * der  = static_cast<const char *>(info.derived_bin);
    d.init_blob.assign(init, init + info.init_bytes);
    d.derived_blob.assign(der, der + info.derived_bytes);
    for (int i = 0; i < info.n_chunks; ++i) {
        uint64_t lo = 0, hi = 0;
        g_fmr.manifest_chunk(m, i, &lo, &hi);
        hexagon_device::rdata_chunk c;
        c.lo       = size_t(lo);
        c.hi       = size_t(hi);
        c.buf.size = c.hi > c.lo ? c.hi - c.lo : 4096;  // an empty head: a page nothing reads
        d.chunks.push_back(c);
    }
    d.rdata_total = size_t(info.rdata_bytes);
    return true;
}

// At the first plan, before any launch lays the weights out: every weight of the part written by llama.cpp, and its
// bytes those the part was built from (sampled CRC). A GGUF of another model, quantization or revision stops here.
bool check_weights(hexagon_device & d) {
    size_t unfilled = 0, bad = 0;
    for (const auto & kv : d.slots) {
        const rdata_slot & s = kv.second;
        const char *       b = rdata_at(d, s.offset);
        if (s.filled < s.nbytes || b == nullptr) {
            if (unfilled++ < 3) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: weight %s: %zu of %zu bytes written by llama.cpp\n", d.index,
                               kv.first.c_str(), s.filled, s.nbytes);
            }
            continue;
        }
        const uint32_t want = d.wsig[kv.first].second, have = g_fmr.weight_crc(b, s.nbytes);
        if (have != want && bad++ < 3) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: weight %s: CRC %08x, the part was built from %08x\n", d.index,
                           kv.first.c_str(), have, want);
        }
    }
    if (unfilled > 0 || bad > 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %zu weights not written, %zu differ: the model llama.cpp loaded is not the one "
                       "FlagMega part %s was built from\n", d.index, unfilled, bad, d.part.c_str());
        return false;
    }
    GGML_LOG_INFO("FlagOS Hexagon:%d: %zu weights match the manifest\n", d.index, d.slots.size());
    return true;
}

bool load_part(hexagon_device & d) {
    if (!load_manifest(d)) {
        return false;
    }
    bool layers = false;
    for (const auto & kv : d.slots) {  // layer kinds from the part's weights: attn_q -> full attention, ssm_conv1d -> GDN
        std::string kind;
        const int   il = layer_of(kv.first, &kind);
        if (il >= 0) {
            layers = true;
            if (kind == llama_name::ATTN_Q) {
                d.attn_layers.push_back(il);
            } else if (kind == llama_name::SSM_CONV1D) {
                d.gdn_layers.push_back(il);
            }
        } else if (kv.first != llama_name::TOKEN_EMBD && !is_output_weight(kv.first.c_str())) {
            // every weight the part declares must be one llama.cpp names this way (llama_name): placement and bind
            // find the part's tensors in llama.cpp's graphs by these names
            GGML_LOG_ERROR("FlagOS Hexagon:%d: %s declares weight %s, which is not a llama.cpp tensor name the provider "
                           "knows (token_embd.weight, output*.weight, blk.<il>.*)\n", d.index, d.part.c_str(), kv.first.c_str());
            return false;
        }
    }
    if (layers && d.attn_layers.empty() && d.gdn_layers.empty()) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s has layers but neither %s nor %s: the layer kinds are not llama.cpp's names\n",
                       d.index, d.part.c_str(), llama_name::ATTN_Q, llama_name::SSM_CONV1D);
        return false;
    }
    std::sort(d.attn_layers.begin(), d.attn_layers.end());
    std::sort(d.gdn_layers.begin(), d.gdn_layers.end());
    const size_t total = d.rdata_total;
    d.rdata.size       = total;
    if (!d.dsp) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: FlagMega parts need the cDSP sessions (FLAGOS_HEXAGON_LIBS)\n", d.index);
        return false;
    }
    {
        // The rdata pieces the library takes as launch arguments (the manifest's chunks): a >1 GB dmabuf has a single
        // legal IOVA in a 32-bit context bank (size-aligned allocation, MSI hole at 128 MB); a layer has dozens.
        for (const auto & kv : d.slots) {  // a weight never straddles a cut
            const size_t o = kv.second.offset, e = o + kv.second.nbytes;
            auto it = std::upper_bound(d.chunks.begin(), d.chunks.end(), o,
                                       [](size_t x, const hexagon_device::rdata_chunk & c) { return x < c.lo; });
            --it;
            if (e > it->hi) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: weight %s straddles chunk [%zu, %zu)\n", d.index, kv.first.c_str(),
                              it->lo, it->hi);
                return false;
            }
            it->weights = true;
        }
        if (d.chunks.front().weights) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: the first rdata chunk holds weights (the programs' rdata argument)\n", d.index);
            return false;
        }
        std::vector<size_t> order(d.chunks.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return d.chunks[a].buf.size > d.chunks[b].buf.size; });
        for (size_t i : order) {  // largest first: the big tail (tied LM head) takes its aligned IOVA while it is free
            if (d.chunks[i].weights) {
                continue;  // ggml allocates it (alloc_buffer_n -> rt_place_tensors)
            }
            hexagon_buffer & b = d.chunks[i].buf;
            if (fmh_alloc_once(d.index, b.size, &b.fd, &b.base) != 0) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: rdata chunk %zu (%zu bytes) failed\n", d.index, i, b.size);
                return false;
            }
        }
        d.rdata = d.chunks.front().buf;
        GGML_LOG_INFO("FlagOS Hexagon:%d: rdata in %zu chunks (largest %zu MiB)\n", d.index, d.chunks.size(),
                      d.chunks[order.front()].buf.size >> 20);
    }
    size_t derived_bytes = 0;
    for (const auto & e : d.derived) {  // in a ggml chunk: written once ggml placed it (rt_tensors_placed)
        if (char * dst = rdata_at(d, e.offset)) {
            std::memcpy(dst, d.derived_blob.data() + e.blob, e.nbytes);
            derived_bytes += e.nbytes;
        }
    }
    GGML_LOG_INFO("FlagOS Hexagon:%d: part %s: rdata %zu MiB (%s), %zu GGUF slots, %zu derived bytes, %zu GDN + %zu "
                  "attention layers\n", d.index, d.part.c_str(), total >> 20, "chunks", d.slots.size(),
                  derived_bytes, d.gdn_layers.size(), d.attn_layers.size());
    return true;
}

// P2a check: every slot filled exactly once and the whole rdata equal to the FlagMega artifact's image.
void verify_part(hexagon_device & d) {
    size_t mismatched = 0;
    FILE * image = std::fopen((d.part + "/assets/rdata.bin").c_str(), "rb");
    std::vector<char> chunk(size_t(16) << 20);
    size_t done = 0;
    while (image != nullptr && done < d.rdata_total) {
        size_t span = std::min(chunk.size(), d.rdata_total - done);
        for (const auto & c : d.chunks) {  // never across a chunk end
            if (done >= c.lo && done < c.hi) {
                span = std::min(span, c.hi - done);
            }
        }
        const size_t n = std::fread(chunk.data(), 1, span, image);
        if (n == 0) {
            break;
        }
        const char * have = rdata_at(d, done);
        if (have == nullptr || std::memcmp(chunk.data(), have, n) != 0) {
            mismatched++;
        }
        done += n;
    }
    if (image != nullptr) {
        std::fclose(image);
    }
    GGML_LOG_INFO("FlagOS Hexagon:%d: rdata check: %zu slots, %zu of %zu MiB compared, %zu "
                  "16-MiB chunks differ from rdata.bin\n", d.index, d.slots.size(), done >> 20,
                  d.rdata_total >> 20, mismatched);
}

//
// Stage B: llama.cpp's graph of a part runs as that part's FlagMega program
//

bool alloc_buffer(hexagon_device & d, size_t bytes, hexagon_buffer & out) {
    out.size = bytes;
    if (d.dsp) {
        if (fmh_alloc_once(d.index, bytes, &out.fd, &out.base) != 0) {
            return false;
        }
    } else if (posix_memalign(&out.base, 4096, bytes) != 0) {
        return false;
    }
    std::memset(out.base, 0, bytes);
    d.allocated += bytes;
    return true;
}


bool load_program(hexagon_device & d, const hexagon_device::manifest_program & mp) {
    const std::vector<char> & init = d.init_blob;
    const char *              dir  = mp.name.c_str();
    fm_program prog;
    prog.id   = mp.id;
    prog.rows = mp.rows;
    prog.embedding_panels = mp.flags.count("embedding-panels/v1") > 0;
    for (const auto & ma : mp.args) {
        fm_arg a;
        a.name     = ma.name;
        a.kind     = ma.kind;
        a.nbytes   = ma.nbytes;
        a.init_off = ma.init_off;
        const char * name = ma.name.c_str();
        if (a.kind == "state") {
            auto it = d.states.find(a.name);
            const int placed = a.name == PLACED_STATES_NAME(0) ? 0 : a.name == PLACED_STATES_NAME(1) ? 1 :
                               a.name == PLACED_STATES_NAME(2) ? 2 : -1;
            if (it == d.states.end() && placed >= 0 && g_place && d.dsp) {
                hexagon_buffer b;  // ggml allocates it with llama.cpp's KV cache (rt_place_tensors)
                b.size = a.nbytes;
                it     = d.states.emplace(a.name, b).first;
            } else if (it == d.states.end()) {  // the decode program (loaded first) owns the states
                hexagon_buffer b;
                if (!alloc_buffer(d, a.nbytes, b)) {
                    GGML_LOG_WARN("FlagOS Hexagon:%d: state %s (%zu bytes) allocation failed\n", d.index, name, a.nbytes);
                    return false;
                }
                it = d.states.emplace(a.name, b).first;
            } else if (it->second.size != a.nbytes) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: state %s differs between programs\n", d.index, name);
                return false;
            }
            a.buf = it->second;
        } else if (a.kind == "pool.rdata") {
            if (a.nbytes > d.rdata_total) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: %s needs rdata %zu > %zu\n", d.index, dir, a.nbytes,
                              d.rdata_total);
                return false;
            }
            a.buf = d.rdata;
        } else {
            if (!alloc_buffer(d, a.nbytes ? a.nbytes : 128, a.buf)) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: %s %s (%zu bytes) allocation failed\n", d.index, dir, name,
                              a.nbytes);
                return false;
            }
            if (a.init_off >= 0 && size_t(a.init_off) + a.nbytes <= init.size()) {
                std::memcpy(a.buf.base, init.data() + a.init_off, a.nbytes);
            }
            if (a.kind == "input" && prog.input < 0) {
                prog.input = int(prog.args.size());
            } else if (a.kind == "result" && prog.result < 0) {
                prog.result = int(prog.args.size());
            }
        }
        prog.args.push_back(a);
    }
    if (mp.id == 0) {
        d.state_init = init;  // the decode program's states: initial bytes at their init.bin offsets
    }
    if (prog.input < 0 || prog.result < 0) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: %s has no input or result argument\n", d.index, dir);
        return false;
    }
    d.programs.push_back(std::move(prog));
    return true;
}

// The states back to their initial bytes (an empty sequence).
void fm_reset(hexagon_device & d) {
    const fm_program & decode = d.programs.front();
    for (const fm_arg & a : decode.args) {
        if (a.kind != "state" || a.buf.base == nullptr) {
            continue;
        }
        if (d.dsp) {
            g_fmh.set_host_access(d.index, a.buf.base, 1);
        }
        if (a.init_off >= 0 && size_t(a.init_off) + a.nbytes <= d.state_init.size()) {
            std::memcpy(a.buf.base, d.state_init.data() + a.init_off, a.nbytes);
        } else {
            std::memset(a.buf.base, 0, a.nbytes);
        }
        if (d.dsp) {
            g_fmh.set_host_access(d.index, a.buf.base, 0);  // device-only between launches
        }
    }
    d.length = 0;
}

// Programs of part dir <base>/decode-s<i>: <base>/prefill<N>-s<i> for N in FLAGOS_HEXAGON_PREFILL_SIZES (the
// library's build order: program 1 + k).
bool load_programs(hexagon_device & d) {
    if (std::getenv("FLAGOS_HEXAGON_PREFILL_SIZES") != nullptr) {
        GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_PREFILL_SIZES is no longer used (the manifest lists the programs)\n");
    }
    if (d.mprograms.front().rows != 1) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: program 0 (%s) is not the decode program\n", d.index,
                       d.mprograms.front().name.c_str());
        return false;
    }
    // The states llama.cpp's tensors are (cache_k/v, cache_r, cache_s) and the KV position fields, by FlagMega's roles.
    std::string placed[3], seq_lens, slot_mapping, block_table;
    for (const auto & a : d.mprograms.front().args) {
        for (int k = 0; k < 3; ++k) {
            if (a.role == PLACED_ROLES[k]) {
                placed[k] = a.name;
            }
        }
        seq_lens     = a.role == "paged_attention_kv_cache.seq_lens" ? a.name : seq_lens;
        slot_mapping = a.role == "paged_attention_kv_cache.slot_mapping" ? a.name : slot_mapping;
        if (a.role == "paged_attention_kv_cache.block_table") {
            block_table = a.name;
            d.kv_blocks = int(a.nbytes / 4);
        }
        if ((a.role == "paged_attention_kv_cache.seq_lens" && a.nbytes != 4) ||
            (a.role == "paged_attention_kv_cache.slot_mapping" && a.nbytes != 8) ||
            (a.role == "paged_attention_kv_cache.block_table" && (a.nbytes == 0 || a.nbytes % 4 != 0))) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: KV field %s is %zu bytes: not one sequence\n", d.index, a.role.c_str(),
                           a.nbytes);
            return false;
        }
    }
    for (int k = 0; k < 3; ++k) {
        if (placed[k].empty() || (!g_placed[k].empty() && g_placed[k] != placed[k])) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: the decode program has no state of role %s (or another argument than the "
                           "other parts)\n", d.index, PLACED_ROLES[k]);
            return false;
        }
        g_placed[k] = placed[k];
    }
    if (seq_lens.empty() || slot_mapping.empty() || block_table.empty()) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: the KV state has no seq_lens / slot_mapping / block_table field\n", d.index);
        return false;
    }
    g_seq_lens     = seq_lens;
    g_slot_mapping = slot_mapping;
    g_block_table  = block_table;
    for (const auto & mp : d.mprograms) {
        if (!load_program(d, mp)) {
            return false;
        }
    }
    fm_reset(d);
    GGML_LOG_INFO("FlagOS Hexagon:%d: %zu FlagMega programs, %zu states, device total %zu MiB\n", d.index,
                  d.programs.size(), d.states.size(), d.allocated >> 20);
    return true;
}

ggml_tensor * find_leaf(ggml_cgraph * g, const char * name) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor * t = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC && t->src[j] != nullptr; ++j) {
            if (std::strcmp(t->src[j]->name, name) == 0) {
                return t->src[j];
            }
        }
    }
    return nullptr;
}

// The graph's boundary tensors: what crosses from the previous part (or the token ids) and what leaves.
bool fm_bind(hexagon_device & d, hexagon_plan & plan) {
    ggml_cgraph *       g  = plan.graph;
    const int           n  = ggml_graph_n_nodes(g);
    if (n == 0) {
        return false;
    }
    ggml_tensor * first = ggml_graph_node(g, 0);
    plan.output         = ggml_graph_node(g, n - 1);
    plan.pos            = find_leaf(g, llama_name::INP_POS);
    // Qwen3.5 ties its LM head to token_embd: when that tensor sits on this device, llama.cpp schedules the head
    // here as a graph of its own; the last part's FlagMega program already computed these logits.
    if (n == 1 && first->op == GGML_OP_MUL_MAT && std::strcmp(first->name, llama_name::RESULT_OUTPUT) == 0) {
        // The rows are the last part's (its bind refuses output rows its programs cannot produce); replay checks them.
        plan.lm_tail = true;
        return true;
    }
    plan.out_ids = find_leaf(g, llama_name::OUT_IDS);
    if (first->op == GGML_OP_GET_ROWS && first->src[1] != nullptr && first->src[1]->type == GGML_TYPE_I32) {
        plan.input    = first->src[1];
        plan.embd     = first->src[0];
        plan.n_tokens = plan.input->ne[0];
        // Token ids in: the part's programs embed them (a part 0 built with FlagMega's embedding; a tied token_embd
        // read as the LM head's panels, embedding-panels/v1). A part built with hidden input would need the embedding
        // done here, outside FlagMega: refused before any launch.
        if (d.programs.front().args[d.programs.front().input].name == "hidden") {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: FlagMega part %s takes hidden rows but this part is fed token ids: build "
                           "part 0 as the prefix part (its own embedding)\n", d.index, d.part.c_str());
            return false;
        }
    } else if (first->op == GGML_OP_RMS_NORM && first->src[0] != nullptr && first->src[0]->type == GGML_TYPE_F32) {
        plan.input    = first->src[0];
        plan.n_tokens = plan.input->ne[1];
    } else {
        GGML_LOG_WARN("FlagOS Hexagon:%d: graph starts with %s %s: not a part boundary\n", d.index,
                      ggml_op_name(first->op), first->name);
        return false;
    }
    if (plan.pos == nullptr || plan.output->type != GGML_TYPE_F32) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: graph has no inp_pos or a non-F32 output\n", d.index);
        return false;
    }
    // llama.cpp's graph and FlagMega's program are two definitions of one model: the graph must read exactly this
    // part's weights (the same layers, the same tensors), else the program would silently compute something else.
    // token_embd is left out: the tied embedding / LM head sits on one device for several parts.
    std::set<std::string> used;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = t->src[j];
            while (s != nullptr && s->view_src != nullptr) {
                s = s->view_src;
            }
            if (s != nullptr && s->op == GGML_OP_NONE &&
                (std::strncmp(s->name, llama_name::LAYER_PREFIX, 4) == 0 || std::strncmp(s->name, llama_name::OUTPUT, 6) == 0)) {
                used.insert(s->name);
            }
        }
        if (t->op == GGML_OP_SET_ROWS && t->src[1] != nullptr) {  // a KV write: llama.cpp's cell of each row
            // ggml_set_rows(a, b, c): src[0] = the rows b, src[1] = the indices c, src[2] = the destination a
            const ggml_tensor * dst = t->src[2];
            while (dst != nullptr && dst->view_src != nullptr) {
                dst = dst->view_src;
            }
            // Without flash attention llama.cpp keeps V transposed and writes it element by element (rows of one
            // value); FlagMega's attention reads the flash-attention layout (a cell's K and V rows).
            if (dst != nullptr && std::strncmp(dst->name, llama_name::CACHE_V, 9) == 0 && t->src[0] != nullptr &&
                t->src[0]->ne[0] == 1 && dst->ne[0] != 1) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: %s is transposed (flash attention off); FlagMega reads the flash "
                               "attention layout: run with -fa on\n", d.index, dst->name);
                return false;
            }
            if (dst != nullptr && (std::strncmp(dst->name, llama_name::CACHE_K, 9) == 0 || std::strncmp(dst->name, llama_name::CACHE_V, 9) == 0) &&
                std::find(plan.kv_idx.begin(), plan.kv_idx.end(), t->src[1]) == plan.kv_idx.end()) {
                plan.kv_idx.push_back(t->src[1]);
            }
        }
    }
    std::vector<std::string> missing, extra;
    for (const auto & kv : d.slots) {
        if (kv.first != llama_name::TOKEN_EMBD && used.count(kv.first) == 0) {
            missing.push_back(kv.first);
        }
    }
    // A tensor the graph reads that is not one of the part's raw weights must be one FlagMega consumed in a derived
    // form (e.g. ssm_a, folded into a compiler-computed constant): a layer of this part. The bytes themselves are
    // bound by the weights' CRCs.
    int lo = 1 << 30, hi = -1;
    for (const auto & kv : d.slots) {
        const int il = layer_of(kv.first);
        if (il >= 0) {
            lo = std::min(lo, il);
            hi = std::max(hi, il);
        }
    }
    // The last part computes the LM head: output_norm may be consumed in a derived form there (a FlagMega build
    // packed with source ranges declares only the GGUF tensors it keeps raw, rdata index v5).
    const bool head = d.index == g_count - 1;
    for (const std::string & name : used) {
        const int il = layer_of(name);
        if (d.slots.count(name) == 0 && !(il >= 0 && il >= lo && il <= hi) && !(head && name == llama_name::OUTPUT_NORM)) {
            extra.push_back(name);
        }
    }
    if (!missing.empty() || !extra.empty()) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: the graph's weights are not FlagMega part %s's: %zu of the part's not read "
                       "(first %s), %zu read from outside the part's layers (first %s)\n", d.index, d.part.c_str(), missing.size(),
                       missing.empty() ? "-" : missing[0].c_str(), extra.size(), extra.empty() ? "-" : extra[0].c_str());
        return false;
    }
    if (!d.attn_layers.empty() && plan.kv_idx.empty()) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: the graph writes no KV cell indices (SET_ROWS into cache_k/v)\n", d.index);
        return false;
    }
    // What the programs return must be what the graph's output holds: hidden rows of its row size (copied out row by
    // row), or the logits (the head's graph: result_output, at most its last row; or the head on token_embd's device).
    for (const fm_program & prog : d.programs) {
        const fm_arg & res = prog.args[prog.result];
        if (res.name == "logits") {
            const int64_t lrows = logits_rows(d.programs, prog);
            if (lrows < 0) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: the part returns logits but has no one-row (decode) program to size "
                               "a row by\n", d.index);
                return false;
            }
            // More than one output row needs every prefill chunk to return all its rows' logits (--all-logits).
            if (plan.output->ne[1] > 1 && prog.rows > 1 && lrows == 1) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: logits wanted for %lld rows; program %u computes its last row's only "
                               "(build with --all-logits for llama-perplexity)\n", d.index,
                               (long long) plan.output->ne[1], prog.id);
                return false;
            }
        } else if (res.nbytes != size_t(prog.rows) * size_t(plan.output->nb[1]) ||
                   std::strcmp(plan.output->name, llama_name::RESULT_OUTPUT) == 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: program %u returns %s (%zu bytes for %d rows), the graph ends in %s (%zu "
                           "bytes per row)\n", d.index, prog.id, res.name.c_str(), res.nbytes, prog.rows,
                           plan.output->name, size_t(plan.output->nb[1]));
            return false;
        }
    }
    return true;
}

// The launch in flight (debugging a DSP that does not return: gdb -p PID -batch -ex 'p g_last_launch'):
// device, program id, flags (valid rows), KV position, launches so far.
volatile long long g_last_launch[5] = { -1, -1, -1, -1, 0 };

// FLAGOS_HEXAGON_KERNEL_PROFILE=1 with a kernel-profiling library (FTT_KERNEL_PROFILE): per part, the summed table
// of the decode (1-row) and the prefill launches (u64 microseconds at [i], calls at [512 + i]), printed at exit.
// The table is FlagMega's ftt_kernel_profile[1024] (codegen/cpp/build.py), copied after the reply's 16-byte header
// when the reply has room for it (libraries without FTT_KERNEL_PROFILE return zeros).
constexpr int KPROF_WORDS = 1024;
struct kernel_profile {
    std::vector<unsigned long long> sum[HEXAGON_MAX_DEVICES][2];
    unsigned long long              launches[HEXAGON_MAX_DEVICES][2] = {};
    unsigned long long              dsp_us[HEXAGON_MAX_DEVICES][2]   = {};
    ~kernel_profile() {
        for (int d = 0; d < HEXAGON_MAX_DEVICES; ++d) {
            for (int k = 0; k < 2; ++k) {
                if (sum[d][k].empty() || launches[d][k] == 0) {
                    continue;
                }
                std::fprintf(stderr, "flagos-kprof part %d %s launches %llu dsp_us %llu\n", d, k ? "prefill" : "decode",
                             launches[d][k], dsp_us[d][k]);
                for (int i = 0; i < KPROF_WORDS / 2; ++i) {
                    if (sum[d][k][size_t(i) + KPROF_WORDS / 2] != 0) {
                        std::fprintf(stderr, "flagos-kprof part %d %s id %d us %llu calls %llu\n", d,
                                     k ? "prefill" : "decode", i, sum[d][k][size_t(i)], sum[d][k][size_t(i) + KPROF_WORDS / 2]);
                    }
                }
            }
        }
    }
};
kernel_profile g_kprof;

enum flagos_core_status fm_launch(hexagon_device & d, const fm_program & prog, unsigned flags, double * ms = nullptr) {
    std::vector<int>                fds;
    std::vector<unsigned long long> offsets;
    for (const fm_arg & a : prog.args) {
        if (d.dsp && a.buf.fd < 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: argument %s has no buffer (KV not placed by ggml?)\n", d.index,
                           a.name.c_str());
            return FLAGOS_CORE_STATUS_FAILED;
        }
        fds.push_back(a.buf.fd);
        offsets.push_back(0);
    }
    for (size_t i = 1; i < d.chunks.size(); ++i) {  // FLAGOS_HEXAGON_CHUNKS: the layer and tail chunks
        if (d.chunks[i].buf.fd < 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: rdata chunk %zu [%zu, %zu) has no buffer (weights not placed)\n",
                           d.index, i, d.chunks[i].lo, d.chunks[i].hi);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        fds.push_back(d.chunks[i].buf.fd);
        offsets.push_back(0);
    }
    int                entry = 0;
    unsigned long long dsp_us = 0;
    double             host_us = 0;
    if (d.embedding_reader) {
        flags |= 4u;  // embedding-panels/v1: the shared matrix is the other part's LM head panels
    }
    g_last_launch[0] = d.index;
    g_last_launch[1] = prog.id;
    g_last_launch[2] = flags;
    g_last_launch[3] = d.length;
    g_last_launch[4] = g_last_launch[4] + 1;
    const auto t_call = std::chrono::steady_clock::now();
    static const bool kprof = env_on("FLAGOS_HEXAGON_KERNEL_PROFILE") && g_fmh.launch_chain_reply != nullptr;
    int rc = 0;
    if (kprof) {
        std::vector<unsigned char> reply(16 + KPROF_WORDS * 8);
        const unsigned word  = prog.id | (flags << 16);
        const int      count = int(fds.size());
        rc = g_fmh.launch_chain_reply(d.index, 1, &word, &count, fds.data(), offsets.data(), &entry, &dsp_us, &host_us,
                                      reply.data(), int(reply.size()));
        if (rc == 0 && entry == 0) {  // a failed launch's reply holds no table
            const int k = prog.rows > 1 ? 1 : 0;
            auto &    s = g_kprof.sum[d.index][k];
            s.resize(KPROF_WORDS);
            for (int i = 0; i < KPROF_WORDS; ++i) {
                unsigned long long v = 0;
                std::memcpy(&v, reply.data() + 16 + 8 * i, 8);
                s[size_t(i)] += v;
            }
            g_kprof.launches[d.index][k] += 1;
            g_kprof.dsp_us[d.index][k] += dsp_us;
        }
    } else {
        rc = g_fmh.launch_program(d.index, prog.id | (flags << 16), int(fds.size()), fds.data(), offsets.data(),
                                  &entry, &dsp_us, &host_us);
    }
    const double call_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_call).count();
    if (rc != 0 || entry != 0) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: program %u launch failed (rc %d, entry %d)\n", d.index, prog.id, rc, entry);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    if (g_trace) {
        GGML_LOG_INFO("FlagOS Hexagon:%d: program %u (%d rows) %.2f ms DSP, %.2f ms host, %.2f ms call\n", d.index,
                      prog.id, prog.rows, dsp_us / 1000.0, host_us / 1000.0, call_ms);
    }
    if (ms != nullptr) {
        *ms = host_us / 1000.0;
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// The chunks of an n-row ubatch at KV position pos: FlagMega's own plan (fmr_plan_prefill, the policy FlagMega's
// backend runs), over the part's prefill programs of at most max_rows rows, their warm costs measured at the warmup,
// within the KV capacity left.
std::vector<std::pair<const fm_program *, int64_t>> plan_chunks(const hexagon_device & d, int64_t n, int64_t pos,
                                                               int max_rows = 1 << 30) {
    std::vector<std::pair<const fm_program *, int64_t>> plan;
    std::vector<const fm_program *>                     progs;
    std::vector<fmr_prefill_program>                    in;
    bool measured = d.programs.front().cost_ms > 0;
    for (size_t i = 1; i < d.programs.size(); ++i) {
        if (d.programs[i].rows <= max_rows) {
            progs.push_back(&d.programs[i]);
            in.push_back({ d.programs[i].rows, d.programs[i].cost_ms });
            measured = measured && d.programs[i].cost_ms > 0;
        }
    }
    std::vector<fmr_chunk> out(size_t(n) + 8);
    const int k = g_fmr.plan_prefill(n, d.capacity - pos, in.data(), int(in.size()), d.programs.front().cost_ms,
                                     (measured ? FMR_PLAN_MEASURED : 0u) | FMR_PLAN_PADDING | FMR_PLAN_LOGITS,
                                     out.data(), int(out.size()));
    for (int i = 0; i < k; ++i) {
        plan.emplace_back(out[size_t(i)].program >= 0 ? progs[size_t(out[size_t(i)].program)] : &d.programs.front(),
                          out[size_t(i)].valid);
    }
    return plan;
}

// Chunks of an n-row ubatch starting at KV position pos. FLAGOS_HEXAGON_ALIGN_CHUNKS=1 keeps every 256-row chunk on a
// 256-cell KV page, for FlagMega libraries built with FlagMega-v81's own prefill attention on v73: that kernel is not
// run-to-run deterministic for a 256-row chunk that straddles two pages (past ~1K tokens; the rows in the next page).
// Then the rows up to the next page boundary go first (as valid rows of any chunk up to 256: a padded chunk's valid
// rows are bit-identical; only its padding cells past the boundary differ, and the next chunk rewrites them before
// anything reads them), the rest in chunks of at most 256 (no 320: it would leave the next chunk off the boundary).
// Off by default: v73 builds since FlagMega 7a2f220 use the FlagTree kernel, deterministic for any chunk (W4A16 and
// W8A16 4K chats, every launch checksum equal over runs), and the free plan is faster (W4A16 4K chat on 9075:
// 4118-token prompt 8.22-8.28 s vs 8.41-8.47 s aligned, 510 tokens resumed at 3606 1.27 s vs 1.45-1.46 s).
std::vector<std::pair<const fm_program *, int64_t>> plan_chunks_at(const hexagon_device & d, int64_t n, int64_t pos) {
    static const bool align = [] {
        const char * e = std::getenv("FLAGOS_HEXAGON_ALIGN_CHUNKS");
        return e != nullptr && std::strcmp(e, "0") != 0;
    }();
    constexpr int64_t page = 256;
    if (!align || n == 1) {
        return plan_chunks(d, n, pos);
    }
    const int64_t head = (page - pos % page) % page;
    if (n <= head) {
        return plan_chunks(d, n, pos, page);
    }
    std::vector<std::pair<const fm_program *, int64_t>> plan;
    if (head > 0) {
        plan = plan_chunks(d, head, pos, page);
    }
    for (auto & c : plan_chunks(d, n - head, pos + head, page)) {
        plan.push_back(c);
    }
    return plan;
}

// Debug (FLAGOS_HEXAGON_CHECKSUM=1: every launch's input and result bytes; =2: also every state at each replay):
// 64-bit FNV-1a over 8-byte words, logged as "CKS ..." lines, for diffing two runs to the first launch whose inputs
// (host/provider side) or outputs given equal inputs and states (device side) differ.
uint64_t cks(const void * p, size_t n) {
    const auto * w = static_cast<const uint64_t *>(p);
    uint64_t     h = 1469598103934665603ull;
    for (size_t i = 0; i < n / 8; ++i) {
        h = (h ^ w[i]) * 1099511628211ull;
    }
    for (size_t i = n & ~size_t(7); i < n; ++i) {
        h = (h ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ull;
    }
    return h;
}
int g_cks = -1;
long long g_cks_seq = 0;
FILE * g_cks_file = nullptr;  // FLAGOS_HEXAGON_CHECKSUM_FILE (default /tmp/flagos-cks-<pid>.log): servers drop backend logs

// Warm every program once (as FlagMega's own backend does) before the first real launch: a program's first launch
// also lays out its weights and is several times slower. Not at load: llama.cpp writes the weights after the provider
// is probed, and a launch over the still-empty rdata would lay out zeros. A part reading another part's LM head panels
// (embedding_reader) warms that part first: its first launch is what lays the shared matrix out.
enum flagos_core_status fm_warm(hexagon_device & d) {
    if (d.warmed) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (d.embedding_reader) {
        for (int k = 0; k < g_count; ++k) {
            hexagon_device & o = g_devices[k];
            if (&o == &d || o.embedding_reader || o.programs.empty() || o.warmed) {
                continue;
            }
            // its weights are checked before its first launch lays them out (its own first plan comes later)
            if (!o.weights_checked) {
                if (!check_weights(o)) {
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                o.weights_checked = true;
            }
            if (fm_warm(o) != FLAGOS_CORE_STATUS_SUCCESS) {
                return FLAGOS_CORE_STATUS_FAILED;
            }
        }
    }
    d.warmed = true;
    // As FlagMega's own backend does: the weights and the scratch pools are device-only between launches (the
    // CPU never touches them after llama.cpp wrote the weights), so launches do no cache maintenance over them.
    // Closing them now also writes the loaded weights back from the CPU caches before the first launch.
    // FLAGOS_HEXAGON_HOST_POOLS=1 keeps them CPU-open (the earlier behaviour).
    if (d.dsp && !env_on("FLAGOS_HEXAGON_HOST_POOLS")) {
        g_fmh.set_host_access(d.index, d.rdata.base, 0);
        for (size_t i = 1; i < d.chunks.size(); ++i) {  // in the session that allocated it (a shared chunk: another's)
            const hexagon_buffer & b = d.chunks[i].buf;
            g_fmh.set_host_access(b.session >= 0 ? b.session : d.index, b.base, 0);
        }
        for (const fm_program & prog : d.programs) {
            for (const fm_arg & a : prog.args) {
                if (a.kind.rfind("pool.", 0) == 0 && a.kind != "pool.rdata") {
                    g_fmh.set_host_access(d.index, a.buf.base, 0);
                }
            }
        }
    }
    if (d.dsp && !env_on("FLAGOS_HEXAGON_NO_WARMUP")) {
        // The warmup launches and resets the states; llama.cpp's own states may already hold a restored session
        // (state loaded before the first graph), so keep their bytes across it.
        std::vector<std::pair<const hexagon_buffer *, std::vector<char>>> kept;
        if (g_place) {
            for (const std::string & placed : g_placed) {
            const char * name = placed.c_str();
                const hexagon_buffer * b = state_buffer(d, name);
                if (b != nullptr && b->base != nullptr) {
                    host_window w(b, d.index);
                    kept.emplace_back(b, std::vector<char>(static_cast<char *>(b->base),
                                                           static_cast<char *>(b->base) + b->size));
                }
            }
        }
        bool warm_ok = true;
        for (fm_program & prog : d.programs) {
            const fm_arg & in = prog.args[prog.input];
            std::memset(in.buf.base, 0, in.nbytes);
            for (int k = 0; k < 2 && warm_ok; ++k) {  // the second launch is the warm cost
                // A program ending in logits warms its first launch with its head: the first head launch lays the
                // tied LM head's weights out in panels in place, and part 0's embedding reads those panels
                // (embedding-panels/v1). Warmed with skip-head only, a first sequence whose early calls want no
                // logits (llama-perplexity's first half; any run with --no-warmup) embedded from the unlaid GGUF
                // rows: NaN states. The second launch (the cost the chunk planner compares) skips the head, as
                // before: an --all-logits program's head would otherwise dominate its cost.
                const bool head = k == 0 && prog.args[prog.result].name == "logits";
                warm_ok = fm_launch(d, prog, head ? 0u : 1u, &prog.cost_ms) == FLAGOS_CORE_STATUS_SUCCESS;
                fm_reset(d);
            }
            if (!warm_ok) {
                break;
            }
        }
        if (!warm_ok) {  // llama.cpp's states back as they were; the part stays unwarmed (a retry warms again)
            for (const auto & k : kept) {
                host_window w(k.first, d.index);
                std::memcpy(k.first->base, k.second.data(), k.second.size());
            }
            d.warmed = false;
            return FLAGOS_CORE_STATUS_FAILED;
        }
        for (const auto & k : kept) {
            host_window w(k.first, d.index);
            std::memcpy(k.first->base, k.second.data(), k.second.size());
        }
        if (g_trace) {
            std::string costs;
            for (const fm_program & prog : d.programs) {
                costs += std::to_string(prog.rows) + ":" + std::to_string(prog.cost_ms).substr(0, 6) + " ";
            }
            GGML_LOG_INFO("FlagOS Hexagon:%d: warm costs (rows:ms) %s\n", d.index, costs.c_str());
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status fm_replay(hexagon_device & d, const hexagon_plan & plan) {
    if (plan.lm_tail) {  // logits of the last output row; earlier rows are not produced by the FlagMega head
        ggml_tensor * o     = plan.output;
        if (o->ne[1] == 0) {
            return FLAGOS_CORE_STATUS_SUCCESS;
        }
        if (g_logits_rows != o->ne[1]) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: logits wanted for %lld rows, the last part computed %lld\n", d.index,
                           (long long) o->ne[1], (long long) g_logits_rows);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        const size_t bytes = std::min(g_logits_row_bytes, size_t(o->ne[0]) * sizeof(float));
        std::memset(o->data, 0, ggml_nbytes(o));
        for (int64_t k = 0; k < o->ne[1]; ++k) {
            std::memcpy(static_cast<char *>(o->data) + k * o->nb[1], g_logits.data() + k * g_logits_row_bytes, bytes);
        }
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (fm_warm(d) != FLAGOS_CORE_STATUS_SUCCESS) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    const int64_t n   = plan.n_tokens;
    const int32_t pos = static_cast<const int32_t *>(plan.pos->data)[0];
    // llama.cpp owns the sequence; FlagMega keeps no cell map: row i of a call is position pos + i, written to and
    // attending over KV cells [0, pos + i]. Refuse anything else (a context shift, a hole left by a partial removal,
    // a second sequence) instead of computing on the wrong cells.
    for (int64_t i = 0; i < n; ++i) {
        const int32_t p = static_cast<const int32_t *>(plan.pos->data)[i];
        int64_t       cell = pos + i;
        for (const ggml_tensor * idx : plan.kv_idx) {
            if (idx->type != GGML_TYPE_I64 || idx->ne[0] < n) {
                cell = -1;
            } else if (static_cast<const int64_t *>(idx->data)[i] != pos + i) {
                cell = static_cast<const int64_t *>(idx->data)[i];
            }
        }
        if (p != pos + i || cell != pos + i) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: row %lld of the call is position %d in KV cell %lld; FlagMega needs "
                           "position %lld in cell %lld (one sequence, contiguous from 0: no context shift)\n", d.index,
                           (long long) i, p, (long long) cell, (long long) (pos + i), (long long) (pos + i));
            return FLAGOS_CORE_STATUS_FAILED;
        }
    }
    if (pos == 0 && d.length != 0) {
        fm_reset(d);  // a new sequence (llama.cpp cleared its memory)
    }
    if (pos > 0 && pos != d.length) {
        // llama.cpp restored its state (which is FlagMega's: a rewind, or a jump forward when a saved session is
        // loaded into a fresh process); FlagMega's position bookkeeping moves to pos.
        // The fields' meaning is FlagMega's (libflagmega_rt fmr_kv_set_length): seq_lens, the next token's slot.
        const hexagon_buffer * bl = state_buffer(d, g_seq_lens.c_str());
        const hexagon_buffer * bs = state_buffer(d, g_slot_mapping.c_str());
        const hexagon_buffer * bt = state_buffer(d, g_block_table.c_str());
        if (bl == nullptr || bs == nullptr || bt == nullptr) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: no KV position fields\n", d.index);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        for (const hexagon_buffer * b : { bl, bs, bt }) {
            if (d.dsp) {
                g_fmh.set_host_access(d.index, b->base, 1);
            }
        }
        const int n_blocks = d.kv_blocks;
        const int rc = g_fmr.kv_set_length(pos, d.capacity / n_blocks, static_cast<const int32_t *>(bt->base), n_blocks,
                                           static_cast<int32_t *>(bl->base), static_cast<int64_t *>(bs->base));
        for (const hexagon_buffer * b : { bl, bs, bt }) {
            if (d.dsp) {
                g_fmh.set_host_access(d.index, b->base, 0);
            }
        }
        if (rc != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: no KV position %d in this part's cache\n", d.index, pos);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        if (g_trace) {
            GGML_LOG_INFO("FlagOS Hexagon:%d: rewind %lld -> %d\n", d.index, (long long) d.length, pos);
        }
        d.length = pos;
    }
    if (pos != d.length) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: position %d but the part's state holds %lld tokens (no rewind yet)\n",
                       d.index, pos, (long long) d.length);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    if (g_cks < 0) {
        const char * e = std::getenv("FLAGOS_HEXAGON_CHECKSUM");
        g_cks = e != nullptr ? std::atoi(e) : 0;
        if (g_cks > 0) {
            const char * f = std::getenv("FLAGOS_HEXAGON_CHECKSUM_FILE");
            const std::string path = f != nullptr ? f : "/tmp/flagos-cks-" + std::to_string(getpid()) + ".log";
            g_cks_file = std::fopen(path.c_str(), "w");
        }
    }
    if (g_cks >= 2) {
        std::string line;
        for (const auto & kv : d.states) {
            if (d.dsp) {
                g_fmh.set_host_access(d.index, kv.second.base, 1);
            }
            char buf[96];
            std::snprintf(buf, sizeof(buf), " %s=%016llx", kv.first.c_str(),
                          (unsigned long long) cks(kv.second.base, kv.second.size));
            line += buf;
            if (d.dsp) {
                g_fmh.set_host_access(d.index, kv.second.base, 0);
            }
        }
        if (g_cks_file != nullptr) {
            std::fprintf(g_cks_file, "CKS %lld dev %d states pos %d n %lld%s\n", g_cks_seq++, d.index, pos,
                         (long long) plan.n_tokens, line.c_str());
            std::fflush(g_cks_file);
        }
    }
    const bool   ids    = plan.input->type == GGML_TYPE_I32;
    static const char * canary_env = std::getenv("FLAGOS_HEXAGON_CANARY");
    if (canary_env != nullptr && std::strcmp(canary_env, "none") != 0) {  // debug: does the provider read memory llama.cpp never wrote?
        const uint8_t c   = uint8_t(std::atoi(canary_env));
        const uint8_t pat[4] = { c, c, c, c };
        const size_t  in_bytes = size_t(n) * (ids ? sizeof(int32_t) : size_t(plan.input->nb[1]));
        size_t hits = 0;
        for (size_t o = 0; o + 4 <= in_bytes; o += 4) {
            hits += std::memcmp(static_cast<const char *>(plan.input->data) + o, pat, 4) == 0;
        }
        if (hits || std::memcmp(plan.pos->data, pat, 4) == 0) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: canary in %s (%zu words of %zu) or inp_pos (pos %d), n %lld\n", d.index,
                          plan.input->name, hits, in_bytes / 4, pos, (long long) n);
        }
    }
    // llama.cpp asks for logits only for its output rows: a ubatch without any (a prompt's earlier ubatches) makes the
    // last part's graph end in zero rows; its FlagMega program then skips the LM head (skip-head launch flag).
    const bool   want_logits = plan.output->ne[1] > 0;
    const size_t row_in = ids ? sizeof(int32_t) : size_t(plan.input->nb[1]);
    // The output index of each row of the call (-1: no logits wanted); out_ids lists the rows in output order.
    std::vector<int64_t> output_of;
    const bool returns_logits = d.programs.front().args[d.programs.front().result].name == "logits";
    if (returns_logits) {
        const int64_t n_out = plan.output->ne[1];
        output_of.assign(size_t(n), -1);
        if (plan.out_ids != nullptr) {
            if (plan.out_ids->type != GGML_TYPE_I32 || plan.out_ids->ne[0] != n_out) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: out_ids is not I32 [%lld]\n", d.index, (long long) n_out);
                return FLAGOS_CORE_STATUS_FAILED;
            }
            for (int64_t k = 0; k < n_out; ++k) {
                const int32_t r = static_cast<const int32_t *>(plan.out_ids->data)[k];
                if (r < 0 || r >= n || output_of[size_t(r)] >= 0) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: out_ids[%lld] = %d (call of %lld rows)\n", d.index,
                                   (long long) k, r, (long long) n);
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                output_of[size_t(r)] = k;
            }
        } else if (n_out == n) {
            for (int64_t r = 0; r < n; ++r) output_of[size_t(r)] = r;
        } else if (n_out == 1) {
            output_of[size_t(n - 1)] = 0;
        } else if (n_out != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: %lld output rows of %lld and no out_ids\n", d.index, (long long) n_out,
                           (long long) n);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        g_logits_rows = 0;
        g_logits_row_bytes = 0;
        g_logits.clear();
    }
    const std::vector<std::pair<const fm_program *, int64_t>> chunks = plan_chunks_at(d, n, d.length);
    int64_t done = 0;
    for (const auto & chunk : chunks) {
        const fm_program * prog = chunk.first;
        const int64_t      take = chunk.second;
        const fm_arg & in  = prog->args[prog->input];
        const fm_arg & out = prog->args[prog->result];
        // input rows; a padded chunk repeats its last row (padded rows change no state: valid-rows flag)
        const char * src = static_cast<const char *>(plan.input->data) + done * row_in;
        for (int64_t r = 0; r < prog->rows; ++r) {
            std::memcpy(static_cast<char *>(in.buf.base) + r * row_in, src + std::min<int64_t>(r, take - 1) * row_in,
                        row_in);
        }
        // Logits from this chunk: an all-rows program's for any output row in it; a one-row program's (its last valid
        // row) when that row is an output.
        const int64_t  lrows = returns_logits ? logits_rows(d.programs, *prog) : 0;
        bool           head  = false;
        if (want_logits && lrows > 0) {
            for (int64_t r = lrows == 1 ? take - 1 : 0; r < take && !head; ++r) head = output_of[size_t(done + r)] >= 0;
        }
        unsigned       flags = take < prog->rows ? unsigned(take) << 4 : 0u;
        if (!head) {
            flags |= 1u;  // skip-head: no logits wanted from this chunk
        }
        // Debug (FLAGOS_HEXAGON_SELFTEST=N): on each device's first real chunk, launch it N extra times from a
        // snapshot of the states (restored before each launch) and log the result hashes: equal hashes = the launch is
        // repeatable within the process.
        static const int selftest = std::getenv("FLAGOS_HEXAGON_SELFTEST") ? std::atoi(std::getenv("FLAGOS_HEXAGON_SELFTEST")) : 0;
        static bool selftested[HEXAGON_MAX_DEVICES] = {};
        if (selftest > 0 && !selftested[d.index] && g_cks_file != nullptr) {
            selftested[d.index] = true;
            std::map<std::string, std::vector<char>> snap;
            for (const auto & kv : d.states) {
                if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 1);
                snap[kv.first].assign(static_cast<char *>(kv.second.base), static_cast<char *>(kv.second.base) + kv.second.size);
                if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 0);
            }
            for (int t = 0; t < selftest; ++t) {
                for (const auto & kv : d.states) {
                    if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 1);
                    std::memcpy(kv.second.base, snap[kv.first].data(), kv.second.size);
                    if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 0);
                }
                if (fm_launch(d, *prog, flags) != FLAGOS_CORE_STATUS_SUCCESS) {
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                std::fprintf(g_cks_file, "SELF dev %d prog %u try %d in %016llx out %016llx\n", d.index, prog->id, t,
                             (unsigned long long) cks(in.buf.base, in.nbytes), (unsigned long long) cks(out.buf.base, out.nbytes));
                std::fflush(g_cks_file);
            }
            for (const auto & kv : d.states) {  // back to the snapshot for the real launch below
                if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 1);
                std::memcpy(kv.second.base, snap[kv.first].data(), kv.second.size);
                if (d.dsp) g_fmh.set_host_access(d.index, kv.second.base, 0);
            }
        }
        const uint64_t in_cks = g_cks >= 1 ? cks(in.buf.base, in.nbytes) : 0;
        if (g_cks_file != nullptr) {
            std::fprintf(g_cks_file, "LAUNCH dev %d prog %u flags %x len %lld\n", d.index, prog->id, flags,
                         (long long) d.length);
            std::fflush(g_cks_file);
        }
        const enum flagos_core_status st = fm_launch(d, *prog, flags);
        if (st != FLAGOS_CORE_STATUS_SUCCESS) {
            return st;
        }
        if (g_cks >= 1) {
            if (g_cks_file != nullptr) {
                std::fprintf(g_cks_file, "CKS %lld dev %d prog %u flags %x len %lld take %lld in %016llx out %016llx\n",
                             g_cks_seq++, d.index, prog->id, flags, (long long) d.length, (long long) take,
                             (unsigned long long) in_cks, (unsigned long long) cks(out.buf.base, out.nbytes));
                std::fflush(g_cks_file);
            }
        }
        if (out.name == "logits") {
            if (head) {  // the output rows' logits, at their output index
                const size_t row_bytes = out.nbytes / size_t(lrows);
                if (g_logits_row_bytes == 0) {
                    g_logits_row_bytes = row_bytes;
                    g_logits.assign(size_t(plan.output->ne[1]) * row_bytes, 0);
                }
                for (int64_t r = lrows == 1 ? take - 1 : 0; r < take; ++r) {
                    const int64_t k = output_of[size_t(done + r)];
                    if (k >= 0) {
                        std::memcpy(g_logits.data() + k * row_bytes,
                                    static_cast<const char *>(out.buf.base) + (lrows == 1 ? 0 : r) * row_bytes, row_bytes);
                        ++g_logits_rows;
                    }
                }
            }
        } else {  // hidden rows [take][hidden] -> llama.cpp's output [hidden, n] at column done
            const size_t row_out = size_t(plan.output->nb[1]);
            for (int64_t r = 0; r < take; ++r) {
                std::memcpy(static_cast<char *>(plan.output->data) + (done + r) * row_out,
                            static_cast<const char *>(out.buf.base) + r * row_out, row_out);
            }
        }
        done += take;
        d.length += take;
    }
    if (returns_logits && done == n && g_logits_rows != plan.output->ne[1]) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: logits for %lld of %lld output rows (a one-row program's row is its chunk's "
                       "last; build with --all-logits)\n", d.index, (long long) g_logits_rows,
                       (long long) plan.output->ne[1]);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    if (returns_logits && std::strcmp(plan.output->name, llama_name::RESULT_OUTPUT) == 0) {  // the head on this device too
        const size_t bytes = std::min(g_logits_row_bytes, size_t(plan.output->ne[0]) * sizeof(float));
        for (int64_t k = 0; k < plan.output->ne[1]; ++k) {
            std::memcpy(static_cast<char *>(plan.output->data) + k * plan.output->nb[1],
                        g_logits.data() + k * g_logits_row_bytes, bytes);
        }
    }
    if (done != n) {  // the planner could not place all rows (past the programs' KV capacity): no partial result
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %lld of %lld rows planned at KV position %d (capacity %lld)\n", d.index,
                       (long long) done, (long long) n, pos, (long long) d.capacity);
        return FLAGOS_CORE_STATUS_FAILED;
    }
    // Debug (FLAGOS_HEXAGON_DUMP_STATE=<prefix>): the part's states after the first multi-token call, for comparing
    // their layout with llama.cpp's cache_r/cache_s/cache_k/cache_v.
    static const char * dump = std::getenv("FLAGOS_HEXAGON_DUMP_STATE");
    if (dump != nullptr && n > 2) {  // not llama.cpp's 2-token warmup
        static bool dumped[HEXAGON_MAX_DEVICES] = {};
        if (!dumped[d.index]) {
            dumped[d.index] = true;
            for (const auto & kv : d.states) {
                if (d.dsp) {
                    g_fmh.set_host_access(d.index, kv.second.base, 1);
                }
                const std::string path = std::string(dump) + ".dev" + std::to_string(d.index) + "." + kv.first + ".bin";
                if (FILE * f = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(kv.second.base, 1, kv.second.size, f);
                    std::fclose(f);
                }
                if (d.dsp) {
                    g_fmh.set_host_access(d.index, kv.second.base, 0);
                }
            }
            GGML_LOG_INFO("FlagOS Hexagon:%d: states dumped to %s.dev%d.* at length %lld\n", d.index, dump, d.index,
                          (long long) d.length);
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_stream_create(void *, void *, void ** out) {
    *out = reinterpret_cast<void *>(uintptr_t(1));
    return FLAGOS_CORE_STATUS_SUCCESS;
}

void rt_stream_destroy(void *, void *) {}

enum flagos_core_status rt_stream_synchronize(void *, void *) {
    return FLAGOS_CORE_STATUS_SUCCESS;
}

//
// Op library (FLAGOS_HEXAGON_OPLIB)
//

bool oplib_load(hexagon_device & d, const std::string & dir) {
    FILE * f = std::fopen((dir + "/oplib.txt").c_str(), "r");
    if (f == nullptr) {
        GGML_LOG_ERROR("FlagOS Hexagon:%d: %s/oplib.txt: cannot open\n", d.index, dir.c_str());
        return false;
    }
    char line[1024];
    bool ok = true;
    while (ok && std::fgets(line, sizeof(line), f) != nullptr) {
        std::vector<std::string> w;
        for (char * tok = std::strtok(line, " \t\r\n"); tok != nullptr; tok = std::strtok(nullptr, " \t\r\n")) {
            w.emplace_back(tok);
        }
        if (w.empty()) {
            continue;
        }
        if (w[0] == "program" && w.size() >= 6) {
            oplib_prog pr;
            pr.id = unsigned(std::strtoul(w[1].c_str(), nullptr, 10));
            pr.op = w[2];
            for (const std::string & t : split_list(w[3].c_str())) {
                pr.types.push_back(t);
            }
            for (size_t i = 4; i + 2 < w.size(); ++i) {
                pr.ne.push_back(std::strtoll(w[i].c_str(), nullptr, 10));
            }
            const std::string & eps = w[w.size() - 2];
            pr.has_eps              = eps != "-";
            pr.eps                  = pr.has_eps ? std::strtof(eps.c_str(), nullptr) : 0.0f;
            d.oplib_progs.push_back(pr);
        } else if (w[0] == "arg" && w.size() >= 4 && !d.oplib_progs.empty()) {
            oplib_arg a;
            a.name  = w[1];
            a.kind  = w[2];
            a.bytes = w[3] == "-" ? 0 : size_t(std::strtoull(w[3].c_str(), nullptr, 10));
            a.file  = w.size() >= 5 ? dir + "/" + w[4] : std::string();
            d.oplib_progs.back().args.push_back(a);
        } else {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: oplib.txt: unknown record %s\n", d.index, w[0].c_str());
            ok = false;
        }
    }
    std::fclose(f);
    for (oplib_prog & pr : d.oplib_progs) {
        for (oplib_arg & a : pr.args) {
            size_t bytes = a.bytes;
            if (a.kind == "g") {
                bytes = size_t(pr.ne.empty() ? 0 : pr.ne[0]) * sizeof(float);
            } else if (a.kind != "rdata" && a.kind != "scratch") {
                continue;
            }
            if (!ok || bytes == 0) {
                ok = ok && bytes != 0;
                break;
            }
            a.buf.size = (bytes + 4095) & ~size_t(4095);
            if (fmh_alloc_once(d.index, a.buf.size, &a.buf.fd, &a.buf.base) != 0) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: op library program %u: %s of %zu bytes failed\n", d.index, pr.id,
                               a.name.c_str(), a.buf.size);
                ok = false;
                break;
            }
            d.allocated += a.buf.size;
            std::memset(a.buf.base, 0, a.buf.size);
            if (a.kind == "g") {
                for (size_t i = 0; i < bytes / sizeof(float); ++i) {
                    static_cast<float *>(a.buf.base)[i] = 1.0f;
                }
            } else if (!a.file.empty()) {
                FILE * rf = std::fopen(a.file.c_str(), "rb");
                const size_t got = rf != nullptr ? std::fread(a.buf.base, 1, bytes, rf) : 0;
                if (rf != nullptr) {
                    std::fclose(rf);
                }
                if (got != bytes) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: %s: %zu of %zu bytes\n", d.index, a.file.c_str(), got, bytes);
                    ok = false;
                    break;
                }
            }
        }
    }
    if (ok) {
        GGML_LOG_INFO("FlagOS Hexagon:%d: op library %s: %zu programs\n", d.index, dir.c_str(), d.oplib_progs.size());
    }
    return ok && !d.oplib_progs.empty();
}

bool oplib_type_is(const std::string & name, ggml_type t) {
    return strcasecmp(name.c_str(), ggml_type_name(t)) == 0;
}

bool oplib_ne_is(const ggml_tensor * t, std::initializer_list<int64_t> ne) {
    int i = 0;
    for (int64_t n : ne) {
        if (t->ne[i++] != n) {
            return false;
        }
    }
    for (; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] != 1) {
            return false;
        }
    }
    return true;
}

// A tensor an op library program can take: contiguous, and in one of this provider's dmabufs once allocated.
bool oplib_tensor_ok(const hexagon_device & d, const ggml_tensor * t) {
    if (t == nullptr || !ggml_is_contiguous(t)) {
        return false;
    }
    const ggml_backend_buffer_t b = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    return b == nullptr || b->buft == &d.core_dev.buffer_type;
}

// The program for exactly this op (type, shape, eps; no broadcast, no views across buffers), else nullptr.
// d: the device holding the op library; bufs: the device whose buffers the tensors must be in (default d).
const oplib_prog * oplib_match(const hexagon_device & d, const ggml_tensor * op, const hexagon_device * bufs = nullptr) {
    const hexagon_device & bd = bufs != nullptr ? *bufs : d;
    const ggml_tensor *    a  = op->src[0];
    const ggml_tensor *    b  = op->src[1];
    if (a == nullptr || !oplib_tensor_ok(bd, op) || !oplib_tensor_ok(bd, a) || (b != nullptr && !oplib_tensor_ok(bd, b))) {
        return nullptr;
    }
    for (const oplib_prog & pr : d.oplib_progs) {
        const auto & ne = pr.ne;
        switch (op->op) {
            case GGML_OP_RMS_NORM: {
                float eps = 0.0f;
                std::memcpy(&eps, op->op_params, sizeof(eps));
                if (pr.op == "RMS_NORM" && ne.size() == 4 && pr.has_eps && eps == pr.eps && a->type == GGML_TYPE_F32 &&
                    op->type == GGML_TYPE_F32 && oplib_ne_is(a, { ne[0], ne[1], ne[2], ne[3] })) {
                    return &pr;
                }
                break;
            }
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && pr.op == "UNARY_SILU" && ne.size() == 4 &&
                    a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    oplib_ne_is(a, { ne[0], ne[1], ne[2], ne[3] })) {
                    return &pr;
                }
                break;
            case GGML_OP_ADD:
            case GGML_OP_MUL:
                if (pr.op == ggml_op_name(op->op) && ne.size() == 4 && b != nullptr && a->type == GGML_TYPE_F32 &&
                    b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    oplib_ne_is(a, { ne[0], ne[1], ne[2], ne[3] }) && oplib_ne_is(b, { ne[0], ne[1], ne[2], ne[3] })) {
                    return &pr;
                }
                break;
            case GGML_OP_MUL_MAT:  // ne: m (weight rows), n (activation rows), k
                if (pr.op == "MUL_MAT" && ne.size() == 3 && pr.types.size() == 2 && b != nullptr &&
                    oplib_type_is(pr.types[0], a->type) && oplib_type_is(pr.types[1], b->type) &&
                    op->type == GGML_TYPE_F32 && oplib_ne_is(a, { ne[2], ne[0] }) && oplib_ne_is(b, { ne[2], ne[1] })) {
                    return &pr;
                }
                break;
            case GGML_OP_GET_ROWS:  // ne: row length, rows, ids
                if (pr.op == "GET_ROWS" && ne.size() == 3 && pr.types.size() == 2 && b != nullptr &&
                    oplib_type_is(pr.types[0], a->type) && b->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                    oplib_ne_is(a, { ne[0], ne[1] }) && oplib_ne_is(b, { ne[2] })) {
                    return &pr;
                }
                break;
            default:
                break;
        }
    }
    return nullptr;
}

// (dmabuf fd, offset) of a tensor in one of the provider's buffers.
bool oplib_locate(const ggml_tensor * t, int * fd, unsigned long long * off, const hexagon_buffer ** buf = nullptr) {
    const char * p  = static_cast<const char *>(t->data);
    auto         it = g_live.upper_bound(p);
    if (p == nullptr || it == g_live.begin()) {
        return false;
    }
    --it;
    const hexagon_buffer * b = it->second;
    if (b->fd < 0 || p + ggml_nbytes(t) > it->first + b->size) {
        return false;
    }
    *fd  = b->fd;
    *off = (unsigned long long) (p - it->first);
    if (buf != nullptr) {
        *buf = b;
    }
    return true;
}

enum flagos_core_status oplib_replay(hexagon_device & d, const hexagon_plan & plan) {
    const int run = d.oplib ? d.index : (g_oplib_dev != nullptr ? g_oplib_dev->index : -1);
    if (run < 0) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    for (const auto & step : plan.oplib_steps) {
        const oplib_prog * pr = step.first;
        ggml_tensor *      op = step.second;
        std::vector<int>                fds;
        std::vector<unsigned long long> offsets;
        for (const oplib_arg & a : pr->args) {
            const ggml_tensor * t = nullptr;
            const bool mm = op->op == GGML_OP_MUL_MAT;  // w = the weight (src0), x = the activations (src1)
            if (a.kind == "y") {
                t = op;
            } else if (a.kind == "w" || a.kind == "t" || (a.kind == "x" && !mm)) {
                t = op->src[0];
            } else if (a.kind == "z" || a.kind == "ids" || (a.kind == "x" && mm)) {
                t = op->src[1];
            }
            int                fd  = a.buf.fd;
            unsigned long long off = 0;
            const hexagon_buffer * hb = nullptr;
            if (t != nullptr && !oplib_locate(t, &fd, &off, &hb)) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: %s (%s of program %u) is not in a cDSP buffer\n", d.index, t->name,
                               a.name.c_str(), pr->id);
                return FLAGOS_CORE_STATUS_FAILED;
            }
            if (hb != nullptr && hb->owner != run &&
                g_oplib_imported.count(static_cast<const char *>(hb->base)) == 0) {  // a model device's buffer
                if (g_fmh.import(run, hb->fd, hb->base, hb->size) != 0) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: mapping %s into the op library's session %d failed\n", d.index,
                                   t->name, run);
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                g_oplib_imported.insert(static_cast<const char *>(hb->base));
            }
            if (fd < 0) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: program %u argument %s (%s) has no buffer\n", d.index, pr->id,
                               a.name.c_str(), a.kind.c_str());
                return FLAGOS_CORE_STATUS_FAILED;
            }
            fds.push_back(fd);
            offsets.push_back(off);
        }
        int                entry   = 0;
        unsigned long long dsp_us  = 0;
        double             host_us = 0;
        const int rc = g_fmh.launch_program(run, pr->id, int(fds.size()), fds.data(), offsets.data(), &entry, &dsp_us,
                                            &host_us);
        if (rc != 0 || entry != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: op library program %u (%s) launch failed (rc %d, entry %d)\n", d.index,
                           pr->id, pr->op.c_str(), rc, entry);
            return FLAGOS_CORE_STATUS_FAILED;
        }
        if (g_trace) {
            GGML_LOG_INFO("FlagOS Hexagon:%d: %s -> program %u, DSP %llu us\n", d.index, op->name, pr->id, dsp_us);
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// The device's FlagMega part is bound to a loaded model: ggml allocated (placed) its weights, or, without placement,
// llama.cpp's loader wrote them into the part's rdata.
bool model_bound(const hexagon_device & d) {
    for (const auto & c : d.chunks) {
        if (c.weights && c.buf.base != nullptr) {
            return true;
        }
    }
    for (const auto & kv : d.slots) {
        if (kv.second.filled > 0) {
            return true;
        }
    }
    return false;
}

// A weight of any FlagMega part, by GGUF name (a size mismatch is refused, with its reason, at placement), that is
// or would be in this device's buffers: llama.cpp's weight buffer selection asks with the weight in a buffer of the
// candidate type. A part weight llama.cpp keeps elsewhere (-ngl 0: in host memory) is not the device's.
bool part_weight(const hexagon_device & d, const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t == nullptr || t->name[0] == '\0' || (t->buffer != nullptr && t->buffer->buft != &d.core_dev.buffer_type)) {
        return false;
    }
    for (int i = 0; i < g_count; ++i) {
        if (g_devices[i].slots.count(t->name) != 0) {
            return true;
        }
    }
    return false;
}

// The support contract. The device runs whole graphs of the model its FlagMega part was built from, nothing else:
//  - an op reading one of the parts' weights: yes. llama.cpp's weight buffer selection asks with such ops, a yes puts
//    the weight on the device (placement then checks the model and the layer split, with its reasons), and from then
//    on the device is loading that model (model_seen).
//  - the model loaded or being loaded (model_seen, or its weights placed): every op. The scheduler then hands the
//    device its whole layer range as one graph, and plan_build refuses (fail-closed) a graph the part's programs do
//    not cover. Every op also in a dry run (common_fit): its KV and state views sit in the device's buffers, and the
//    scheduler aborts on a tensor in a buffer whose device refuses its op.
//  - any other op (no model: test-backend-ops, another model's graph): no. Claiming it would hand the device a graph
//    it cannot run (test-backend-ops before this contract: every case claimed, every case failed).
// A tensor in another FlagOS Hexagon device's buffer. Every device accepts host buffers (accepts_host_buffers), and the
// devices' dmabufs are host buffers, so without this check ggml-sched gives the first device ops whose weights (or KV
// views) another device holds: llama-bench's graphs then reached part 0 with a piece of layer 10.
bool foreign_tensor(const hexagon_device & d, const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t == nullptr || t->buffer == nullptr || t->buffer->buft == &d.core_dev.buffer_type ||
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        (t->name[0] != '\0' && d.slots.count(t->name) != 0)) {  // one of this part's weights held by another device
        return false;                                              // (the tied LM head reads part 0's token_embd)
    }
    return true;  // a weight or cache in another device's (or the CPU's) buffer
}

// A weight probe for the part's layer range: blk.<il>.* with il in the part's layers, or a weight outside the layers
// (output_norm) for the last part. FlagMega folds some weights (the layers' attn_norm) into derived constants, so
// they are no part weights by name, but they belong to the part's layers: refusing them left them in a CPU buffer
// when llama.cpp asked before any part weight (llama-bench, no common_fit dry run), and the scheduler then ran the
// op on another device.
bool part_layer_weight(const hexagon_device & d, const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t == nullptr || t->name[0] == '\0' || t->buffer == nullptr || t->buffer->buft != &d.core_dev.buffer_type) {
        return false;  // (llama.cpp probes with the weight in a 0-byte buffer of the candidate type, usage any)
    }
    int lo = INT32_MAX, hi = -1;
    for (const auto & kv : d.slots) {
        const int il = layer_of(kv.first);
        if (il >= 0) {
            lo = std::min(lo, il);
            hi = std::max(hi, il);
        }
    }
    const int il = layer_of(t->name);
    if (il >= 0) {
        return il >= lo && il <= hi;
    }
    return d.index + 1 == g_count && is_output_weight(t->name);
}

// Some of the part's weight chunks allocated by ggml, others not: llama.cpp keeps part of the part's layers on another
// backend (-ngl 0 with token_embd overridden to this device, or a split llama.cpp chose itself). The part cannot run;
// the device claims nothing, so the scheduler leaves every op (including those reading the weights it holds, which
// are host-visible) to the CPU instead of handing the device pieces its compute buffer was never reserved for.
bool part_incomplete(hexagon_device & d) {
    if (!g_place) {
        return false;
    }
    size_t have = 0, miss = 0;
    for (const auto & c : d.chunks) {
        have += (c.weights && c.buf.base != nullptr) ? 1 : 0;
        miss += (c.weights && c.buf.base == nullptr) ? 1 : 0;
    }
    if (have == 0 || miss == 0) {
        return false;
    }
    if (!d.incomplete_logged) {
        d.incomplete_logged = true;
        GGML_LOG_WARN("FlagOS Hexagon:%d: only %zu of %zu weight chunks of FlagMega part %s are on this device (llama.cpp "
                      "keeps the other layers elsewhere, e.g. -ngl 0): the device runs nothing, use -ngl 99 to run the "
                      "part\n", d.index, have, have + miss, d.part.c_str());
    }
    return true;
}

bool rt_supports_op(void * p, const ggml_tensor * op) {
    hexagon_device * d = dev_of(p);
    if (d->oplib) {  // an op library device: exactly the ops it has a program for
        return oplib_match(*d, op) != nullptr;
    }
    if (d->programs.empty() || part_incomplete(*d)) {
        return false;
    }
    if (foreign_tensor(*d, op)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (foreign_tensor(*d, op->src[i])) {
            return false;
        }
    }
    if (d->model_seen || model_bound(*d)) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (part_weight(*d, op->src[i]) || part_layer_weight(*d, op->src[i])) {
            d->model_seen = true;
            return true;
        }
    }
    // no model here (yet): the op library's single ops, when one is loaded (FLAGOS_HEXAGON_OPLIB with PARTS)
    return g_oplib_dev != nullptr && !d->model_seen && !model_bound(*d) && oplib_match(*g_oplib_dev, op, d) != nullptr;
}

void * rt_plan_create(void *) {
    return new hexagon_plan();
}

void rt_plan_destroy(void *, void * plan) {
    delete static_cast<hexagon_plan *>(plan);
}

void rt_plan_reset(void *, void * plan) {
    *static_cast<hexagon_plan *>(plan) = {};
}

bool rt_plan_build(void * p, void * plan_opaque, ggml_cgraph * g, bool, flagos_core_plan_summary * out) {
    hexagon_device * d    = dev_of(p);
    auto *           plan = static_cast<hexagon_plan *>(plan_opaque);
    const int        n    = ggml_graph_n_nodes(g);
    *plan                 = {};  // a rebuild replaces the whole plan (one device alternates graph kinds)
    // one launch per node; every node must have its program: an op library device, or a model device no model uses
    // yet with the op library in its own session
    const hexagon_device * od = d->oplib ? d : (g_oplib_dev != nullptr && !d->model_seen && !model_bound(*d) ? g_oplib_dev : nullptr);
    if (od != nullptr) {
        for (int i = 0; i < n; ++i) {
            ggml_tensor * t = ggml_graph_node(g, i);
            if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) {
                continue;
            }
            const oplib_prog * pr = oplib_match(*od, t, d);
            if (pr == nullptr) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: no op library program for %s (%s)\n", d->index, t->name,
                               ggml_op_desc(t));
                return false;
            }
            plan->oplib_steps.emplace_back(pr, t);
        }
        plan->graph         = g;
        plan->n_nodes       = n;
        plan->device        = d;
        out->n_steps        = plan->oplib_steps.empty() ? 0 : 1;
        out->workspace_size = 0;
        out->has_names      = false;
        return true;
    }
    if (g_trace) {
        std::map<std::string, int> ops;
        int64_t                    n_tokens = 0;
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * t = ggml_graph_node(g, i);
            ops[ggml_op_name(t->op)]++;
            if (t->op == GGML_OP_RMS_NORM && n_tokens == 0) {
                n_tokens = t->ne[1];
            }
        }
        std::string summary;
        for (const auto & kv : ops) {
            summary += kv.first + ":" + std::to_string(kv.second) + " ";
        }
        GGML_LOG_INFO("FlagOS Hexagon:%d: plan %d nodes, n_tokens %lld, first %s, last %s | %s\n", d->index, n,
                      (long long) n_tokens, n > 0 ? ggml_graph_node(g, 0)->name : "-",
                      n > 0 ? ggml_graph_node(g, n - 1)->name : "-", summary.c_str());
    }
    if (g_verify && !d->slots.empty()) {
        static bool verified[HEXAGON_MAX_DEVICES] = {};
        if (!verified[d->index]) {
            verified[d->index] = true;
            verify_part(*d);
        }
    }
    plan->graph   = g;
    plan->n_nodes = n;
    plan->device  = d;
    if (!d->programs.empty() && !d->weights_checked) {
        if (!check_weights(*d)) {
            return false;
        }
        d->weights_checked = true;
    }
    plan->fm      = !d->programs.empty() && fm_bind(*d, *plan);
    if (!plan->fm) {  // fail-closed: a graph this part's FlagMega programs do not cover
        GGML_LOG_ERROR("FlagOS Hexagon:%d: refused a graph of %d nodes (%s .. %s): FlagMega part %s runs its whole layer "
                       "range as one graph; llama.cpp gave it %s\n", d->index, n, n > 0 ? ggml_graph_node(g, 0)->name : "-",
                       n > 0 ? ggml_graph_node(g, n - 1)->name : "-", d->part.c_str(),
                       n < 8 ? "a piece of it (part of the range went to another backend: GGML_SCHED_DEBUG=2 shows the "
                               "splits)" : "a graph it does not recognize");
        return false;
    }
    out->n_steps        = 1;
    out->workspace_size = 0;
    out->has_names      = false;
    return true;
}

// CPU wake-up latency hold for the length of one replay (FLAGOS_HEXAGON_CPU_LATENCY_US, default 0; "off": none).
// A launch blocks the calling thread on the DSP for 18-28 ms (decode); from a deep idle state the CPU then answers
// the DSP late. 9075, W4A16 4K, 47 decode tokens: without 71.31 / 74.06 ms/token (RPC beyond the DSP time 0.8 or
// 1.7 ms per launch), with 0 70.89 / 70.84 (0.4 ms); prefill unchanged. Held only inside a replay, so an idle server
// lets the CPUs sleep (FlagMega's FLAGMEGA_HEXAGON_CPU_LATENCY_US holds it for the whole session).
struct cpu_latency_hold {
    int fd = -1;
    cpu_latency_hold() {
        static const char * env = std::getenv("FLAGOS_HEXAGON_CPU_LATENCY_US");
        if (env != nullptr && std::strcmp(env, "off") == 0) {
            return;
        }
        const int32_t us = env != nullptr ? int32_t(std::atoi(env)) : 0;
        fd = open("/dev/cpu_dma_latency", O_WRONLY | O_CLOEXEC);
        if (fd >= 0 && write(fd, &us, sizeof(us)) != ssize_t(sizeof(us))) {
            close(fd);
            fd = -1;
        }
    }
    ~cpu_latency_hold() {
        if (fd >= 0) {
            close(fd);
        }
    }
};

enum flagos_core_status rt_replay(void *, void *, void * plan_opaque, size_t first, size_t count, void *, void *,
                                  size_t, uint32_t) {
    auto * plan = static_cast<hexagon_plan *>(plan_opaque);
    if (first != 0 || count == 0 || plan->graph == nullptr) {
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (!plan->oplib_steps.empty()) {
        return oplib_replay(*plan->device, *plan);
    }
    if (plan->fm) {
        // TRACE: a replay's wall time and the time since the previous replay ended (llama.cpp's share between them).
        static std::chrono::steady_clock::time_point prev_end;
        const auto t0 = std::chrono::steady_clock::now();
        enum flagos_core_status st;
        {
            const cpu_latency_hold hold;
            st = fm_replay(*plan->device, *plan);
        }
        if (g_trace) {
            const auto   t1  = std::chrono::steady_clock::now();
            const double gap = prev_end.time_since_epoch().count() == 0
                                   ? 0.0
                                   : std::chrono::duration<double, std::milli>(t0 - prev_end).count();
            GGML_LOG_INFO("FlagOS Hexagon:%d: replay %.2f ms, %.2f ms since previous replay\n", plan->device->index,
                          std::chrono::duration<double, std::milli>(t1 - t0).count(), gap);
            prev_end = t1;
        }
        return st;
    }
    return FLAGOS_CORE_STATUS_FAILED;  // plan_build refuses graphs without a FlagMega program
}

// A weight two parts were built with (Qwen3.5's tied token_embd: part 0's embedding, the last part's LM head) is one
// ggml tensor in one buffer, mapped into both sessions (rt_tensors_placed). The LM head lays it out in FlagMega's
// panels in place, which the other session's layout table cannot know: the embedding part must read the panels
// (its programs honor embedding-panels/v1; launch flag bit 2 then) and the LM head part warms first. Refused: a
// shared weight neither part reads that way, or the weight in its own chunk of each part (one buffer for both).
bool resolve_shared_weights() {
    for (int i = 0; i < g_count; ++i) {
        hexagon_device & d = g_devices[i];
        for (const auto & kv : d.slots) {
            for (int k = 0; k < g_count; ++k) {
                if (k == i || g_devices[k].slots.count(kv.first) == 0) {
                    continue;
                }
                const bool reads_panels = !d.programs.empty() &&
                    std::all_of(d.programs.begin(), d.programs.end(), [](const fm_program & p) { return p.embedding_panels; });
                const bool other_reads  = !g_devices[k].programs.empty() &&
                    std::all_of(g_devices[k].programs.begin(), g_devices[k].programs.end(),
                                [](const fm_program & p) { return p.embedding_panels; });
                if (reads_panels == other_reads) {
                    GGML_LOG_ERROR("FlagOS Hexagon: %s is in FlagMega parts %d and %d, and %s of them reads it as the "
                                   "other's panels (embedding-panels/v1): rebuild part 0 with a FlagMega that declares "
                                   "embedding-panels/v1\n", kv.first.c_str(), i, k, reads_panels ? "both" : "neither");
                    return false;
                }
                d.embedding_reader = d.embedding_reader || reads_panels;
            }
        }
        if (d.embedding_reader) {
            GGML_LOG_INFO("FlagOS Hexagon:%d: reads a weight shared with another part in that part's panel layout\n", i);
        }
    }
    return true;
}

bool hexagon_probe_impl(ggml_backend_reg_t owner_reg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_probed) {
        return g_count > 0;
    }
    g_probed = true;
    if (env_on("FLAGOS_HEXAGON_DISABLE")) {
        return false;
    }
    g_trace = env_on("FLAGOS_HEXAGON_TRACE");
    for (const char * old : { "FLAGOS_HEXAGON_PLACE", "FLAGOS_HEXAGON_PLACE_KV", "FLAGOS_HEXAGON_PLACE_GDN",
                              "FLAGOS_HEXAGON_CHUNKS", "FLAGOS_HEXAGON_EXEC", "FLAGOS_HEXAGON_NO_EXEC",
                              "FLAGOS_HEXAGON_STATE_VIEWS", "FLAGOS_HEXAGON_HOST_LLAMA_BUFFERS" }) {
        if (std::getenv(old) != nullptr) {
            GGML_LOG_WARN("FlagOS Hexagon: %s is no longer used (FlagMega parts always run with ggml-owned weights and "
                          "states)\n", old);
        }
    }

    const char * n_env = std::getenv("FLAGOS_HEXAGON_DEVICES");
    int          count = n_env != nullptr ? std::atoi(n_env) : 3;
    if (count < 1 || count > HEXAGON_MAX_DEVICES) {
        count = 3;
    }
    g_verify = env_on("FLAGOS_HEXAGON_VERIFY_RDATA");
    const std::vector<std::string> libs  = split_list(std::getenv("FLAGOS_HEXAGON_LIBS"));
    const std::vector<std::string> parts = split_list(std::getenv("FLAGOS_HEXAGON_PARTS"));
    const char * const             oplib = std::getenv("FLAGOS_HEXAGON_OPLIB");
    std::vector<std::string>       oplib_libs;
    if (parts.empty() && oplib != nullptr && *oplib != '\0') {
        // One device, one session, running the op library's single-op programs (no model).
        count      = 1;
        oplib_libs = { std::string(oplib) + "/libflagmega_oplib.so" };
        if (!fmh_load()) {
            GGML_LOG_WARN("FlagOS Hexagon: the FlagMega host library lacks a required symbol\n");
            return false;
        }
    } else if (parts.empty()) {
        GGML_LOG_INFO("FlagOS Hexagon: neither FLAGOS_HEXAGON_PARTS (FlagMega model parts) nor FLAGOS_HEXAGON_OPLIB "
                      "(a FlagMega op library) set: no devices\n");
        return false;
    }
    if (oplib_libs.empty() && (int) parts.size() != count) {
        GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_PARTS lists %zu parts for %d devices\n", parts.size(), count);
        return false;
    }
    const bool                     dsp  = !libs.empty() || !oplib_libs.empty();
    if (!parts.empty() && !dsp) {
        GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_PARTS needs FLAGOS_HEXAGON_LIBS (FlagMega runs on the cDSP)\n");
        return false;
    }
    g_place = !parts.empty();
    if (dsp && oplib_libs.empty()) {
        if ((int) libs.size() != count) {
            GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_LIBS lists %zu libraries for %d devices\n", libs.size(), count);
            return false;
        }
        if (!fmh_load()) {
            GGML_LOG_WARN("FlagOS Hexagon: the FlagMega host library lacks a required symbol\n");
            return false;
        }
        if (!parts.empty() && !fmr_load()) {
            return false;
        }
    }

    for (int i = 0; i < count; ++i) {
        hexagon_device & d = g_devices[i];
        d.index            = i;
        d.dsp              = dsp;
        if (dsp) {
            d.library  = oplib_libs.empty() ? libs[i] : oplib_libs[0];
            int loader = 0;
            const int rc = g_fmh.open(i, d.library.c_str(), HEXAGON_STACK_BYTES, &loader);
            if (rc != 0) {
                char text[256] = {};
                g_fmh.loader_error(i, text, sizeof(text));
                GGML_LOG_WARN("FlagOS Hexagon:%d: session open failed (%d, loader %d: %s) for %s\n", i, rc, loader, text,
                              d.library.c_str());
                for (int j = 0; j < i; ++j) {
                    g_fmh.close(j);
                }
                return false;
            }
        }
        if (!oplib_libs.empty()) {
            d.oplib = true;
            if (!oplib_load(d, oplib)) {
                g_fmh.close(i);
                return false;
            }
        }
        if (!parts.empty()) {
            d.part = parts[i];
            if (!load_part(d)) {
                return false;
            }
            if (!load_programs(d)) {
                return false;
            }
        }
        flagos_core_device_context & cd = d.core_dev;
        cd.name                         = "FlagOS:Hexagon:" + std::to_string(i);
        cd.description                  = d.oplib ? "Qualcomm Hexagon cDSP session (FlagMega op library)"
                                          : dsp     ? "Qualcomm Hexagon cDSP session (FlagMega)"
                                                    : "Hexagon provider, host memory";
        cd.buft_name                    = "FlagOS:Hexagon:" + std::to_string(i);
        cd.log_prefix                   = "FlagOS Hexagon";
        cd.ordinal                      = uint32_t(i);
        cd.n_tiles                      = 1;
        cd.dev_type                     = GGML_BACKEND_DEVICE_TYPE_IGPU;
        cd.buffer_alignment             = HEXAGON_ALIGNMENT;
        std::memcpy(&cd.backend_guid, &k_backend_guid, sizeof(k_backend_guid));
        cd.mem_caps  = { /* .mmap_support = */ false, /* .buffer_from_host_ptr = */ false,
                         /* .accepts_host_buffers = */ true };
        cd.exec_caps = { /* .replay_is_synchronous = */ true,
                         /* .serialize_runs = */ true,
                         /* .async_ggml_cap = */ false,
                         /* .host_buffer_cap = */ false,
                         /* .events_cap = */ false,
                         /* .fast_async_host_input_cap = */ false,
                         /* .require_step_counters_for_stats = */ false };
        cd.provider_ctx = &d;
        cd.plugin_dev   = &d;

        flagos_core_runtime_ops & rt = cd.ops;
        rt                           = {};
        rt.device_memory             = rt_device_memory;
        rt.buffer_alloc              = rt_buffer_alloc;
        rt.buffer_free               = rt_buffer_free;
        rt.buffer_base               = rt_buffer_base;
        rt.buffer_clear              = rt_buffer_clear;
        rt.mem_write                 = rt_mem_write;
        rt.mem_read                  = rt_mem_read;
        rt.mem_fill                  = rt_mem_fill;
        rt.mem_copy_d2d              = rt_mem_copy_d2d;
        if (!d.slots.empty()) {
            rt.tensor_set        = rt_tensor_set;
            rt.tensor_get        = rt_tensor_get;
            rt.tensor_fill       = rt_tensor_fill;
            rt.tensor_layout     = rt_tensor_layout;
            rt.tensor_alloc_size = rt_tensor_alloc_size;
        }
        if (g_place) {
            rt.buffer_max_size = rt_buffer_max_size;
            rt.place_tensors   = rt_place_tensors;
            rt.tensors_placed  = rt_tensors_placed;
        }
        rt.stream_create             = rt_stream_create;
        rt.stream_destroy            = rt_stream_destroy;
        rt.stream_synchronize        = rt_stream_synchronize;
        rt.supports_op               = rt_supports_op;
        rt.plan_create               = rt_plan_create;
        rt.plan_destroy              = rt_plan_destroy;
        rt.plan_reset                = rt_plan_reset;
        rt.plan_build                = rt_plan_build;
        rt.replay                    = rt_replay;
        if (g_trace) {
            GGML_LOG_INFO("FlagOS Hexagon:%d: core device init\n", i);
        }
        if (!flagos_core_device_init(&cd, owner_reg)) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: core device init failed\n", i);
            return false;
        }
    }
    g_count = count;
    if (!parts.empty() && !resolve_shared_weights()) {
        return false;
    }
    if (!parts.empty() && oplib != nullptr && *oplib != '\0') {
        hexagon_device * od = count < HEXAGON_MAX_DEVICES ? &g_devices[count] : nullptr;
        int              loader = 0;
        if (od != nullptr) {
            od->index   = count;
            od->dsp     = true;
            od->oplib   = true;
            od->library = std::string(oplib) + "/libflagmega_oplib.so";
        }
        if (od == nullptr || g_fmh.open(count, od->library.c_str(), HEXAGON_STACK_BYTES, &loader) != 0) {
            GGML_LOG_WARN("FlagOS Hexagon: no session for the op library %s (loader %d): the model devices run no "
                          "single ops\n", oplib, loader);
        } else if (!oplib_load(*od, oplib)) {
            g_fmh.close(count);
        } else {
            g_oplib_dev = od;
            GGML_LOG_INFO("FlagOS Hexagon: op library %s in session %d: a model device runs its single ops while no "
                          "model uses the device\n", oplib, count);
        }
    }
    GGML_LOG_INFO("FlagOS Hexagon: %d device(s), %s\n", count, dsp ? "cDSP sessions (FlagMega host library)" : "host memory");
    return true;
}

bool hexagon_probe(ggml_backend_reg_t owner_reg) {
    return hexagon_probe_impl(owner_reg);
}

size_t hexagon_device_count() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return size_t(g_count);
}

ggml_backend_dev_t hexagon_device_get(size_t index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return index < size_t(g_count) ? &g_devices[index].core_dev.device : nullptr;
}

bool hexagon_device_identity(size_t index, flagos_device_identity * identity) {
    if (identity == nullptr || index >= size_t(HEXAGON_MAX_DEVICES)) {
        return false;
    }
    *identity = { HEXAGON_PROVIDER_ID, uuid_hi(), uint64_t(index) + 1, HEXAGON_MEMORY_DOMAIN_ID, uint32_t(index) };
    return true;
}

bool hexagon_device_caps(size_t index, flagos_device_caps * caps) {
    if (caps == nullptr || index >= size_t(HEXAGON_MAX_DEVICES)) {
        return false;
    }
    *caps = { flagos_provider_kind::dsp, FLAGOS_MEMORY_HOST_VISIBLE | FLAGOS_MEMORY_UNIFIED_COHERENT,
              FLAGOS_EXECUTION_NATIVE_GRAPH | FLAGOS_EXECUTION_AOT_MODULE, "flagmega-hexagon-v73" };
    return true;
}

bool hexagon_is_backend(ggml_backend_t backend) {
    for (int i = 0; i < g_count; ++i) {
        if (flagos_core_is_backend(&g_devices[i].core_dev, backend)) {
            return true;
        }
    }
    return false;
}

bool hexagon_set_device(size_t index) {
    return index < size_t(g_count);
}

int hexagon_get_device() {
    return g_count > 0 ? 0 : -1;
}

// Scored before any backend is loaded: no probe here (opening cDSP sessions belongs to the registry's probe).
int hexagon_score() {
    return env_on("FLAGOS_HEXAGON_DISABLE") ? 0 : 1;
}

}  // namespace

const flagos_provider_v1 * flagos_hexagon_provider() {
    static const flagos_provider_v1 provider = {
        /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
        /* .struct_size        = */ sizeof(flagos_provider_v1),
        /* .identity           = */ { HEXAGON_PROVIDER_ID, "Hexagon", 1 },
        /* .probe              = */ hexagon_probe,
        /* .device_count       = */ hexagon_device_count,
        /* .device_get         = */ hexagon_device_get,
        /* .device_identity    = */ hexagon_device_identity,
        /* .device_caps        = */ hexagon_device_caps,
        /* .is_backend         = */ hexagon_is_backend,
        /* .set_device         = */ hexagon_set_device,
        /* .get_device         = */ hexagon_get_device,
        /* .score              = */ hexagon_score,
        /* .get_device_profile = */ nullptr,
    };
    return &provider;
}
