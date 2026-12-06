// FlagOS Hexagon provider, the core's side (PoC stage A).
//
// One ggml device per cDSP session. Buffers are dmabufs from FlagMega's host library (libflagmega_hexagon_host.so,
// dlopen'd: the only piece that talks FastRPC), CPU-mapped and mapped into the device's session, so the model's
// weights exist once and are already where a FlagMega program reads them. Stage A runs every planned graph on the
// CPU backend over that memory: it proves the buffers, the load and the scheduler's split of the model; stage B
// replaces the replay with the FlagMega program the plan recognizes.
//
// Environment:
//   FLAGOS_HEXAGON_DISABLE=1        do not register the provider
//   FLAGOS_HEXAGON_DEVICES=N        number of devices (default 3, the 4B pipeline's sessions)
//   FLAGOS_HEXAGON_LIBS=a,b,c       one FlagMega program library per device; unset: host memory only (no DSP)
//   FLAGMEGA_HEXAGON_HOST_LIBRARY   path of libflagmega_hexagon_host.so (default: the loader's search path)
//   FLAGOS_HEXAGON_TRACE=1          print each plan (node count, ops, n_tokens)
//   FLAGOS_HEXAGON_PARTS=a,b,c      P2a: one FlagMega artifact directory per device (decode-sN); its weights are
//                                   placed in that part's rdata layout (assets/reloc.txt from fm_relocmap.py)
//   FLAGOS_HEXAGON_VERIFY_RDATA=1   P2a: compare the filled rdata with the artifact's rdata.bin at the first plan
//   FLAGOS_HEXAGON_NO_EXEC=1        P2a: plan but do not execute (weights are placeholders for the CPU)
//   FLAGOS_HEXAGON_EXEC=1           stage B: run each part's graph as its FlagMega program (needs PARTS + LIBS)
//   FLAGOS_HEXAGON_PREFILL_SIZES    stage B: prefill chunk programs in library order (default 320,256,64,32,8,2)
//   FLAGOS_HEXAGON_PLACE=1          ggml owns the weights: alloc_buffer_n places each weight at its FlagMega offset in
//                                   a chunk of <part>/assets/chunks.txt (ggml-allocated, freed with the model); only
//                                   the derived-constant chunks are the provider's. Implies FLAGOS_HEXAGON_CHUNKS.
//   FLAGOS_HEXAGON_CHUNKS=1         rdata as one dmabuf per layer (head, layers, tail; largest mapped first), each
//                                   passed to the programs as an extra launch argument (libraries built for it)

#include "flagos-hexagon.h"

#include "../../../core/flagos-core-backend.h"
#include "../../../flagos-provider.h"

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint64_t HEXAGON_PROVIDER_ID      = 0x48455841474f4e31ull;  // "HEXAGON1"
constexpr uint64_t HEXAGON_UUID_HI          = 0x51435339303735ull;    // "QCS9075"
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
    int (*launch_program)(int, unsigned, int, const int *, const unsigned long long *, int *, unsigned long long *,
                          double *)                         = nullptr;
};

struct hexagon_buffer {
    void * base    = nullptr;
    size_t size    = 0;
    int    fd      = -1;  // -1: host memory
    int    session = -1;  // the session it is allocated in when not the allocating device's (a placed chunk)
    bool   shared  = false;  // FLAGOS_HEXAGON_PLACE_KV: ggml's KV buffer, a FlagMega state too (device-only between CPU accesses)
};

struct hexagon_device;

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
    ggml_tensor * embd   = nullptr;  // token_embd when the graph starts at the token ids (GET_ROWS)
    int64_t       n_tokens = 0;
};

// One launch argument of a FlagMega program (assets/abi.txt from fm_abi.py).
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
    std::vector<std::pair<size_t, size_t>> derived;  // FLAGOS_HEXAGON_PLACE: derived constants in ggml chunks
    // stage B: the part's FlagMega programs (decode = program 0, then the prefill chunk programs) and its states,
    // shared by all of them (one sequence)
    std::vector<fm_program>    programs;
    std::map<std::string, hexagon_buffer> states;
    std::vector<char>          state_init;  // the decode artifact's abi_init.bin
    int64_t                    length = 0;  // tokens the part's state holds
    std::vector<int>           gdn_layers, attn_layers;  // the part's model layers of each kind, in FlagMega order
    bool                       warmed = false;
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
hexagon_device g_devices[HEXAGON_MAX_DEVICES];
ggml_backend_t g_cpu     = nullptr;  // stage A executor
bool           g_trace   = false;
bool           g_verify  = false;
bool           g_place   = false;  // FLAGOS_HEXAGON_PLACE
// FLAGOS_HEXAGON_PLACE_KV (with PLACE): llama.cpp's cache_k/v tensors are FlagMega's KV state. ggml allocates one
// buffer per device holding the part's attention layers' K and V in llama.cpp's layout ([layer][K/V][cell][kv][d]),
// which the programs read when built with FTT_KV_LLAMA_LAYOUT; the paged_state_0 argument is that buffer.
bool           g_place_kv = false;
// FLAGOS_HEXAGON_PLACE_GDN (with PLACE): llama.cpp's cache_r/s tensors are FlagMega's GDN states (gdn_state_0/1).
// cache_s has FlagMega's layout already (plain bytes); cache_r keeps FlagMega's conv layout ([c/8][h][c%8]) and is a
// custom-layout tensor whose reads and writes the provider converts (state_xfer).
bool           g_place_gdn = false;
const char * const KV_STATE = "paged_state_0";
// The FlagMega states ggml may allocate: index k of a placed state (pending entries are SIZE_MAX - k).
const char * const PLACED_STATES[3] = { "paged_state_0", "gdn_state_0", "gdn_state_1" };
bool state_placed(int k) {
    return k == 0 ? g_place_kv : g_place_gdn;
}
// The whole sequence state (KV and GDN) is llama.cpp's tensors: whatever llama.cpp restores is the state, at any
// position (a session loaded into a fresh process, a checkpoint).
bool llama_owns_states() {
    return g_place_kv && g_place_gdn;
}
// The last part's logits (its FlagMega program computes the LM head) for the tied LM head's separate graph.
std::vector<char> g_logits;

bool env_on(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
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
           bind_sym(g_fmh.handle, "fmh_launch_program", g_fmh.launch_program);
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
    // One session maps at most ~3.5 GB (32-bit DSP addresses); report that so llama.cpp's fit logic sees the limit.
    const size_t limit = size_t(3500) << 20;
    hexagon_device * d = dev_of(p);
    *total             = limit;
    *free              = d->allocated < limit ? limit - d->allocated : 0;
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
    char kind = 0;
    int  il   = -1;
    if (std::sscanf(t->name, "cache_%c_l%d", &kind, &il) != 2) {
        return -1;
    }
    const int k = kind == 'k' || kind == 'v' ? 0 : kind == 'r' ? 1 : kind == 's' ? 2 : -1;
    if (k < 0 || !state_placed(k)) {
        return -1;
    }
    const auto & layers = k == 0 ? d->attn_layers : d->gdn_layers;
    const int    idx    = index_of(layers, il);
    const hexagon_buffer * b = state_buffer(*d, PLACED_STATES[k]);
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

// The layer ranges the parts hold and the --tensor-split that gives llama.cpp the same ranges (layer il goes to the
// device whose cumulative split share passes il + 0.5; the output layer counts as layer n).
std::string tensor_split_hint() {
    std::string ranges, split;
    std::vector<std::pair<int, int>> r;
    int n = 0;
    for (int i = 0; i < g_count; ++i) {
        int lo = 1 << 30, hi = -1;
        for (const auto & kv : g_devices[i].slots) {
            int il = -1;
            if (std::sscanf(kv.first.c_str(), "blk.%d.", &il) == 1) {
                lo = std::min(lo, il);
                hi = std::max(hi, il);
            }
        }
        r.emplace_back(lo, hi);
        n = std::max(n, hi + 1);
    }
    double prev = 0;
    char   buf[64];
    for (size_t k = 0; k < r.size(); ++k) {
        const double b = k + 1 < r.size() ? r[k].second + 0.5 : n + 1;
        std::snprintf(buf, sizeof(buf), "%s[%d..%d]", k ? " " : "", r[k].first, r[k].second);
        ranges += buf;
        std::snprintf(buf, sizeof(buf), "%s%.1f", k ? "," : "", b - prev);
        split += buf;
        prev = b;
    }
    return "the FlagMega parts hold layers " + ranges + "; run with --tensor-split " + split;
}

// FLAGOS_HEXAGON_PLACE: the chunks of the last rt_place_tensors, in placement order (device, chunk index). The core
// allocates them right after placing, in this order; each goes into the session of the part that reads it.
std::vector<std::pair<hexagon_device *, size_t>> g_pending;
size_t                                           g_pending_next = 0;

enum flagos_core_status rt_buffer_alloc(void * p, void *, size_t size, void ** out) {
    hexagon_device * d = dev_of(p);
    if (g_pending_next < g_pending.size() && g_pending[g_pending_next].second >= SIZE_MAX - 2) {  // a state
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
    // Experiment (FLAGOS_HEXAGON_HOST_LLAMA_BUFFERS=1): with FlagMega running the parts the DSP reads only the
    // provider's own buffers, so llama.cpp's could be plain memory, zero-filled like a fresh dmabuf.
    static const bool host_llama = env_on("FLAGOS_HEXAGON_HOST_LLAMA_BUFFERS");
    if (host_llama && !d->programs.empty()) {
        if (posix_memalign(&b->base, 4096, size) != 0) {
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        static const char * canary = std::getenv("FLAGOS_HEXAGON_CANARY");  // debug: fill byte instead of zero
        if (canary == nullptr || std::strcmp(canary, "none") != 0) {  // "none": leave the memory as allocated
            std::memset(b->base, canary != nullptr ? std::atoi(canary) : 0, size);
        }
        d->allocated += size;
        *out = b;
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (d->dsp) {
        int    fd   = -1;
        void * addr = nullptr;
        const int rc = fmh_alloc_once(d->index, size, &fd, &addr);
        if (rc != 0) {
            GGML_LOG_ERROR("FlagOS Hexagon:%d: dmabuf allocation of %zu bytes failed (%d)\n", d->index, size, rc);
            delete b;
            return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        }
        b->fd   = fd;
        b->base = addr;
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
    d->allocated += size;
    if (g_trace) {
        GGML_LOG_INFO("FlagOS Hexagon:%d: buffer %zu MiB (%s), device total %zu MiB\n", d->index, size >> 20,
                      d->dsp ? "dmabuf" : "host", d->allocated >> 20);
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
            for (const char * name : PLACED_STATES) {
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
// weight on this device but only another part reads it, e.g. token_embd when part 0 takes hidden rows and the
// provider does the embedding from the LM head's copy). *owner: the device whose rdata holds the slot.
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

// llama.cpp's KV and recurrent-state tensors of a part whose graphs run as FlagMega programs: FlagMega keeps its
// own KV and GDN states, so these are never read (P2b-lite: one copy of the sequence state, FlagMega's).
bool is_sequence_state(const hexagon_device * d, const ggml_tensor * t) {
    if (d->programs.empty() || t == nullptr) {
        return false;
    }
    if (state_tensor(d, t) >= 0) {
        return false;  // ggml's own tensor (state_tensor), the FlagMega state itself
    }
    static const char * const prefixes[] = { "cache_k_l", "cache_v_l", "cache_r_l", "cache_s_l" };
    for (const char * prefix : prefixes) {
        if (std::strncmp(t->name, prefix, std::strlen(prefix)) == 0) {
            return true;
        }
    }
    return false;
}

void check_state_fits(const hexagon_device * d, const ggml_tensor * t);

// Layout 1: a weight held in the part's rdata; 2: a sequence state FlagMega holds itself; 0: plain bytes at the
// tensor's own address.
uint32_t rt_tensor_layout(void * p, const ggml_tensor * t) {
    const hexagon_device * d = dev_of(p);
    if (slot_of(d, t) != nullptr) {
        return g_place ? 0u : 1u;  // placed: plain bytes at the tensor's own (FlagMega) address
    }
    if (state_tensor(d, t) == 1) {
        return 2u;  // cache_r in FlagMega's conv layout: reads and writes converted (state_xfer)
    }
    if (is_sequence_state(d, t)) {
        check_state_fits(d, t);
        return 2u;
    }
    return 0u;
}

// A relocated weight or a FlagMega-held state keeps only a placeholder in llama.cpp's buffer.
size_t rt_tensor_alloc_size(void * p, const ggml_tensor * t) {
    const hexagon_device * d = dev_of(p);
    size_t     slot = 0;
    const int  k    = state_tensor(d, t, nullptr, &slot);
    if (k == 1 || k == 2) {
        if (ggml_nbytes(t) != slot) {
            GGML_ABORT("FlagOS Hexagon:%d: %s is %zu bytes but FlagMega holds %zu per layer: FlagMega keeps one "
                       "sequence; run with -np 1 (n_seq_max 1)", d->index, t->name, ggml_nbytes(t), slot);
        }
        return slot;
    }
    if (k == 0) {
        const size_t slab = slot;
        if (ggml_nbytes(t) > slab) {
            GGML_ABORT("FlagOS Hexagon:%d: %s is %zu bytes but FlagMega's KV holds %zu per layer: at most %zu cells "
                       "(the build's context); run with -c <= %zu", d->index, t->name, ggml_nbytes(t), slab,
                       slab / size_t(t->nb[1]), slab / size_t(t->nb[1]));
        }
        if (t->ne[2] != 1 || t->type != GGML_TYPE_F16) {
            GGML_ABORT("FlagOS Hexagon:%d: %s: FlagMega's KV is one F16 stream (n_stream 1, -ctk/-ctv f16)", d->index,
                       t->name);
        }
        return slab;
    }
    if (slot_of(d, t) != nullptr) {
        return g_place ? ggml_nbytes(t) : HEXAGON_ALIGNMENT;
    }
    if (is_sequence_state(d, t)) {
        check_state_fits(d, t);  // allocation is where llama.cpp's n_seq_max / n_ctx first show up
        return HEXAGON_ALIGNMENT;
    }
    return ggml_nbytes(t);
}

// Scratch that absorbs llama.cpp's writes to a FlagMega-held state (clears, the warmup) and serves its reads (zeros).
std::vector<char> g_state_sink;

// P2b (FLAGOS_HEXAGON_STATE_VIEWS, on unless =0): llama.cpp's cache_r/s/k/v tensors read and write FlagMega's own states, so
// llama.cpp's state save/restore (prefix cache, context checkpoints) captures the real sequence state. Layouts
// (checked on the board, 2026-12-05):
//   cache_s_l{il} F32 [32][128][128]  = gdn_state_1 slice g (same order)
//   cache_r_l{il} F32 [c][h]          = gdn_state_0 slice g at ((c >> 3) * 3 + h) * 8 + (c & 7)
//   cache_k/v_l{il} F16 [cell][kv][d] = paged_state_0 [cell / 256][a][K/V][cell % 256][kv][d]
bool g_state_views = false;


// FlagMega holds one sequence with a fixed KV capacity (the build's --max-model-len). llama.cpp sizes its cache
// tensors by n_seq_max (cache_r/s gain a sequence dimension) and n_ctx (cache_k/v cells): a cache tensor that does
// not fit FlagMega's state would be read and written out of bounds, so refuse it (run llama-server with -np 1 and a
// context no larger than the build's).
void check_state_fits(const hexagon_device * d, const ggml_tensor * t) {
    char kind = 0;
    int  il   = -1;
    if (std::sscanf(t->name, "cache_%c_l%d", &kind, &il) != 2) {
        return;
    }
    const bool gdn = kind == 'r' || kind == 's';
    const auto & layers = gdn ? d->gdn_layers : d->attn_layers;
    const hexagon_buffer * b = state_buffer(*d, kind == 'r' ? "gdn_state_0" : kind == 's' ? "gdn_state_1" : "paged_state_0");
    if (b == nullptr || layers.empty() || index_of(layers, il) < 0) {
        return;
    }
    const size_t per_layer = gdn ? b->size / layers.size() : b->size / (layers.size() * 2);
    if (ggml_nbytes(t) > per_layer) {
        if (gdn) {
            GGML_ABORT("FlagOS Hexagon:%d: %s is %zu bytes but FlagMega holds %zu per layer: FlagMega keeps one "
                       "sequence; run with -np 1 (n_seq_max 1)", d->index, t->name, ggml_nbytes(t), per_layer);
        }
        GGML_ABORT("FlagOS Hexagon:%d: %s is %zu bytes but FlagMega holds %zu per layer: at most %zu cells (the "
                   "build's context); run with -c <= %zu", d->index, t->name, ggml_nbytes(t), per_layer,
                   per_layer / size_t(t->nb[1]), per_layer / size_t(t->nb[1]));
    }
}

// Copy [soff, soff + sz) of llama.cpp's state tensor to (to_state) or from FlagMega's state. False: not mapped.
bool state_xfer(hexagon_device & d, const ggml_tensor * t, size_t soff, size_t sz, char * host, bool to_state) {
    char kind = 0;
    int  il   = -1;
    if (std::sscanf(t->name, "cache_%c_l%d", &kind, &il) != 2) {
        return false;
    }
    const bool gdn = kind == 'r' || kind == 's';
    const int  idx = index_of(gdn ? d.gdn_layers : d.attn_layers, il);
    const hexagon_buffer * b = state_buffer(d, kind == 'r' ? "gdn_state_0" : kind == 's' ? "gdn_state_1" : "paged_state_0");
    if (idx < 0 || b == nullptr || b->base == nullptr) {
        return false;
    }
    char * base = static_cast<char *>(b->base);
    if (d.dsp) {
        g_fmh.set_host_access(d.index, b->base, 1);
    }
    if (kind == 's') {
        char * slice = base + size_t(idx) * ggml_nbytes(t);
        to_state ? std::memcpy(slice + soff, host, sz) : std::memcpy(host, slice + soff, sz);
    } else if (kind == 'r') {
        float * slice = reinterpret_cast<float *>(base) + size_t(idx) * size_t(ggml_nelements(t));
        auto *  h     = reinterpret_cast<float *>(host);
        for (size_t e = soff / 4; e < (soff + sz) / 4; ++e) {
            const size_t c = e / 3, k = e % 3, f = ((c >> 3) * 3 + k) * 8 + (c & 7);
            to_state ? (slice[f] = h[e - soff / 4]) : (h[e - soff / 4] = slice[f]);
        }
    } else {  // k / v: rows of [kv heads x head dim] halves, 256-half runs in the paged layout
        const size_t row = size_t(t->nb[1]), run = 256 * sizeof(uint16_t), heads = row / run;
        const size_t n_attn = d.attn_layers.size();
        const size_t kv = kind == 'k' ? 0 : 1;
        for (size_t o = soff; o < soff + sz;) {
            const size_t cell = o / row, within = o % row, head = within / run, in_run = within % run;
            const size_t n = std::min(run - in_run, soff + sz - o);
            const size_t f = (((((cell / 256) * n_attn + idx) * 2 + kv) * 256 + cell % 256) * heads + head) * run + in_run;
            to_state ? std::memcpy(base + f, host + (o - soff), n) : std::memcpy(host + (o - soff), base + f, n);
            o += n;
        }
    }
    if (d.dsp) {
        g_fmh.set_host_access(d.index, b->base, 0);
    }
    return true;
}

char * tensor_bytes(hexagon_device * d, const ggml_tensor * storage, size_t soff, size_t sz, rdata_slot ** slot_out) {
    const hexagon_device * owner = d;
    rdata_slot * s = const_cast<rdata_slot *>(slot_of(d, storage, &owner));
    *slot_out      = s;
    if (s == nullptr && is_sequence_state(d, storage)) {
        if (g_state_sink.size() < sz) {
            g_state_sink.assign(sz, 0);
        }
        return g_state_sink.data();
    }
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
        host_window w(state_buffer(*dev_of(p), PLACED_STATES[k]), dev_of(p)->index);
        std::memcpy(static_cast<char *>(storage->data) + soff, data, sz);
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (g_state_views && is_sequence_state(dev_of(p), storage) &&
        state_xfer(*dev_of(p), storage, soff, sz, const_cast<char *>(static_cast<const char *>(data)), true)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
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
            std::memcpy(rdata_at(o, it->second.offset) + soff, data, sz);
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
        host_window w(state_buffer(*dev_of(p), PLACED_STATES[k]), dev_of(p)->index);
        std::memcpy(data, static_cast<const char *>(storage->data) + soff, sz);
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    if (g_state_views && is_sequence_state(dev_of(p), storage) &&
        state_xfer(*dev_of(p), storage, soff, sz, static_cast<char *>(data), false)) {
        return FLAGOS_CORE_STATUS_SUCCESS;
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
        host_window w(state_buffer(*dev_of(p), PLACED_STATES[k]), dev_of(p)->index);
        std::memset(static_cast<char *>(storage->data) + soff, val, sz);  // a uniform byte: the same in any layout
        return FLAGOS_CORE_STATUS_SUCCESS;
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
    g_pending.clear();
    g_pending_next = 0;
    std::map<std::pair<hexagon_device *, size_t>, int> local;
    out->chunk_of.assign(size_t(n), -1);
    out->offset_of.assign(size_t(n), 0);
    int state_chunk[3] = { -1, -1, -1 };
    for (int i = 0; i < n; ++i) {
        size_t    off = 0;
        const int sk  = state_tensor(d, tensors[i], &off);
        if (sk >= 0) {
            const hexagon_buffer * b = state_buffer(*d, PLACED_STATES[sk]);
            if (b->base != nullptr) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: %s: %s placed already\n", d->index, tensors[i]->name, PLACED_STATES[sk]);
                return FLAGOS_CORE_STATUS_FAILED;
            }
            if (state_chunk[sk] < 0) {
                state_chunk[sk] = int(g_pending.size());
                g_pending.emplace_back(d, SIZE_MAX - size_t(sk));
                out->chunk_sizes.push_back(b->size);
            }
            out->chunk_of[size_t(i)]  = state_chunk[sk];
            out->offset_of[size_t(i)] = off;
            continue;
        }
        const hexagon_device * owner = nullptr;
        const rdata_slot *     s     = slot_of(d, tensors[i], &owner);
        int                    il    = -1;
        if (s != nullptr && owner != d && std::sscanf(tensors[i]->name, "blk.%d.", &il) == 1) {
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
        auto ins = local.emplace(std::make_pair(o, k), int(g_pending.size()));
        if (ins.second) {
            g_pending.emplace_back(o, k);
            out->chunk_sizes.push_back(o->chunks[k].hi - o->chunks[k].lo);
        }
        out->chunk_of[size_t(i)]  = ins.first->second;
        out->offset_of[size_t(i)] = s->offset - o->chunks[k].lo;
    }
    return out->chunk_sizes.empty() ? FLAGOS_CORE_STATUS_UNSUPPORTED : FLAGOS_CORE_STATUS_SUCCESS;
}

// The placed chunks now exist: record them in their parts and write the derived constants they hold.
enum flagos_core_status rt_tensors_placed(void *, ggml_tensor * const *, int, void * const * chunks, int n_chunks) {
    if (size_t(n_chunks) != g_pending.size()) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    for (int j = 0; j < n_chunks; ++j) {
        hexagon_device & o = *g_pending[size_t(j)].first;
        if (g_pending[size_t(j)].second >= SIZE_MAX - 2) {  // a state buffer: the FlagMega state from now on
            const char * name = PLACED_STATES[SIZE_MAX - g_pending[size_t(j)].second];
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
        FILE * image = std::fopen((o.part + "/assets/rdata.bin").c_str(), "rb");
        for (const auto & e : o.derived) {
            if (e.first < c.lo || e.first >= c.hi) {
                continue;
            }
            if (image == nullptr || std::fseek(image, long(e.first), SEEK_SET) != 0 ||
                std::fread(static_cast<char *>(c.buf.base) + (e.first - c.lo), 1, e.second, image) != e.second) {
                if (image != nullptr) {
                    std::fclose(image);
                }
                GGML_LOG_ERROR("FlagOS Hexagon:%d: derived constants unreadable from %s/assets/rdata.bin\n", o.index,
                               o.part.c_str());
                return FLAGOS_CORE_STATUS_FAILED;
            }
        }
        if (image != nullptr) {
            std::fclose(image);
        }
    }
    g_pending.clear();
    g_pending_next = 0;
    return FLAGOS_CORE_STATUS_SUCCESS;
}

size_t rt_buffer_max_size(void *) {
    static const size_t mb = [] {
        const char * e = std::getenv("FLAGOS_HEXAGON_MAX_BUFFER_MB");
        return size_t(e != nullptr ? std::atoi(e) : 512);
    }();
    return mb << 20;
}

bool load_part(hexagon_device & d) {
    const std::string reloc_path = d.part + "/assets/reloc.txt", image_path = d.part + "/assets/rdata.bin";
    FILE * reloc = std::fopen(reloc_path.c_str(), "r");
    if (reloc == nullptr) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: no %s (run fm_relocmap.py)\n", d.index, reloc_path.c_str());
        return false;
    }
    struct derived_entry { size_t offset, nbytes; };
    std::vector<derived_entry> derived;
    size_t total = 0;
    unsigned long long off = 0, n = 0;
    char name[512];
    while (std::fscanf(reloc, "%llu %llu %511s", &off, &n, name) == 3) {
        if (std::strcmp(name, "-") == 0) {
            derived.push_back({ size_t(off), size_t(n) });
        } else {
            d.slots[name] = { size_t(off), size_t(n), 0 };
        }
        total = std::max(total, size_t(off + n));
    }
    std::fclose(reloc);
    for (const auto & kv : d.slots) {  // layer kinds from the part's weights: attn_q -> full attention, ssm_conv1d -> GDN
        int il = -1;
        char kind[64] = {};
        if (std::sscanf(kv.first.c_str(), "blk.%d.%63s", &il, kind) == 2) {
            if (std::strcmp(kind, "attn_q.weight") == 0) {
                d.attn_layers.push_back(il);
            } else if (std::strcmp(kind, "ssm_conv1d.weight") == 0) {
                d.gdn_layers.push_back(il);
            }
        }
    }
    std::sort(d.attn_layers.begin(), d.attn_layers.end());
    std::sort(d.gdn_layers.begin(), d.gdn_layers.end());
    total         = (total + 4095) & ~size_t(4095);  // FlagMega pads its rdata pool past the last entry
    d.rdata.size  = total;
    d.rdata_total = total;
    if (d.dsp && (g_place || env_on("FLAGOS_HEXAGON_CHUNKS"))) {
        // The chunk manifest (chunkgen.py writes it with the libraries' sources; both must agree): a >1 GB dmabuf has
        // a single legal IOVA in a 32-bit context bank (size-aligned allocation, MSI hole at 128 MB); a layer has dozens.
        std::vector<size_t> cuts;
        FILE * cf = std::fopen((d.part + "/assets/chunks.txt").c_str(), "r");
        unsigned long long clo = 0, chi = 0;
        while (cf != nullptr && std::fscanf(cf, "%llu %llu", &clo, &chi) == 2) {
            if (cuts.empty()) {
                cuts.push_back(size_t(clo));
            }
            if (size_t(clo) != cuts.back() || chi <= clo) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: %s/assets/chunks.txt: chunks not contiguous\n", d.index, d.part.c_str());
                std::fclose(cf);
                return false;
            }
            cuts.push_back(size_t(chi));
        }
        if (cf != nullptr) {
            std::fclose(cf);
        }
        if (cuts.empty() || cuts.front() != 0 || cuts.back() != total) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: %s/assets/chunks.txt missing or not covering rdata [0, %zu)\n", d.index,
                          d.part.c_str(), total);
            return false;
        }
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            hexagon_device::rdata_chunk c;
            c.lo = cuts[i];
            c.hi = cuts[i + 1];
            c.buf.size = c.hi - c.lo;
            d.chunks.push_back(c);
        }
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
            if (g_place && d.chunks[i].weights) {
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
    } else if (d.dsp) {
        if (fmh_alloc_once(d.index, total, &d.rdata.fd, &d.rdata.base) != 0) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: rdata dmabuf of %zu bytes failed\n", d.index, total);
            return false;
        }
    } else if (posix_memalign(&d.rdata.base, 4096, total) != 0) {
        return false;
    }
    if (!g_place) {
        d.allocated += total;
    }
    d.derived.clear();
    FILE * image = std::fopen(image_path.c_str(), "rb");
    size_t derived_bytes = 0;
    for (const derived_entry & e : derived) {
        if (g_place && rdata_at(d, e.offset) == nullptr) {  // in a ggml chunk: written once ggml placed it
            d.derived.push_back({ e.offset, e.nbytes });
            continue;
        }
        if (image == nullptr || std::fseek(image, long(e.offset), SEEK_SET) != 0 ||
            std::fread(rdata_at(d, e.offset), 1, e.nbytes, image) != e.nbytes) {
            GGML_LOG_WARN("FlagOS Hexagon:%d: derived constants unreadable from %s\n", d.index, image_path.c_str());
            if (image != nullptr) {
                std::fclose(image);
            }
            return false;
        }
        derived_bytes += e.nbytes;
    }
    if (image != nullptr) {
        std::fclose(image);
    }
    GGML_LOG_INFO("FlagOS Hexagon:%d: part %s: rdata %zu MiB (%s), %zu GGUF slots, %zu derived bytes, %zu GDN + %zu "
                  "attention layers\n", d.index, d.part.c_str(), total >> 20, d.dsp ? "dmabuf" : "host", d.slots.size(),
                  derived_bytes, d.gdn_layers.size(), d.attn_layers.size());
    return true;
}

// P2a check: every slot filled exactly once and the whole rdata equal to the FlagMega artifact's image.
void verify_part(hexagon_device & d) {
    size_t unfilled = 0, mismatched = 0;
    for (const auto & kv : d.slots) {
        if (!g_place && kv.second.filled != kv.second.nbytes) {  // placed weights are written at their own address
            if (unfilled++ < 4) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: slot %s filled %zu of %zu bytes\n", d.index, kv.first.c_str(),
                              kv.second.filled, kv.second.nbytes);
            }
        }
    }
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
    GGML_LOG_INFO("FlagOS Hexagon:%d: rdata check: %zu of %zu slots unfilled, %zu of %zu MiB compared, %zu "
                  "16-MiB chunks differ from rdata.bin\n", d.index, unfilled, d.slots.size(), done >> 20,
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

bool read_file(const std::string & path, std::vector<char> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    out.resize(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    const bool ok = out.empty() || std::fread(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}

bool load_program(hexagon_device & d, const std::string & dir, unsigned id, int rows) {
    FILE * abi = std::fopen((dir + "/assets/abi.txt").c_str(), "r");
    if (abi == nullptr) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: no %s/assets/abi.txt (run fm_abi.py)\n", d.index, dir.c_str());
        return false;
    }
    std::vector<char> init;
    read_file(dir + "/assets/abi_init.bin", init);
    fm_program prog;
    prog.id   = id;
    prog.rows = rows;
    char name[128], kind[64];
    unsigned long long nbytes = 0;
    long init_off = -1;
    while (std::fscanf(abi, "%127s %63s %llu %ld", name, kind, &nbytes, &init_off) == 4) {
        fm_arg a;
        a.name     = name;
        a.kind     = kind;
        a.nbytes   = size_t(nbytes);
        a.init_off = init_off;
        if (a.kind == "state") {
            auto it = d.states.find(a.name);
            const int placed = a.name == PLACED_STATES[0] ? 0 : a.name == PLACED_STATES[1] ? 1 :
                               a.name == PLACED_STATES[2] ? 2 : -1;
            if (it == d.states.end() && placed >= 0 && state_placed(placed) && d.dsp) {
                hexagon_buffer b;  // ggml allocates it with llama.cpp's KV cache (rt_place_tensors)
                b.size = a.nbytes;
                it     = d.states.emplace(a.name, b).first;
            } else if (it == d.states.end()) {  // the decode program (loaded first) owns the states
                hexagon_buffer b;
                if (!alloc_buffer(d, a.nbytes, b)) {
                    GGML_LOG_WARN("FlagOS Hexagon:%d: state %s (%zu bytes) allocation failed\n", d.index, name, a.nbytes);
                    std::fclose(abi);
                    return false;
                }
                it = d.states.emplace(a.name, b).first;
            } else if (it->second.size != a.nbytes) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: state %s differs between programs\n", d.index, name);
                std::fclose(abi);
                return false;
            }
            a.buf = it->second;
        } else if (a.kind == "pool.rdata") {
            if (a.nbytes > d.rdata_total) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: %s needs rdata %zu > %zu\n", d.index, dir.c_str(), a.nbytes,
                              d.rdata_total);
                std::fclose(abi);
                return false;
            }
            a.buf = d.rdata;
        } else {
            if (!alloc_buffer(d, a.nbytes ? a.nbytes : 128, a.buf)) {
                GGML_LOG_WARN("FlagOS Hexagon:%d: %s %s (%zu bytes) allocation failed\n", d.index, dir.c_str(), name,
                              a.nbytes);
                std::fclose(abi);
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
    std::fclose(abi);
    if (id == 0) {
        read_file(dir + "/assets/abi_init.bin", d.state_init);
    }
    if (prog.input < 0 || prog.result < 0) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: %s has no input or result argument\n", d.index, dir.c_str());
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
    const size_t cut = d.part.rfind("/decode-s");
    if (cut == std::string::npos) {
        GGML_LOG_WARN("FlagOS Hexagon:%d: part %s is not a decode-s<i> artifact\n", d.index, d.part.c_str());
        return false;
    }
    const std::string base = d.part.substr(0, cut), suffix = d.part.substr(cut + std::strlen("/decode"));
    if (!load_program(d, d.part, 0, 1)) {
        return false;
    }
    const char * sizes_env = std::getenv("FLAGOS_HEXAGON_PREFILL_SIZES");
    unsigned     id        = 1;
    for (const std::string & size : split_list(sizes_env != nullptr ? sizes_env : "320,256,64,32,8,2")) {
        if (!load_program(d, base + "/prefill" + size + suffix, id++, std::atoi(size.c_str()))) {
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
    plan.pos            = find_leaf(g, "inp_pos");
    // Qwen3.5 ties its LM head to token_embd: when that tensor sits on this device, llama.cpp schedules the head
    // here as a graph of its own; the last part's FlagMega program already computed these logits.
    if (n == 1 && first->op == GGML_OP_MUL_MAT && std::strcmp(first->name, "result_output") == 0) {
        plan.lm_tail = true;
        return true;
    }
    if (first->op == GGML_OP_GET_ROWS && first->src[1] != nullptr && first->src[1]->type == GGML_TYPE_I32) {
        plan.input    = first->src[1];
        plan.embd     = first->src[0];
        plan.n_tokens = plan.input->ne[0];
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
    return true;
}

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
    const auto t_call = std::chrono::steady_clock::now();
    const int rc = g_fmh.launch_program(d.index, prog.id | (flags << 16), int(fds.size()), fds.data(), offsets.data(),
                                        &entry, &dsp_us, &host_us);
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

// The chunks of an n-row ubatch, as FlagMega's own prefill planner (serving/hexagon_backend.prefill) takes them:
// whole chunks of one size, then the rest in the smallest chunk that holds it (padded, valid rows) or one decode
// step; of these plans and the exact one (largest chunks that fit, single tokens on the decode program), the one of
// the least measured cost, then the fewest chunks.
std::vector<std::pair<const fm_program *, int64_t>> plan_chunks(const hexagon_device & d, int64_t n, int max_rows = 1 << 30) {
    std::vector<std::pair<const fm_program *, int64_t>> best;
    if (n == 1) {
        best.emplace_back(&d.programs.front(), 1);
        return best;
    }
    std::vector<const fm_program *> sizes;  // prefill programs, largest first
    for (size_t i = 1; i < d.programs.size(); ++i) {
        if (d.programs[i].rows <= max_rows) {
            sizes.push_back(&d.programs[i]);
        }
    }
    std::sort(sizes.begin(), sizes.end(), [](const fm_program * a, const fm_program * b) { return a->rows > b->rows; });
    const fm_program * decode = &d.programs.front();
    double best_cost = 0;
    size_t best_chunks = 0;
    auto consider = [&](std::vector<std::pair<const fm_program *, int64_t>> plan) {
        double cost = 0;
        for (const auto & c : plan) {
            cost += c.first->cost_ms;
        }
        if (best.empty() || cost < best_cost || (cost == best_cost && plan.size() < best_chunks)) {
            best_cost   = cost;
            best_chunks = plan.size();
            best        = std::move(plan);
        }
    };
    {  // exact: the largest chunks that fit, single tokens on the decode program
        std::vector<std::pair<const fm_program *, int64_t>> plan;
        int64_t left = n;
        for (const fm_program * p : sizes) {
            while (left >= p->rows) {
                plan.emplace_back(p, p->rows);
                left -= p->rows;
            }
        }
        while (left-- > 0) {
            plan.emplace_back(decode, 1);
        }
        consider(std::move(plan));
    }
    for (const fm_program * top : sizes) {
        const int64_t whole = n / top->rows, rest = n % top->rows;
        std::vector<std::pair<const fm_program *, int64_t>> plan(size_t(whole), { top, top->rows });
        if (rest == 1) {
            plan.emplace_back(decode, 1);
        } else if (rest > 1) {
            const fm_program * tail = nullptr;
            for (const fm_program * p : sizes) {
                if (p->rows >= rest && p->rows <= 0x3ff && (tail == nullptr || p->rows < tail->rows)) {
                    tail = p;
                }
            }
            if (tail == nullptr) {
                continue;
            }
            plan.emplace_back(tail, rest);
        }
        consider(std::move(plan));
    }
    return best;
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
        return plan_chunks(d, n);
    }
    const int64_t head = (page - pos % page) % page;
    if (n <= head) {
        return plan_chunks(d, n, page);
    }
    std::vector<std::pair<const fm_program *, int64_t>> plan;
    if (head > 0) {
        plan = plan_chunks(d, head, page);
    }
    for (auto & c : plan_chunks(d, n - head, page)) {
        plan.push_back(c);
    }
    return plan;
}

// One row of a Q8_0 matrix that a FlagMega program has rearranged in place into its HVX panel layout (FlagMega
// codegen/cpp/ftt/include/ftt/arch/hexagon/q8_0_hvx.h, q8_0_panel_value): panels of 32 rows; per 64 columns a tile
// pair of 2176 bytes = [1024 B quants of block 2t][1024 B quants of block 2t + 1][128 B FP16 scales], quant byte
// (lane / 2) * 64 + 2 * row_in_panel + lane % 2, scale of row c / block parity p at halfword 2 c + p.
void q8_0_panel_row(const char * base, int64_t k, int64_t row, float * out) {
    const size_t row_bytes = size_t(k / 32) * 34, pair = 2176, tile = 1024;
    const char * panel  = base + size_t(row / 32) * row_bytes * 32;
    const int64_t column = row % 32;
    for (int64_t b = 0; b < k / 32; ++b) {
        const char * tiles = panel + size_t(b / 2) * pair;
        ggml_fp16_t  h;
        std::memcpy(&h, tiles + 2 * tile + size_t(2 * column + b % 2) * 2, 2);
        const float  dsc = GGML_FP16_TO_FP32(h);
        const char * q   = tiles + size_t(b % 2) * tile + 2 * column;
        for (int lane = 0; lane < 32; ++lane) {
            out[b * 32 + lane] = dsc * float(static_cast<int8_t>(q[(lane / 2) * 64 + lane % 2]));
        }
    }
}

// One row of a Q6_K matrix in FlagMega's in-place K-quant panel layout (kquant_hvx.h, the inverse of
// kq_repack_unit<q6_k>): panels of 32 rows, units of 512 columns (two blocks per row) of 13440 bytes; per block b
// at b * 6656: [4 x 1024 B nibbles][4 x 512 B high pairs][512 B int8 scales], then the units' FP16 d at 13312.
// Values as FlagMega's decode<q6_k>: (d * scale) * (code - 32).
void q6_k_panel_row(const char * base, int64_t k, int64_t row, float * out) {
    const size_t  row_bytes = size_t(k / 256) * 210;
    const auto *  panel     = reinterpret_cast<const uint8_t *>(base) + size_t(row / 32) * row_bytes * 32;
    const int     c         = int(row % 32);
    for (int64_t u = 0; u < k / 512; ++u) {
        const uint8_t * unit = panel + size_t(u) * 13440;
        for (int b = 0; b < 2; ++b) {
            const uint8_t * blk = unit + b * 6656;
            ggml_fp16_t     h;
            std::memcpy(&h, unit + 13312 + (2 * c + b) * 2, 2);
            const float d   = GGML_FP16_TO_FP32(h);
            float *     dst = out + (2 * u + b) * 256;
            for (int t = 0; t < 4; ++t) {
                for (int j = 0; j < 32; ++j) {
                    const int     p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                    const uint8_t nib = blk[t * 1024 + v * 128 + lane];
                    const uint8_t hi  = (blk[4096 + t * 512 + (v / 2) * 128 + lane] >> (4 * (v % 2))) & 15;
                    const int     ca  = int((nib & 15) | ((hi & 3) << 4)) - 32;
                    const int     ch  = int((nib >> 4) | ((hi >> 2) << 4)) - 32;
                    const int     col_a = 64 * t + j, col_h = 64 * t + 32 + j;
                    dst[col_a] = (d * float(static_cast<int8_t>(blk[6144 + (col_a / 16) * 32 + c]))) * float(ca);
                    dst[col_h] = (d * float(static_cast<int8_t>(blk[6144 + (col_h / 16) * 32 + c]))) * float(ch);
                }
            }
        }
    }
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

enum flagos_core_status fm_replay(hexagon_device & d, const hexagon_plan & plan) {
    if (plan.lm_tail) {  // logits of the last output row; earlier rows are not produced by the FlagMega head
        ggml_tensor * o     = plan.output;
        const size_t  bytes = std::min(g_logits.size(), size_t(o->ne[0]) * sizeof(float));
        std::memset(o->data, 0, ggml_nbytes(o));
        std::memcpy(static_cast<char *>(o->data) + (o->ne[1] - 1) * o->nb[1], g_logits.data(), bytes);
        return FLAGOS_CORE_STATUS_SUCCESS;
    }
    // Warm every program once (as FlagMega's own backend does) before the first real launch: a program's first
    // launch also lays out its weights and is several times slower. Not at load: llama.cpp writes the weights after
    // the provider is probed, and a launch over the still-empty rdata would lay out zeros.
    if (!d.warmed) {
        d.warmed = true;
        // As FlagMega's own backend does: the weights and the scratch pools are device-only between launches (the
        // CPU never touches them after llama.cpp wrote the weights), so launches do no cache maintenance over them.
        // Closing them now also writes the loaded weights back from the CPU caches before the first launch.
        // FLAGOS_HEXAGON_HOST_POOLS=1 keeps them CPU-open (the earlier behaviour).
        if (d.dsp && !env_on("FLAGOS_HEXAGON_HOST_POOLS")) {
            g_fmh.set_host_access(d.index, d.rdata.base, 0);
            for (size_t i = 1; i < d.chunks.size(); ++i) {
                g_fmh.set_host_access(d.index, d.chunks[i].buf.base, 0);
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
            if (llama_owns_states()) {
                for (const char * name : PLACED_STATES) {
                    const hexagon_buffer * b = state_buffer(d, name);
                    if (b != nullptr && b->base != nullptr) {
                        host_window w(b, d.index);
                        kept.emplace_back(b, std::vector<char>(static_cast<char *>(b->base),
                                                               static_cast<char *>(b->base) + b->size));
                    }
                }
            }
            for (fm_program & prog : d.programs) {
                const fm_arg & in = prog.args[prog.input];
                std::memset(in.buf.base, 0, in.nbytes);
                for (int k = 0; k < 2; ++k) {  // the second launch is the warm cost
                    if (fm_launch(d, prog, 1u, &prog.cost_ms) != FLAGOS_CORE_STATUS_SUCCESS) {  // skip-head
                        return FLAGOS_CORE_STATUS_FAILED;
                    }
                    fm_reset(d);
                }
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
    }
    const int64_t n   = plan.n_tokens;
    const int32_t pos = static_cast<const int32_t *>(plan.pos->data)[0];
    if (pos == 0 && d.length != 0) {
        fm_reset(d);  // a new sequence (llama.cpp cleared its memory)
    }
    if (pos > 0 && pos != d.length && ((g_state_views && pos < d.length) || llama_owns_states())) {
        // A rewind: llama.cpp restored its state (now FlagMega's, through the state views) and drops the rest.
        // The KV cells below pos hold the same prefix; FlagMega's position bookkeeping moves back to pos. With
        // llama.cpp owning the whole state, also a jump forward (a session restored into a fresh process).
        for (const char * name : { "paged_state_2", "paged_state_3" }) {  // seq_lens (i32), slot_mapping (i64)
            const hexagon_buffer * b = state_buffer(d, name);
            if (b == nullptr) {
                continue;
            }
            if (d.dsp) {
                g_fmh.set_host_access(d.index, b->base, 1);
            }
            if (std::strcmp(name, "paged_state_2") == 0) {
                *static_cast<int32_t *>(b->base) = pos;
            } else {
                *static_cast<int64_t *>(b->base) = pos;
            }
            if (d.dsp) {
                g_fmh.set_host_access(d.index, b->base, 0);
            }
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
    // A part 0 built with hidden input (no token_embd in its rdata): the embedding rows come from the one copy of
    // token_embd (the last part's LM head slot), dequantized to F32 here as FlagMega's embedding does (Q8_0: the
    // F16 scale times the int8, exact in F32).
    const char * embd_base = nullptr;
    ggml_to_float_t embd_to_float = nullptr;
    bool embd_panels = false;  // the owning part has launched: its LM head took FlagMega's panel layout in place
    if (ids && plan.embd != nullptr) {
        const fm_program & p0 = d.programs.front();
        if (p0.args[p0.input].name == "hidden") {
            const hexagon_device * owner = nullptr;
            const rdata_slot *     es    = slot_of(&d, plan.embd, &owner);
            embd_base     = es != nullptr ? static_cast<const char *>(rdata_at(*owner, es->offset))
                                          : static_cast<const char *>(plan.embd->data);
            if (es != nullptr && owner != &d && owner->dsp && owner->warmed) {
                const int64_t k = plan.embd->ne[0], rows = plan.embd->ne[1];
                const bool q8 = plan.embd->type == GGML_TYPE_Q8_0 && k % 64 == 0;
                const bool q6 = plan.embd->type == GGML_TYPE_Q6_K && k % 512 == 0;
                if (!(q8 || q6) || rows % 32 != 0) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: token_embd %s [%lld, %lld] in part %d's rdata: only Q8_0 / Q6_K "
                                   "panel layouts are read back (build part 0 with its own embedding)\n", d.index,
                                   ggml_type_name(plan.embd->type), (long long) k, (long long) rows, owner->index);
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                embd_panels = true;
                static bool invalidated[HEXAGON_MAX_DEVICES] = {};
                if (!invalidated[owner->index]) {  // the DSP rewrote these bytes: drop the host's cached lines once
                    invalidated[owner->index] = true;
                    void * eb = rdata_buffer_at(*owner, es->offset).base;
                    g_fmh.set_host_access(owner->index, eb, 1);
                    g_fmh.set_host_access(owner->index, eb, 0);
                }
            }
            embd_to_float = plan.embd->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(plan.embd->type)->to_float;
            const size_t hidden_bytes = size_t(plan.embd->ne[0]) * sizeof(float);
            if (p0.args[p0.input].nbytes != hidden_bytes || (embd_to_float == nullptr && plan.embd->type != GGML_TYPE_F32)) {
                GGML_LOG_ERROR("FlagOS Hexagon:%d: hidden input of %zu bytes per row, token_embd %s rows of %zu\n",
                               d.index, p0.args[p0.input].nbytes, ggml_type_name(plan.embd->type), hidden_bytes);
                return FLAGOS_CORE_STATUS_FAILED;
            }
        }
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
        if (embd_base != nullptr) {
            const int64_t hidden = plan.embd->ne[0];
            for (int64_t r = 0; r < prog->rows; ++r) {
                const int32_t tok = reinterpret_cast<const int32_t *>(src)[std::min<int64_t>(r, take - 1)];
                if (tok < 0 || tok >= plan.embd->ne[1]) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: token id %d out of range\n", d.index, tok);
                    return FLAGOS_CORE_STATUS_FAILED;
                }
                const char * row = embd_base + size_t(tok) * plan.embd->nb[1];
                float *      dst = reinterpret_cast<float *>(static_cast<char *>(in.buf.base)) + r * hidden;
                if (embd_panels) {
                    (plan.embd->type == GGML_TYPE_Q6_K ? q6_k_panel_row : q8_0_panel_row)(embd_base, hidden, tok, dst);
                } else if (embd_to_float != nullptr) {
                    embd_to_float(row, dst, hidden);
                } else {
                    std::memcpy(dst, row, size_t(hidden) * sizeof(float));
                }
                if (g_trace && r == 0) {
                    GGML_LOG_INFO("FlagOS Hexagon:%d: embed token %d (%s, row stride %zu): %g %g %g %g\n", d.index, tok,
                                  ggml_type_name(plan.embd->type), size_t(plan.embd->nb[1]), dst[0], dst[1], dst[2], dst[3]);
                }
            }
        } else {
            for (int64_t r = 0; r < prog->rows; ++r) {
                std::memcpy(static_cast<char *>(in.buf.base) + r * row_in, src + std::min<int64_t>(r, take - 1) * row_in,
                            row_in);
            }
        }
        const bool     last  = done + take == n;
        const bool     head  = last && want_logits;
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
            if (head) {  // the logits of the chunk's last valid row: llama.cpp's last output row
                g_logits.assign(static_cast<const char *>(out.buf.base), static_cast<const char *>(out.buf.base) + out.nbytes);
                if (std::strcmp(plan.output->name, "result_output") == 0) {  // the head on this device too
                    const size_t  vocab_bytes = size_t(plan.output->ne[0]) * sizeof(float);
                    char *        dst         = static_cast<char *>(plan.output->data);
                    const int64_t n_out       = plan.output->ne[1];
                    std::memcpy(dst + (n_out - 1) * plan.output->nb[1], out.buf.base, std::min(vocab_bytes, out.nbytes));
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

// Stage A executor: the CPU backend, created on first use (it is a separate module under GGML_BACKEND_DL and is
// not registered yet when the core scores and probes this provider).
ggml_backend_t cpu_backend() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        g_cpu = cpu_dev != nullptr ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
        if (g_cpu == nullptr) {
            GGML_LOG_ERROR("FlagOS Hexagon: no CPU backend to execute stage-A plans\n");
        }
    });
    return g_cpu;
}

// Stage A claims every op the CPU backend runs, so the scheduler hands each device its whole layer range.
bool rt_supports_op(void *, const ggml_tensor * op) {
    ggml_backend_t cpu = cpu_backend();
    return cpu != nullptr && ggml_backend_supports_op(cpu, op);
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
    plan->fm      = !d->programs.empty() && fm_bind(*d, *plan);
    if (!d->programs.empty() && !plan->fm) {
        return false;  // fail-closed: a graph this part's FlagMega programs do not cover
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
    // P2a with relocated weights: llama.cpp's tensors hold placeholders, so the CPU must not run the graph.
    static const bool no_exec = env_on("FLAGOS_HEXAGON_NO_EXEC");
    if (no_exec) {
        return FLAGOS_CORE_STATUS_SUCCESS;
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
    ggml_backend_t cpu = cpu_backend();
    if (cpu == nullptr) {
        return FLAGOS_CORE_STATUS_FAILED;
    }
    return ggml_backend_graph_compute(cpu, plan->graph) == GGML_STATUS_SUCCESS ? FLAGOS_CORE_STATUS_SUCCESS
                                                                               : FLAGOS_CORE_STATUS_FAILED;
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
    g_place = env_on("FLAGOS_HEXAGON_PLACE");
    g_place_kv = g_place && env_on("FLAGOS_HEXAGON_PLACE_KV");
    g_place_gdn = g_place && env_on("FLAGOS_HEXAGON_PLACE_GDN");

    const char * n_env = std::getenv("FLAGOS_HEXAGON_DEVICES");
    int          count = n_env != nullptr ? std::atoi(n_env) : 3;
    if (count < 1 || count > HEXAGON_MAX_DEVICES) {
        count = 3;
    }
    g_verify = env_on("FLAGOS_HEXAGON_VERIFY_RDATA");
    {   // on by default: llama-server prefix caching (cache_prompt defaults to true) needs the real state; =0 turns it off
        const char * sv = std::getenv("FLAGOS_HEXAGON_STATE_VIEWS");
        g_state_views = sv == nullptr || std::strcmp(sv, "0") != 0;
    }
    const std::vector<std::string> libs  = split_list(std::getenv("FLAGOS_HEXAGON_LIBS"));
    const std::vector<std::string> parts = split_list(std::getenv("FLAGOS_HEXAGON_PARTS"));
    if (!parts.empty() && (int) parts.size() != count) {
        GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_PARTS lists %zu parts for %d devices\n", parts.size(), count);
        return false;
    }
    const bool                     dsp  = !libs.empty();
    if (dsp) {
        if ((int) libs.size() != count) {
            GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_LIBS lists %zu libraries for %d devices\n", libs.size(), count);
            return false;
        }
        if (!fmh_load()) {
            GGML_LOG_WARN("FlagOS Hexagon: the FlagMega host library lacks a required symbol\n");
            return false;
        }
    }

    for (int i = 0; i < count; ++i) {
        hexagon_device & d = g_devices[i];
        d.index            = i;
        d.dsp              = dsp;
        if (dsp) {
            d.library  = libs[i];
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
        if (!parts.empty()) {
            d.part = parts[i];
            if (!load_part(d)) {
                return false;
            }
            if (env_on("FLAGOS_HEXAGON_EXEC") && !load_programs(d)) {
                return false;
            }
            // The KV layout the programs were built for (<part>/assets/kv_layout.txt: "llama" = FTT_KV_LLAMA_LAYOUT,
            // absent = FlagMega's paged layout) must be the one the provider assumes: llama.cpp's cache tensors as
            // the KV (PLACE_KV) read it in llama.cpp's layout, the state views in the paged one. A mismatch reads
            // and writes the wrong cells without any error, so refuse it.
            if (!d.programs.empty()) {
                char   layout[32] = "paged";
                FILE * lf         = std::fopen((d.part + "/assets/kv_layout.txt").c_str(), "r");
                if (lf != nullptr) {
                    if (std::fscanf(lf, "%31s", layout) != 1) {
                        std::strcpy(layout, "?");
                    }
                    std::fclose(lf);
                }
                const bool llama_layout = std::strcmp(layout, "llama") == 0;
                if (llama_layout != g_place_kv || (!llama_layout && std::strcmp(layout, "paged") != 0)) {
                    GGML_LOG_ERROR("FlagOS Hexagon:%d: %s was built for the %s KV layout but FLAGOS_HEXAGON_PLACE_KV is %s "
                                   "(llama layout <-> PLACE_KV=1 with PLACE=1)\n", i, d.part.c_str(), layout,
                                   g_place_kv ? "on" : "off");
                    return false;
                }
            }
        }
        flagos_core_device_context & cd = d.core_dev;
        cd.name                         = "FlagOS:Hexagon:" + std::to_string(i);
        cd.description                  = dsp ? "Qualcomm Hexagon cDSP session (FlagMega)" : "Hexagon provider, host memory";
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
        if (g_place && dsp) {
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
    *identity = { HEXAGON_PROVIDER_ID, HEXAGON_UUID_HI, uint64_t(index) + 1, HEXAGON_MEMORY_DOMAIN_ID, uint32_t(index) };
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
