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

#include "flagos-hexagon.h"

#include "../../../core/flagos-core-backend.h"
#include "../../../flagos-provider.h"

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <dlfcn.h>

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
};

struct hexagon_buffer {
    void * base  = nullptr;
    size_t size  = 0;
    int    fd    = -1;  // -1: host memory
};

struct hexagon_plan {
    ggml_cgraph * graph   = nullptr;
    int           n_nodes = 0;
};

struct hexagon_device {
    int                        index   = 0;
    bool                       dsp     = false;  // buffers are dmabufs of a cDSP session
    std::string                library;
    size_t                     allocated = 0;
    flagos_core_device_context core_dev;
};

std::mutex     g_mutex;
bool           g_probed  = false;
int            g_count   = 0;
fmh_api        g_fmh;
hexagon_device g_devices[HEXAGON_MAX_DEVICES];
ggml_backend_t g_cpu     = nullptr;  // stage A executor
bool           g_trace   = false;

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
           bind_sym(g_fmh.handle, "fmh_close", g_fmh.close);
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

enum flagos_core_status rt_buffer_alloc(void * p, void *, size_t size, void ** out) {
    hexagon_device * d = dev_of(p);
    auto *           b = new hexagon_buffer();
    b->size            = size;
    if (d->dsp) {
        int    fd   = -1;
        void * addr = nullptr;
        const int rc = g_fmh.alloc(d->index, size, &fd, &addr);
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
    if (b->fd >= 0) {
        g_fmh.free(d->index, b->base);
    } else {
        std::free(b->base);
    }
    d->allocated -= b->size;
    delete b;
}

void * rt_buffer_base(void *, void * buf) {
    return static_cast<hexagon_buffer *>(buf)->base;
}

enum flagos_core_status rt_buffer_clear(void *, void * buf, uint8_t value, size_t size) {
    auto * b = static_cast<hexagon_buffer *>(buf);
    std::memset(b->base, value, size < b->size ? size : b->size);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

// Plain layout: GGUF bytes stay as they are (FlagMega reads them unrepacked).
enum flagos_core_status rt_mem_write(void *, void * buf, size_t off, const void * src, size_t sz) {
    std::memcpy(static_cast<char *>(static_cast<hexagon_buffer *>(buf)->base) + off, src, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_read(void *, void * buf, size_t off, void * dst, size_t sz) {
    std::memcpy(dst, static_cast<const char *>(static_cast<hexagon_buffer *>(buf)->base) + off, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_fill(void *, void * buf, size_t off, uint8_t val, size_t sz) {
    std::memset(static_cast<char *>(static_cast<hexagon_buffer *>(buf)->base) + off, val, sz);
    return FLAGOS_CORE_STATUS_SUCCESS;
}

enum flagos_core_status rt_mem_copy_d2d(void *, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    std::memmove(static_cast<char *>(static_cast<hexagon_buffer *>(dst)->base) + doff,
                 static_cast<const char *>(static_cast<hexagon_buffer *>(src)->base) + soff, sz);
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
    plan->graph   = g;
    plan->n_nodes = n;
    out->n_steps        = 1;
    out->workspace_size = 0;
    out->has_names      = false;
    return true;
}

enum flagos_core_status rt_replay(void *, void *, void * plan_opaque, size_t first, size_t count, void *, void *,
                                  size_t, uint32_t) {
    auto * plan = static_cast<hexagon_plan *>(plan_opaque);
    if (first != 0 || count == 0 || plan->graph == nullptr) {
        return FLAGOS_CORE_STATUS_SUCCESS;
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

    const char * n_env = std::getenv("FLAGOS_HEXAGON_DEVICES");
    int          count = n_env != nullptr ? std::atoi(n_env) : 3;
    if (count < 1 || count > HEXAGON_MAX_DEVICES) {
        count = 3;
    }
    const std::vector<std::string> libs = split_list(std::getenv("FLAGOS_HEXAGON_LIBS"));
    const bool                     dsp  = !libs.empty();
    if (dsp) {
        if ((int) libs.size() != count) {
            GGML_LOG_WARN("FlagOS Hexagon: FLAGOS_HEXAGON_LIBS lists %zu libraries for %d devices\n", libs.size(), count);
            return false;
        }
        if (!fmh_load()) {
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
        rt.stream_create             = rt_stream_create;
        rt.stream_destroy            = rt_stream_destroy;
        rt.stream_synchronize        = rt_stream_synchronize;
        rt.supports_op               = rt_supports_op;
        rt.plan_create               = rt_plan_create;
        rt.plan_destroy              = rt_plan_destroy;
        rt.plan_reset                = rt_plan_reset;
        rt.plan_build                = rt_plan_build;
        rt.replay                    = rt_replay;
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
