// FlagOS provider for Arm China Zhouyi X2 (CIX P1 / CD8180) NPU:
// Thin adapter over core/flagos-core-backend. Zero vendor SDKs linked into libggml-flagos.so.
// Loads libflagos-provider-zhouyi via C11 dlopen ABI v1.

#include "flagos-zhouyi-loader.h"
#include "flagos-zhouyi-plugin.h"

#include "core/flagos-core-backend.h"
#include "flagos-provider.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint64_t ZHOUYI_PROVIDER_ID       = 0x5A484F5500000001ULL;  // "ZHOU", 1
constexpr uint64_t ZHOUYI_DEFAULT_UUID_HI   = 0x5A484F5559495832ULL;  // "ZHOUYIX2"
constexpr uint64_t ZHOUYI_DEFAULT_UUID_LO   = 0x0000000000001204ULL;  // X2_1204MP3
constexpr uint64_t ZHOUYI_MEMORY_DOMAIN_ID  = 0x5A484F5500010000ULL;
constexpr size_t   ZHOUYI_BUFFER_ALIGNMENT  = 256;
constexpr size_t   ZHOUYI_MAX_BUFFER_SIZE   = 960ULL * 1024ULL * 1024ULL; /* 1 GiB per hardware ASID */

constexpr uint32_t ZY_LAYOUT_PLAIN = 0;
constexpr uint32_t ZY_LAYOUT_Q8_0  = 1;
constexpr uint32_t ZY_LAYOUT_Q4_0  = 2;
constexpr uint32_t ZY_LAYOUT_Q4_K  = 3;
constexpr uint32_t ZY_LAYOUT_Q6_K  = 4;
constexpr uint32_t ZY_LAYOUT_Q4_1     = 5;
constexpr uint32_t ZY_LAYOUT_BF16     = 6;
constexpr uint32_t ZY_LAYOUT_Q8_AS_Q4 = 7;
constexpr uint32_t ZY_LAYOUT_Q5_K     = 8;

const ggml_guid k_backend_guid = { 0x46, 0x6c, 0x61, 0x67, 0x4f, 0x53, 0x2d, 0x5a,
                                   0x48, 0x4f, 0x55, 0x59, 0x49, 0x58, 0x32, 0x01 };

struct zhouyi_alloc_record {
    zhouyi_plugin_buffer * buf  = nullptr;
    size_t                 size = 0;
};

struct zhouyi_plan_payload {
    std::vector<zhouyi_op_desc>        steps;
    std::vector<flagos_core_diag_step> diag;
};

struct zhouyi_adapter_context {
    zhouyi_plugin                              plugin   = {};
    const zhouyi_plugin_v1 *                   table    = nullptr;
    zhouyi_plugin_device *                     dev      = nullptr;
    zhouyi_device_info                         dev_info = {};
    flagos_core_device_context                 core_dev;
    std::mutex                                 alloc_mu;
    std::map<uintptr_t, zhouyi_alloc_record>   allocs;
};

std::mutex             g_mutex;
bool                   g_probed  = false;
bool                   g_present = false;
zhouyi_adapter_context g_device;

enum flagos_core_status to_core_status(enum zhouyi_plugin_status s) {
    switch (s) {
        case ZHOUYI_PLUGIN_STATUS_SUCCESS:          return FLAGOS_CORE_STATUS_SUCCESS;
        case ZHOUYI_PLUGIN_STATUS_FAILED:           return FLAGOS_CORE_STATUS_FAILED;
        case ZHOUYI_PLUGIN_STATUS_UNSUPPORTED:      return FLAGOS_CORE_STATUS_UNSUPPORTED;
        case ZHOUYI_PLUGIN_STATUS_ALLOC_FAILED:     return FLAGOS_CORE_STATUS_ALLOC_FAILED;
        case ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT: return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    return FLAGOS_CORE_STATUS_FAILED;
}

bool resolve_device_alloc(zhouyi_adapter_context * d, const void * ptr, size_t len,
                          zhouyi_plugin_buffer ** out_buf, size_t * out_off) {
    if (d == nullptr || ptr == nullptr || out_buf == nullptr || out_off == nullptr) {
        return false;
    }
    const uintptr_t             addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(d->alloc_mu);
    auto                        it = d->allocs.upper_bound(addr);
    if (it == d->allocs.begin()) {
        return false;
    }
    --it;
    const uintptr_t             base = it->first;
    const zhouyi_alloc_record & rec  = it->second;
    const size_t                off  = static_cast<size_t>(addr - base);
    if (off > rec.size || len > rec.size - off) {
        return false;
    }
    *out_buf = rec.buf;
    *out_off = off;
    return true;
}

bool is_repackable_quant_weight(const ggml_tensor * t) {
    if (t == nullptr) return false;
    if (!ggml_is_contiguous(t)) return false;
    if (t->ne[3] != 1) return false;
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0) return false;
    const uint64_t total_rows = static_cast<uint64_t>(t->ne[1]) * static_cast<uint64_t>(t->ne[2]);
    if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_BF16) {
        if ((t->ne[0] % 32) != 0) return false;
        const uint64_t approx = (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_BF16)
                                    ? (total_rows * static_cast<uint64_t>(t->ne[0]) * 9ULL / 8ULL)
                                    : (total_rows * static_cast<uint64_t>(t->ne[0]) * 5ULL / 8ULL);
        return approx <= ZHOUYI_MAX_BUFFER_SIZE;
    }
    if (t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q4_1 || t->type == GGML_TYPE_Q5_K) {
        if ((t->ne[0] % 256) != 0) return false;
        const uint64_t approx = (t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q5_K)
                                    ? (total_rows * static_cast<uint64_t>(t->ne[0]) * 9ULL / 8ULL)
                                    : (total_rows * static_cast<uint64_t>(t->ne[0]) * 5ULL / 8ULL);
        return approx <= ZHOUYI_MAX_BUFFER_SIZE;
    }
    return false;
}

bool is_q8_to_q4_enabled() {
    static const bool en = []() {
        const char * v = std::getenv("GGML_FLAGOS_ZHOUYI_Q8_TO_Q4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return en;
}

bool should_compress_q8_to_q4(const ggml_tensor * t) {
    if (!is_q8_to_q4_enabled()) return false;
    if (t == nullptr || t->type != GGML_TYPE_Q8_0) return false;
    if (t->ne[2] != 1 || t->ne[3] != 1) return false;
    if (t->ne[0] < 512 || t->ne[1] < 512 || (t->ne[0] % 32) != 0) return false;
    const char * nm = t->name;
    if (nm != nullptr && nm[0] != '\0') {
        if (std::strstr(nm, "hc_") != nullptr ||
            std::strstr(nm, "indexer") != nullptr ||
            std::strstr(nm, "ssm_beta") != nullptr ||
            std::strstr(nm, "token_embd") != nullptr ||
            std::strcmp(nm, "output.weight") == 0 ||
            std::strcmp(nm, "output") == 0) {
            return false;
        }
    }
    return true;
}

uint32_t rt_tensor_layout(void * p, const ggml_tensor * t) {
    GGML_UNUSED(p);
    if (!is_repackable_quant_weight(t)) return ZY_LAYOUT_PLAIN;
    if (t->type == GGML_TYPE_Q8_0) return should_compress_q8_to_q4(t) ? ZY_LAYOUT_Q8_AS_Q4 : ZY_LAYOUT_Q8_0;
    if (t->type == GGML_TYPE_BF16) return ZY_LAYOUT_BF16;
    if (t->type == GGML_TYPE_Q4_0) return ZY_LAYOUT_Q4_0;
    if (t->type == GGML_TYPE_Q4_K) return ZY_LAYOUT_Q4_K;
    if (t->type == GGML_TYPE_Q4_1) return ZY_LAYOUT_Q4_1;
    if (t->type == GGML_TYPE_Q5_K) return ZY_LAYOUT_Q5_K;
    return ZY_LAYOUT_Q6_K;
}

ggml_type effective_w_type(void * p, const ggml_tensor * w) {
    if (w != nullptr) {
        const uint32_t lay = rt_tensor_layout(p, w);
        if (lay == ZY_LAYOUT_Q8_AS_Q4) return GGML_TYPE_Q4_0;
        if (lay == ZY_LAYOUT_Q5_K)     return GGML_TYPE_Q8_0;
    }
    return w != nullptr ? w->type : GGML_TYPE_F32;
}

size_t rt_tensor_alloc_size(void * p, const ggml_tensor * t) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    const uint32_t lay = rt_tensor_layout(p, t);
    const int32_t total_rows = static_cast<int32_t>(t->ne[1] * t->ne[2]);
    if (lay == ZY_LAYOUT_Q8_0 || lay == ZY_LAYOUT_BF16 || lay == ZY_LAYOUT_Q5_K) {
        return d->table->packed_q8_0_bytes(total_rows, static_cast<int32_t>(t->ne[0]));
    }
    if (lay == ZY_LAYOUT_Q4_0 || lay == ZY_LAYOUT_Q8_AS_Q4) {
        return d->table->packed_q4_0_bytes(total_rows, static_cast<int32_t>(t->ne[0]));
    }
    if (lay == ZY_LAYOUT_Q4_K || lay == ZY_LAYOUT_Q4_1) {
        return d->table->packed_q4_k_bytes(total_rows, static_cast<int32_t>(t->ne[0]));
    }
    if (lay == ZY_LAYOUT_Q6_K) {
        return d->table->packed_q6_k_bytes(total_rows, static_cast<int32_t>(t->ne[0]));
    }
    return ggml_nbytes(t);
}

enum flagos_core_status rt_device_memory(void * p, void * dev, size_t * free_mem, size_t * total_mem) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->device_memory(static_cast<zhouyi_plugin_device *>(dev), free_mem, total_mem));
}

enum flagos_core_status rt_buffer_alloc_impl(void * p, void * dev, size_t size, bool for_weights, void ** out) {
    auto *                        d   = static_cast<zhouyi_adapter_context *>(p);
    zhouyi_plugin_buffer *        buf = nullptr;
    const enum zhouyi_plugin_status s =
        for_weights ? d->table->buffer_alloc_weight(static_cast<zhouyi_plugin_device *>(dev), size, &buf)
                    : d->table->buffer_alloc(static_cast<zhouyi_plugin_device *>(dev), size, &buf);
    if (s == ZHOUYI_PLUGIN_STATUS_SUCCESS && buf != nullptr && size > 0) {
        void * base = d->table->buffer_base(buf);
        if (base != nullptr) {
            std::lock_guard<std::mutex> lock(d->alloc_mu);
            d->allocs[reinterpret_cast<uintptr_t>(base)] = { buf, size };
        }
    }
    *out = buf;
    return to_core_status(s);
}

enum flagos_core_status rt_buffer_alloc(void * p, void * dev, size_t size, void ** out) {
    return rt_buffer_alloc_impl(p, dev, size, false, out);
}

enum flagos_core_status rt_buffer_alloc_weight(void * p, void * dev, size_t size, void ** out) {
    return rt_buffer_alloc_impl(p, dev, size, true, out);
}

void rt_buffer_free(void * p, void * buf) {
    auto * d    = static_cast<zhouyi_adapter_context *>(p);
    auto * pbuf = static_cast<zhouyi_plugin_buffer *>(buf);
    if (pbuf != nullptr) {
        void * base = d->table->buffer_base(pbuf);
        if (base != nullptr) {
            std::lock_guard<std::mutex> lock(d->alloc_mu);
            d->allocs.erase(reinterpret_cast<uintptr_t>(base));
        }
    }
    d->table->buffer_free(pbuf);
}

void * rt_buffer_base(void * p, void * buf) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return d->table->buffer_base(static_cast<zhouyi_plugin_buffer *>(buf));
}

enum flagos_core_status rt_buffer_clear(void * p, void * buf, uint8_t value, size_t size) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->buffer_clear(static_cast<zhouyi_plugin_buffer *>(buf), value, size));
}

enum flagos_core_status rt_mem_write(void * p, void * buf, size_t off, const void * src, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->mem_write(static_cast<zhouyi_plugin_buffer *>(buf), off, src, sz));
}

enum flagos_core_status rt_mem_read(void * p, void * buf, size_t off, void * dst, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->mem_read(static_cast<zhouyi_plugin_buffer *>(buf), off, dst, sz));
}

enum flagos_core_status rt_mem_fill(void * p, void * buf, size_t off, uint8_t val, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->mem_fill(static_cast<zhouyi_plugin_buffer *>(buf), off, val, sz));
}

enum flagos_core_status rt_mem_copy_d2d(void * p, void * dst, size_t doff, void * src, size_t soff, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->mem_copy_d2d(static_cast<zhouyi_plugin_buffer *>(dst), doff,
                                                 static_cast<zhouyi_plugin_buffer *>(src), soff, sz));
}

enum flagos_core_status rt_tensor_set(void * p, ggml_tensor * storage, const void * data, size_t soff, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    const uint32_t lay = rt_tensor_layout(p, storage);
    const size_t alloc_sz = rt_tensor_alloc_size(p, storage);
    zhouyi_plugin_buffer * buf = nullptr;
    size_t buf_off = 0;
    if (!resolve_device_alloc(d, storage->data, alloc_sz, &buf, &buf_off)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    const size_t ggml_row_sz = static_cast<size_t>(storage->nb[1]);
    if (ggml_row_sz == 0 || (soff % ggml_row_sz) != 0 || (sz % ggml_row_sz) != 0) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    const int32_t row_start = static_cast<int32_t>(soff / ggml_row_sz);
    const int32_t n_rows    = static_cast<int32_t>(sz / ggml_row_sz);
    const int32_t K         = static_cast<int32_t>(storage->ne[0]);
    if (lay == ZY_LAYOUT_Q8_0) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->pack_q8_0_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_BF16) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->pack_bf16_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q5_K) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->pack_q5_k_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_0) {
        const size_t packed_row = d->table->packed_q4_0_bytes(1, K);
        return to_core_status(d->table->pack_q4_0_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q8_AS_Q4) {
        const size_t packed_row = d->table->packed_q4_0_bytes(1, K);
        return to_core_status(d->table->pack_q4_0_from_q8_0(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_K) {
        const size_t packed_row = d->table->packed_q4_k_bytes(1, K);
        return to_core_status(d->table->pack_q4_k_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_1) {
        const size_t packed_row = d->table->packed_q4_k_bytes(1, K);
        return to_core_status(d->table->pack_q4_1_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q6_K) {
        const size_t packed_row = d->table->packed_q6_k_bytes(1, K);
        return to_core_status(d->table->pack_q6_k_from_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    return to_core_status(d->table->mem_write(buf, buf_off + soff, data, sz));
}

enum flagos_core_status rt_tensor_get(void * p, const ggml_tensor * storage, void * data, size_t soff, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    const uint32_t lay = rt_tensor_layout(p, storage);
    const size_t alloc_sz = rt_tensor_alloc_size(p, storage);
    zhouyi_plugin_buffer * buf = nullptr;
    size_t buf_off = 0;
    if (!resolve_device_alloc(d, storage->data, alloc_sz, &buf, &buf_off)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    const size_t ggml_row_sz = static_cast<size_t>(storage->nb[1]);
    if (ggml_row_sz == 0 || (soff % ggml_row_sz) != 0 || (sz % ggml_row_sz) != 0) {
        return FLAGOS_CORE_STATUS_UNSUPPORTED;
    }
    const int32_t row_start = static_cast<int32_t>(soff / ggml_row_sz);
    const int32_t n_rows    = static_cast<int32_t>(sz / ggml_row_sz);
    const int32_t K         = static_cast<int32_t>(storage->ne[0]);
    if (lay == ZY_LAYOUT_Q8_0) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->unpack_q8_0_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_BF16) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->unpack_bf16_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q5_K) {
        const size_t packed_row = d->table->packed_q8_0_bytes(1, K);
        return to_core_status(d->table->unpack_q5_k_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_0) {
        const size_t packed_row = d->table->packed_q4_0_bytes(1, K);
        return to_core_status(d->table->unpack_q4_0_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q8_AS_Q4) {
        const size_t packed_row = d->table->packed_q4_0_bytes(1, K);
        return to_core_status(d->table->unpack_q4_0_to_q8_0(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_K) {
        const size_t packed_row = d->table->packed_q4_k_bytes(1, K);
        return to_core_status(d->table->unpack_q4_k_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q4_1) {
        const size_t packed_row = d->table->packed_q4_k_bytes(1, K);
        return to_core_status(d->table->unpack_q4_1_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    if (lay == ZY_LAYOUT_Q6_K) {
        const size_t packed_row = d->table->packed_q6_k_bytes(1, K);
        return to_core_status(d->table->unpack_q6_k_to_ggml(buf, buf_off + static_cast<size_t>(row_start) * packed_row,
                                                            data, n_rows, K));
    }
    return to_core_status(d->table->mem_read(buf, buf_off + soff, data, sz));
}

enum flagos_core_status rt_tensor_fill(void * p, ggml_tensor * storage, uint8_t val, size_t soff, size_t sz) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    const size_t alloc_sz = rt_tensor_alloc_size(p, storage);
    zhouyi_plugin_buffer * buf = nullptr;
    size_t buf_off = 0;
    if (!resolve_device_alloc(d, storage->data, alloc_sz, &buf, &buf_off)) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    if (soff == 0 && sz == ggml_nbytes(storage)) {
        return to_core_status(d->table->mem_fill(buf, buf_off, val, alloc_sz));
    }
    return to_core_status(d->table->mem_fill(buf, buf_off + soff, val, sz));
}

enum flagos_core_status rt_stream_create(void * p, void * dev, void ** out) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    zhouyi_plugin_stream * s = nullptr;
    auto st = d->table->stream_create(static_cast<zhouyi_plugin_device *>(dev), &s);
    *out = s;
    return to_core_status(st);
}

void rt_stream_destroy(void * p, void * stream) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    d->table->stream_destroy(static_cast<zhouyi_plugin_stream *>(stream));
}

enum flagos_core_status rt_stream_synchronize(void * p, void * stream) {
    auto * d = static_cast<zhouyi_adapter_context *>(p);
    return to_core_status(d->table->stream_synchronize(static_cast<zhouyi_plugin_stream *>(stream)));
}

bool is_row_broadcast_ok(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * dst) {
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(dst)) return false;
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(a, dst)) return false;
    if (ggml_are_same_shape(a, b)) return true;
    /* Contiguous prefix broadcast: b matches leading dims of a (e.g. [ne0] or [ne0, ne1]) and is 1 on trailing dims */
    bool in_tail = false;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (!in_tail) {
            if (b->ne[d] == a->ne[d]) continue;
            if (d > 0 && b->ne[d] == 1) { in_tail = true; continue; }
            return false;
        } else {
            if (b->ne[d] != 1) return false;
        }
    }
    return true;
}

bool rt_supports_op(void * p, const ggml_tensor * op) {
    GGML_UNUSED(p);
    if (op == nullptr) return false;
    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return op->src[0] != nullptr && op->src[1] != nullptr &&
                   is_row_broadcast_ok(op->src[0], op->src[1], op);

        case GGML_OP_UNARY: {
            if (op->src[0] == nullptr || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) return false;
            const enum ggml_unary_op uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SOFTPLUS;
        }

        case GGML_OP_L2_NORM: {
            const ggml_tensor * a = op->src[0];
            if (a == nullptr || op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(a, op)) return false;
            return a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        }

        case GGML_OP_SSM_CONV: {
            const ggml_tensor * s0 = op->src[0];
            const ggml_tensor * s1 = op->src[1];
            if (s0 == nullptr || s1 == nullptr) return false;
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->ne[1] <= 4) return false; /* Keep M<=4 Decode conv state on cached CPU (zero copy!) */
            return ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op);
        }

        case GGML_OP_FILL: {
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) return false;
            return op->nb[0] == ggml_type_size(op->type);
        }

        case GGML_OP_GATED_DELTA_NET: {
            const ggml_tensor * q    = op->src[0];
            const ggml_tensor * k    = op->src[1];
            const ggml_tensor * v    = op->src[2];
            const ggml_tensor * g    = op->src[3];
            const ggml_tensor * beta = op->src[4];
            const ggml_tensor * s_in = op->src[5];
            if (!q || !k || !v || !g || !beta || !s_in || op->src[6] != nullptr) return false;
            if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
                g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || s_in->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 0) != 1) return false; /* K == 1 snapshot */
            if (v->ne[2] <= 4) return false; /* Keep M<=4 Decode recurrent state in cached CPU LPDDR5 (zero 2MiB/layer copy!) */
            if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v)) return false;
            if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(s_in) || !ggml_is_contiguous(op)) return false;
            const int64_t S_v = v->ne[0];
            if (S_v <= 0 || S_v > 512) return false;
            if (g->ne[0] != 1 && g->ne[0] != S_v) return false;
            if (beta->ne[0] != 1) return false;
            return true;
        }

        case GGML_OP_SCALE: {
            if (op->src[0] == nullptr || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            return ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]);
        }

        case GGML_OP_DSV4_HC_PRE: {
            const ggml_tensor * x = op->src[0];
            const ggml_tensor * w = op->src[1];
            if (x == nullptr || w == nullptr) return false;
            if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(op)) return false;
            return x->ne[3] == 1 && x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0;
        }

        case GGML_OP_DSV4_HC_POST: {
            const ggml_tensor * x    = op->src[0];
            const ggml_tensor * res  = op->src[1];
            const ggml_tensor * post = op->src[2];
            const ggml_tensor * comb = op->src[3];
            if (x == nullptr || res == nullptr || post == nullptr || comb != nullptr) return false;
            if (x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(x) || !ggml_is_contiguous(res) || !ggml_is_contiguous(post) || !ggml_is_contiguous(op)) return false;
            return res->ne[3] == 1 && res->ne[0] > 0 && res->ne[1] > 0 && res->ne[2] > 0;
        }

        case GGML_OP_GLU: {
            if (op->src[0] == nullptr || op->src[1] == nullptr) return false;
            if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1])) return false;
            if (!ggml_are_same_shape(op->src[0], op->src[1]) || !ggml_are_same_shape(op->src[0], op)) return false;
            return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU;
        }

        case GGML_OP_RMS_NORM: {
            if (op->src[0] == nullptr || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) return false;
            const int64_t dim = op->ne[0];
            return dim > 0 && dim <= 4096 && (dim % 8) == 0;
        }

        case GGML_OP_MUL_MAT: {
            const ggml_tensor * w = op->src[0];
            const ggml_tensor * x = op->src[1];
            if (w == nullptr || x == nullptr || op->src[2] != nullptr) return false;
            if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) return false;
            /* Non-batched 2D matrix multiply: W[K, N] x X[K, M] -> Y[N, M] */
            if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
            const int64_t K = w->ne[0];
            const int64_t N = w->ne[1];
            const int64_t M = x->ne[1];
            if (K <= 0 || N <= 0 || M <= 0 || x->ne[0] != K) return false;
            const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
            if (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q5_K) {
                if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) return false;
                return is_repackable_quant_weight(w) && K <= 8192;
            }
            if (w->type == GGML_TYPE_Q4_0) {
                if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) return false;
                return is_repackable_quant_weight(w) && K <= 8192;
            }
            if (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q4_1) {
                if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) return false;
                return is_repackable_quant_weight(w) && K <= 65536;
            }
            if (w->type == GGML_TYPE_F16) {
                return K <= 8192;
            }
            /* Leave FP32 weights (e.g., MoE router ffn_gate_inp) on CPU cached LPDDR5 NEON/KleidiAI */
            return false;
        }

        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor * w   = op->src[0];
            const ggml_tensor * b   = op->src[1];
            const ggml_tensor * ids = op->src[2];
            if (w == nullptr || b == nullptr || ids == nullptr) return false;
            if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            if (!ggml_is_contiguous(w) || !ggml_is_contiguous(b) || !ggml_is_contiguous(op)) return false;
            if (ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0) return false;
            if (w->ne[3] != 1 || b->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            const int64_t K        = w->ne[0];
            const int64_t N        = w->ne[1];
            const int64_t n_expert = w->ne[2];
            const int64_t n_used   = ids->ne[0];
            const int64_t n_tokens = ids->ne[1];
            if (K <= 0 || N <= 0 || n_expert <= 0 || n_used <= 0 || n_tokens <= 0) return false;
            if (b->ne[0] != K || b->ne[2] != n_tokens || (b->ne[1] != 1 && b->ne[1] != n_used)) return false;
            if (op->ne[0] != N || op->ne[1] != n_used || op->ne[2] != n_tokens || op->ne[3] != 1) return false;
            if (ggml_nbytes(b) > 256ULL * 1024 * 1024 || ggml_nbytes(op) > 256ULL * 1024 * 1024) return false;
            const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
            if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) return false;
            if (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K) {
                return is_repackable_quant_weight(w) && K <= 65536;
            }
            if (w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q8_0) {
                return is_repackable_quant_weight(w) && K <= 8192;
            }
            return false;
        }

        case GGML_OP_ROPE: {
            const ggml_tensor * a    = op->src[0];
            const ggml_tensor * pos  = op->src[1];
            const ggml_tensor * freq = op->src[2];
            if (a == nullptr || pos == nullptr) return false;
            if (a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) return false;
            if (a->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_is_contiguous(pos)) return false;
            if (freq != nullptr && (freq->type != GGML_TYPE_F32 || !ggml_is_contiguous(freq))) return false;
            const int32_t mode   = ggml_get_op_params_i32(op, 2);
            const int32_t n_dims = ggml_get_op_params_i32(op, 1);
            const int32_t n_offs = ggml_get_op_params_i32(op, 15);
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
                mode != GGML_ROPE_TYPE_MROPE  && mode != GGML_ROPE_TYPE_VISION &&
                mode != GGML_ROPE_TYPE_IMROPE) {
                return false;
            }
            if (n_dims <= 0 || (n_dims & 1) != 0 || n_offs < 0 || (n_offs & 1) != 0) return false;
            if (mode == GGML_ROPE_TYPE_VISION) {
                if (n_dims != op->ne[0] / 2 || (op->ne[0] & 1) != 0 || n_offs != 0) return false;
            } else {
                if (n_offs + n_dims > op->ne[0]) return false;
            }
            return true;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor * q    = op->src[0];
            const ggml_tensor * k    = op->src[1];
            const ggml_tensor * v    = op->src[2];
            const ggml_tensor * mask = op->src[3];
            if (q == nullptr || k == nullptr || v == nullptr) return false;
            /* Reject optional sinks, kv_rows, and indexed bias */
            if (op->src[4] != nullptr || op->src[5] != nullptr || op->src[6] != nullptr || op->src[7] != nullptr) {
                return false;
            }
            if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) ||
                (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_F32)) {
                return false;
            }
            if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t))) {
                return false;
            }
            if (q->nb[0] != sizeof(float) || op->nb[0] != sizeof(float) || !ggml_is_contiguous(op)) return false;
            if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) return false;
            if (q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1]) return false;
            if (op->ne[0] != v->ne[0] || op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1] || op->ne[3] != q->ne[3]) {
                return false;
            }
            if (q->ne[2] % k->ne[2] != 0 || q->ne[3] % k->ne[3] != 0 ||
                q->ne[2] % v->ne[2] != 0 || q->ne[3] % v->ne[3] != 0) {
                return false;
            }
            /* Bound head dims to NPU LSRAM MMA range (16..256); leave D=512 on multi-thread CPU */
            if (q->ne[0] > 256 || v->ne[0] > 256) return false;
            return true;
        }

        case GGML_OP_SET_ROWS: {
            const ggml_tensor * src  = op->src[0];
            const ggml_tensor * idxs = op->src[1];
            if (src == nullptr || idxs == nullptr) return false;
            if ((src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) ||
                (op->type  != GGML_TYPE_F32 && op->type  != GGML_TYPE_F16) ||
                (idxs->type != GGML_TYPE_I64 && idxs->type != GGML_TYPE_I32)) {
                return false;
            }
            if (src->nb[0] != ggml_type_size(src->type) || op->nb[0] != ggml_type_size(op->type)) {
                return false;
            }
            if (src->ne[0] != op->ne[0] || src->ne[2] != op->ne[2] || src->ne[3] != op->ne[3]) return false;
            if (idxs->ne[0] != src->ne[1] || src->ne[2] % idxs->ne[1] != 0 || src->ne[3] % idxs->ne[2] != 0) {
                return false;
            }
            return true;
        }

        default:
            return false;
    }
}

void * rt_plan_create(void * p) {
    GGML_UNUSED(p);
    return new zhouyi_plan_payload();
}

void rt_plan_destroy(void * p, void * plan) {
    GGML_UNUSED(p);
    delete static_cast<zhouyi_plan_payload *>(plan);
}

void rt_plan_reset(void * p, void * plan) {
    GGML_UNUSED(p);
    auto * pl = static_cast<zhouyi_plan_payload *>(plan);
    if (pl != nullptr) {
        pl->steps.clear();
        pl->diag.clear();
    }
}

const char * op_kind_label(enum zhouyi_op_kind k) {
    switch (k) {
        case ZHOUYI_OP_ADD_F32:               return "zhouyi_add_f32";
        case ZHOUYI_OP_MUL_F32:               return "zhouyi_mul_f32";
        case ZHOUYI_OP_SILU_F32:              return "zhouyi_silu_f32";
        case ZHOUYI_OP_SWIGLU_F32:            return "zhouyi_swiglu_fused";
        case ZHOUYI_OP_RMS_NORM_F32:          return "zhouyi_rmsnorm_f32";
        case ZHOUYI_OP_MUL_MAT_Q8_0:          return "zhouyi_mul_mat_q8_0";
        case ZHOUYI_OP_MUL_MAT_Q4_0:          return "zhouyi_mul_mat_q4_0";
        case ZHOUYI_OP_MUL_MAT_Q4_K:          return "zhouyi_mul_mat_q4_k";
        case ZHOUYI_OP_MUL_MAT_Q6_K:          return "zhouyi_mul_mat_q6_k";
        case ZHOUYI_OP_MUL_MAT_F16:           return "zhouyi_mul_mat_f16";
        case ZHOUYI_OP_MUL_MAT_F32:           return "zhouyi_mul_mat_f32";
        case ZHOUYI_OP_FUSED_RMSNORM_GEMV_Q8:  return "zhouyi_fused_rmsnorm_gemv_q8";
        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_0: return "zhouyi_fused_swiglu_gemv_q4_0";
        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_K: return "zhouyi_fused_swiglu_gemv_q4_k";
        case ZHOUYI_OP_FUSED_QKV_GEMV_Q4_0:    return "zhouyi_fused_qkv_gemv_q4_0";
        case ZHOUYI_OP_FUSED_QKV_GEMV_Q4_K:    return "zhouyi_fused_qkv_gemv_q4_k";
        case ZHOUYI_OP_MUL_MAT_ID_Q4_K:        return "zhouyi_mul_mat_id_q4_k";
        case ZHOUYI_OP_MUL_MAT_ID_Q6_K:        return "zhouyi_mul_mat_id_q6_k";
        case ZHOUYI_OP_MUL_MAT_ID_Q4_0:        return "zhouyi_mul_mat_id_q4_0";
        case ZHOUYI_OP_MUL_MAT_ID_Q8_0:        return "zhouyi_mul_mat_id_q8_0";
        case ZHOUYI_OP_FUSED_MOE_SWIGLU_Q4_K:  return "zhouyi_fused_moe_swiglu_q4_k";
        case ZHOUYI_OP_ROPE_F32:               return "zhouyi_rope_f32";
        case ZHOUYI_OP_FLASH_ATTN_EXT:         return "zhouyi_flash_attn_ext";
        case ZHOUYI_OP_SET_ROWS:               return "zhouyi_set_rows";
        case ZHOUYI_OP_SIGMOID_F32:            return "zhouyi_sigmoid_f32";
        case ZHOUYI_OP_SCALE_F32:              return "zhouyi_scale_f32";
        case ZHOUYI_OP_DSV4_HC_PRE_F32:        return "zhouyi_dsv4_hc_pre_f32";
        case ZHOUYI_OP_DSV4_HC_POST_F32:       return "zhouyi_dsv4_hc_post_f32";
        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q8_0: return "zhouyi_fused_swiglu_gemv_q8_0";
        case ZHOUYI_OP_FUSED_QKV_GEMV_Q8_0:    return "zhouyi_fused_qkv_gemv_q8_0";
        case ZHOUYI_OP_FUSED_HC_MIX_Q8:        return "zhouyi_fused_hc_mix_q8";
        case ZHOUYI_OP_SSM_CONV_F32:           return "zhouyi_ssm_conv_f32";
        case ZHOUYI_OP_GATED_DELTA_NET_F32:    return "zhouyi_gated_delta_net_f32";
        case ZHOUYI_OP_L2_NORM_F32:            return "zhouyi_l2_norm_f32";
        case ZHOUYI_OP_SOFTPLUS_F32:           return "zhouyi_softplus_f32";
        case ZHOUYI_OP_FILL:                   return "zhouyi_fill";
        case ZHOUYI_OP_CPY:                    return "zhouyi_cpy";
        case ZHOUYI_OP_CONCAT:                 return "zhouyi_concat";
    }
    return "zhouyi_unknown";
}

size_t tensor_access_span(const ggml_tensor * t) {
    if (t == nullptr) return 0;
    size_t span = ggml_row_size(t->type, t->ne[0]);
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (t->ne[i] > 1) {
            span += static_cast<size_t>(t->ne[i] - 1) * static_cast<size_t>(t->nb[i]);
        }
    }
    return span;
}

bool resolve_tensor(zhouyi_adapter_context * d, const ggml_tensor * t,
                    zhouyi_plugin_buffer ** out_buf, size_t * out_off) {
    if (t == nullptr || t->data == nullptr) return false;
    const uint32_t lay = rt_tensor_layout(d, t);
    const size_t sz = (lay == ZY_LAYOUT_PLAIN) ? tensor_access_span(t) : rt_tensor_alloc_size(d, t);
    return resolve_device_alloc(d, t->data, sz, out_buf, out_off);
}

bool tensor_used_after(const ggml_cgraph * g, const ggml_tensor * target, int after_idx) {
    for (int j = after_idx + 1; j < g->n_nodes; j++) {
        const ggml_tensor * n = g->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (n->src[s] == target) return true;
        }
    }
    return false;
}

int next_non_empty_idx(const ggml_cgraph * g, int start_idx) {
    for (int j = start_idx; j < g->n_nodes; j++) {
        const ggml_tensor * n = g->nodes[j];
        if (!ggml_op_is_empty(n->op) && !ggml_is_empty(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return j;
        }
    }
    return -1;
}

bool rt_plan_build(void * p, void * plan, ggml_cgraph * g, bool want_names, flagos_core_plan_summary * out) {
    auto * d  = static_cast<zhouyi_adapter_context *>(p);
    auto * pl = static_cast<zhouyi_plan_payload *>(plan);
    if (d == nullptr || pl == nullptr || g == nullptr || out == nullptr) return false;

    std::vector<zhouyi_op_desc>        new_steps;
    std::vector<flagos_core_diag_step> new_diag;
    new_steps.reserve(static_cast<size_t>(g->n_nodes));

    for (int i = 0; i < g->n_nodes; i++) {
        const ggml_tensor * node = g->nodes[i];
        if (ggml_op_is_empty(node->op) || ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!rt_supports_op(p, node)) {
            return false;
        }

        // Fusion Pattern 1: SILU(gate) + MUL(silu_out, up) -> single fused SWIGLU step!
        if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU &&
            i + 1 < g->n_nodes && g->nodes[i + 1]->op == GGML_OP_MUL) {
            const ggml_tensor * mul = g->nodes[i + 1];
            const ggml_tensor * up  = nullptr;
            if (mul->src[0] == node && ggml_are_same_shape(node->src[0], mul->src[1])) {
                up = mul->src[1];
            } else if (mul->src[1] == node && ggml_are_same_shape(node->src[0], mul->src[0])) {
                up = mul->src[0];
            }
            if (up != nullptr && !tensor_used_after(g, node, i + 1)) {
                zhouyi_op_desc desc = {};
                desc.kind = ZHOUYI_OP_SWIGLU_F32;
                desc.n    = static_cast<int32_t>(ggml_nelements(mul));
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, up,           &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, mul,          &desc.dst_buf,  &desc.dst_off)) {
                    return false;
                }
                new_steps.push_back(desc);
                if (want_names) {
                    new_diag.push_back({ static_cast<uint64_t>(desc.kind), mul, op_kind_label(desc.kind) });
                }
                i++; /* consume MUL too */
                continue;
            }
        }

        // Fusion Pattern 2: RMS_NORM(x) [+ optional MUL(norm, w)] + MUL_MAT(W_q8_0, x_norm, M=1, K<=4096)
        if (node->op == GGML_OP_RMS_NORM && i + 1 < g->n_nodes && node->ne[1] == 1 &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->ne[0] <= 4096 && (node->ne[0] % 32) == 0) {
            const ggml_tensor * norm_w = nullptr;
            const ggml_tensor * mm     = nullptr;
            int consume = 0;
            if (g->nodes[i + 1]->op == GGML_OP_MUL_MAT && g->nodes[i + 1]->src[1] == node &&
                !tensor_used_after(g, node, i + 1)) {
                mm = g->nodes[i + 1];
                consume = 1;
            } else if (i + 2 < g->n_nodes && g->nodes[i + 1]->op == GGML_OP_MUL &&
                       g->nodes[i + 2]->op == GGML_OP_MUL_MAT && g->nodes[i + 2]->src[1] == g->nodes[i + 1] &&
                       !tensor_used_after(g, node, i + 1) && !tensor_used_after(g, g->nodes[i + 1], i + 2)) {
                const ggml_tensor * mul = g->nodes[i + 1];
                if (mul->src[0] == node && ggml_are_same_shape(node, mul->src[1])) norm_w = mul->src[1];
                else if (mul->src[1] == node && ggml_are_same_shape(node, mul->src[0])) norm_w = mul->src[0];
                if (norm_w != nullptr) {
                    mm = g->nodes[i + 2];
                    consume = 2;
                }
            }
            if (mm != nullptr && effective_w_type(p, mm->src[0]) == GGML_TYPE_Q8_0 && mm->src[1]->ne[1] == 1 && rt_supports_op(p, mm)) {
                zhouyi_op_desc desc = {};
                desc.kind = ZHOUYI_OP_FUSED_RMSNORM_GEMV_Q8;
                desc.m    = 1;
                desc.n    = static_cast<int32_t>(mm->src[0]->ne[1]);
                desc.k    = static_cast<int32_t>(mm->src[0]->ne[0]);
                std::memcpy(&desc.eps, node->op_params, sizeof(float));
                if (!resolve_tensor(d, mm->src[0],  &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, node->src[0], &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, mm,           &desc.dst_buf,  &desc.dst_off)) {
                    return false;
                }
                if (norm_w != nullptr && !resolve_tensor(d, norm_w, &desc.src2_buf, &desc.src2_off)) {
                    return false;
                }
                new_steps.push_back(desc);
                if (want_names) {
                    new_diag.push_back({ static_cast<uint64_t>(desc.kind), mm, op_kind_label(desc.kind) });
                }
                i += consume;
                continue;
            }
        }

        // Fusion Pattern 3: RMS_NORM(x[M, D]) + MUL(norm, w[1, D]) -> single weighted RMS_NORM_F32!
        if (node->op == GGML_OP_RMS_NORM && i + 1 < g->n_nodes && g->nodes[i + 1]->op == GGML_OP_MUL &&
            !tensor_used_after(g, node, i + 1)) {
            const ggml_tensor * mul = g->nodes[i + 1];
            const ggml_tensor * w = nullptr;
            if (mul->src[0] == node && mul->src[1] != nullptr &&
                mul->src[1]->ne[0] == node->ne[0] && ggml_nrows(mul->src[1]) == 1) {
                w = mul->src[1];
            } else if (mul->src[1] == node && mul->src[0] != nullptr &&
                       mul->src[0]->ne[0] == node->ne[0] && ggml_nrows(mul->src[0]) == 1) {
                w = mul->src[0];
            }
            if (w != nullptr && ggml_is_contiguous(w) && w->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node, mul)) {
                zhouyi_op_desc desc = {};
                desc.kind = ZHOUYI_OP_RMS_NORM_F32;
                desc.m    = static_cast<int32_t>(ggml_nrows(node));
                desc.n    = static_cast<int32_t>(node->ne[0]);
                std::memcpy(&desc.eps, node->op_params, sizeof(float));
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, w,            &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, mul,          &desc.dst_buf,  &desc.dst_off)) {
                    return false;
                }
                new_steps.push_back(desc);
                if (want_names) {
                    new_diag.push_back({ static_cast<uint64_t>(desc.kind), mul, op_kind_label(desc.kind) });
                }
                i++; /* consume MUL too */
                continue;
            }
        }

        // Fusion Pattern 7: 1-ioctl Fused Hyper-Connection Mix (M=1, Qwen4 / DeepSeek-V4):
        //   MUL_MAT(w_down_inject, xn) -> SCALE(s_dn) -> SILU(lo) -> MUL_MAT(w_up, lo) -> DSV4_HC_PRE(xn, gate, s_pre)
        // Eliminates 1 KMD ioctl + SCALE + SILU + gate[8192] DDR traffic + CPU DSV4_HC_PRE staging (80x/token)!
        if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] == 1 &&
            (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_BF16) &&
            node->src[0]->ne[0] <= 8192 && node->src[0]->ne[1] <= 384) {
            const int i1 = next_non_empty_idx(g, i + 1);
            if (i1 >= 0 && g->nodes[i1]->op == GGML_OP_SCALE && rt_supports_op(p, g->nodes[i1]) &&
                g->nodes[i1]->src[0] == node && ggml_get_op_params_f32(g->nodes[i1], 1) == 0.0f &&
                !tensor_used_after(g, node, i1)) {
                const ggml_tensor * n1 = g->nodes[i1];
                const int i2 = next_non_empty_idx(g, i1 + 1);
                if (i2 >= 0 && g->nodes[i2]->op == GGML_OP_UNARY && rt_supports_op(p, g->nodes[i2]) &&
                    ggml_get_unary_op(g->nodes[i2]) == GGML_UNARY_OP_SILU) {
                    const ggml_tensor * n2 = g->nodes[i2];
                    const ggml_tensor * lo_src = n2->src[0];
                    const bool lo_ok = (lo_src == n1) || (lo_src != nullptr && lo_src->view_src == n1 && lo_src->view_offs == 0);
                    const int64_t K_up = lo_ok ? ggml_nelements(lo_src) : 0;
                    if (lo_ok && K_up > 0 && K_up <= 512 && (K_up % 32) == 0 && K_up <= node->src[0]->ne[1]) {
                        const int i3 = next_non_empty_idx(g, i2 + 1);
                        if (i3 >= 0 && g->nodes[i3]->op == GGML_OP_MUL_MAT && rt_supports_op(p, g->nodes[i3]) &&
                            g->nodes[i3]->src[1] == n2 &&
                            (g->nodes[i3]->src[0]->type == GGML_TYPE_Q8_0 || g->nodes[i3]->src[0]->type == GGML_TYPE_BF16) &&
                            g->nodes[i3]->src[0]->ne[0] == K_up &&
                            g->nodes[i3]->src[0]->ne[1] == node->src[0]->ne[0] &&
                            !tensor_used_after(g, n2, i3)) {
                            const ggml_tensor * n3 = g->nodes[i3];
                            const int i4 = next_non_empty_idx(g, i3 + 1);
                            if (i4 >= 0 && g->nodes[i4]->op == GGML_OP_DSV4_HC_PRE && rt_supports_op(p, g->nodes[i4])) {
                                const ggml_tensor * n4 = g->nodes[i4];
                                const int32_t gated  = ggml_get_op_params_i32(n4, 1);
                                const int64_t n_embd = n4->src[0]->ne[0];
                                const int64_t hc     = n4->src[0]->ne[1];
                                const int64_t nt     = n4->src[0]->ne[2];
                                if (gated == 1 && nt == 1 && hc > 0 && (n_embd % 16) == 0 &&
                                    n_embd * hc == node->src[0]->ne[0] &&
                                    n4->src[0]->data == node->src[1]->data &&
                                    n4->src[1]->data == n3->data &&
                                    n4->data != node->src[1]->data &&
                                    n1->data != node->src[1]->data &&
                                    n4->data != n1->data &&
                                    !tensor_used_after(g, n3, i4)) {
                                    zhouyi_op_desc desc = {};
                                    desc.kind = ZHOUYI_OP_FUSED_HC_MIX_Q8;
                                    desc.m    = static_cast<int32_t>(hc);
                                    desc.k    = static_cast<int32_t>(node->src[0]->ne[0]); /* K_down */
                                    desc.n    = static_cast<int32_t>(node->src[0]->ne[1]); /* N_down */
                                    desc.n1   = static_cast<int32_t>(K_up);
                                    desc.n2   = static_cast<int32_t>(n_embd);
                                    desc.eps  = ggml_get_op_params_f32(n1, 0); /* scale_down */
                                    desc.bias = ggml_get_op_params_f32(n4, 0); /* scale_pre  */
                                    if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                                        !resolve_tensor(d, n3->src[0],   &desc.src1_buf, &desc.src1_off) ||
                                        !resolve_tensor(d, node->src[1], &desc.src2_buf, &desc.src2_off) ||
                                        !resolve_tensor(d, n4,           &desc.dst_buf,  &desc.dst_off)  ||
                                        !resolve_tensor(d, n1,           &desc.dst1_buf, &desc.dst1_off)) {
                                        return false;
                                    }
                                    new_steps.push_back(desc);
                                    if (want_names) {
                                        new_diag.push_back({ static_cast<uint64_t>(desc.kind), n4, op_kind_label(desc.kind) });
                                    }
                                    i = i4;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fusion Pattern 4: Decode Gate + Up + SwiGLU GEMV (M=1, K<=4096, Q4_0 / Q4_K / Q8_0 / BF16)
        // Eliminates 1 GEMV ioctl + 1 redundant x_quant + entire SwiGLU op & DDR intermediate!
        if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] == 1 &&
            node->src[0]->ne[0] <= 4096 &&
            (node->src[0]->type == GGML_TYPE_Q4_0 || node->src[0]->type == GGML_TYPE_Q4_K ||
             node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_BF16)) {
            const int i1 = next_non_empty_idx(g, i + 1);
            if (i1 >= 0 && g->nodes[i1]->op == GGML_OP_MUL_MAT && rt_supports_op(p, g->nodes[i1])) {
                const ggml_tensor * n0 = node;
                const ggml_tensor * n1 = g->nodes[i1];
                const ggml_type t0 = effective_w_type(p, n0->src[0]);
                const ggml_type t1 = effective_w_type(p, n1->src[0]);
                const bool same_fam = (t1 == t0) ||
                                      ((t0 == GGML_TYPE_Q8_0 || t0 == GGML_TYPE_BF16) &&
                                       (t1 == GGML_TYPE_Q8_0 || t1 == GGML_TYPE_BF16));
                if (n1->src[1] == n0->src[1] && same_fam &&
                    n1->src[0]->ne[0] == n0->src[0]->ne[0] && n1->src[0]->ne[1] == n0->src[0]->ne[1]) {
                    const int i2 = next_non_empty_idx(g, i1 + 1);
                    const ggml_tensor * w_gate = nullptr;
                    const ggml_tensor * w_up   = nullptr;
                    const ggml_tensor * dst_t  = nullptr;
                    int end_idx = -1;
                    if (i2 >= 0 && g->nodes[i2]->op == GGML_OP_GLU && rt_supports_op(p, g->nodes[i2]) &&
                        ggml_get_glu_op(g->nodes[i2]) == GGML_GLU_OP_SWIGLU) {
                        const ggml_tensor * glu = g->nodes[i2];
                        const int32_t swapped = ggml_get_op_params_i32(glu, 1);
                        const ggml_tensor * gt = swapped ? glu->src[1] : glu->src[0];
                        const ggml_tensor * ut = swapped ? glu->src[0] : glu->src[1];
                        if (((gt == n0 && ut == n1) || (gt == n1 && ut == n0)) &&
                            !tensor_used_after(g, n0, i2) && !tensor_used_after(g, n1, i2)) {
                            w_gate  = (gt == n0) ? n0->src[0] : n1->src[0];
                            w_up    = (ut == n0) ? n0->src[0] : n1->src[0];
                            dst_t   = glu;
                            end_idx = i2;
                        }
                    } else if (i2 >= 0 && g->nodes[i2]->op == GGML_OP_UNARY && rt_supports_op(p, g->nodes[i2]) &&
                               ggml_get_unary_op(g->nodes[i2]) == GGML_UNARY_OP_SILU) {
                        const int i3 = next_non_empty_idx(g, i2 + 1);
                        if (i3 >= 0 && g->nodes[i3]->op == GGML_OP_MUL && rt_supports_op(p, g->nodes[i3])) {
                            const ggml_tensor * silu = g->nodes[i2];
                            const ggml_tensor * mul  = g->nodes[i3];
                            const ggml_tensor * gt   = silu->src[0];
                            const ggml_tensor * ut   = (mul->src[0] == silu) ? mul->src[1]
                                                     : ((mul->src[1] == silu) ? mul->src[0] : nullptr);
                            if (ut != nullptr && ((gt == n0 && ut == n1) || (gt == n1 && ut == n0)) &&
                                !tensor_used_after(g, n0, i3) && !tensor_used_after(g, n1, i3) &&
                                !tensor_used_after(g, silu, i3)) {
                                w_gate  = (gt == n0) ? n0->src[0] : n1->src[0];
                                w_up    = (ut == n0) ? n0->src[0] : n1->src[0];
                                dst_t   = mul;
                                end_idx = i3;
                            }
                        }
                    }
                    if (dst_t != nullptr && end_idx >= 0) {
                        zhouyi_op_desc desc = {};
                        const ggml_type wt_gate = effective_w_type(p, w_gate);
                        if (wt_gate == GGML_TYPE_Q4_K) desc.kind = ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_K;
                        else if (wt_gate == GGML_TYPE_Q4_0) desc.kind = ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_0;
                        else desc.kind = ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q8_0;
                        desc.m = 1;
                        desc.n = static_cast<int32_t>(w_gate->ne[1]);
                        desc.k = static_cast<int32_t>(w_gate->ne[0]);
                        if (!resolve_tensor(d, w_gate,    &desc.src0_buf, &desc.src0_off) ||
                            !resolve_tensor(d, w_up,      &desc.src1_buf, &desc.src1_off) ||
                            !resolve_tensor(d, n0->src[1],&desc.src2_buf, &desc.src2_off) ||
                            !resolve_tensor(d, dst_t,     &desc.dst_buf,  &desc.dst_off)) {
                            return false;
                        }
                        new_steps.push_back(desc);
                        if (want_names) {
                            new_diag.push_back({ static_cast<uint64_t>(desc.kind), dst_t, op_kind_label(desc.kind) });
                        }
                        i = end_idx;
                        continue;
                    }
                }
            }
        }

        // Fusion Pattern 5: Decode 2-Way / 3-Way Shared-X GEMV (Q+K+V or QKV+Z or Indexer, M=1, K<=4096, Q4_0/Q4_K/Q8_0/BF16)
        // Also supports optional interleaved bias ADDs (e.g. Qwen2 Q/K/V biases), deferred right after QKV GEMV!
        if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] == 1 &&
            node->src[0]->ne[0] <= 4096 && (node->src[0]->ne[1] % 16) == 0 &&
            (node->src[0]->type == GGML_TYPE_Q4_0 || node->src[0]->type == GGML_TYPE_Q4_K ||
             node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_BF16)) {
            const ggml_tensor * shared_x = node->src[1];
            const ggml_type     qtype    = effective_w_type(p, node->src[0]);
            const bool          is_q8f   = (qtype == GGML_TYPE_Q8_0 || qtype == GGML_TYPE_BF16);
            const int64_t       K_dim    = node->src[0]->ne[0];

            const ggml_tensor * mms[3] = { node, nullptr, nullptr };
            const ggml_tensor * bias_adds[3] = { nullptr, nullptr, nullptr };
            int cnt = 1;
            int last_idx = i;
            int cursor = i;

            for (int k = 0; k < 3; k++) {
                // Check optional bias ADD immediately after mms[k]
                int nxt = next_non_empty_idx(g, cursor + 1);
                if (nxt >= 0 && g->nodes[nxt]->op == GGML_OP_ADD && rt_supports_op(p, g->nodes[nxt])) {
                    const ggml_tensor * add = g->nodes[nxt];
                    const ggml_tensor * b   = (add->src[0] == mms[k]) ? add->src[1]
                                            : ((add->src[1] == mms[k]) ? add->src[0] : nullptr);
                    if (b != nullptr && b != mms[k] && add->data != shared_x->data &&
                        ggml_are_same_shape(mms[k], add)) {
                        bias_adds[k] = add;
                        cursor = nxt;
                        last_idx = nxt;
                    }
                }
                if (cnt == 3) break;
                // Check next MUL_MAT sharing the same X and qtype
                int nxt_mm = next_non_empty_idx(g, cursor + 1);
                if (nxt_mm >= 0 && g->nodes[nxt_mm]->op == GGML_OP_MUL_MAT && rt_supports_op(p, g->nodes[nxt_mm])) {
                    const ggml_tensor * nm = g->nodes[nxt_mm];
                    const ggml_type nm_t = effective_w_type(p, nm->src[0]);
                    const bool nm_same = is_q8f ? (nm_t == GGML_TYPE_Q8_0 || nm_t == GGML_TYPE_BF16)
                                                : (nm_t == qtype);
                    if (nm->src[1] == shared_x && nm_same &&
                        nm->src[0]->ne[0] == K_dim && (nm->src[0]->ne[1] % 16) == 0 &&
                        nm->data != shared_x->data) {
                        mms[cnt++] = nm;
                        cursor = nxt_mm;
                        last_idx = nxt_mm;
                        continue;
                    }
                }
                break;
            }

            if (cnt >= 2) {
                zhouyi_op_desc desc = {};
                if (qtype == GGML_TYPE_Q4_K) desc.kind = ZHOUYI_OP_FUSED_QKV_GEMV_Q4_K;
                else if (qtype == GGML_TYPE_Q4_0) desc.kind = ZHOUYI_OP_FUSED_QKV_GEMV_Q4_0;
                else desc.kind = ZHOUYI_OP_FUSED_QKV_GEMV_Q8_0;
                desc.m  = 1;
                desc.k  = static_cast<int32_t>(K_dim);
                desc.n  = static_cast<int32_t>(mms[0]->src[0]->ne[1]);
                desc.n1 = static_cast<int32_t>(mms[1]->src[0]->ne[1]);
                desc.n2 = (cnt == 3) ? static_cast<int32_t>(mms[2]->src[0]->ne[1]) : 0;
                bool ok = resolve_tensor(d, mms[0]->src[0], &desc.src0_buf, &desc.src0_off) &&
                          resolve_tensor(d, mms[1]->src[0], &desc.src1_buf, &desc.src1_off) &&
                          resolve_tensor(d, shared_x,       &desc.src3_buf, &desc.src3_off) &&
                          resolve_tensor(d, mms[0],         &desc.dst_buf,  &desc.dst_off)  &&
                          resolve_tensor(d, mms[1],         &desc.dst1_buf, &desc.dst1_off);
                if (ok && cnt == 3) {
                    ok = resolve_tensor(d, mms[2]->src[0], &desc.src2_buf, &desc.src2_off) &&
                         resolve_tensor(d, mms[2],         &desc.dst2_buf, &desc.dst2_off);
                }
                if (!ok) return false;
                new_steps.push_back(desc);
                if (want_names) {
                    new_diag.push_back({ static_cast<uint64_t>(desc.kind), mms[cnt - 1], op_kind_label(desc.kind) });
                }
                // Emit any deferred bias ADD steps cleanly in order
                for (int k = 0; k < cnt; k++) {
                    if (bias_adds[k] == nullptr) continue;
                    const ggml_tensor * add = bias_adds[k];
                    zhouyi_op_desc ad = {};
                    ad.kind = ZHOUYI_OP_ADD_F32;
                    ad.m = static_cast<int32_t>(ggml_nrows(add));
                    ad.n = static_cast<int32_t>(add->ne[0]);
                    ad.src1_nrows = static_cast<int32_t>(ggml_nrows(add->src[1]));
                    if (!resolve_tensor(d, add->src[0], &ad.src0_buf, &ad.src0_off) ||
                        !resolve_tensor(d, add->src[1], &ad.src1_buf, &ad.src1_off) ||
                        !resolve_tensor(d, add,         &ad.dst_buf,  &ad.dst_off)) {
                        return false;
                    }
                    new_steps.push_back(ad);
                    if (want_names) {
                        new_diag.push_back({ static_cast<uint64_t>(ad.kind), add, op_kind_label(ad.kind) });
                    }
                }
                i = last_idx;
                continue;
            }
        }

        // Fusion Pattern 6: MoE Gate + Up + SwiGLU (Q4_K, shared-X, BOTH Decode and Prefill!)
        // Decode: single-launch gemv_q4_k_moe_swiglu_dma. Prefill: 100% X-cache hit + in-register NEON SwiGLU!
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0]->type == GGML_TYPE_Q4_K &&
            node->src[1]->ne[1] == 1) {
            const int i1 = next_non_empty_idx(g, i + 1);
            if (i1 >= 0 && g->nodes[i1]->op == GGML_OP_MUL_MAT_ID && rt_supports_op(p, g->nodes[i1])) {
                const ggml_tensor * n0 = node;
                const ggml_tensor * n1 = g->nodes[i1];
                if (n1->src[0]->type == GGML_TYPE_Q4_K &&
                    n1->src[1] == n0->src[1] && n1->src[2] == n0->src[2] &&
                    n1->src[0]->ne[0] == n0->src[0]->ne[0] &&
                    n1->src[0]->ne[1] == n0->src[0]->ne[1] &&
                    n1->src[0]->ne[2] == n0->src[0]->ne[2]) {
                    const int i2 = next_non_empty_idx(g, i1 + 1);
                    const ggml_tensor * w_gate = nullptr;
                    const ggml_tensor * w_up   = nullptr;
                    const ggml_tensor * dst_t  = nullptr;
                    int end_idx = -1;
                    if (i2 >= 0 && g->nodes[i2]->op == GGML_OP_GLU && rt_supports_op(p, g->nodes[i2]) &&
                        ggml_get_glu_op(g->nodes[i2]) == GGML_GLU_OP_SWIGLU) {
                        const ggml_tensor * glu = g->nodes[i2];
                        const int32_t swapped = ggml_get_op_params_i32(glu, 1);
                        const ggml_tensor * gt = swapped ? glu->src[1] : glu->src[0];
                        const ggml_tensor * ut = swapped ? glu->src[0] : glu->src[1];
                        if (((gt == n0 && ut == n1) || (gt == n1 && ut == n0)) &&
                            !tensor_used_after(g, n0, i2) && !tensor_used_after(g, n1, i2)) {
                            w_gate  = (gt == n0) ? n0->src[0] : n1->src[0];
                            w_up    = (ut == n0) ? n0->src[0] : n1->src[0];
                            dst_t   = glu;
                            end_idx = i2;
                        }
                    } else if (i2 >= 0 && g->nodes[i2]->op == GGML_OP_UNARY && rt_supports_op(p, g->nodes[i2]) &&
                               ggml_get_unary_op(g->nodes[i2]) == GGML_UNARY_OP_SILU) {
                        const int i3 = next_non_empty_idx(g, i2 + 1);
                        if (i3 >= 0 && g->nodes[i3]->op == GGML_OP_MUL && rt_supports_op(p, g->nodes[i3])) {
                            const ggml_tensor * silu = g->nodes[i2];
                            const ggml_tensor * mul  = g->nodes[i3];
                            const ggml_tensor * gt   = silu->src[0];
                            const ggml_tensor * ut   = (mul->src[0] == silu) ? mul->src[1]
                                                     : ((mul->src[1] == silu) ? mul->src[0] : nullptr);
                            if (ut != nullptr && ((gt == n0 && ut == n1) || (gt == n1 && ut == n0)) &&
                                !tensor_used_after(g, n0, i3) && !tensor_used_after(g, n1, i3) &&
                                !tensor_used_after(g, silu, i3)) {
                                w_gate  = (gt == n0) ? n0->src[0] : n1->src[0];
                                w_up    = (ut == n0) ? n0->src[0] : n1->src[0];
                                dst_t   = mul;
                                end_idx = i3;
                            }
                        }
                    }
                    if (w_gate != nullptr && w_up != nullptr && dst_t != nullptr) {
                        const ggml_tensor * ids = n0->src[2];
                        zhouyi_op_desc desc = {};
                        desc.kind       = ZHOUYI_OP_FUSED_MOE_SWIGLU_Q4_K;
                        desc.k          = static_cast<int32_t>(w_gate->ne[0]);
                        desc.n          = static_cast<int32_t>(w_gate->ne[1]);
                        desc.n1         = static_cast<int32_t>(w_gate->ne[2]);
                        desc.n2         = static_cast<int32_t>(ids->ne[0]);
                        desc.m          = static_cast<int32_t>(ids->ne[1]);
                        desc.src1_nrows = 1;
                        desc.ids_stride = static_cast<int32_t>(ids->nb[1] / sizeof(int32_t));
                        if (!resolve_tensor(d, w_gate,    &desc.src0_buf, &desc.src0_off) ||
                            !resolve_tensor(d, w_up,      &desc.src1_buf, &desc.src1_off) ||
                            !resolve_tensor(d, n0->src[1],&desc.src2_buf, &desc.src2_off) ||
                            !resolve_tensor(d, ids,       &desc.src3_buf, &desc.src3_off) ||
                            !resolve_tensor(d, dst_t,     &desc.dst_buf,  &desc.dst_off)) {
                            return false;
                        }
                        new_steps.push_back(desc);
                        if (want_names) {
                            new_diag.push_back({ static_cast<uint64_t>(desc.kind), dst_t, op_kind_label(desc.kind) });
                        }
                        i = end_idx;
                        continue;
                    }
                }
            }
        }

        // Standard single-op lowering
        zhouyi_op_desc desc = {};
        if (!resolve_tensor(d, node, &desc.dst_buf, &desc.dst_off)) return false;

        switch (node->op) {
            case GGML_OP_ADD:
            case GGML_OP_MUL:
                desc.kind = (node->op == GGML_OP_ADD) ? ZHOUYI_OP_ADD_F32 : ZHOUYI_OP_MUL_F32;
                if (ggml_are_same_shape(node->src[0], node->src[1])) {
                    desc.m = static_cast<int32_t>(ggml_nrows(node));
                    desc.n = static_cast<int32_t>(node->ne[0]);
                    desc.src1_nrows = desc.m;
                } else {
                    const int64_t b_ne = ggml_nelements(node->src[1]);
                    desc.n = static_cast<int32_t>(b_ne);
                    desc.m = static_cast<int32_t>(ggml_nelements(node) / b_ne);
                    desc.src1_nrows = 1;
                }
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, node->src[1], &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;

            case GGML_OP_UNARY: {
                const enum ggml_unary_op uop = ggml_get_unary_op(node);
                if (uop == GGML_UNARY_OP_SIGMOID)       desc.kind = ZHOUYI_OP_SIGMOID_F32;
                else if (uop == GGML_UNARY_OP_SOFTPLUS) desc.kind = ZHOUYI_OP_SOFTPLUS_F32;
                else                                    desc.kind = ZHOUYI_OP_SILU_F32;
                desc.n = static_cast<int32_t>(ggml_nelements(node));
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off)) return false;
                break;
            }

            case GGML_OP_L2_NORM: {
                const ggml_tensor * a = node->src[0];
                desc.kind         = ZHOUYI_OP_L2_NORM_F32;
                desc.m            = static_cast<int32_t>(node->ne[1] * node->ne[2] * node->ne[3]);
                desc.n            = static_cast<int32_t>(node->ne[0]);
                desc.l2_norm.ne0  = static_cast<int32_t>(node->ne[0]);
                desc.l2_norm.ne1  = static_cast<int32_t>(node->ne[1]);
                desc.l2_norm.ne2  = static_cast<int32_t>(node->ne[2]);
                desc.l2_norm.ne3  = static_cast<int32_t>(node->ne[3]);
                desc.l2_norm.nb01 = static_cast<int32_t>(a->nb[1]);
                desc.l2_norm.nb02 = static_cast<int32_t>(a->nb[2]);
                desc.l2_norm.nb03 = static_cast<int32_t>(a->nb[3]);
                desc.l2_norm.nb1  = static_cast<int32_t>(node->nb[1]);
                desc.l2_norm.nb2  = static_cast<int32_t>(node->nb[2]);
                desc.l2_norm.nb3  = static_cast<int32_t>(node->nb[3]);
                std::memcpy(&desc.l2_norm.eps, node->op_params, sizeof(float));
                if (!resolve_tensor(d, a, &desc.src0_buf, &desc.src0_off)) return false;
                break;
            }

            case GGML_OP_SSM_CONV: {
                const ggml_tensor * s0 = node->src[0];
                const ggml_tensor * s1 = node->src[1];
                desc.kind = ZHOUYI_OP_SSM_CONV_F32;
                desc.k    = static_cast<int32_t>(s1->ne[0]);   /* nc */
                desc.n1   = static_cast<int32_t>(s0->ne[0]);   /* ncs */
                desc.n    = static_cast<int32_t>(s0->ne[1]);   /* nr */
                desc.m    = static_cast<int32_t>(node->ne[1]); /* n_t */
                desc.n2   = static_cast<int32_t>(node->ne[2]); /* n_s */
                if (!resolve_tensor(d, s0, &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, s1, &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_FILL: {
                desc.kind         = ZHOUYI_OP_FILL;
                desc.n1           = (node->type == GGML_TYPE_F16) ? 1 : 0;
                desc.m            = static_cast<int32_t>(node->ne[1] * node->ne[2] * node->ne[3]);
                desc.n            = static_cast<int32_t>(node->ne[0]);
                desc.l2_norm.ne0  = static_cast<int32_t>(node->ne[0]);
                desc.l2_norm.ne1  = static_cast<int32_t>(node->ne[1]);
                desc.l2_norm.ne2  = static_cast<int32_t>(node->ne[2]);
                desc.l2_norm.ne3  = static_cast<int32_t>(node->ne[3]);
                desc.l2_norm.nb1  = static_cast<int32_t>(node->nb[1]);
                desc.l2_norm.nb2  = static_cast<int32_t>(node->nb[2]);
                desc.l2_norm.nb3  = static_cast<int32_t>(node->nb[3]);
                desc.l2_norm.eps  = ggml_get_op_params_f32(node, 0);
                break;
            }

            case GGML_OP_CPY:
            case GGML_OP_CONT: {
                const ggml_tensor * a = node->src[0];
                desc.kind = ZHOUYI_OP_CPY;
                desc.m    = static_cast<int32_t>(node->ne[1] * node->ne[2] * node->ne[3]);
                desc.n    = static_cast<int32_t>(node->ne[0]);
                for (int k = 0; k < 4; k++) {
                    desc.cpy.sne[k] = static_cast<int32_t>(a->ne[k]);
                    desc.cpy.snb[k] = static_cast<int32_t>(a->nb[k]);
                    desc.cpy.dne[k] = static_cast<int32_t>(node->ne[k]);
                    desc.cpy.dnb[k] = static_cast<int32_t>(node->nb[k]);
                }
                desc.cpy.src_type = (a->type == GGML_TYPE_F16) ? 1 : ((a->type == GGML_TYPE_I32) ? 2 : 0);
                desc.cpy.dst_type = (node->type == GGML_TYPE_F16) ? 1 : ((node->type == GGML_TYPE_I32) ? 2 : 0);
                if (!resolve_tensor(d, a, &desc.src0_buf, &desc.src0_off)) return false;
                break;
            }

            case GGML_OP_CONCAT: {
                const ggml_tensor * a = node->src[0];
                const ggml_tensor * b = node->src[1];
                desc.kind           = ZHOUYI_OP_CONCAT;
                desc.m              = static_cast<int32_t>(node->ne[1] * node->ne[2] * node->ne[3]);
                desc.n              = static_cast<int32_t>(node->ne[0]);
                desc.cpy.concat_dim = ggml_get_op_params_i32(node, 0);
                desc.cpy.dst_type   = (node->type == GGML_TYPE_F16) ? 1 : ((node->type == GGML_TYPE_I32) ? 2 : 0);
                desc.cpy.src_type   = desc.cpy.dst_type;
                for (int k = 0; k < 4; k++) {
                    desc.cpy.sne[k]  = static_cast<int32_t>(a->ne[k]);
                    desc.cpy.snb[k]  = static_cast<int32_t>(a->nb[k]);
                    desc.cpy.s1ne[k] = static_cast<int32_t>(b->ne[k]);
                    desc.cpy.s1nb[k] = static_cast<int32_t>(b->nb[k]);
                    desc.cpy.dne[k]  = static_cast<int32_t>(node->ne[k]);
                    desc.cpy.dnb[k]  = static_cast<int32_t>(node->nb[k]);
                }
                if (!resolve_tensor(d, a, &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, b, &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_GATED_DELTA_NET: {
                const ggml_tensor * q    = node->src[0];
                const ggml_tensor * k    = node->src[1];
                const ggml_tensor * v    = node->src[2];
                const ggml_tensor * g_t  = node->src[3];
                const ggml_tensor * beta = node->src[4];
                const ggml_tensor * s_in = node->src[5];
                desc.kind = ZHOUYI_OP_GATED_DELTA_NET_F32;
                desc.k    = static_cast<int32_t>(v->ne[0]); /* S_v */
                desc.n    = static_cast<int32_t>(v->ne[1]); /* H */
                desc.m    = static_cast<int32_t>(v->ne[2]); /* n_tokens */
                desc.gdn.S_v       = static_cast<int32_t>(v->ne[0]);
                desc.gdn.H         = static_cast<int32_t>(v->ne[1]);
                desc.gdn.H_q       = static_cast<int32_t>(q->ne[1]);
                desc.gdn.H_k       = static_cast<int32_t>(k->ne[1]);
                desc.gdn.n_tokens  = static_cast<int32_t>(v->ne[2]);
                desc.gdn.n_seqs    = static_cast<int32_t>(v->ne[3]);
                desc.gdn.rq3       = static_cast<int32_t>(v->ne[3] / q->ne[3]);
                desc.gdn.rk3       = static_cast<int32_t>(v->ne[3] / k->ne[3]);
                desc.gdn.kda       = (g_t->ne[0] == v->ne[0]) ? 1 : 0;
                desc.gdn.nbq1      = static_cast<int32_t>(q->nb[1]);
                desc.gdn.nbq2      = static_cast<int32_t>(q->nb[2]);
                desc.gdn.nbq3      = static_cast<int32_t>(q->nb[3]);
                desc.gdn.nbk1      = static_cast<int32_t>(k->nb[1]);
                desc.gdn.nbk2      = static_cast<int32_t>(k->nb[2]);
                desc.gdn.nbk3      = static_cast<int32_t>(k->nb[3]);
                desc.gdn.nbv1      = static_cast<int32_t>(v->nb[1]);
                desc.gdn.nbv2      = static_cast<int32_t>(v->nb[2]);
                desc.gdn.nbv3      = static_cast<int32_t>(v->nb[3]);
                desc.gdn.nbg1      = static_cast<int32_t>(g_t->nb[1]);
                desc.gdn.nbg2      = static_cast<int32_t>(g_t->nb[2]);
                desc.gdn.nbg3      = static_cast<int32_t>(g_t->nb[3]);
                desc.gdn.nbb1      = static_cast<int32_t>(beta->nb[1]);
                desc.gdn.nbb2      = static_cast<int32_t>(beta->nb[2]);
                desc.gdn.nbb3      = static_cast<int32_t>(beta->nb[3]);
                desc.gdn.s_seq_str = static_cast<int32_t>(s_in->nb[3]);
                desc.gdn.scale     = 1.0f / std::sqrt(static_cast<float>(v->ne[0]));
                if (!resolve_tensor(d, q,    &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, k,    &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, v,    &desc.src2_buf, &desc.src2_off) ||
                    !resolve_tensor(d, g_t,  &desc.src3_buf, &desc.src3_off) ||
                    !resolve_tensor(d, beta, &desc.src4_buf, &desc.src4_off) ||
                    !resolve_tensor(d, s_in, &desc.src5_buf, &desc.src5_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_SCALE:
                desc.kind = ZHOUYI_OP_SCALE_F32;
                desc.n    = static_cast<int32_t>(ggml_nelements(node));
                desc.eps  = ggml_get_op_params_f32(node, 0);
                desc.bias = ggml_get_op_params_f32(node, 1);
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off)) return false;
                break;

            case GGML_OP_DSV4_HC_PRE:
                desc.kind = ZHOUYI_OP_DSV4_HC_PRE_F32;
                desc.k    = static_cast<int32_t>(node->src[0]->ne[0]); /* n_embd */
                desc.n    = static_cast<int32_t>(node->src[0]->ne[1]); /* hc */
                desc.m    = static_cast<int32_t>(node->src[0]->ne[2]); /* n_tokens */
                desc.eps  = ggml_get_op_params_f32(node, 0);           /* scale */
                desc.n1   = ggml_get_op_params_i32(node, 1);           /* gated */
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, node->src[1], &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;

            case GGML_OP_DSV4_HC_POST:
                desc.kind = ZHOUYI_OP_DSV4_HC_POST_F32;
                desc.k    = static_cast<int32_t>(node->src[1]->ne[0]); /* n_embd */
                desc.n    = static_cast<int32_t>(node->src[1]->ne[1]); /* hc */
                desc.m    = static_cast<int32_t>(node->src[1]->ne[2]); /* n_tokens */
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, node->src[1], &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, node->src[2], &desc.src2_buf, &desc.src2_off)) {
                    return false;
                }
                break;

            case GGML_OP_GLU: {
                const int32_t swapped = ggml_get_op_params_i32(node, 1);
                const ggml_tensor * gate = swapped ? node->src[1] : node->src[0];
                const ggml_tensor * up   = swapped ? node->src[0] : node->src[1];
                desc.kind = ZHOUYI_OP_SWIGLU_F32;
                desc.n    = static_cast<int32_t>(ggml_nelements(node));
                if (!resolve_tensor(d, gate, &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, up,   &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_RMS_NORM:
                desc.kind = ZHOUYI_OP_RMS_NORM_F32;
                desc.m    = static_cast<int32_t>(ggml_nrows(node));
                desc.n    = static_cast<int32_t>(node->ne[0]);
                std::memcpy(&desc.eps, node->op_params, sizeof(float));
                if (!resolve_tensor(d, node->src[0], &desc.src0_buf, &desc.src0_off)) return false;
                break;

            case GGML_OP_MUL_MAT: {
                const ggml_tensor * w = node->src[0];
                const ggml_tensor * x = node->src[1];
                const ggml_type wt = effective_w_type(p, w);
                if (wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_BF16) desc.kind = ZHOUYI_OP_MUL_MAT_Q8_0;
                else if (wt == GGML_TYPE_Q4_0) desc.kind = ZHOUYI_OP_MUL_MAT_Q4_0;
                else if (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q4_1) desc.kind = ZHOUYI_OP_MUL_MAT_Q4_K;
                else if (wt == GGML_TYPE_Q6_K) desc.kind = ZHOUYI_OP_MUL_MAT_Q6_K;
                else if (wt == GGML_TYPE_F16) desc.kind = ZHOUYI_OP_MUL_MAT_F16;
                else desc.kind = ZHOUYI_OP_MUL_MAT_F32;
                desc.k = static_cast<int32_t>(w->ne[0]);
                desc.n = static_cast<int32_t>(w->ne[1]);
                desc.m = static_cast<int32_t>(x->ne[1]);
                if (!resolve_tensor(d, w, &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, x, &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_MUL_MAT_ID: {
                const ggml_tensor * w   = node->src[0];
                const ggml_tensor * b   = node->src[1];
                const ggml_tensor * ids = node->src[2];
                if (w->type == GGML_TYPE_Q4_K)      desc.kind = ZHOUYI_OP_MUL_MAT_ID_Q4_K;
                else if (w->type == GGML_TYPE_Q6_K) desc.kind = ZHOUYI_OP_MUL_MAT_ID_Q6_K;
                else if (w->type == GGML_TYPE_Q4_0) desc.kind = ZHOUYI_OP_MUL_MAT_ID_Q4_0;
                else                                desc.kind = ZHOUYI_OP_MUL_MAT_ID_Q8_0;
                desc.k          = static_cast<int32_t>(w->ne[0]);
                desc.n          = static_cast<int32_t>(w->ne[1]);
                desc.n1         = static_cast<int32_t>(w->ne[2]);       /* n_expert */
                desc.n2         = static_cast<int32_t>(ids->ne[0]);     /* n_expert_used */
                desc.m          = static_cast<int32_t>(ids->ne[1]);     /* n_tokens */
                desc.src1_nrows = static_cast<int32_t>(b->ne[1]);       /* 1 or n_expert_used */
                desc.ids_stride = static_cast<int32_t>(ids->nb[1] / sizeof(int32_t));
                if (!resolve_tensor(d, w,   &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, b,   &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, ids, &desc.src2_buf, &desc.src2_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_ROPE: {
                const ggml_tensor * a    = node->src[0];
                const ggml_tensor * pos  = node->src[1];
                const ggml_tensor * freq = node->src[2];
                desc.kind = ZHOUYI_OP_ROPE_F32;
                desc.rope.ne0        = static_cast<int32_t>(node->ne[0]);
                desc.rope.ne1        = static_cast<int32_t>(node->ne[1]);
                desc.rope.ne2        = static_cast<int32_t>(node->ne[2]);
                desc.rope.ne3        = static_cast<int32_t>(node->ne[3]);
                desc.rope.nb01       = static_cast<int32_t>(a->nb[1]);
                desc.rope.nb02       = static_cast<int32_t>(a->nb[2]);
                desc.rope.nb03       = static_cast<int32_t>(a->nb[3]);
                desc.rope.nb1        = static_cast<int32_t>(node->nb[1]);
                desc.rope.nb2        = static_cast<int32_t>(node->nb[2]);
                desc.rope.nb3        = static_cast<int32_t>(node->nb[3]);
                desc.rope.n_dims     = ggml_get_op_params_i32(node, 1);
                desc.rope.mode       = ggml_get_op_params_i32(node, 2);
                desc.rope.truncate   = (ggml_get_op_params_i32(node, 3) == 0);
                desc.rope.n_ctx_orig = ggml_get_op_params_i32(node, 4);
                std::memcpy(&desc.rope.freq_base,   (const int32_t *)node->op_params + 5,  sizeof(float));
                std::memcpy(&desc.rope.freq_scale,  (const int32_t *)node->op_params + 6,  sizeof(float));
                std::memcpy(&desc.rope.ext_factor,  (const int32_t *)node->op_params + 7,  sizeof(float));
                std::memcpy(&desc.rope.attn_factor, (const int32_t *)node->op_params + 8,  sizeof(float));
                std::memcpy(&desc.rope.beta_fast,   (const int32_t *)node->op_params + 9,  sizeof(float));
                std::memcpy(&desc.rope.beta_slow,   (const int32_t *)node->op_params + 10, sizeof(float));
                std::memcpy(desc.rope.sections,     (const int32_t *)node->op_params + 11, sizeof(int32_t) * 4);
                desc.rope.n_offs     = ggml_get_op_params_i32(node, 15);
                if (!resolve_tensor(d, a,   &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, pos, &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                if (freq != nullptr && !resolve_tensor(d, freq, &desc.src2_buf, &desc.src2_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_FLASH_ATTN_EXT: {
                const ggml_tensor * q    = node->src[0];
                const ggml_tensor * k    = node->src[1];
                const ggml_tensor * v    = node->src[2];
                const ggml_tensor * mask = node->src[3];
                desc.kind = ZHOUYI_OP_FLASH_ATTN_EXT;
                desc.fattn.dk   = static_cast<int32_t>(q->ne[0]);
                desc.fattn.dv   = static_cast<int32_t>(v->ne[0]);
                desc.fattn.n_q  = static_cast<int32_t>(q->ne[1]);
                desc.fattn.n_kv = static_cast<int32_t>(k->ne[1]);
                desc.fattn.h_q  = static_cast<int32_t>(q->ne[2]);
                desc.fattn.h_k  = static_cast<int32_t>(k->ne[2]);
                desc.fattn.h_v  = static_cast<int32_t>(v->ne[2]);
                desc.fattn.b_q  = static_cast<int32_t>(q->ne[3]);
                desc.fattn.b_k  = static_cast<int32_t>(k->ne[3]);
                desc.fattn.b_v  = static_cast<int32_t>(v->ne[3]);
                desc.fattn.m_h  = mask ? static_cast<int32_t>(mask->ne[2]) : 1;
                desc.fattn.m_b  = mask ? static_cast<int32_t>(mask->ne[3]) : 1;
                desc.fattn.nbq1 = static_cast<int32_t>(q->nb[1]);
                desc.fattn.nbq2 = static_cast<int32_t>(q->nb[2]);
                desc.fattn.nbq3 = static_cast<int32_t>(q->nb[3]);
                desc.fattn.nbk1 = static_cast<int32_t>(k->nb[1]);
                desc.fattn.nbk2 = static_cast<int32_t>(k->nb[2]);
                desc.fattn.nbk3 = static_cast<int32_t>(k->nb[3]);
                desc.fattn.nbv1 = static_cast<int32_t>(v->nb[1]);
                desc.fattn.nbv2 = static_cast<int32_t>(v->nb[2]);
                desc.fattn.nbv3 = static_cast<int32_t>(v->nb[3]);
                desc.fattn.nbm1 = mask ? static_cast<int32_t>(mask->nb[1]) : 0;
                desc.fattn.nbm2 = mask ? static_cast<int32_t>(mask->nb[2]) : 0;
                desc.fattn.nbm3 = mask ? static_cast<int32_t>(mask->nb[3]) : 0;
                desc.fattn.k_is_f32 = (k->type == GGML_TYPE_F32) ? 1 : 0;
                desc.fattn.v_is_f32 = (v->type == GGML_TYPE_F32) ? 1 : 0;
                std::memcpy(&desc.fattn.scale,         (const float *)node->op_params + 0, sizeof(float));
                std::memcpy(&desc.fattn.max_bias,      (const float *)node->op_params + 1, sizeof(float));
                std::memcpy(&desc.fattn.logit_softcap, (const float *)node->op_params + 2, sizeof(float));
                if (!resolve_tensor(d, q, &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, k, &desc.src1_buf, &desc.src1_off) ||
                    !resolve_tensor(d, v, &desc.src2_buf, &desc.src2_off)) {
                    return false;
                }
                if (mask != nullptr && !resolve_tensor(d, mask, &desc.src3_buf, &desc.src3_off)) {
                    return false;
                }
                break;
            }

            case GGML_OP_SET_ROWS: {
                const ggml_tensor * src  = node->src[0];
                const ggml_tensor * idxs = node->src[1];
                desc.kind = ZHOUYI_OP_SET_ROWS;
                desc.set_rows.nc   = static_cast<int32_t>(src->ne[0]);
                desc.set_rows.nr   = static_cast<int32_t>(src->ne[1]);
                desc.set_rows.ne02 = static_cast<int32_t>(src->ne[2]);
                desc.set_rows.ne03 = static_cast<int32_t>(src->ne[3]);
                desc.set_rows.ne1  = static_cast<int32_t>(node->ne[1]);
                desc.set_rows.ne11 = static_cast<int32_t>(idxs->ne[1]);
                desc.set_rows.ne12 = static_cast<int32_t>(idxs->ne[2]);
                desc.set_rows.nb01 = static_cast<int32_t>(src->nb[1]);
                desc.set_rows.nb02 = static_cast<int32_t>(src->nb[2]);
                desc.set_rows.nb03 = static_cast<int32_t>(src->nb[3]);
                desc.set_rows.nb10 = static_cast<int32_t>(idxs->nb[0]);
                desc.set_rows.nb11 = static_cast<int32_t>(idxs->nb[1]);
                desc.set_rows.nb12 = static_cast<int32_t>(idxs->nb[2]);
                desc.set_rows.nb1  = static_cast<int32_t>(node->nb[1]);
                desc.set_rows.nb2  = static_cast<int32_t>(node->nb[2]);
                desc.set_rows.nb3  = static_cast<int32_t>(node->nb[3]);
                desc.set_rows.src_is_f16 = (src->type  == GGML_TYPE_F16) ? 1 : 0;
                desc.set_rows.dst_is_f16 = (node->type == GGML_TYPE_F16) ? 1 : 0;
                desc.set_rows.idx_is_i64 = (idxs->type == GGML_TYPE_I64) ? 1 : 0;
                if (!resolve_tensor(d, src,  &desc.src0_buf, &desc.src0_off) ||
                    !resolve_tensor(d, idxs, &desc.src1_buf, &desc.src1_off)) {
                    return false;
                }
                break;
            }

            default:
                return false;
        }

        new_steps.push_back(desc);
        if (want_names) {
            new_diag.push_back({ static_cast<uint64_t>(desc.kind), node, op_kind_label(desc.kind) });
        }
    }

    // Fail-closed commit: only mutate cached plan once every node succeeded
    pl->steps.swap(new_steps);
    pl->diag.swap(new_diag);
    out->n_steps        = pl->steps.size();
    out->workspace_size = 0;
    out->has_names      = want_names;
    return true;
}

void rt_plan_diag_steps(void * p, void * plan, std::vector<flagos_core_diag_step> & out) {
    GGML_UNUSED(p);
    auto * pl = static_cast<zhouyi_plan_payload *>(plan);
    out = pl != nullptr ? pl->diag : std::vector<flagos_core_diag_step>{};
}

enum flagos_core_status rt_replay(void * p, void * stream, void * plan, size_t first, size_t count,
                                  void * ws_buf, void * ws_base, size_t ws_size, uint32_t flags) {
    GGML_UNUSED(ws_buf);
    GGML_UNUSED(ws_base);
    GGML_UNUSED(ws_size);
    GGML_UNUSED(flags);
    auto * d  = static_cast<zhouyi_adapter_context *>(p);
    auto * st = static_cast<zhouyi_plugin_stream *>(stream);
    auto * pl = static_cast<zhouyi_plan_payload *>(plan);
    if (d == nullptr || st == nullptr || pl == nullptr || first + count > pl->steps.size()) {
        return FLAGOS_CORE_STATUS_INVALID_ARGUMENT;
    }
    for (size_t i = first; i < first + count; i++) {
        auto rc = d->table->execute_op(st, &pl->steps[i]);
        if (rc != ZHOUYI_PLUGIN_STATUS_SUCCESS) {
            return to_core_status(rc);
        }
    }
    return FLAGOS_CORE_STATUS_SUCCESS;
}

bool zhouyi_probe(ggml_backend_reg_t owner_reg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_probed) {
        return true;
    }
    g_probed  = true;
    g_present = false;

    const char * dis = std::getenv("FLAGOS_ZHOUYI_DISABLE");
    if (dis != nullptr && std::strcmp(dis, "1") == 0) {
        return true;
    }

    std::string detail;
    if (!flagos_zhouyi_load_plugin(&g_device.plugin, &detail)) {
        GGML_LOG_WARN("FlagOS Zhouyi: plugin load skipped (%s)\n", detail.c_str());
        return true;
    }
    g_device.table = g_device.plugin.table;

    uint32_t count = 0;
    if (g_device.table->device_count(&count) != ZHOUYI_PLUGIN_STATUS_SUCCESS || count == 0) {
        flagos_zhouyi_unload_plugin(&g_device.plugin);
        g_device.table = nullptr;
        return true;
    }

    if (g_device.table->device_open(0, &g_device.dev) != ZHOUYI_PLUGIN_STATUS_SUCCESS || g_device.dev == nullptr) {
        flagos_zhouyi_unload_plugin(&g_device.plugin);
        g_device.table = nullptr;
        return true;
    }

    g_device.dev_info.struct_size = sizeof(g_device.dev_info);
    if (g_device.table->device_info(g_device.dev, &g_device.dev_info) != ZHOUYI_PLUGIN_STATUS_SUCCESS) {
        g_device.table->device_close(g_device.dev);
        g_device.dev = nullptr;
        flagos_zhouyi_unload_plugin(&g_device.plugin);
        g_device.table = nullptr;
        return true;
    }

    auto & cd        = g_device.core_dev;
    cd.name          = "FlagOS:Zhouyi:0";
    cd.description   = g_device.dev_info.name[0] ? g_device.dev_info.name : "Arm China Zhouyi X2 NPU";
    cd.buft_name     = "FlagOS_Zhouyi0";
    cd.log_prefix    = "FlagOS Zhouyi";
    cd.ordinal       = 0;
    cd.n_tiles       = g_device.dev_info.core_cnt * g_device.dev_info.tec_cnt;
    cd.dev_type         = GGML_BACKEND_DEVICE_TYPE_IGPU;
    cd.buffer_alignment = ZHOUYI_BUFFER_ALIGNMENT;
    cd.max_buffer_size  = ZHOUYI_MAX_BUFFER_SIZE; /* 1 GiB per hardware ASID window (ASID 0..5 = 6 GiB total) */
    std::memcpy(cd.backend_guid, k_backend_guid, sizeof(ggml_guid));

    cd.mem_caps.mmap_support         = false;
    cd.mem_caps.buffer_from_host_ptr = false;
    cd.mem_caps.accepts_host_buffers = false;

    cd.exec_caps.replay_is_synchronous           = true;
    cd.exec_caps.serialize_runs                  = true;
    cd.exec_caps.require_step_counters_for_stats = false;

    cd.provider_ctx = &g_device;
    cd.plugin_dev   = g_device.dev;

    cd.ops.device_memory       = rt_device_memory;
    cd.ops.buffer_alloc        = rt_buffer_alloc;
    cd.ops.buffer_alloc_weight = rt_buffer_alloc_weight;
    cd.ops.buffer_free         = rt_buffer_free;
    cd.ops.buffer_base        = rt_buffer_base;
    cd.ops.buffer_clear       = rt_buffer_clear;
    cd.ops.mem_write          = rt_mem_write;
    cd.ops.mem_read           = rt_mem_read;
    cd.ops.mem_fill           = rt_mem_fill;
    cd.ops.mem_copy_d2d       = rt_mem_copy_d2d;
    cd.ops.tensor_set         = rt_tensor_set;
    cd.ops.tensor_get         = rt_tensor_get;
    cd.ops.tensor_fill        = rt_tensor_fill;
    cd.ops.tensor_layout      = rt_tensor_layout;
    cd.ops.tensor_alloc_size  = rt_tensor_alloc_size;
    cd.ops.stream_create      = rt_stream_create;
    cd.ops.stream_destroy     = rt_stream_destroy;
    cd.ops.stream_synchronize = rt_stream_synchronize;
    cd.ops.supports_op        = rt_supports_op;
    cd.ops.plan_create        = rt_plan_create;
    cd.ops.plan_destroy       = rt_plan_destroy;
    cd.ops.plan_reset         = rt_plan_reset;
    cd.ops.plan_build         = rt_plan_build;
    cd.ops.plan_diag_steps    = rt_plan_diag_steps;
    cd.ops.replay             = rt_replay;

    if (!flagos_core_device_init(&cd, owner_reg)) {
        g_device.table->device_close(g_device.dev);
        g_device.dev = nullptr;
        flagos_zhouyi_unload_plugin(&g_device.plugin);
        g_device.table = nullptr;
        return false;
    }

    g_present = true;
    return true;
}

size_t zhouyi_device_count() { return g_present ? 1 : 0; }

ggml_backend_dev_t zhouyi_device_get(size_t index) {
    return (g_present && index == 0) ? &g_device.core_dev.device : nullptr;
}

bool zhouyi_device_identity(size_t index, flagos_device_identity * identity) {
    if (!g_present || index != 0 || identity == nullptr) return false;
    identity->provider_id      = ZHOUYI_PROVIDER_ID;
    identity->uuid_hi          = g_device.dev_info.uuid_hi ? g_device.dev_info.uuid_hi : ZHOUYI_DEFAULT_UUID_HI;
    identity->uuid_lo          = g_device.dev_info.uuid_lo ? g_device.dev_info.uuid_lo : ZHOUYI_DEFAULT_UUID_LO;
    identity->memory_domain_id = ZHOUYI_MEMORY_DOMAIN_ID;
    identity->ordinal          = 0;
    return true;
}

bool zhouyi_device_caps(size_t index, flagos_device_caps * caps) {
    if (!g_present || index != 0 || caps == nullptr) return false;
    caps->kind       = flagos_provider_kind::ai_accelerator;
    caps->memory     = FLAGOS_MEMORY_DEVICE_LOCAL | FLAGOS_MEMORY_HOST_VISIBLE;
    caps->execution  = FLAGOS_EXECUTION_NATIVE_GRAPH | FLAGOS_EXECUTION_AOT_MODULE;
    caps->aot_format = "zybin";
    return true;
}

bool zhouyi_is_backend(ggml_backend_t backend) {
    return g_present && flagos_core_is_backend(&g_device.core_dev, backend);
}

bool zhouyi_set_device(size_t index) { return g_present && index == 0; }
int  zhouyi_get_device() { return g_present ? 0 : -1; }
int zhouyi_score() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_probed) return g_present ? 50 : 0;
    const char * dis = std::getenv("FLAGOS_ZHOUYI_DISABLE");
    if (dis != nullptr && std::strcmp(dis, "1") == 0) return 0;
    zhouyi_plugin tmp = {};
    if (!flagos_zhouyi_load_plugin(&tmp, nullptr)) return 0;
    uint32_t count = 0;
    bool ok = (tmp.table->device_count(&count) == ZHOUYI_PLUGIN_STATUS_SUCCESS && count > 0);
    flagos_zhouyi_unload_plugin(&tmp);
    return ok ? 50 : 0;
}

bool zhouyi_get_device_profile(size_t index, flagos_device_profile * profile) {
    if (!g_present || index != 0 || profile == nullptr) return false;
    *profile                    = {};
    profile->struct_size        = sizeof(*profile);
    profile->version            = 1;
    profile->engine             = flagos_engine_kind::npu;
    profile->features           = FLAGOS_FEATURE_SIMD | FLAGOS_FEATURE_FP16 | FLAGOS_FEATURE_BF16 |
                                  FLAGOS_FEATURE_INT8 | FLAGOS_FEATURE_INT4 | FLAGOS_FEATURE_MATRIX |
                                  FLAGOS_FEATURE_UNIFIED_MEMORY;
    profile->vector_bits        = 256;
    profile->lane_count         = 8;
    profile->matrix_m           = 4;
    profile->matrix_n           = 4;
    profile->matrix_k           = 4;
    profile->concurrency        = g_device.dev_info.core_cnt * g_device.dev_info.tec_cnt;
    profile->memory_domain_id   = ZHOUYI_MEMORY_DOMAIN_ID;
    profile->vendor             = "ArmChina";
    profile->architecture       = g_device.dev_info.arch[0] ? g_device.dev_info.arch : "X2_1204MP3";
    profile->microarchitecture  = "Zhouyi-V3-TPC";
    profile->target             = "zhouyi-x2";
    profile->runtime            = g_device.dev_info.runtime[0] ? g_device.dev_info.runtime : "zhouyi-sdk";
    profile->aot_format         = "zybin";
    return true;
}

const flagos_provider_v1 k_zhouyi_provider = {
    /* .api_version        = */ FLAGOS_PROVIDER_API_VERSION,
    /* .struct_size        = */ sizeof(flagos_provider_v1),
    /* .identity           = */ { ZHOUYI_PROVIDER_ID, "zhouyi", 1 },
    /* .probe              = */ zhouyi_probe,
    /* .device_count       = */ zhouyi_device_count,
    /* .device_get         = */ zhouyi_device_get,
    /* .device_identity    = */ zhouyi_device_identity,
    /* .device_caps        = */ zhouyi_device_caps,
    /* .is_backend         = */ zhouyi_is_backend,
    /* .set_device         = */ zhouyi_set_device,
    /* .get_device         = */ zhouyi_get_device,
    /* .score              = */ zhouyi_score,
    /* .get_device_profile = */ zhouyi_get_device_profile,
};

}  // namespace

const flagos_provider_v1 * flagos_zhouyi_provider() {
    return &k_zhouyi_provider;
}
