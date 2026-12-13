// Standalone FlagOS Zhouyi NPU plugin (libflagos-provider-zhouyi.so)
// Loaded dynamically via C11 dlopen ABI v1 by providers/zhouyi/core/flagos-zhouyi-loader.cpp.
// Wraps zhouyi_sdk (raw /dev/aipu KMD + OpenCL C microkernels on CIX P1, or host simulator for CI).

#include "providers/zhouyi/core/flagos-zhouyi-plugin.h"
#include "zhouyi_sdk.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__)
#    include <arm_neon.h>
#endif
#ifdef _OPENMP
#    include <omp.h>
#endif

#ifndef FLAGOS_ZHOUYI_HOST_SIM
#    define FLAGOS_ZHOUYI_HOST_SIM 0
#endif

#ifndef FLAGOS_ZHOUYI_DEFAULT_KERNEL_DIR
#    define FLAGOS_ZHOUYI_DEFAULT_KERNEL_DIR ""
#endif

struct zhouyi_plugin_buffer;

struct ActCacheSlot {
    const zhouyi_plugin_buffer * buf   = nullptr;
    size_t                       off   = 0;
    size_t                       bytes = 0;
    uint64_t                     stamp = 0;
    std::vector<uint8_t>         data;
};

struct zhouyi_plugin_device {
    zy_ctx_t *       ctx   = nullptr;
    zy_ops_t *       ops   = nullptr;
    zy_device_info_t info  = {};
    bool             is_sim = false;
    bool             profile = false;
    bool             use_cpu_shadow     = false;
    bool             use_dual_bus       = false;
    bool             use_large_dual_bus = false;
    int32_t          dual_bus_pct       = 38;
    size_t           moe_shadow_budget  = 6144ULL * 1024u * 1024u;
    size_t           moe_shadow_used    = 0;
    uint64_t         op_calls[38] = {};
    double           op_ms[38]    = {};
    int32_t          op_max_m[38] = {};
    int32_t          op_max_n[38] = {};
    int32_t          op_max_k[38] = {};
    uint64_t         mem_rd_calls = 0, mem_wr_calls = 0, mem_d2d_calls = 0;
    uint64_t         mem_rd_bytes = 0, mem_wr_bytes = 0, mem_d2d_bytes = 0;
    double           mem_rd_ms    = 0.0, mem_wr_ms = 0.0, mem_d2d_ms = 0.0;
    /* Persistent cached host staging vectors (avoids per-op malloc & Normal-NC scalar stalls) */
    std::vector<float>    stage_a;
    std::vector<float>    stage_b;
    std::vector<float>    stage_c;
    std::vector<uint16_t> stage_w16;
    std::vector<int8_t>   stage_xq;
    std::vector<float>    stage_xs;
    std::vector<float>    stage_xsum;
    std::vector<int32_t>  stage_xq_sum8;
    /* Coherent write-through cache for small Decode activations (eliminates 1.7 GB/s Normal-NC reads!) */
    static constexpr size_t kActCacheSlots    = 32;
    static constexpr size_t kActCacheMaxBytes = 256u * 1024u;
    ActCacheSlot            act_cache[kActCacheSlots];
    uint64_t                act_cache_clock = 0;
    /* Persistent MoE Prefill scratch buffers (lazily allocated, freed on close) */
    zy_buf_t              moe_x_buf = {};
    zy_buf_t              moe_y_buf = {};
    std::vector<int32_t>  moe_ids;
    std::vector<float>    moe_hy_batch;
    std::vector<uint8_t>  fa_k_stage;
    std::vector<uint8_t>  fa_v_stage;
    std::vector<uint16_t> fa_m_stage;
};

struct zhouyi_plugin_buffer {
    zhouyi_plugin_device *                           dev       = nullptr;
    zy_buf_t                                         buf       = {};
    bool                                             is_weight = false;
    size_t                                           moe_shadow_bytes = 0;
    std::unordered_map<size_t, std::vector<uint8_t>> shadows;
    std::unordered_map<size_t, std::vector<uint8_t>> q5k_shadows;
};

struct zhouyi_plugin_stream {
    zhouyi_plugin_device * dev = nullptr;
};

namespace {

static inline void cpu_quant_x_q8_0(const float * x, int8_t * xq, float * xs, int32_t K,
                                    float * xsum = nullptr, int32_t * xq_sum8 = nullptr) {
    const int32_t nb = K >> 5;
    for (int32_t b = 0; b < nb; b++) {
        const float * xb = x + b * 32;
        int8_t * qb = xq + b * 32;
#if defined(__aarch64__)
        float32x4_t v0 = vld1q_f32(xb +  0);
        float32x4_t v1 = vld1q_f32(xb +  4);
        float32x4_t v2 = vld1q_f32(xb +  8);
        float32x4_t v3 = vld1q_f32(xb + 12);
        float32x4_t v4 = vld1q_f32(xb + 16);
        float32x4_t v5 = vld1q_f32(xb + 20);
        float32x4_t v6 = vld1q_f32(xb + 24);
        float32x4_t v7 = vld1q_f32(xb + 28);
        if (xsum) {
            float32x4_t s0 = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
            float32x4_t s1 = vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7));
            xsum[b] = vaddvq_f32(vaddq_f32(s0, s1));
        }
        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m4 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m4));
        float d  = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;
        float32x4_t vid = vdupq_n_f32(id);
        int16x8_t s0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid))));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid))));
        int8x16_t qlo = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
        vst1q_s8(qb +  0, qlo);
        int16x8_t s2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid))));
        int16x8_t s3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid))));
        int8x16_t qhi = vcombine_s8(vqmovn_s16(s2), vqmovn_s16(s3));
        vst1q_s8(qb + 16, qhi);
        if (xq_sum8) {
            xq_sum8[b] = (static_cast<int32_t>(vaddlvq_s8(qlo)) + static_cast<int32_t>(vaddlvq_s8(qhi))) << 3;
        }
#else
        float amax = 0.0f;
        float bsum = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
            bsum += xb[j];
        }
        if (xsum) xsum[b] = bsum;
        float d  = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;
        int32_t qsum = 0;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] * id;
            int iv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            qb[j] = (int8_t)iv;
            qsum += iv;
        }
        if (xq_sum8) xq_sum8[b] = qsum << 3;
#endif
    }
}

static inline float cpu_dot_q8_0_row(const uint8_t * row, const int8_t * xq, const float * xs, int32_t K) {
    const int32_t nb = K >> 5;
    const int8_t * wq = reinterpret_cast<const int8_t *>(row);
    const float  * ws = reinterpret_cast<const float *>(row + K);
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t z = vdupq_n_s32(0);
    int32_t b = 0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (; b + 1 < nb; b += 2) {
        int32x4_t d0 = vdotq_s32(vdotq_s32(z, vld1q_s8(wq + b * 32 +  0), vld1q_s8(xq + b * 32 +  0)),
                                              vld1q_s8(wq + b * 32 + 16), vld1q_s8(xq + b * 32 + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(z, vld1q_s8(wq + b * 32 + 32), vld1q_s8(xq + b * 32 + 32)),
                                              vld1q_s8(wq + b * 32 + 48), vld1q_s8(xq + b * 32 + 48));
        acc0 += (float)vaddvq_s32(d0) * (ws[b + 0] * xs[b + 0]);
        acc1 += (float)vaddvq_s32(d1) * (ws[b + 1] * xs[b + 1]);
    }
    if (b < nb) {
        int32x4_t d0 = vdotq_s32(vdotq_s32(z, vld1q_s8(wq + b * 32 +  0), vld1q_s8(xq + b * 32 +  0)),
                                              vld1q_s8(wq + b * 32 + 16), vld1q_s8(xq + b * 32 + 16));
        acc0 += (float)vaddvq_s32(d0) * (ws[b] * xs[b]);
    }
    acc = acc0 + acc1;
#else
    for (int32_t b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)wq[b * 32 + j] * (int32_t)xq[b * 32 + j];
        acc += (float)s * (ws[b] * xs[b]);
    }
#endif
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static inline float32x4_t cpu_dot_q8_0_4row_vec(const uint8_t * r0, const uint8_t * r1,
                                                const uint8_t * r2, const uint8_t * r3,
                                                const int8_t * xq, const float * xs, int32_t K,
                                                float scale = 1.0f) {
    const int32_t nb = K >> 5;
    const int8_t * w0 = reinterpret_cast<const int8_t *>(r0);
    const int8_t * w1 = reinterpret_cast<const int8_t *>(r1);
    const int8_t * w2 = reinterpret_cast<const int8_t *>(r2);
    const int8_t * w3 = reinterpret_cast<const int8_t *>(r3);
    const float  * s0 = reinterpret_cast<const float *>(r0 + K);
    const float  * s1 = reinterpret_cast<const float *>(r1 + K);
    const float  * s2 = reinterpret_cast<const float *>(r2 + K);
    const float  * s3 = reinterpret_cast<const float *>(r3 + K);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const size_t o = static_cast<size_t>(b) * 32u;
        __builtin_prefetch(w0 + o + 256, 0, 0);
        __builtin_prefetch(w1 + o + 256, 0, 0);
        __builtin_prefetch(w2 + o + 256, 0, 0);
        __builtin_prefetch(w3 + o + 256, 0, 0);
        int8x16_t xa = vld1q_s8(xq + o +  0);
        int8x16_t xb = vld1q_s8(xq + o + 16);
        int8x16_t xc = vld1q_s8(xq + o + 32);
        int8x16_t xd = vld1q_s8(xq + o + 48);

        int32x4_t d0a = vdotq_s32(vdotq_s32(z, vld1q_s8(w0 + o +  0), xa), vld1q_s8(w0 + o + 16), xb);
        int32x4_t d1a = vdotq_s32(vdotq_s32(z, vld1q_s8(w1 + o +  0), xa), vld1q_s8(w1 + o + 16), xb);
        int32x4_t d2a = vdotq_s32(vdotq_s32(z, vld1q_s8(w2 + o +  0), xa), vld1q_s8(w2 + o + 16), xb);
        int32x4_t d3a = vdotq_s32(vdotq_s32(z, vld1q_s8(w3 + o +  0), xa), vld1q_s8(w3 + o + 16), xb);

        int32x4_t d0b = vdotq_s32(vdotq_s32(z, vld1q_s8(w0 + o + 32), xc), vld1q_s8(w0 + o + 48), xd);
        int32x4_t d1b = vdotq_s32(vdotq_s32(z, vld1q_s8(w1 + o + 32), xc), vld1q_s8(w1 + o + 48), xd);
        int32x4_t d2b = vdotq_s32(vdotq_s32(z, vld1q_s8(w2 + o + 32), xc), vld1q_s8(w2 + o + 48), xd);
        int32x4_t d3b = vdotq_s32(vdotq_s32(z, vld1q_s8(w3 + o + 32), xc), vld1q_s8(w3 + o + 48), xd);

        float32x4_t fa = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)));
        float32x4_t fb = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0b, d1b), vpaddq_s32(d2b, d3b)));

        float32x4_t sc01 = vcombine_f32(vld1_f32(s0 + b), vld1_f32(s1 + b));
        float32x4_t sc23 = vcombine_f32(vld1_f32(s2 + b), vld1_f32(s3 + b));
        acc0 = vfmaq_f32(acc0, fa, vmulq_n_f32(vuzp1q_f32(sc01, sc23), xs[b + 0]));
        acc1 = vfmaq_f32(acc1, fb, vmulq_n_f32(vuzp2q_f32(sc01, sc23), xs[b + 1]));
    }
    if (b < nb) {
        const size_t o = static_cast<size_t>(b) * 32u;
        int8x16_t xa = vld1q_s8(xq + o +  0);
        int8x16_t xb = vld1q_s8(xq + o + 16);
        int32x4_t d0a = vdotq_s32(vdotq_s32(z, vld1q_s8(w0 + o +  0), xa), vld1q_s8(w0 + o + 16), xb);
        int32x4_t d1a = vdotq_s32(vdotq_s32(z, vld1q_s8(w1 + o +  0), xa), vld1q_s8(w1 + o + 16), xb);
        int32x4_t d2a = vdotq_s32(vdotq_s32(z, vld1q_s8(w2 + o +  0), xa), vld1q_s8(w2 + o + 16), xb);
        int32x4_t d3a = vdotq_s32(vdotq_s32(z, vld1q_s8(w3 + o +  0), xa), vld1q_s8(w3 + o + 16), xb);
        float32x4_t fa = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)));
        float sc_arr[4] = { s0[b], s1[b], s2[b], s3[b] };
        acc0 = vfmaq_f32(acc0, fa, vmulq_n_f32(vld1q_f32(sc_arr), xs[b]));
    }
    float32x4_t res = vaddq_f32(acc0, acc1);
    if (scale != 1.0f) res = vmulq_n_f32(res, scale);
    return res;
}

static inline void cpu_dot_q8_0_4row(const uint8_t * r0, const uint8_t * r1,
                                     const uint8_t * r2, const uint8_t * r3,
                                     const int8_t * xq, const float * xs, int32_t K,
                                     float * out4, float scale) {
    vst1q_f32(out4, cpu_dot_q8_0_4row_vec(r0, r1, r2, r3, xq, xs, K, scale));
}

static inline float32x4_t cpu_dot_q4_0_4row_vec(const uint8_t * r0, const uint8_t * r1,
                                                const uint8_t * r2, const uint8_t * r3,
                                                const int8_t * xq, const float * xs, const int32_t * xq_sum8,
                                                int32_t K, size_t qbytes) {
    const int32_t nb = K >> 5;
    const int32_t full_pairs = nb >> 1;
    const float * s0 = reinterpret_cast<const float *>(r0 + qbytes);
    const float * s1 = reinterpret_cast<const float *>(r1 + qbytes);
    const float * s2 = reinterpret_cast<const float *>(r2 + qbytes);
    const float * s3 = reinterpret_cast<const float *>(r3 + qbytes);
    const int32x4_t  z   = vdupq_n_s32(0);
    const uint8x16_t m0f = vdupq_n_u8(0x0fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t p = 0; p < full_pairs; p++) {
        const size_t po = static_cast<size_t>(p) * 32u;
        __builtin_prefetch(r0 + po + 256, 0, 0);
        __builtin_prefetch(r1 + po + 256, 0, 0);
        __builtin_prefetch(r2 + po + 256, 0, 0);
        __builtin_prefetch(r3 + po + 256, 0, 0);
        const int8_t * xb = xq + static_cast<size_t>(p) * 64u;
        int8x16_t x0a = vld1q_s8(xb +  0);
        int8x16_t x0b = vld1q_s8(xb + 16);
        int8x16_t x1a = vld1q_s8(xb + 32);
        int8x16_t x1b = vld1q_s8(xb + 48);

        uint8x16_t p0a = vld1q_u8(r0 + po +  0), p0b = vld1q_u8(r0 + po + 16);
        int32x4_t d0a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p0a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p0b, m0f)), x0b);
        int32x4_t d0b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p0a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p0b, 4)), x1b);

        uint8x16_t p1a = vld1q_u8(r1 + po +  0), p1b = vld1q_u8(r1 + po + 16);
        int32x4_t d1a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p1a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p1b, m0f)), x0b);
        int32x4_t d1b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p1a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p1b, 4)), x1b);

        uint8x16_t p2a = vld1q_u8(r2 + po +  0), p2b = vld1q_u8(r2 + po + 16);
        int32x4_t d2a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p2a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p2b, m0f)), x0b);
        int32x4_t d2b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p2a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p2b, 4)), x1b);

        uint8x16_t p3a = vld1q_u8(r3 + po +  0), p3b = vld1q_u8(r3 + po + 16);
        int32x4_t d3a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p3a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p3b, m0f)), x0b);
        int32x4_t d3b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p3a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p3b, 4)), x1b);

        const int32_t b0 = p << 1;
        int32x4_t sa = vsubq_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)), vdupq_n_s32(xq_sum8[b0 + 0]));
        int32x4_t sb = vsubq_s32(vpaddq_s32(vpaddq_s32(d0b, d1b), vpaddq_s32(d2b, d3b)), vdupq_n_s32(xq_sum8[b0 + 1]));

        float32x4_t sc01 = vcombine_f32(vld1_f32(s0 + b0), vld1_f32(s1 + b0));
        float32x4_t sc23 = vcombine_f32(vld1_f32(s2 + b0), vld1_f32(s3 + b0));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sa), vmulq_n_f32(vuzp1q_f32(sc01, sc23), xs[b0 + 0]));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sb), vmulq_n_f32(vuzp2q_f32(sc01, sc23), xs[b0 + 1]));
    }
    if (nb & 1) {
        const int32_t p  = full_pairs;
        const int32_t b0 = p << 1;
        const size_t  po = static_cast<size_t>(p) * 32u;
        const int8_t * xb = xq + static_cast<size_t>(p) * 64u;
        int8x16_t x0a = vld1q_s8(xb +  0);
        int8x16_t x0b = vld1q_s8(xb + 16);
        int32x4_t d0a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r0 + po), m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r0 + po + 16), m0f)), x0b);
        int32x4_t d1a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r1 + po), m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r1 + po + 16), m0f)), x0b);
        int32x4_t d2a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r2 + po), m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r2 + po + 16), m0f)), x0b);
        int32x4_t d3a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r3 + po), m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(vld1q_u8(r3 + po + 16), m0f)), x0b);
        int32x4_t sa = vsubq_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)), vdupq_n_s32(xq_sum8[b0]));
        float sc_arr[4] = { s0[b0], s1[b0], s2[b0], s3[b0] };
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sa), vmulq_n_f32(vld1q_f32(sc_arr), xs[b0]));
    }
    return vaddq_f32(acc0, acc1);
}

static inline void cpu_dot_q4_0_4row(const uint8_t * r0, const uint8_t * r1,
                                     const uint8_t * r2, const uint8_t * r3,
                                     const int8_t * xq, const float * xs, const int32_t * xq_sum8,
                                     int32_t K, size_t qbytes, float * out4) {
    vst1q_f32(out4, cpu_dot_q4_0_4row_vec(r0, r1, r2, r3, xq, xs, xq_sum8, K, qbytes));
}
#endif

static inline float cpu_dot_q4_k_row(const uint8_t * row, const int8_t * xq,
                                     const float * xs, const float * xsum,
                                     int32_t K, size_t qbytes) {
    const int32_t nb = K >> 5;
    const int32_t pairs = nb >> 1;
    const uint16_t * dm = reinterpret_cast<const uint16_t *>(row + qbytes);
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int32x4_t  z   = vdupq_n_s32(0);
    const uint8x16_t m0f = vdupq_n_u8(0x0fu);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t p = 0; p < pairs; p++) {
        const uint8_t * pk = row + static_cast<size_t>(p) * 32u;
        const int8_t  * xb = xq  + static_cast<size_t>(p) * 64u;
        uint8x16_t pa = vld1q_u8(pk +  0);
        uint8x16_t pb = vld1q_u8(pk + 16);
        int32x4_t d0 = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(pa, m0f)), vld1q_s8(xb +  0)),
                                              vreinterpretq_s8_u8(vandq_u8(pb, m0f)), vld1q_s8(xb + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(pa, 4)), vld1q_s8(xb + 32)),
                                              vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), vld1q_s8(xb + 48));
        const int32_t b0 = p << 1;
        float32x4_t dmf = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(dm + b0 * 2)));
        acc0 += (float)vaddvq_s32(d0) * (vgetq_lane_f32(dmf, 0) * xs[b0 + 0]) - vgetq_lane_f32(dmf, 1) * xsum[b0 + 0];
        acc1 += (float)vaddvq_s32(d1) * (vgetq_lane_f32(dmf, 2) * xs[b0 + 1]) - vgetq_lane_f32(dmf, 3) * xsum[b0 + 1];
    }
    acc = acc0 + acc1;
#else
    for (int32_t p = 0; p < pairs; p++) {
        const uint8_t * pk = row + static_cast<size_t>(p) * 32u;
        const int8_t  * xb = xq  + static_cast<size_t>(p) * 64u;
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 32; j++) {
            s0 += (int32_t)(pk[j] & 0x0fu) * (int32_t)xb[j];
            s1 += (int32_t)(pk[j] >> 4)    * (int32_t)xb[32 + j];
        }
        const int32_t b0 = p << 1;
        float sc0 = zy_f16_to_f32(dm[b0 * 2 + 0]), mn0 = zy_f16_to_f32(dm[b0 * 2 + 1]);
        float sc1 = zy_f16_to_f32(dm[b0 * 2 + 2]), mn1 = zy_f16_to_f32(dm[b0 * 2 + 3]);
        acc += (float)s0 * (sc0 * xs[b0 + 0]) - mn0 * xsum[b0 + 0]
             + (float)s1 * (sc1 * xs[b0 + 1]) - mn1 * xsum[b0 + 1];
    }
#endif
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline float32x4_t cpu_dot_q4_k_4row_vec(const uint8_t * r0, const uint8_t * r1,
                                                const uint8_t * r2, const uint8_t * r3,
                                                const int8_t * xq, const float * xs, const float * xsum,
                                                int32_t K, size_t qbytes) {
    const int32_t pairs = K >> 6;
    const uint16_t * dm0 = reinterpret_cast<const uint16_t *>(r0 + qbytes);
    const uint16_t * dm1 = reinterpret_cast<const uint16_t *>(r1 + qbytes);
    const uint16_t * dm2 = reinterpret_cast<const uint16_t *>(r2 + qbytes);
    const uint16_t * dm3 = reinterpret_cast<const uint16_t *>(r3 + qbytes);
    const int32x4_t  z   = vdupq_n_s32(0);
    const uint8x16_t m0f = vdupq_n_u8(0x0fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t p = 0; p < pairs; p++) {
        const size_t po = static_cast<size_t>(p) * 32u;
        __builtin_prefetch(r0 + po + 256, 0, 0);
        __builtin_prefetch(r1 + po + 256, 0, 0);
        __builtin_prefetch(r2 + po + 256, 0, 0);
        __builtin_prefetch(r3 + po + 256, 0, 0);
        const int8_t * xb = xq + static_cast<size_t>(p) * 64u;
        int8x16_t x0a = vld1q_s8(xb +  0);
        int8x16_t x0b = vld1q_s8(xb + 16);
        int8x16_t x1a = vld1q_s8(xb + 32);
        int8x16_t x1b = vld1q_s8(xb + 48);

        uint8x16_t p0a = vld1q_u8(r0 + po +  0), p0b = vld1q_u8(r0 + po + 16);
        int32x4_t d0a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p0a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p0b, m0f)), x0b);
        int32x4_t d0b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p0a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p0b, 4)), x1b);

        uint8x16_t p1a = vld1q_u8(r1 + po +  0), p1b = vld1q_u8(r1 + po + 16);
        int32x4_t d1a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p1a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p1b, m0f)), x0b);
        int32x4_t d1b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p1a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p1b, 4)), x1b);

        uint8x16_t p2a = vld1q_u8(r2 + po +  0), p2b = vld1q_u8(r2 + po + 16);
        int32x4_t d2a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p2a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p2b, m0f)), x0b);
        int32x4_t d2b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p2a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p2b, 4)), x1b);

        uint8x16_t p3a = vld1q_u8(r3 + po +  0), p3b = vld1q_u8(r3 + po + 16);
        int32x4_t d3a = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(p3a, m0f)), x0a),
                                               vreinterpretq_s8_u8(vandq_u8(p3b, m0f)), x0b);
        int32x4_t d3b = vdotq_s32(vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(p3a, 4)), x1a),
                                               vreinterpretq_s8_u8(vshrq_n_u8(p3b, 4)), x1b);

        float32x4_t fa = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0a, d1a), vpaddq_s32(d2a, d3a)));
        float32x4_t fb = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0b, d1b), vpaddq_s32(d2b, d3b)));

        const int32_t b0 = p << 1;
        float32x4_t f0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(dm0 + b0 * 2)));
        float32x4_t f1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(dm1 + b0 * 2)));
        float32x4_t f2 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(dm2 + b0 * 2)));
        float32x4_t f3 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(dm3 + b0 * 2)));

        float32x4_t t0 = vuzp1q_f32(f0, f1);
        float32x4_t t1 = vuzp1q_f32(f2, f3);
        float32x4_t u0 = vuzp2q_f32(f0, f1);
        float32x4_t u1 = vuzp2q_f32(f2, f3);
        float32x4_t sc0_v = vuzp1q_f32(t0, t1);
        float32x4_t sc1_v = vuzp2q_f32(t0, t1);
        float32x4_t mn0_v = vuzp1q_f32(u0, u1);
        float32x4_t mn1_v = vuzp2q_f32(u0, u1);

        acc0 = vfmaq_f32(acc0, fa, vmulq_n_f32(sc0_v, xs[b0 + 0]));
        acc0 = vfmsq_f32(acc0, mn0_v, vdupq_n_f32(xsum[b0 + 0]));
        acc1 = vfmaq_f32(acc1, fb, vmulq_n_f32(sc1_v, xs[b0 + 1]));
        acc1 = vfmsq_f32(acc1, mn1_v, vdupq_n_f32(xsum[b0 + 1]));
    }
    return vaddq_f32(acc0, acc1);
}
#endif

static inline float cpu_dot_q6_k_row(const uint8_t * row, const int8_t * xq, const float * xs, int32_t K) {
    const int32_t nb = K >> 5;
    const int8_t   * wq = reinterpret_cast<const int8_t *>(row);
    const uint16_t * sc = reinterpret_cast<const uint16_t *>(row + K);
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int32x4_t z = vdupq_n_s32(0);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t b = 0; b < nb; b += 2) {
        const size_t o = static_cast<size_t>(b) * 32u;
        int32x4_t d00 = vdotq_s32(z, vld1q_s8(wq + o +  0), vld1q_s8(xq + o +  0));
        int32x4_t d01 = vdotq_s32(z, vld1q_s8(wq + o + 16), vld1q_s8(xq + o + 16));
        int32x4_t d10 = vdotq_s32(z, vld1q_s8(wq + o + 32), vld1q_s8(xq + o + 32));
        int32x4_t d11 = vdotq_s32(z, vld1q_s8(wq + o + 48), vld1q_s8(xq + o + 48));
        float32x4_t sf = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(sc + b * 2)));
        acc0 += ((float)vaddvq_s32(d00) * vgetq_lane_f32(sf, 0) + (float)vaddvq_s32(d01) * vgetq_lane_f32(sf, 1)) * xs[b + 0];
        acc1 += ((float)vaddvq_s32(d10) * vgetq_lane_f32(sf, 2) + (float)vaddvq_s32(d11) * vgetq_lane_f32(sf, 3)) * xs[b + 1];
    }
    acc = acc0 + acc1;
#else
    for (int32_t b = 0; b < nb; b++) {
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 16; j++) {
            s0 += (int32_t)wq[b * 32 + j]      * (int32_t)xq[b * 32 + j];
            s1 += (int32_t)wq[b * 32 + 16 + j] * (int32_t)xq[b * 32 + 16 + j];
        }
        acc += ((float)s0 * zy_f16_to_f32(sc[b * 2 + 0]) + (float)s1 * zy_f16_to_f32(sc[b * 2 + 1])) * xs[b];
    }
#endif
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline float32x4_t cpu_dot_q6_k_4row_vec(const uint8_t * r0, const uint8_t * r1,
                                                const uint8_t * r2, const uint8_t * r3,
                                                const int8_t * xq, const float * xs, int32_t K) {
    const int32_t nb = K >> 5;
    const int8_t * w0 = reinterpret_cast<const int8_t *>(r0);
    const int8_t * w1 = reinterpret_cast<const int8_t *>(r1);
    const int8_t * w2 = reinterpret_cast<const int8_t *>(r2);
    const int8_t * w3 = reinterpret_cast<const int8_t *>(r3);
    const uint16_t * sc0 = reinterpret_cast<const uint16_t *>(r0 + K);
    const uint16_t * sc1 = reinterpret_cast<const uint16_t *>(r1 + K);
    const uint16_t * sc2 = reinterpret_cast<const uint16_t *>(r2 + K);
    const uint16_t * sc3 = reinterpret_cast<const uint16_t *>(r3 + K);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t b = 0; b < nb; b += 2) {
        const size_t o = static_cast<size_t>(b) * 32u;
        __builtin_prefetch(w0 + o + 256, 0, 0);
        __builtin_prefetch(w1 + o + 256, 0, 0);
        __builtin_prefetch(w2 + o + 256, 0, 0);
        __builtin_prefetch(w3 + o + 256, 0, 0);
        int8x16_t x00 = vld1q_s8(xq + o +  0);
        int8x16_t x01 = vld1q_s8(xq + o + 16);
        int8x16_t x10 = vld1q_s8(xq + o + 32);
        int8x16_t x11 = vld1q_s8(xq + o + 48);

        int32x4_t a0 = vdotq_s32(z, vld1q_s8(w0 + o +  0), x00);
        int32x4_t a1 = vdotq_s32(z, vld1q_s8(w1 + o +  0), x00);
        int32x4_t a2 = vdotq_s32(z, vld1q_s8(w2 + o +  0), x00);
        int32x4_t a3 = vdotq_s32(z, vld1q_s8(w3 + o +  0), x00);

        int32x4_t b0 = vdotq_s32(z, vld1q_s8(w0 + o + 16), x01);
        int32x4_t b1 = vdotq_s32(z, vld1q_s8(w1 + o + 16), x01);
        int32x4_t b2 = vdotq_s32(z, vld1q_s8(w2 + o + 16), x01);
        int32x4_t b3 = vdotq_s32(z, vld1q_s8(w3 + o + 16), x01);

        int32x4_t c0 = vdotq_s32(z, vld1q_s8(w0 + o + 32), x10);
        int32x4_t c1 = vdotq_s32(z, vld1q_s8(w1 + o + 32), x10);
        int32x4_t c2 = vdotq_s32(z, vld1q_s8(w2 + o + 32), x10);
        int32x4_t c3 = vdotq_s32(z, vld1q_s8(w3 + o + 32), x10);

        int32x4_t d0 = vdotq_s32(z, vld1q_s8(w0 + o + 48), x11);
        int32x4_t d1 = vdotq_s32(z, vld1q_s8(w1 + o + 48), x11);
        int32x4_t d2 = vdotq_s32(z, vld1q_s8(w2 + o + 48), x11);
        int32x4_t d3 = vdotq_s32(z, vld1q_s8(w3 + o + 48), x11);

        float32x4_t fa = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
        float32x4_t fb = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3)));
        float32x4_t fc = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c0, c1), vpaddq_s32(c2, c3)));
        float32x4_t fd = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)));

        float32x4_t f0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(sc0 + b * 2)));
        float32x4_t f1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(sc1 + b * 2)));
        float32x4_t f2 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(sc2 + b * 2)));
        float32x4_t f3 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(sc3 + b * 2)));

        float32x4_t t0 = vuzp1q_f32(f0, f1);
        float32x4_t t1 = vuzp1q_f32(f2, f3);
        float32x4_t u0 = vuzp2q_f32(f0, f1);
        float32x4_t u1 = vuzp2q_f32(f2, f3);
        float32x4_t s00 = vuzp1q_f32(t0, t1);
        float32x4_t s10 = vuzp2q_f32(t0, t1);
        float32x4_t s01 = vuzp1q_f32(u0, u1);
        float32x4_t s11 = vuzp2q_f32(u0, u1);

        float32x4_t sum_b0 = vfmaq_f32(vmulq_f32(fa, s00), fb, s01);
        float32x4_t sum_b1 = vfmaq_f32(vmulq_f32(fc, s10), fd, s11);
        acc0 = vfmaq_f32(acc0, sum_b0, vdupq_n_f32(xs[b + 0]));
        acc1 = vfmaq_f32(acc1, sum_b1, vdupq_n_f32(xs[b + 1]));
    }
    return vaddq_f32(acc0, acc1);
}
#endif

static inline void cpu_gemv_q6_k_range(const uint8_t * w_packed, const int8_t * xq, const float * xs,
                                       float * y, int32_t r0, int32_t r1, int32_t K) {
    const size_t rb = zy_packed_q6_k_row_bytes(K);
    const int32_t nr = r1 - r0;
    const int64_t work = static_cast<int64_t>(nr) * static_cast<int64_t>(K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int32_t n4 = nr >> 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t g = 0; g < n4; g++) {
        const int32_t r = r0 + (g << 2);
        const uint8_t * base = w_packed + static_cast<size_t>(r) * rb;
        vst1q_f32(y + r, cpu_dot_q6_k_4row_vec(base + 0 * rb, base + 1 * rb, base + 2 * rb, base + 3 * rb,
                                               xq, xs, K));
    }
    for (int32_t r = r0 + (n4 << 2); r < r1; r++) {
        y[r] = cpu_dot_q6_k_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K);
    }
#else
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t r = r0; r < r1; r++) {
        y[r] = cpu_dot_q6_k_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K);
    }
#endif
}

static inline float cpu_dot_q4_0_row(const uint8_t * row, const int8_t * xq, const float * xs,
                                     int32_t K, size_t qbytes) {
    const int32_t nb = K >> 5;
    const int32_t full_pairs = nb >> 1;
    const float * ws = reinterpret_cast<const float *>(row + qbytes);
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t  z   = vdupq_n_s32(0);
    const uint8x16_t m0f = vdupq_n_u8(0x0fu);
    const int8x16_t  s8  = vdupq_n_s8(8);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t p = 0; p < full_pairs; p++) {
        const uint8_t * pk = row + (size_t)p * 32u;
        const int8_t  * xb = xq  + (size_t)p * 64u;
        uint8x16_t pa = vld1q_u8(pk +  0);
        uint8x16_t pb = vld1q_u8(pk + 16);
        int8x16_t w0a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pa, m0f)), s8);
        int8x16_t w0b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, m0f)), s8);
        int8x16_t w1a = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pa, 4)), s8);
        int8x16_t w1b = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), s8);
        int32x4_t d0  = vdotq_s32(vdotq_s32(z, w0a, vld1q_s8(xb +  0)), w0b, vld1q_s8(xb + 16));
        int32x4_t d1  = vdotq_s32(vdotq_s32(z, w1a, vld1q_s8(xb + 32)), w1b, vld1q_s8(xb + 48));
        int32_t b0 = p << 1;
        acc0 += (float)vaddvq_s32(d0) * (ws[b0 + 0] * xs[b0 + 0]);
        acc1 += (float)vaddvq_s32(d1) * (ws[b0 + 1] * xs[b0 + 1]);
    }
    if (nb & 1) {
        int32_t p = full_pairs;
        int32_t b0 = p << 1;
        const uint8_t * pk = row + (size_t)p * 32u;
        const int8_t  * xb = xq  + (size_t)p * 64u;
        int8x16_t w0a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(pk +  0), m0f)), s8);
        int8x16_t w0b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(pk + 16), m0f)), s8);
        int32x4_t d0  = vdotq_s32(vdotq_s32(z, w0a, vld1q_s8(xb +  0)), w0b, vld1q_s8(xb + 16));
        acc0 += (float)vaddvq_s32(d0) * (ws[b0] * xs[b0]);
    }
    acc = acc0 + acc1;
#else
    for (int32_t p = 0; p < full_pairs; p++) {
        const uint8_t * pk = row + (size_t)p * 32u;
        const int8_t  * xb = xq  + (size_t)p * 64u;
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 32; j++) {
            s0 += ((int32_t)(pk[j] & 0x0fu) - 8) * (int32_t)xb[j];
            s1 += ((int32_t)(pk[j] >> 4)    - 8) * (int32_t)xb[32 + j];
        }
        int32_t b0 = p << 1;
        acc += (float)s0 * (ws[b0 + 0] * xs[b0 + 0]) + (float)s1 * (ws[b0 + 1] * xs[b0 + 1]);
    }
    if (nb & 1) {
        int32_t p = full_pairs, b0 = p << 1, s0 = 0;
        const uint8_t * pk = row + (size_t)p * 32u;
        const int8_t  * xb = xq  + (size_t)p * 64u;
        for (int j = 0; j < 32; j++) s0 += ((int32_t)(pk[j] & 0x0fu) - 8) * (int32_t)xb[j];
        acc += (float)s0 * (ws[b0] * xs[b0]);
    }
#endif
    return acc;
}

static inline void cpu_gemv_q8_0_range(const uint8_t * w_packed, const int8_t * xq, const float * xs,
                                       float * y, int32_t r0, int32_t r1, int32_t K, float scale = 1.0f) {
    const size_t rb = zy_packed_q8_0_row_bytes(K);
    const int32_t nr = r1 - r0;
    const int64_t work = static_cast<int64_t>(nr) * static_cast<int64_t>(K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32_t n4 = nr >> 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t g = 0; g < n4; g++) {
        const int32_t r = r0 + (g << 2);
        const uint8_t * base = w_packed + static_cast<size_t>(r) * rb;
        cpu_dot_q8_0_4row(base + 0 * rb, base + 1 * rb, base + 2 * rb, base + 3 * rb,
                          xq, xs, K, y + r, scale);
    }
    for (int32_t r = r0 + (n4 << 2); r < r1; r++) {
        y[r] = cpu_dot_q8_0_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K) * scale;
    }
#else
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t r = r0; r < r1; r++) {
        y[r] = cpu_dot_q8_0_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K) * scale;
    }
#endif
}

static inline void cpu_gemv_q4_0_range(const uint8_t * w_packed, const int8_t * xq, const float * xs,
                                       const int32_t * xq_sum8, float * y, int32_t r0, int32_t r1, int32_t K) {
    const size_t rb = zy_packed_q4_0_row_bytes(K);
    const size_t qb = zy_packed_q4_0_qbytes(K);
    const int32_t nr = r1 - r0;
    const int64_t work = static_cast<int64_t>(nr) * static_cast<int64_t>(K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32_t n4 = nr >> 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t g = 0; g < n4; g++) {
        const int32_t r = r0 + (g << 2);
        const uint8_t * base = w_packed + static_cast<size_t>(r) * rb;
        cpu_dot_q4_0_4row(base + 0 * rb, base + 1 * rb, base + 2 * rb, base + 3 * rb,
                          xq, xs, xq_sum8, K, qb, y + r);
    }
    for (int32_t r = r0 + (n4 << 2); r < r1; r++) {
        y[r] = cpu_dot_q4_0_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K, qb);
    }
#else
    (void)xq_sum8;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t r = r0; r < r1; r++) {
        y[r] = cpu_dot_q4_0_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, K, qb);
    }
#endif
}

static inline void cpu_gemv_q4_k_range(const uint8_t * w_packed, const int8_t * xq,
                                       const float * xs, const float * xsum,
                                       float * y, int32_t r0, int32_t r1, int32_t K) {
    const size_t rb = zy_packed_q4_k_row_bytes(K);
    const size_t qb = zy_packed_q4_k_qbytes(K);
    const int32_t nr = r1 - r0;
    const int64_t work = static_cast<int64_t>(nr) * static_cast<int64_t>(K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int32_t n4 = nr >> 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t g = 0; g < n4; g++) {
        const int32_t r = r0 + (g << 2);
        const uint8_t * base = w_packed + static_cast<size_t>(r) * rb;
        vst1q_f32(y + r, cpu_dot_q4_k_4row_vec(base + 0 * rb, base + 1 * rb, base + 2 * rb, base + 3 * rb,
                                               xq, xs, xsum, K, qb));
    }
    for (int32_t r = r0 + (n4 << 2); r < r1; r++) {
        y[r] = cpu_dot_q4_k_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, xsum, K, qb);
    }
#else
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(work >= 65536)
#endif
    for (int32_t r = r0; r < r1; r++) {
        y[r] = cpu_dot_q4_k_row(w_packed + static_cast<size_t>(r) * rb, xq, xs, xsum, K, qb);
    }
#endif
}

static inline const uint8_t * find_shadow(const zhouyi_plugin_buffer * buf, size_t off, size_t need) {
    if (buf == nullptr || buf->shadows.empty()) return nullptr;
    auto it = buf->shadows.find(off);
    if (it == buf->shadows.end() || it->second.size() < need) return nullptr;
    return it->second.data();
}

static inline void act_cache_clear(zhouyi_plugin_device * d) {
    if (!d) return;
    for (size_t i = 0; i < zhouyi_plugin_device::kActCacheSlots; i++) {
        d->act_cache[i].buf = nullptr;
    }
}

static inline void act_cache_invalidate_buf(zhouyi_plugin_device * d, const zhouyi_plugin_buffer * buf) {
    if (!d || !buf) return;
    for (size_t i = 0; i < zhouyi_plugin_device::kActCacheSlots; i++) {
        if (d->act_cache[i].buf == buf) d->act_cache[i].buf = nullptr;
    }
}

static inline void act_cache_invalidate(zhouyi_plugin_device * d, const zhouyi_plugin_buffer * buf,
                                        size_t off, size_t bytes) {
    if (!d || !buf || bytes == 0) return;
    const size_t end = off + bytes;
    for (size_t i = 0; i < zhouyi_plugin_device::kActCacheSlots; i++) {
        auto & s = d->act_cache[i];
        if (s.buf == buf && off < (s.off + s.bytes) && s.off < end) {
            s.buf = nullptr;
        }
    }
}

static inline void act_cache_put(zhouyi_plugin_device * d, const zhouyi_plugin_buffer * buf,
                                 size_t off, const void * src, size_t bytes) {
    if (!d || !d->use_cpu_shadow || !buf || bytes == 0) return;
    act_cache_invalidate(d, buf, off, bytes);
    if (bytes > zhouyi_plugin_device::kActCacheMaxBytes) return;
    size_t victim = 0;
    uint64_t best_stamp = UINT64_MAX;
    for (size_t i = 0; i < zhouyi_plugin_device::kActCacheSlots; i++) {
        if (d->act_cache[i].buf == nullptr) { victim = i; break; }
        if (d->act_cache[i].stamp < best_stamp) {
            best_stamp = d->act_cache[i].stamp;
            victim = i;
        }
    }
    auto & s = d->act_cache[victim];
    s.buf   = buf;
    s.off   = off;
    s.bytes = bytes;
    s.stamp = ++d->act_cache_clock;
    if (s.data.size() < bytes) s.data.resize(bytes);
    std::memcpy(s.data.data(), src, bytes);
}

static inline const uint8_t * act_cache_find(const zhouyi_plugin_device * d, const zhouyi_plugin_buffer * buf,
                                             size_t off, size_t bytes) {
    if (!buf || bytes == 0) return nullptr;
    if (const uint8_t * sh = find_shadow(buf, off, bytes)) return sh;
    if (!d || !d->use_cpu_shadow) return nullptr;
    const size_t end = off + bytes;
    for (size_t i = 0; i < zhouyi_plugin_device::kActCacheSlots; i++) {
        const auto & s = d->act_cache[i];
        if (s.buf == buf && off >= s.off && end <= (s.off + s.bytes)) {
            return s.data.data() + (off - s.off);
        }
    }
    return nullptr;
}

static inline void cpu_read_barrier() {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

#if defined(__aarch64__)
static inline void copy_neon128(void * dst, const void * src, size_t n) {
    uint8_t * d = static_cast<uint8_t *>(dst);
    const uint8_t * s = static_cast<const uint8_t *>(src);
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        uint8x16_t a0 = vld1q_u8(s + i +   0);
        uint8x16_t a1 = vld1q_u8(s + i +  16);
        uint8x16_t a2 = vld1q_u8(s + i +  32);
        uint8x16_t a3 = vld1q_u8(s + i +  48);
        uint8x16_t a4 = vld1q_u8(s + i +  64);
        uint8x16_t a5 = vld1q_u8(s + i +  80);
        uint8x16_t a6 = vld1q_u8(s + i +  96);
        uint8x16_t a7 = vld1q_u8(s + i + 112);
        vst1q_u8(d + i +   0, a0);
        vst1q_u8(d + i +  16, a1);
        vst1q_u8(d + i +  32, a2);
        vst1q_u8(d + i +  48, a3);
        vst1q_u8(d + i +  64, a4);
        vst1q_u8(d + i +  80, a5);
        vst1q_u8(d + i +  96, a6);
        vst1q_u8(d + i + 112, a7);
    }
    if (i < n) std::memcpy(d + i, s + i, n - i);
}

/* Multi-threaded Normal-NC read copy: overcomes 1-core ARM64 NC read queue limit (1.74 -> 17.0 GB/s on 8xA720!). */
static inline void fast_nc_copy(void * dst, const void * src, size_t n) {
#ifdef _OPENMP
    if (n >= 16384) {
        const int max_t = omp_get_max_threads();
        int nt = (n >= 131072) ? 8 : 4;
        if (nt > max_t) nt = max_t;
        if (nt > 1) {
            uint8_t * d = static_cast<uint8_t *>(dst);
            const uint8_t * s = static_cast<const uint8_t *>(src);
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int nthr = omp_get_num_threads();
                const size_t chunk = (n / static_cast<size_t>(nthr)) & ~static_cast<size_t>(127);
                const size_t off = static_cast<size_t>(tid) * chunk;
                const size_t len = (tid == nthr - 1) ? (n - off) : chunk;
                copy_neon128(d + off, s + off, len);
            }
            return;
        }
    }
#endif
    copy_neon128(dst, src, n);
}

static inline float32x4_t neon_exp2_f32(float32x4_t t) {
    t = vmaxq_f32(t, vdupq_n_f32(-126.0f));
    t = vminq_f32(t, vdupq_n_f32(126.0f));
    float32x4_t k = vrndnq_f32(t);
    float32x4_t f = vsubq_f32(t, k);
    float32x4_t p = vdupq_n_f32(1.535336188319500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.339887440266574e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(9.618437357674640e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.550332471162809e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.402264791363012e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.931472028550421e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
    int32x4_t ki = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
    float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
    return vmulq_f32(p, pow2k);
}
static inline void fast_silu_f32(const float * x, float * y, size_t n) {
    const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t e  = neon_exp2_f32(vmulq_f32(vx, ln2e));
        float32x4_t vy = vdivq_f32(vx, vaddq_f32(one, e));
        vst1q_f32(y + i, vy);
    }
    for (; i < n; i++) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}
static inline void fast_swiglu_f32(const float * g, const float * u, float * o, size_t n) {
    const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vg = vld1q_f32(g + i);
        float32x4_t vu = vld1q_f32(u + i);
        float32x4_t e  = neon_exp2_f32(vmulq_f32(vg, ln2e));
        float32x4_t vo = vmulq_f32(vdivq_f32(vg, vaddq_f32(one, e)), vu);
        vst1q_f32(o + i, vo);
    }
    for (; i < n; i++) o[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
}
static inline void fast_sigmoid_f32(const float * x, float * y, size_t n) {
    const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t e  = neon_exp2_f32(vmulq_f32(vx, ln2e));
        vst1q_f32(y + i, vdivq_f32(one, vaddq_f32(one, e)));
    }
    for (; i < n; i++) y[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
static inline void fast_add_f32(const float * a, const float * b, float * c, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(c + i +  0, vaddq_f32(vld1q_f32(a + i +  0), vld1q_f32(b + i +  0)));
        vst1q_f32(c + i +  4, vaddq_f32(vld1q_f32(a + i +  4), vld1q_f32(b + i +  4)));
        vst1q_f32(c + i +  8, vaddq_f32(vld1q_f32(a + i +  8), vld1q_f32(b + i +  8)));
        vst1q_f32(c + i + 12, vaddq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i < n; i++) c[i] = a[i] + b[i];
}
static inline void fast_mul_f32(const float * a, const float * b, float * c, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(c + i +  0, vmulq_f32(vld1q_f32(a + i +  0), vld1q_f32(b + i +  0)));
        vst1q_f32(c + i +  4, vmulq_f32(vld1q_f32(a + i +  4), vld1q_f32(b + i +  4)));
        vst1q_f32(c + i +  8, vmulq_f32(vld1q_f32(a + i +  8), vld1q_f32(b + i +  8)));
        vst1q_f32(c + i + 12, vmulq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i < n; i++) c[i] = a[i] * b[i];
}
static inline void fast_scale_f32(const float * x, float * y, size_t n, float s, float bias) {
    const float32x4_t vs = vdupq_n_f32(s);
    const float32x4_t vb = vdupq_n_f32(bias);
    size_t i = 0;
    if (bias == 0.0f) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i +  0, vmulq_f32(vld1q_f32(x + i +  0), vs));
            vst1q_f32(y + i +  4, vmulq_f32(vld1q_f32(x + i +  4), vs));
            vst1q_f32(y + i +  8, vmulq_f32(vld1q_f32(x + i +  8), vs));
            vst1q_f32(y + i + 12, vmulq_f32(vld1q_f32(x + i + 12), vs));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i +  0, vfmaq_f32(vb, vld1q_f32(x + i +  0), vs));
            vst1q_f32(y + i +  4, vfmaq_f32(vb, vld1q_f32(x + i +  4), vs));
            vst1q_f32(y + i +  8, vfmaq_f32(vb, vld1q_f32(x + i +  8), vs));
            vst1q_f32(y + i + 12, vfmaq_f32(vb, vld1q_f32(x + i + 12), vs));
        }
    }
    for (; i < n; i++) y[i] = x[i] * s + bias;
}
static inline void fast_rmsnorm_f32(const float * x, const float * w, float * y,
                                    int32_t m, int32_t n, float eps) {
    for (int32_t r = 0; r < m; r++) {
        const float * xr = x + static_cast<size_t>(r) * static_cast<size_t>(n);
        float *       yr = y + static_cast<size_t>(r) * static_cast<size_t>(n);
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            float32x4_t a0 = vld1q_f32(xr + i +  0);
            float32x4_t a1 = vld1q_f32(xr + i +  4);
            float32x4_t a2 = vld1q_f32(xr + i +  8);
            float32x4_t a3 = vld1q_f32(xr + i + 12);
            s0 = vfmaq_f32(s0, a0, a0);
            s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2);
            s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; i++) ss += xr[i] * xr[i];
        const float sc = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        const float32x4_t vsc = vdupq_n_f32(sc);
        i = 0;
        if (w != nullptr) {
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(yr + i +  0, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  0), vsc), vld1q_f32(w + i +  0)));
                vst1q_f32(yr + i +  4, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  4), vsc), vld1q_f32(w + i +  4)));
                vst1q_f32(yr + i +  8, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  8), vsc), vld1q_f32(w + i +  8)));
                vst1q_f32(yr + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(xr + i + 12), vsc), vld1q_f32(w + i + 12)));
            }
            for (; i < n; i++) yr[i] = xr[i] * sc * w[i];
        } else {
            for (; i + 16 <= n; i += 16) {
                vst1q_f32(yr + i +  0, vmulq_f32(vld1q_f32(xr + i +  0), vsc));
                vst1q_f32(yr + i +  4, vmulq_f32(vld1q_f32(xr + i +  4), vsc));
                vst1q_f32(yr + i +  8, vmulq_f32(vld1q_f32(xr + i +  8), vsc));
                vst1q_f32(yr + i + 12, vmulq_f32(vld1q_f32(xr + i + 12), vsc));
            }
            for (; i < n; i++) yr[i] = xr[i] * sc;
        }
    }
}
static inline void pack_x_f16_mma_mtile(uint8_t * dst_nc, const float * hb,
                                        const int32_t * pair_tok, const int32_t * pair_slot,
                                        int32_t tile_base_p, int32_t m_cur, int32_t K,
                                        bool shared_x, int32_t n_used) {
    const int32_t nb_pairs = K >> 6;
    const int32_t m_groups = (m_cur + 15) >> 4;
    alignas(64) uint8_t lpanel[2048];
    for (int32_t p = 0; p < nb_pairs; p++) {
        for (int32_t mg = 0; mg < m_groups; mg++) {
            const int32_t r_mg  = mg << 4;
            const int32_t r_cnt = std::min<int32_t>(16, m_cur - r_mg);
            if (r_cnt < 16) std::memset(lpanel, 0, sizeof(lpanel));
            for (int32_t rl = 0; rl < r_cnt; rl++) {
                const int32_t idx = tile_base_p + r_mg + rl;
                const size_t  src_row = shared_x
                    ? static_cast<size_t>(pair_tok[idx])
                    : (static_cast<size_t>(pair_tok[idx]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[idx]));
                const float * xr = hb + src_row * static_cast<size_t>(K) + static_cast<size_t>(p) * 64u;
                const int32_t rb = rl >> 2;
                const int32_t r4 = rl & 3;
                uint8_t * base = lpanel + rb * 32 + r4 * 8;
                for (int32_t ks = 0; ks < 16; ks++) {
                    uint16x4_t h = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(xr + ks * 4)));
                    vst1_u16(reinterpret_cast<uint16_t *>(base + ks * 128), h);
                }
            }
            std::memcpy(dst_nc + (static_cast<size_t>(p) * static_cast<size_t>(m_groups) + static_cast<size_t>(mg)) * 2048u,
                        lpanel, 2048u);
        }
    }
}
static inline void pack_x_i8_aiff_job(uint8_t * a_dst_nc, float * xs_dst_nc, const float * hb,
                                      const int32_t * pair_tok, const int32_t * pair_slot,
                                      int32_t job_base_p, int32_t m_cnt, int32_t m_pad, int32_t K,
                                      bool shared_x, int32_t n_used) {
    const int32_t nb = K >> 5;
    const size_t  a_bytes  = static_cast<size_t>(m_pad) * static_cast<size_t>(K);
    const size_t  xs_cnt   = static_cast<size_t>(m_pad >> 2) * 16u;
    thread_local std::vector<int8_t> tl_a;
    thread_local std::vector<float>  tl_xs;
    if (tl_a.size()  < a_bytes) tl_a.resize(a_bytes);
    if (tl_xs.size() < xs_cnt)  tl_xs.resize(xs_cnt);
    int8_t * la  = tl_a.data();
    float  * lxs = tl_xs.data();
    if (m_cnt < m_pad) std::memset(la, 0, a_bytes);
    std::memset(lxs, 0, xs_cnt * sizeof(float));

    for (int32_t r = 0; r < m_cnt; r++) {
        const int32_t idx = job_base_p + r;
        const size_t src_row = shared_x
            ? static_cast<size_t>(pair_tok[idx])
            : (static_cast<size_t>(pair_tok[idx]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[idx]));
        const float * xr = hb + src_row * static_cast<size_t>(K);

        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
        float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
        for (int32_t k = 0; k < K; k += 16) {
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xr + k +  0)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xr + k +  4)));
            vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(xr + k +  8)));
            vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(xr + k + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
        float sc   = amax * (1.0f / 127.0f);
        float inv  = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        lxs[(r >> 2) * 16 + (r & 3)] = sc;

        float32x4_t vinv = vdupq_n_f32(inv);
        for (int32_t b = 0; b < nb; b++) {
            const float * xb = xr + (b << 5);
            int8_t *      db = la + (static_cast<size_t>(b) * static_cast<size_t>(m_pad) + static_cast<size_t>(r)) * 32u;
            int16x4_t s0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb +  0), vinv)));
            int16x4_t s1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb +  4), vinv)));
            int16x4_t s2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb +  8), vinv)));
            int16x4_t s3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + 12), vinv)));
            int8x8_t  q0 = vqmovn_s16(vcombine_s16(s0, s1));
            int8x8_t  q1 = vqmovn_s16(vcombine_s16(s2, s3));
            vst1q_s8(db + 0, vcombine_s8(q0, q1));
            int16x4_t s4 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + 16), vinv)));
            int16x4_t s5 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + 20), vinv)));
            int16x4_t s6 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + 24), vinv)));
            int16x4_t s7 = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + 28), vinv)));
            int8x8_t  q2 = vqmovn_s16(vcombine_s16(s4, s5));
            int8x8_t  q3 = vqmovn_s16(vcombine_s16(s6, s7));
            vst1q_s8(db + 16, vcombine_s8(q2, q3));
        }
    }
    std::memcpy(a_dst_nc,  la,  a_bytes);
    std::memcpy(xs_dst_nc, lxs, xs_cnt * sizeof(float));
}
#else
static inline void fast_nc_copy(void * dst, const void * src, size_t n) {
    std::memcpy(dst, src, n);
}
static inline void fast_silu_f32(const float * x, float * y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}
static inline void fast_swiglu_f32(const float * g, const float * u, float * o, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
}
static inline void fast_sigmoid_f32(const float * x, float * y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
static inline void fast_add_f32(const float * a, const float * b, float * c, size_t n) {
    for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
}
static inline void fast_mul_f32(const float * a, const float * b, float * c, size_t n) {
    for (size_t i = 0; i < n; i++) c[i] = a[i] * b[i];
}
static inline void fast_scale_f32(const float * x, float * y, size_t n, float s, float bias) {
    for (size_t i = 0; i < n; i++) y[i] = x[i] * s + bias;
}
static inline void fast_rmsnorm_f32(const float * x, const float * w, float * y,
                                    int32_t m, int32_t n, float eps) {
    zy_ref_rmsnorm_f32(x, w, y, m, n, eps);
}
static inline void pack_x_f16_mma_mtile(uint8_t * dst_nc, const float * hb,
                                        const int32_t * pair_tok, const int32_t * pair_slot,
                                        int32_t tile_base_p, int32_t m_cur, int32_t K,
                                        bool shared_x, int32_t n_used) {
    const int32_t nb_pairs = K >> 6;
    const int32_t m_groups = (m_cur + 15) >> 4;
    alignas(64) uint8_t lpanel[2048];
    for (int32_t p = 0; p < nb_pairs; p++) {
        for (int32_t mg = 0; mg < m_groups; mg++) {
            const int32_t r_mg  = mg << 4;
            const int32_t r_cnt = std::min<int32_t>(16, m_cur - r_mg);
            if (r_cnt < 16) std::memset(lpanel, 0, sizeof(lpanel));
            for (int32_t rl = 0; rl < r_cnt; rl++) {
                const int32_t idx = tile_base_p + r_mg + rl;
                const size_t  src_row = shared_x
                    ? static_cast<size_t>(pair_tok[idx])
                    : (static_cast<size_t>(pair_tok[idx]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[idx]));
                const float * xr = hb + src_row * static_cast<size_t>(K) + static_cast<size_t>(p) * 64u;
                const int32_t rb = rl >> 2;
                const int32_t r4 = rl & 3;
                uint8_t * base = lpanel + rb * 32 + r4 * 8;
                for (int32_t ks = 0; ks < 16; ks++) {
                    uint16_t * hd = reinterpret_cast<uint16_t *>(base + ks * 128);
                    hd[0] = zy_f32_to_f16(xr[ks * 4 + 0]);
                    hd[1] = zy_f32_to_f16(xr[ks * 4 + 1]);
                    hd[2] = zy_f32_to_f16(xr[ks * 4 + 2]);
                    hd[3] = zy_f32_to_f16(xr[ks * 4 + 3]);
                }
            }
            std::memcpy(dst_nc + (static_cast<size_t>(p) * static_cast<size_t>(m_groups) + static_cast<size_t>(mg)) * 2048u,
                        lpanel, 2048u);
        }
    }
}
static inline void pack_x_i8_aiff_job(uint8_t * a_dst_nc, float * xs_dst_nc, const float * hb,
                                      const int32_t * pair_tok, const int32_t * pair_slot,
                                      int32_t job_base_p, int32_t m_cnt, int32_t m_pad, int32_t K,
                                      bool shared_x, int32_t n_used) {
    const int32_t nb = K >> 5;
    const size_t  a_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(K);
    const size_t  xs_cnt  = static_cast<size_t>(m_pad >> 2) * 16u;
    std::vector<int8_t> la(a_bytes, 0);
    std::vector<float>  lxs(xs_cnt, 0.0f);
    for (int32_t r = 0; r < m_cnt; r++) {
        const int32_t idx = job_base_p + r;
        const size_t src_row = shared_x
            ? static_cast<size_t>(pair_tok[idx])
            : (static_cast<size_t>(pair_tok[idx]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[idx]));
        const float * xr = hb + src_row * static_cast<size_t>(K);
        float amax = 0.0f;
        for (int32_t k = 0; k < K; k++) amax = std::max(amax, std::fabs(xr[k]));
        float sc  = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        lxs[(r >> 2) * 16 + (r & 3)] = sc;
        for (int32_t b = 0; b < nb; b++) {
            int8_t * db = la.data() + (static_cast<size_t>(b) * static_cast<size_t>(m_pad) + static_cast<size_t>(r)) * 32u;
            for (int32_t j = 0; j < 32; j++) {
                int v = static_cast<int>(std::nearbyintf(xr[(b << 5) + j] * inv));
                if (v > 127) v = 127; else if (v < -128) v = -128;
                db[j] = static_cast<int8_t>(v);
            }
        }
    }
    std::memcpy(a_dst_nc,  la.data(),  a_bytes);
    std::memcpy(xs_dst_nc, lxs.data(), xs_cnt * sizeof(float));
}
#endif

enum zhouyi_plugin_status from_zy(zy_status_t st) {
    switch (st) {
        case ZY_OK:              return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        case ZY_ERR_INVALID_ARG: return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
        case ZY_ERR_NOMEM:       return ZHOUYI_PLUGIN_STATUS_ALLOC_FAILED;
        case ZY_ERR_UNSUPPORTED: return ZHOUYI_PLUGIN_STATUS_UNSUPPORTED;
        default:                 return ZHOUYI_PLUGIN_STATUS_FAILED;
    }
}

bool has_hw_device() {
    return ::access("/dev/aipu", R_OK | W_OK) == 0;
}

enum zhouyi_plugin_status pl_device_count(uint32_t * out_count) {
    if (out_count == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    if (has_hw_device() || FLAGOS_ZHOUYI_HOST_SIM) {
        *out_count = 1;
    } else {
        *out_count = 0;
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

static inline const float * read_buf_f32(zhouyi_plugin_device * d, const zhouyi_plugin_buffer * buf,
                                         size_t off, size_t count, std::vector<float> & stage) {
    const size_t bytes = count * sizeof(float);
    if (const uint8_t * p = act_cache_find(d, buf, off, bytes)) {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
            return reinterpret_cast<const float *>(p);
        }
    }
    if (stage.size() < count) stage.resize(count);
    cpu_read_barrier();
    fast_nc_copy(stage.data(), static_cast<const uint8_t *>(buf->buf.va) + off, bytes);
    return stage.data();
}

static inline void write_buf_thru(zhouyi_plugin_device * d, zhouyi_plugin_buffer * buf,
                                  size_t off, const void * src, size_t bytes) {
    std::memcpy(static_cast<uint8_t *>(buf->buf.va) + off, src, bytes);
    cpu_read_barrier();
    act_cache_put(d, buf, off, src, bytes);
}

enum zhouyi_plugin_status pl_device_open(uint32_t ordinal, zhouyi_plugin_device ** out_dev) {
    if (ordinal != 0 || out_dev == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    *out_dev = nullptr;

    const char * dev_path = has_hw_device() ? "/dev/aipu" : (FLAGOS_ZHOUYI_HOST_SIM ? "sim" : nullptr);
    if (dev_path == nullptr) return ZHOUYI_PLUGIN_STATUS_FAILED;

    auto * d = new zhouyi_plugin_device();
    if (zy_init(dev_path, &d->ctx) != ZY_OK) {
        delete d;
        return ZHOUYI_PLUGIN_STATUS_FAILED;
    }
    zy_get_device_info(d->ctx, &d->info);
    d->is_sim = d->info.is_simulated;
    const char * prof = std::getenv("GGML_FLAGOS_ZHOUYI_PROFILE");
    d->profile = (prof != nullptr && prof[0] == '1');
    const char * sh = std::getenv("GGML_FLAGOS_ZHOUYI_CPU_SHADOW");
    d->use_cpu_shadow = (!d->is_sim) && (sh == nullptr || std::atoi(sh) != 0);
    const char * db = std::getenv("GGML_FLAGOS_ZHOUYI_DUAL_BUS");
    d->use_dual_bus   = d->use_cpu_shadow && (db != nullptr && std::atoi(db) != 0);
    const char * ldb = std::getenv("GGML_FLAGOS_ZHOUYI_LARGE_DUAL");
    d->use_large_dual_bus = d->use_cpu_shadow && (ldb == nullptr || std::atoi(ldb) != 0);
    const char * dp = std::getenv("GGML_FLAGOS_ZHOUYI_DUAL_PCT");
    if (dp != nullptr && dp[0] != '\0') {
        int v = std::atoi(dp);
        if (v >= 0 && v <= 60) d->dual_bus_pct = v;
    }
    const char * ms = std::getenv("GGML_FLAGOS_ZHOUYI_MOE_SHADOW_MB");
    if (ms != nullptr && ms[0] != '\0') {
        long long mb = std::atoll(ms);
        d->moe_shadow_budget = (mb > 0) ? (static_cast<size_t>(mb) * 1024u * 1024u) : 0u;
    }

    const char * kdir = std::getenv("GGML_FLAGOS_ZHOUYI_KERNEL_DIR");
    if (kdir == nullptr || kdir[0] == '\0') kdir = FLAGOS_ZHOUYI_DEFAULT_KERNEL_DIR;
    const char * cdir = std::getenv("GGML_FLAGOS_ZHOUYI_CACHE_DIR");
    if (zy_ops_create(d->ctx, kdir, cdir, &d->ops) != ZY_OK) {
        zy_destroy(d->ctx);
        delete d;
        return ZHOUYI_PLUGIN_STATUS_FAILED;
    }
    zy_ops_set_x_cache(d->ops, true);

    *out_dev = d;
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

void pl_device_close(zhouyi_plugin_device * dev) {
    if (dev == nullptr) return;
    if (dev->profile) {
        static const char * k_names[38] = {
            "ADD_F32", "MUL_F32", "SILU_F32", "SWIGLU_F32", "RMS_NORM",
            "MUL_MAT_Q8_0", "MUL_MAT_Q4_0", "MUL_MAT_Q4_K", "MUL_MAT_Q6_K", "MUL_MAT_F16",
            "MUL_MAT_F32", "FUSED_RN_Q8", "FUSED_SWI_Q4", "FUSED_SWI_Q4K", "FUSED_QKV_Q4", "FUSED_QKV_Q4K",
            "MM_ID_Q4_K", "MM_ID_Q6_K", "MM_ID_Q4_0", "MM_ID_Q8_0", "FUSED_MOE_SWI",
            "ROPE_F32", "FLASH_ATTN", "SET_ROWS", "SIGMOID_F32", "SCALE_F32", "DSV4_HC_PRE", "DSV4_HC_POST",
            "FUSED_SWI_Q8", "FUSED_QKV_Q8", "FUSED_HC_MIX",
            "SSM_CONV", "GDN_F32", "L2_NORM", "SOFTPLUS", "FILL", "CPY", "CONCAT"
        };
        double tot = 0.0;
        for (int i = 0; i < 38; i++) tot += dev->op_ms[i];
        std::fprintf(stderr, "\n=== Zhouyi Plugin Op Profile (total=%.2f ms) ===\n", tot);
        for (int i = 0; i < 38; i++) {
            if (dev->op_calls[i] == 0) continue;
            std::fprintf(stderr, "  %-14s calls=%5llu | total=%8.2f ms (%5.1f%%) | avg=%7.1f us | max(M=%d,N=%d,K=%d)\n",
                         k_names[i], (unsigned long long)dev->op_calls[i], dev->op_ms[i],
                         tot > 0.0 ? (100.0 * dev->op_ms[i] / tot) : 0.0,
                         1000.0 * dev->op_ms[i] / (double)dev->op_calls[i],
                         dev->op_max_m[i], dev->op_max_n[i], dev->op_max_k[i]);
        }
    }
    if (dev->moe_y_buf.va != nullptr) zy_buf_free(dev->ctx, &dev->moe_y_buf);
    if (dev->moe_x_buf.va != nullptr) zy_buf_free(dev->ctx, &dev->moe_x_buf);
    if (dev->ops != nullptr) zy_ops_destroy(dev->ops);
    if (dev->ctx != nullptr) zy_destroy(dev->ctx);
    delete dev;
}

enum zhouyi_plugin_status pl_device_info(zhouyi_plugin_device * dev, struct zhouyi_device_info * out_info) {
    if (dev == nullptr || out_info == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size     = sizeof(*out_info);
    out_info->ordinal         = 0;
    out_info->core_cnt        = dev->info.core_cnt;
    out_info->tec_cnt         = dev->info.tec_cnt;
    out_info->gm0_bytes       = dev->info.gm0_size;
    out_info->is_simulated    = dev->is_sim ? 1u : 0u;
    const uint64_t asids      = dev->info.asid_cnt ? dev->info.asid_cnt : 1u;
    out_info->total_mem_bytes = asids * 1024ULL * 1024ULL * 1024ULL; /* Multi-ASID (ASID 0..5 = 6 GiB on Zhouyi X2) */
    out_info->uuid_hi         = 0x5A484F5559495832ULL;
    out_info->uuid_lo         = dev->is_sim ? 0x000000000000514DuLL : 0x0000000000001204ULL;
    std::snprintf(out_info->name, sizeof(out_info->name),
                  "Arm China Zhouyi X2_1204MP3 (%u cores x %u TECs%s)",
                  dev->info.core_cnt, dev->info.tec_cnt, dev->is_sim ? ", host-sim" : "");
    std::snprintf(out_info->arch, sizeof(out_info->arch), "X2_1204MP3");
    std::snprintf(out_info->runtime, sizeof(out_info->runtime), "zhouyi-sdk/%.48s", dev->info.driver_version);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_device_memory(zhouyi_plugin_device * dev, size_t * out_free, size_t * out_total) {
    if (dev == nullptr || out_free == nullptr || out_total == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const uint64_t asids = dev->info.asid_cnt ? dev->info.asid_cnt : 1u;
    *out_total = static_cast<size_t>(asids * 1024ULL * 1024ULL * 1024ULL);
    *out_free  = static_cast<size_t>((asids > 1 ? (asids - 1u) * 960ULL + 768ULL : 960ULL) * 1024ULL * 1024ULL);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_buffer_alloc_impl(zhouyi_plugin_device * dev, size_t size, bool for_weights,
                                               zhouyi_plugin_buffer ** out_buf) {
    if (dev == nullptr || out_buf == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    *out_buf = nullptr;
    auto * b = new zhouyi_plugin_buffer();
    b->dev       = dev;
    b->is_weight = for_weights;
    const size_t alloc_sz = size ? size : 4096;
    zy_status_t st = (for_weights && dev->info.asid_cnt > 1)
                         ? zy_buf_alloc_weight(dev->ctx, alloc_sz, &b->buf)
                         : zy_buf_alloc(dev->ctx, alloc_sz, ZY_MEM_REUSE, &b->buf);
    if (st != ZY_OK) {
        delete b;
        return from_zy(st);
    }
    *out_buf = b;
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_buffer_alloc(zhouyi_plugin_device * dev, size_t size, zhouyi_plugin_buffer ** out_buf) {
    return pl_buffer_alloc_impl(dev, size, false, out_buf);
}

enum zhouyi_plugin_status pl_buffer_alloc_weight(zhouyi_plugin_device * dev, size_t size, zhouyi_plugin_buffer ** out_buf) {
    return pl_buffer_alloc_impl(dev, size, true, out_buf);
}

void pl_buffer_free(zhouyi_plugin_buffer * buf) {
    if (buf == nullptr) return;
    if (buf->dev != nullptr) {
        act_cache_invalidate_buf(buf->dev, buf);
        if (buf->moe_shadow_bytes <= buf->dev->moe_shadow_used) {
            buf->dev->moe_shadow_used -= buf->moe_shadow_bytes;
        } else {
            buf->dev->moe_shadow_used = 0;
        }
        if (buf->dev->ops != nullptr) zy_ops_invalidate_x_cache(buf->dev->ops);
        zy_buf_free(buf->dev->ctx, &buf->buf);
    }
    delete buf;
}

void * pl_buffer_base(zhouyi_plugin_buffer * buf) {
    return (buf != nullptr) ? buf->buf.va : nullptr;
}

enum zhouyi_plugin_status pl_buffer_clear(zhouyi_plugin_buffer * buf, uint8_t value, size_t size) {
    if (buf == nullptr || buf->buf.va == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    if (size > buf->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    if (buf->dev != nullptr) {
        act_cache_invalidate_buf(buf->dev, buf);
        if (buf->moe_shadow_bytes <= buf->dev->moe_shadow_used) {
            buf->dev->moe_shadow_used -= buf->moe_shadow_bytes;
        } else {
            buf->dev->moe_shadow_used = 0;
        }
        buf->moe_shadow_bytes = 0;
        if (buf->dev->ops != nullptr) zy_ops_invalidate_x_cache(buf->dev->ops);
    }
    buf->shadows.clear();
    std::memset(buf->buf.va, value, size);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_mem_write(zhouyi_plugin_buffer * buf, size_t off, const void * src, size_t size) {
    if (buf == nullptr || buf->buf.va == nullptr || src == nullptr || off + size > buf->buf.map_bytes) {
        return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    }
    double t0 = (buf->dev && buf->dev->profile) ? now_ms() : 0.0;
    if (buf->dev != nullptr && buf->dev->ops != nullptr) zy_ops_invalidate_x_cache(buf->dev->ops);
    std::memcpy(static_cast<uint8_t *>(buf->buf.va) + off, src, size);
    cpu_read_barrier();
    if (buf->dev && buf->dev->use_cpu_shadow) {
        if (buf->is_weight) {
            if (size > 0 && size <= 256u * 1024u) {
                auto & v = buf->shadows[off];
                v.resize(size);
                std::memcpy(v.data(), src, size);
            } else {
                buf->shadows.erase(off);
            }
        } else {
            act_cache_put(buf->dev, buf, off, src, size);
        }
    }
    if (buf->dev && buf->dev->profile) {
        buf->dev->mem_wr_calls++;
        buf->dev->mem_wr_bytes += size;
        buf->dev->mem_wr_ms += (now_ms() - t0);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_mem_read(zhouyi_plugin_buffer * buf, size_t off, void * dst, size_t size) {
    if (buf == nullptr || buf->buf.va == nullptr || dst == nullptr || off + size > buf->buf.map_bytes) {
        return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    }
    double t0 = (buf->dev && buf->dev->profile) ? now_ms() : 0.0;
    if (const uint8_t * cached = act_cache_find(buf->dev, buf, off, size)) {
        std::memcpy(dst, cached, size);
    } else {
        /* Stock KMD maps REQ_BUF as pgprot_noncached (Normal-NC): multi-thread NEON128 hits ~17 GB/s vs 1.7 GB/s 1T memcpy */
        cpu_read_barrier();
        fast_nc_copy(dst, static_cast<const uint8_t *>(buf->buf.va) + off, size);
    }
    if (buf->dev && buf->dev->profile) {
        buf->dev->mem_rd_calls++;
        buf->dev->mem_rd_bytes += size;
        buf->dev->mem_rd_ms += (now_ms() - t0);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_mem_fill(zhouyi_plugin_buffer * buf, size_t off, uint8_t value, size_t size) {
    if (buf == nullptr || buf->buf.va == nullptr || off + size > buf->buf.map_bytes) {
        return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    }
    if (buf->dev != nullptr) {
        act_cache_invalidate(buf->dev, buf, off, size);
        if (buf->dev->ops != nullptr) zy_ops_invalidate_x_cache(buf->dev->ops);
    }
    std::memset(static_cast<uint8_t *>(buf->buf.va) + off, value, size);
    cpu_read_barrier();
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_mem_copy_d2d(zhouyi_plugin_buffer * dst, size_t doff,
                                          zhouyi_plugin_buffer * src, size_t soff, size_t size) {
    if (dst == nullptr || src == nullptr || doff + size > dst->buf.map_bytes || soff + size > src->buf.map_bytes) {
        return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    }
    if (dst->dev != nullptr && dst->dev->ops != nullptr) zy_ops_invalidate_x_cache(dst->dev->ops);
    uint8_t * dp = static_cast<uint8_t *>(dst->buf.va) + doff;
    const uint8_t * sp = static_cast<const uint8_t *>(src->buf.va) + soff;
    const bool non_overlap = (dp + size <= sp || sp + size <= dp);
    if (non_overlap) {
        if (const uint8_t * cached = act_cache_find(src->dev, src, soff, size)) {
            std::memcpy(dp, cached, size);
            cpu_read_barrier();
            if (dst->dev && dst->dev->use_cpu_shadow && !dst->is_weight && size <= zhouyi_plugin_device::kActCacheMaxBytes) {
                std::vector<uint8_t> tmp_copy(cached, cached + size);
                act_cache_put(dst->dev, dst, doff, tmp_copy.data(), size);
            } else if (dst->dev) {
                act_cache_invalidate(dst->dev, dst, doff, size);
            }
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }
    }
    cpu_read_barrier();
    if (non_overlap) {
        fast_nc_copy(dp, sp, size);
    } else {
        std::memmove(dp, sp, size);
    }
    cpu_read_barrier();
    if (dst->dev) act_cache_invalidate(dst->dev, dst, doff, size);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

size_t pl_packed_q8_0_bytes(int32_t n, int32_t k) { return zy_packed_q8_0_bytes(n, k); }
size_t pl_packed_q4_0_bytes(int32_t n, int32_t k) { return zy_packed_q4_0_bytes(n, k); }
size_t pl_packed_q4_k_bytes(int32_t n, int32_t k) { return zy_packed_q4_k_bytes(n, k); }
size_t pl_packed_q6_k_bytes(int32_t n, int32_t k) { return zy_packed_q6_k_bytes(n, k); }

enum zhouyi_plugin_status pl_pack_q8_0_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    /* Pack in cached host RAM then burst-copy to Normal-NC NPU buffer (10x faster model load!) */
    std::vector<uint8_t> tmp(need);
    zy_pack_q8_0_from_ggml(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 64u * 1024u * 1024u) {
        dst->shadows[dst_off] = std::move(tmp);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q8_0_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q8_0_to_ggml(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q4_0_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_0_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q4_0_from_ggml(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 64u * 1024u * 1024u) {
        dst->shadows[dst_off] = std::move(tmp);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q4_0_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_0_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q4_0_to_ggml(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q4_k_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_k_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q4_k_from_ggml(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 256u * 1024u * 1024u &&
        dst->dev->moe_shadow_used + need <= dst->dev->moe_shadow_budget) {
        dst->shadows[dst_off] = std::move(tmp);
        dst->dev->moe_shadow_used += need;
        dst->moe_shadow_bytes += need;
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q4_k_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_k_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q4_k_to_ggml(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q6_k_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q6_k_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q6_k_from_ggml(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 768u * 1024u * 1024u &&
        dst->dev->moe_shadow_used + need <= dst->dev->moe_shadow_budget) {
        dst->shadows[dst_off] = std::move(tmp);
        dst->dev->moe_shadow_used += need;
        dst->moe_shadow_bytes += need;
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q6_k_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q6_k_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q6_k_to_ggml(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q4_1_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_k_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q4_1_from_ggml(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q4_1_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_k_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q4_1_to_ggml(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_bf16_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q8_0_from_bf16(static_cast<const uint16_t *>(ggml_src), tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 64u * 1024u * 1024u) {
        dst->shadows[dst_off] = std::move(tmp);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_bf16_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q8_0_to_bf16(tmp.data(), static_cast<uint16_t *>(ggml_dst), n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q4_0_from_q8_0(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_0_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q4_0_from_q8_0(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    if (dst->dev && dst->dev->use_cpu_shadow && need <= 64u * 1024u * 1024u) {
        dst->shadows[dst_off] = std::move(tmp);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q4_0_to_q8_0(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q4_0_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q4_0_to_q8_0(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_pack_q5_k_from_ggml(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                 const void * ggml_src, int32_t n, int32_t k) {
    if (dst == nullptr || ggml_src == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (dst_off + need > dst->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    zy_pack_q8_0_from_q5_k(ggml_src, tmp.data(), n, k);
    std::memcpy(static_cast<uint8_t *>(dst->buf.va) + dst_off, tmp.data(), need);
    cpu_read_barrier();
    const size_t q5k_bytes = static_cast<size_t>(n) * static_cast<size_t>(k / 256) * 176u;
    if (dst->dev && dst->dev->use_cpu_shadow && q5k_bytes <= 64u * 1024u * 1024u) {
        std::vector<uint8_t> raw(q5k_bytes);
        std::memcpy(raw.data(), ggml_src, q5k_bytes);
        dst->q5k_shadows[dst_off] = std::move(raw);
    }
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_unpack_q5_k_to_ggml(const zhouyi_plugin_buffer * src, size_t src_off,
                                                 void * ggml_dst, int32_t n, int32_t k) {
    if (src == nullptr || ggml_dst == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    const size_t need = zy_packed_q8_0_bytes(n, k);
    if (src_off + need > src->buf.map_bytes) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    std::vector<uint8_t> tmp(need);
    cpu_read_barrier();
    std::memcpy(tmp.data(), static_cast<const uint8_t *>(src->buf.va) + src_off, need);
    zy_unpack_q8_0_to_q5_k(tmp.data(), ggml_dst, n, k);
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

enum zhouyi_plugin_status pl_stream_create(zhouyi_plugin_device * dev, zhouyi_plugin_stream ** out_stream) {
    if (dev == nullptr || out_stream == nullptr) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    auto * s = new zhouyi_plugin_stream();
    s->dev = dev;
    *out_stream = s;
    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
}

void pl_stream_destroy(zhouyi_plugin_stream * stream) {
    if (stream && stream->dev && stream->dev->profile) {
        zhouyi_plugin_device * dev = stream->dev;
        static const char * k_names[38] = {
            "ADD_F32", "MUL_F32", "SILU_F32", "SWIGLU_F32", "RMS_NORM",
            "MUL_MAT_Q8_0", "MUL_MAT_Q4_0", "MUL_MAT_Q4_K", "MUL_MAT_Q6_K", "MUL_MAT_F16",
            "MUL_MAT_F32", "FUSED_RN_Q8", "FUSED_SWI_Q4", "FUSED_SWI_Q4K", "FUSED_QKV_Q4", "FUSED_QKV_Q4K",
            "MM_ID_Q4_K", "MM_ID_Q6_K", "MM_ID_Q4_0", "MM_ID_Q8_0", "FUSED_MOE_SWI",
            "ROPE_F32", "FLASH_ATTN", "SET_ROWS", "SIGMOID_F32", "SCALE_F32", "DSV4_HC_PRE", "DSV4_HC_POST",
            "FUSED_SWI_Q8", "FUSED_QKV_Q8", "FUSED_HC_MIX",
            "SSM_CONV", "GDN_F32", "L2_NORM", "SOFTPLUS", "FILL", "CPY", "CONCAT"
        };
        double tot = 0.0;
        for (int i = 0; i < 38; i++) tot += dev->op_ms[i];
        std::fprintf(stderr, "\n=== Zhouyi Plugin Op Profile (total=%.2f ms) ===\n", tot);
        for (int i = 0; i < 38; i++) {
            if (dev->op_calls[i] == 0) continue;
            std::fprintf(stderr, "  %-14s calls=%5llu | total=%8.2f ms (%5.1f%%) | avg=%7.1f us | max(M=%d,N=%d,K=%d)\n",
                         k_names[i], (unsigned long long)dev->op_calls[i], dev->op_ms[i],
                         tot > 0.0 ? (100.0 * dev->op_ms[i] / tot) : 0.0,
                         1000.0 * dev->op_ms[i] / (double)dev->op_calls[i],
                         dev->op_max_m[i], dev->op_max_n[i], dev->op_max_k[i]);
            dev->op_calls[i] = 0;
            dev->op_ms[i] = 0.0;
        }
        std::fprintf(stderr, "  MEM_READ       calls=%5llu | total=%8.2f ms | %.1f MiB (%.2f GB/s)\n",
                     (unsigned long long)dev->mem_rd_calls, dev->mem_rd_ms,
                     (double)dev->mem_rd_bytes / (1024.0 * 1024.0),
                     dev->mem_rd_ms > 0.0 ? ((double)dev->mem_rd_bytes / (dev->mem_rd_ms * 1e6)) : 0.0);
        std::fprintf(stderr, "  MEM_WRITE      calls=%5llu | total=%8.2f ms | %.1f MiB (%.2f GB/s)\n",
                     (unsigned long long)dev->mem_wr_calls, dev->mem_wr_ms,
                     (double)dev->mem_wr_bytes / (1024.0 * 1024.0),
                     dev->mem_wr_ms > 0.0 ? ((double)dev->mem_wr_bytes / (dev->mem_wr_ms * 1e6)) : 0.0);
        dev->mem_rd_calls = dev->mem_wr_calls = dev->mem_d2d_calls = 0;
        dev->mem_rd_bytes = dev->mem_wr_bytes = dev->mem_d2d_bytes = 0;
        dev->mem_rd_ms = dev->mem_wr_ms = dev->mem_d2d_ms = 0.0;
        std::fflush(stderr);
    }
    delete stream;
}

enum zhouyi_plugin_status pl_stream_synchronize(zhouyi_plugin_stream * stream) {
    return (stream != nullptr) ? ZHOUYI_PLUGIN_STATUS_SUCCESS : ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
}

static inline const uint8_t * find_q5k_shadow(const zhouyi_plugin_buffer * buf, size_t off, size_t need) {
    if (buf == nullptr || buf->q5k_shadows.empty()) return nullptr;
    auto it = buf->q5k_shadows.find(off);
    if (it != buf->q5k_shadows.end() && it->second.size() >= need) {
        return it->second.data();
    }
    return nullptr;
}

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
} pl_q5_k_block_t;

static inline void pl_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j - 0] >> 6) << 4));
    }
}

static inline void cpu_gemv_q5_k_range(const uint8_t * raw_q5k, const int8_t * xq, const float * xs,
                                       const float * xsum, float * hy, int32_t r0, int32_t r1, int32_t K) {
    const int32_t nsb = K >> 8;
    const size_t  rb  = static_cast<size_t>(nsb) * sizeof(pl_q5_k_block_t);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32_t n4 = (r1 - r0) >> 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n4 >= 16)
#endif
    for (int32_t g4 = 0; g4 < n4; g4++) {
        const int32_t r = r0 + (g4 << 2);
        const pl_q5_k_block_t * b0 = reinterpret_cast<const pl_q5_k_block_t *>(raw_q5k + static_cast<size_t>(r + 0) * rb);
        const pl_q5_k_block_t * b1 = reinterpret_cast<const pl_q5_k_block_t *>(raw_q5k + static_cast<size_t>(r + 1) * rb);
        const pl_q5_k_block_t * b2 = reinterpret_cast<const pl_q5_k_block_t *>(raw_q5k + static_cast<size_t>(r + 2) * rb);
        const pl_q5_k_block_t * b3 = reinterpret_cast<const pl_q5_k_block_t *>(raw_q5k + static_cast<size_t>(r + 3) * rb);
        float32x4_t acc = vdupq_n_f32(0.0f);
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t v16 = vdupq_n_u8(16u);
        for (int32_t s = 0; s < nsb; s++) {
            const uint16_t hd[4]  = { b0[s].d,    b1[s].d,    b2[s].d,    b3[s].d    };
            const uint16_t hdm[4] = { b0[s].dmin, b1[s].dmin, b2[s].dmin, b3[s].dmin };
            const float32x4_t vd    = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(hd)));
            const float32x4_t vdmin = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(hdm)));
            const uint8x16_t qh0a = vld1q_u8(b0[s].qh),      qh0b = vld1q_u8(b0[s].qh + 16);
            const uint8x16_t qh1a = vld1q_u8(b1[s].qh),      qh1b = vld1q_u8(b1[s].qh + 16);
            const uint8x16_t qh2a = vld1q_u8(b2[s].qh),      qh2b = vld1q_u8(b2[s].qh + 16);
            const uint8x16_t qh3a = vld1q_u8(b3[s].qh),      qh3b = vld1q_u8(b3[s].qh + 16);
            uint8_t u1 = 1u, u2 = 2u;
            for (int32_t g = 0; g < 4; g++) {
                uint8_t sc[4][2], mm[4][2];
                pl_get_scale_min_k4(g * 2 + 0, b0[s].scales, &sc[0][0], &mm[0][0]);
                pl_get_scale_min_k4(g * 2 + 1, b0[s].scales, &sc[0][1], &mm[0][1]);
                pl_get_scale_min_k4(g * 2 + 0, b1[s].scales, &sc[1][0], &mm[1][0]);
                pl_get_scale_min_k4(g * 2 + 1, b1[s].scales, &sc[1][1], &mm[1][1]);
                pl_get_scale_min_k4(g * 2 + 0, b2[s].scales, &sc[2][0], &mm[2][0]);
                pl_get_scale_min_k4(g * 2 + 1, b2[s].scales, &sc[2][1], &mm[2][1]);
                pl_get_scale_min_k4(g * 2 + 0, b3[s].scales, &sc[3][0], &mm[3][0]);
                pl_get_scale_min_k4(g * 2 + 1, b3[s].scales, &sc[3][1], &mm[3][1]);
                const int32_t blk0 = s * 8 + g * 2 + 0;
                const int32_t blk1 = s * 8 + g * 2 + 1;
                const int8x16_t x0a = vld1q_s8(xq + blk0 * 32 +  0);
                const int8x16_t x0b = vld1q_s8(xq + blk0 * 32 + 16);
                const int8x16_t x1a = vld1q_s8(xq + blk1 * 32 +  0);
                const int8x16_t x1b = vld1q_s8(xq + blk1 * 32 + 16);
                const uint8x16_t vu1 = vdupq_n_u8(u1);
                const uint8x16_t vu2 = vdupq_n_u8(u2);
                const int32_t qoff = g * 32;

                const uint8x16_t ql0a = vld1q_u8(b0[s].qs + qoff + 0), ql0b = vld1q_u8(b0[s].qs + qoff + 16);
                const uint8x16_t ql1a = vld1q_u8(b1[s].qs + qoff + 0), ql1b = vld1q_u8(b1[s].qs + qoff + 16);
                const uint8x16_t ql2a = vld1q_u8(b2[s].qs + qoff + 0), ql2b = vld1q_u8(b2[s].qs + qoff + 16);
                const uint8x16_t ql3a = vld1q_u8(b3[s].qs + qoff + 0), ql3b = vld1q_u8(b3[s].qs + qoff + 16);

                int32x4_t p00 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, v0f), vandq_u8(vtstq_u8(qh0a, vu1), v16))), x0a),
                                          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, v0f), vandq_u8(vtstq_u8(qh0b, vu1), v16))), x0b);
                int32x4_t p10 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, v0f), vandq_u8(vtstq_u8(qh1a, vu1), v16))), x0a),
                                          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, v0f), vandq_u8(vtstq_u8(qh1b, vu1), v16))), x0b);
                int32x4_t p20 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2a, v0f), vandq_u8(vtstq_u8(qh2a, vu1), v16))), x0a),
                                          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2b, v0f), vandq_u8(vtstq_u8(qh2b, vu1), v16))), x0b);
                int32x4_t p30 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3a, v0f), vandq_u8(vtstq_u8(qh3a, vu1), v16))), x0a),
                                          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3b, v0f), vandq_u8(vtstq_u8(qh3b, vu1), v16))), x0b);
                int32x4_t d0v = vpaddq_s32(vpaddq_s32(p00, p10), vpaddq_s32(p20, p30));

                int32x4_t p01 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vandq_u8(vtstq_u8(qh0a, vu2), v16))), x1a),
                                          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vandq_u8(vtstq_u8(qh0b, vu2), v16))), x1b);
                int32x4_t p11 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vandq_u8(vtstq_u8(qh1a, vu2), v16))), x1a),
                                          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vandq_u8(vtstq_u8(qh1b, vu2), v16))), x1b);
                int32x4_t p21 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2a, 4), vandq_u8(vtstq_u8(qh2a, vu2), v16))), x1a),
                                          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2b, 4), vandq_u8(vtstq_u8(qh2b, vu2), v16))), x1b);
                int32x4_t p31 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3a, 4), vandq_u8(vtstq_u8(qh3a, vu2), v16))), x1a),
                                          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3b, 4), vandq_u8(vtstq_u8(qh3b, vu2), v16))), x1b);
                int32x4_t d1v = vpaddq_s32(vpaddq_s32(p01, p11), vpaddq_s32(p21, p31));

                const float fsc0[4] = { (float)sc[0][0], (float)sc[1][0], (float)sc[2][0], (float)sc[3][0] };
                const float fsc1[4] = { (float)sc[0][1], (float)sc[1][1], (float)sc[2][1], (float)sc[3][1] };
                const float fmm0[4] = { (float)mm[0][0], (float)mm[1][0], (float)mm[2][0], (float)mm[3][0] };
                const float fmm1[4] = { (float)mm[0][1], (float)mm[1][1], (float)mm[2][1], (float)mm[3][1] };
                acc = vfmaq_f32(acc, vmulq_f32(vmulq_f32(vd, vld1q_f32(fsc0)), vdupq_n_f32(xs[blk0])), vcvtq_f32_s32(d0v));
                acc = vfmsq_f32(acc, vmulq_f32(vdmin, vld1q_f32(fmm0)), vdupq_n_f32(xsum[blk0]));
                acc = vfmaq_f32(acc, vmulq_f32(vmulq_f32(vd, vld1q_f32(fsc1)), vdupq_n_f32(xs[blk1])), vcvtq_f32_s32(d1v));
                acc = vfmsq_f32(acc, vmulq_f32(vdmin, vld1q_f32(fmm1)), vdupq_n_f32(xsum[blk1]));
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        vst1q_f32(hy + r, acc);
    }
    const int32_t tail_r0 = r0 + (n4 << 2);
#else
    const int32_t tail_r0 = r0;
#endif
    for (int32_t r = tail_r0; r < r1; r++) {
        const pl_q5_k_block_t * blks = reinterpret_cast<const pl_q5_k_block_t *>(raw_q5k + static_cast<size_t>(r) * rb);
        float acc = 0.0f;
        for (int32_t s = 0; s < nsb; s++) {
            const pl_q5_k_block_t & blk = blks[s];
            const float d    = zy_f16_to_f32(blk.d);
            const float dmin = zy_f16_to_f32(blk.dmin);
            const uint8_t * ql = blk.qs;
            const uint8_t * qh = blk.qh;
            uint8_t u1 = 1u, u2 = 2u;
            for (int32_t g = 0; g < 4; g++) {
                uint8_t sc0, m0, sc1, m1;
                pl_get_scale_min_k4(g * 2 + 0, blk.scales, &sc0, &m0);
                pl_get_scale_min_k4(g * 2 + 1, blk.scales, &sc1, &m1);
                const int32_t b0 = s * 8 + g * 2 + 0;
                const int32_t b1 = s * 8 + g * 2 + 1;
                const int8_t * xq0 = xq + b0 * 32;
                const int8_t * xq1 = xq + b1 * 32;
                int32_t dot0 = 0, dot1 = 0;
                for (int l = 0; l < 32; l++) {
                    int q0 = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                    int q1 = (ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                    dot0 += q0 * xq0[l];
                    dot1 += q1 * xq1[l];
                }
                acc += (d * (float)sc0 * xs[b0]) * (float)dot0 - (dmin * (float)m0) * xsum[b0];
                acc += (d * (float)sc1 * xs[b1]) * (float)dot1 - (dmin * (float)m1) * xsum[b1];
                ql += 32;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        hy[r] = acc;
    }
}

enum zhouyi_plugin_status pl_execute_op_impl(zhouyi_plugin_stream * stream, const struct zhouyi_op_desc * op);

enum zhouyi_plugin_status pl_execute_op(zhouyi_plugin_stream * stream, const struct zhouyi_op_desc * op) {
    if (stream == nullptr || stream->dev == nullptr || op == nullptr || op->dst_buf == nullptr) {
        return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
    }
    zhouyi_plugin_device * d = stream->dev;
    if (!d->profile) return pl_execute_op_impl(stream, op);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    enum zhouyi_plugin_status st = pl_execute_op_impl(stream, op);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    int idx = (op->kind >= 0 && op->kind < 38) ? (int)op->kind : 0;
    d->op_calls[idx]++;
    d->op_ms[idx] += ((double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
    if (op->m > d->op_max_m[idx]) d->op_max_m[idx] = op->m;
    if (op->n > d->op_max_n[idx]) d->op_max_n[idx] = op->n;
    if (op->k > d->op_max_k[idx]) d->op_max_k[idx] = op->k;
    return st;
}

enum zhouyi_plugin_status pl_execute_op_impl(zhouyi_plugin_stream * stream, const struct zhouyi_op_desc * op) {
    zhouyi_plugin_device * d = stream->dev;

    /* Threshold (in float elements) below which cached host NEON (~2 us) beats ~75 us NPU launch */
    constexpr size_t ZY_NPU_ELEM_MIN = 8192;

    switch (op->kind) {
        case ZHOUYI_OP_ADD_F32: {
            const size_t total = static_cast<size_t>(op->m) * static_cast<size_t>(op->n);
            if (op->src1_nrows == op->m && total > ZY_NPU_ELEM_MIN) {
                act_cache_clear(d);
                zy_buf_t a = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t b = zy_buf_view(&op->src1_buf->buf, op->src1_off, total * 4);
                zy_buf_t c = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                return from_zy(zy_op_add_f32(d->ops, &a, &b, &c, static_cast<int>(total)));
            }
            if (op->src1_nrows == 1 && op->m > 1 && total > ZY_NPU_ELEM_MIN &&
                op->n <= 65536 && (op->n & 15) == 0) {
                zy_buf_t a = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t b = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->n) * 4);
                zy_buf_t c = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                if ((c.dev_addr & 63u) == 0) {
                    act_cache_clear(d);
                    return from_zy(zy_op_bcast_row_f32(d->ops, &a, &b, &c, op->m, op->n, false));
                }
            }
            zy_ops_invalidate_x_cache(d->ops);
            const size_t b_cnt = static_cast<size_t>(op->src1_nrows) * static_cast<size_t>(op->n);
            const float * ha = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
            const float * hb = read_buf_f32(d, op->src1_buf, op->src1_off, b_cnt, d->stage_b);
            if (d->stage_c.size() < total) d->stage_c.resize(total);
            float * hc = d->stage_c.data();
            if (op->src1_nrows == op->m) {
                fast_add_f32(ha, hb, hc, total);
            } else {
                for (int32_t r = 0; r < op->m; r++) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(op->n);
                    fast_add_f32(ha + off, hb, hc + off, static_cast<size_t>(op->n));
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, hc, total * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_MUL_F32: {
            const size_t total = static_cast<size_t>(op->m) * static_cast<size_t>(op->n);
            if (op->src1_nrows == op->m && total > ZY_NPU_ELEM_MIN) {
                act_cache_clear(d);
                zy_buf_t a = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t b = zy_buf_view(&op->src1_buf->buf, op->src1_off, total * 4);
                zy_buf_t c = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                return from_zy(zy_op_mul_f32(d->ops, &a, &b, &c, static_cast<int>(total)));
            }
            if (op->src1_nrows == 1 && op->m > 1 && total > ZY_NPU_ELEM_MIN &&
                op->n <= 65536 && (op->n & 15) == 0) {
                zy_buf_t a = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t b = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->n) * 4);
                zy_buf_t c = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                if ((c.dev_addr & 63u) == 0) {
                    act_cache_clear(d);
                    return from_zy(zy_op_bcast_row_f32(d->ops, &a, &b, &c, op->m, op->n, true));
                }
            }
            zy_ops_invalidate_x_cache(d->ops);
            const size_t b_cnt = static_cast<size_t>(op->src1_nrows) * static_cast<size_t>(op->n);
            const float * ha = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
            const float * hb = read_buf_f32(d, op->src1_buf, op->src1_off, b_cnt, d->stage_b);
            if (d->stage_c.size() < total) d->stage_c.resize(total);
            float * hc = d->stage_c.data();
            if (op->src1_nrows == op->m) {
                fast_mul_f32(ha, hb, hc, total);
            } else {
                for (int32_t r = 0; r < op->m; r++) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(op->n);
                    fast_mul_f32(ha + off, hb, hc + off, static_cast<size_t>(op->n));
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, hc, total * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_SILU_F32: {
            const size_t total = static_cast<size_t>(op->n);
            if (total > 16384) {
                act_cache_clear(d);
                zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                return from_zy(zy_op_silu_f32(d->ops, &x, &y, op->n));
            }
            zy_ops_invalidate_x_cache(d->ops);
            const float * hx = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
            if (d->stage_c.size() < total) d->stage_c.resize(total);
            float * hy = d->stage_c.data();
            fast_silu_f32(hx, hy, total);
            write_buf_thru(d, op->dst_buf, op->dst_off, hy, total * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_SWIGLU_F32: {
            const size_t total = static_cast<size_t>(op->n);
            if (total > 16384) {
                act_cache_clear(d);
                zy_buf_t g = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t u = zy_buf_view(&op->src1_buf->buf, op->src1_off, total * 4);
                zy_buf_t o = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                return from_zy(zy_op_swiglu_f32(d->ops, &g, &u, &o, op->n));
            }
            zy_ops_invalidate_x_cache(d->ops);
            const float * hg = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
            const float * hu = read_buf_f32(d, op->src1_buf, op->src1_off, total, d->stage_b);
            if (d->stage_c.size() < total) d->stage_c.resize(total);
            float * ho = d->stage_c.data();
            fast_swiglu_f32(hg, hu, ho, total);
            write_buf_thru(d, op->dst_buf, op->dst_off, ho, total * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_RMS_NORM_F32: {
            const size_t total = static_cast<size_t>(op->m) * static_cast<size_t>(op->n);
            if (total > ZY_NPU_ELEM_MIN && (op->n & 15) == 0) {
                zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4);
                if ((y.dev_addr & 63u) == 0) {
                    act_cache_clear(d);
                    zy_buf_t w = {};
                    if (op->src1_buf != nullptr) {
                        w = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->n) * 4);
                    }
                    return from_zy(zy_op_rmsnorm_f32(d->ops, &x, op->src1_buf ? &w : nullptr, &y, op->m, op->n, op->eps));
                }
            }
            zy_ops_invalidate_x_cache(d->ops);
            const float * hx = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
            const float * hw = nullptr;
            if (op->src1_buf != nullptr) {
                hw = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->n), d->stage_b);
            }
            if (d->stage_c.size() < total) d->stage_c.resize(total);
            float * hy = d->stage_c.data();
            fast_rmsnorm_f32(hx, hw, hy, op->m, op->n, op->eps);
            write_buf_thru(d, op->dst_buf, op->dst_off, hy, total * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_MUL_MAT_Q8_0: {
            const size_t wb = zy_packed_q8_0_bytes(op->n, op->k);
            zy_buf_t w = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            if (op->m == 1) {
                if ((op->k % 256) == 0) {
                    const size_t q5b = static_cast<size_t>(op->n) * static_cast<size_t>(op->k / 256) * 176u;
                    if (const uint8_t * sh5 = find_q5k_shadow(op->src0_buf, op->src0_off, q5b)) {
                        zy_ops_invalidate_x_cache(d->ops);
                        const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                        const int32_t nb = op->k >> 5;
                        if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                        if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                        if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                        if (d->stage_xsum.size() < static_cast<size_t>(nb)) d->stage_xsum.resize(static_cast<size_t>(nb));
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, d->stage_xsum.data());
                        cpu_gemv_q5_k_range(sh5, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(),
                                            d->stage_c.data(), 0, op->n, op->k);
                        write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                        return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                    }
                }
                if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, wb)) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                    if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(op->k >> 5)) d->stage_xs.resize(static_cast<size_t>(op->k >> 5));
                    cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k);
                    cpu_gemv_q8_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), 0, op->n, op->k);
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
                act_cache_clear(d);
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
                return from_zy(zy_op_gemv_q8_0(d->ops, &w, &x, &y, op->n, op->k));
            }
            act_cache_clear(d);
            if (op->m >= 16 || op->k <= 4096) {
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->m) * op->k * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->m) * op->n * 4);
                return from_zy(zy_op_gemm_q8_0(d->ops, &w, &x, &y, op->m, op->n, op->k));
            }
            for (int32_t m = 0; m < op->m; m++) {
                zy_buf_t xm = zy_buf_view(&op->src1_buf->buf, op->src1_off + static_cast<size_t>(m) * op->k * 4,
                                          static_cast<size_t>(op->k) * 4);
                zy_buf_t ym = zy_buf_view(&op->dst_buf->buf,  op->dst_off  + static_cast<size_t>(m) * op->n * 4,
                                          static_cast<size_t>(op->n) * 4);
                zy_status_t st = zy_op_gemv_q8_0(d->ops, &w, &xm, &ym, op->n, op->k);
                if (st != ZY_OK) return from_zy(st);
            }
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_MUL_MAT_Q4_0: {
            const size_t wb = zy_packed_q4_0_bytes(op->n, op->k);
            zy_buf_t w = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            if (op->m == 1) {
                if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, wb)) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                    const int32_t nb = op->k >> 5;
                    if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    if (d->stage_xq_sum8.size() < static_cast<size_t>(nb)) d->stage_xq_sum8.resize(static_cast<size_t>(nb));
                    cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, nullptr, d->stage_xq_sum8.data());

                    /* Concurrent Dual-Bus NPU + 8xA720 CPU GEMV (opt-in via GGML_FLAGOS_ZHOUYI_DUAL_BUS=1) */
                    if (!d->is_sim && d->use_dual_bus && d->dual_bus_pct > 0 && wb >= 8u * 1024u * 1024u &&
                        ((op->dst_buf->buf.dev_addr + op->dst_off) & 63u) == 0 && (op->n & 15) == 0) {
                        const int32_t n_npu = (((op->n * d->dual_bus_pct) / 100) + 15) & ~15;
                        if (n_npu > 0 && n_npu < op->n) {
                            zy_buf_t w_npu = zy_buf_view(&op->src0_buf->buf, op->src0_off, zy_packed_q4_0_bytes(n_npu, op->k));
                            zy_buf_t x_npu = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4u);
                            zy_buf_t y_npu = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_npu) * 4u);
                            uint64_t jid = 0;
                            zy_status_t st = zy_op_gemv_q4_0_submit(d->ops, &w_npu, &x_npu, &y_npu, n_npu, op->k, &jid);
                            if (st == ZY_OK) {
                                cpu_gemv_q4_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xq_sum8.data(),
                                                    d->stage_c.data(), n_npu, op->n, op->k);
                                st = zy_op_gemv_q4_0_wait(d->ops, jid);
                                if (st != ZY_OK) return from_zy(st);
                                act_cache_invalidate(d, op->dst_buf, op->dst_off, static_cast<size_t>(op->n) * 4u);
                                std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off + static_cast<size_t>(n_npu) * 4u,
                                            d->stage_c.data() + n_npu,
                                            static_cast<size_t>(op->n - n_npu) * 4u);
                                cpu_read_barrier();
                                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                            }
                        }
                    }

                    cpu_gemv_q4_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xq_sum8.data(),
                                        d->stage_c.data(), 0, op->n, op->k);
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
                act_cache_clear(d);
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
                return from_zy(zy_op_gemv_q4_0(d->ops, &w, &x, &y, op->n, op->k));
            }
            act_cache_clear(d);
            if (op->m >= 16 || op->k <= 8192) {
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->m) * op->k * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->m) * op->n * 4);
                return from_zy(zy_op_gemm_q4_0(d->ops, &w, &x, &y, op->m, op->n, op->k));
            }
            for (int32_t m = 0; m < op->m; m++) {
                zy_buf_t xm = zy_buf_view(&op->src1_buf->buf, op->src1_off + static_cast<size_t>(m) * op->k * 4,
                                          static_cast<size_t>(op->k) * 4);
                zy_buf_t ym = zy_buf_view(&op->dst_buf->buf,  op->dst_off  + static_cast<size_t>(m) * op->n * 4,
                                          static_cast<size_t>(op->n) * 4);
                zy_status_t st = zy_op_gemv_q4_0(d->ops, &w, &xm, &ym, op->n, op->k);
                if (st != ZY_OK) return from_zy(st);
            }
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_MUL_MAT_Q4_K: {
            const size_t wb = zy_packed_q4_k_bytes(op->n, op->k);
            if (op->m == 1) {
                if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, wb)) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                    const int32_t nb = op->k >> 5;
                    if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    if (d->stage_xsum.size() < static_cast<size_t>(nb)) d->stage_xsum.resize(static_cast<size_t>(nb));
                    cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, d->stage_xsum.data());

                    /* Concurrent Dual-Bus NPU + 8xA720 CPU (~50.4 GB/s) for large Q4_K >= 24 MiB */
                    if (!d->is_sim && d->use_large_dual_bus && d->dual_bus_pct > 0 && wb >= 24u * 1024u * 1024u &&
                        ((op->dst_buf->buf.dev_addr + op->dst_off) & 63u) == 0 && (op->n & 15) == 0) {
                        const int32_t n_npu = (((op->n * d->dual_bus_pct) / 100) + 15) & ~15;
                        if (n_npu > 0 && n_npu < op->n) {
                            zy_buf_t w_npu = zy_buf_view(&op->src0_buf->buf, op->src0_off, zy_packed_q4_k_bytes(n_npu, op->k));
                            zy_buf_t x_npu = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4u);
                            zy_buf_t y_npu = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_npu) * 4u);
                            uint64_t jid = 0;
                            zy_status_t st = zy_op_gemv_q4_k_submit(d->ops, &w_npu, &x_npu, &y_npu, n_npu, op->k, &jid);
                            if (st == ZY_OK) {
                                cpu_gemv_q4_k_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(),
                                                    d->stage_c.data(), n_npu, op->n, op->k);
                                st = zy_op_gemv_async_wait(d->ops, jid);
                                if (st != ZY_OK) return from_zy(st);
                                std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off + static_cast<size_t>(n_npu) * 4u,
                                            d->stage_c.data() + n_npu,
                                            static_cast<size_t>(op->n - n_npu) * 4u);
                                cpu_read_barrier();
                                const size_t y_bytes = static_cast<size_t>(op->n) * 4u;
                                if (y_bytes <= zhouyi_plugin_device::kActCacheMaxBytes) {
                                    fast_nc_copy(d->stage_c.data(),
                                                 static_cast<const uint8_t *>(op->dst_buf->buf.va) + op->dst_off,
                                                 static_cast<size_t>(n_npu) * 4u);
                                    act_cache_put(d, op->dst_buf, op->dst_off, d->stage_c.data(), y_bytes);
                                } else {
                                    act_cache_invalidate(d, op->dst_buf, op->dst_off, y_bytes);
                                }
                                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                            }
                        }
                    }

                    cpu_gemv_q4_k_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(),
                                        d->stage_c.data(), 0, op->n, op->k);
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
            }
            act_cache_clear(d);
            zy_buf_t w = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            if (op->m == 1) {
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
                return from_zy(zy_op_gemv_q4_k(d->ops, &w, &x, &y, op->n, op->k));
            }
            zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->m) * op->k * 4);
            zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->m) * op->n * 4);
            return from_zy(zy_op_gemm_q4_k(d->ops, &w, &x, &y, op->m, op->n, op->k));
        }

        case ZHOUYI_OP_MUL_MAT_Q6_K: {
            const size_t wb = zy_packed_q6_k_bytes(op->n, op->k);
            if (op->m == 1) {
                if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, wb)) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                    const int32_t nb = op->k >> 5;
                    if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k);

                    /* Concurrent Dual-Bus NPU + 8xA720 CPU (~50.4 GB/s) for large Q6_K >= 24 MiB (ffn_down / lm_head!) */
                    if (!d->is_sim && d->use_large_dual_bus && d->dual_bus_pct > 0 && wb >= 24u * 1024u * 1024u &&
                        ((op->dst_buf->buf.dev_addr + op->dst_off) & 63u) == 0 && (op->n & 15) == 0) {
                        const int32_t n_npu = (((op->n * d->dual_bus_pct) / 100) + 15) & ~15;
                        if (n_npu > 0 && n_npu < op->n) {
                            zy_buf_t w_npu = zy_buf_view(&op->src0_buf->buf, op->src0_off, zy_packed_q6_k_bytes(n_npu, op->k));
                            zy_buf_t x_npu = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4u);
                            zy_buf_t y_npu = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_npu) * 4u);
                            uint64_t jid = 0;
                            zy_status_t st = zy_op_gemv_q6_k_submit(d->ops, &w_npu, &x_npu, &y_npu, n_npu, op->k, &jid);
                            if (st == ZY_OK) {
                                cpu_gemv_q6_k_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), n_npu, op->n, op->k);
                                st = zy_op_gemv_async_wait(d->ops, jid);
                                if (st != ZY_OK) return from_zy(st);
                                std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off + static_cast<size_t>(n_npu) * 4u,
                                            d->stage_c.data() + n_npu,
                                            static_cast<size_t>(op->n - n_npu) * 4u);
                                cpu_read_barrier();
                                const size_t y_bytes = static_cast<size_t>(op->n) * 4u;
                                if (y_bytes <= zhouyi_plugin_device::kActCacheMaxBytes) {
                                    fast_nc_copy(d->stage_c.data(),
                                                 static_cast<const uint8_t *>(op->dst_buf->buf.va) + op->dst_off,
                                                 static_cast<size_t>(n_npu) * 4u);
                                    act_cache_put(d, op->dst_buf, op->dst_off, d->stage_c.data(), y_bytes);
                                } else {
                                    act_cache_invalidate(d, op->dst_buf, op->dst_off, y_bytes);
                                }
                                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                            }
                        }
                    }

                    cpu_gemv_q6_k_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), 0, op->n, op->k);
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
            }
            act_cache_clear(d);
            zy_buf_t w = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            if (op->m == 1) {
                zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
                return from_zy(zy_op_gemv_q6_k(d->ops, &w, &x, &y, op->n, op->k));
            }
            zy_buf_t x = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->m) * op->k * 4);
            zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->m) * op->n * 4);
            return from_zy(zy_op_gemm_q6_k(d->ops, &w, &x, &y, op->m, op->n, op->k));
        }

        case ZHOUYI_OP_MUL_MAT_F16: {
            zy_ops_invalidate_x_cache(d->ops);
            const size_t w_cnt = static_cast<size_t>(op->n) * static_cast<size_t>(op->k);
            const size_t x_cnt = static_cast<size_t>(op->m) * static_cast<size_t>(op->k);
            const size_t y_cnt = static_cast<size_t>(op->m) * static_cast<size_t>(op->n);
            if (d->stage_w16.size() < w_cnt) d->stage_w16.resize(w_cnt);
            if (d->stage_a.size()   < w_cnt) d->stage_a.resize(w_cnt);
            if (d->stage_b.size()   < x_cnt) d->stage_b.resize(x_cnt);
            if (d->stage_c.size()   < y_cnt) d->stage_c.resize(y_cnt);
            cpu_read_barrier();
            fast_nc_copy(d->stage_w16.data(), static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off, w_cnt * 2);
            fast_nc_copy(d->stage_b.data(),   static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off, x_cnt * 4);
            const uint16_t * hw16 = d->stage_w16.data();
            float * hw = d->stage_a.data();
            const float * hx = d->stage_b.data();
            float * hy = d->stage_c.data();
            for (size_t i = 0; i < w_cnt; i++) hw[i] = zy_f16_to_f32(hw16[i]);
            const int32_t M = op->m, N = op->n, K = op->k;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if((int64_t)M * N * K >= 262144)
#endif
            for (int32_t m = 0; m < M; m++) {
                const float * xm = hx + static_cast<size_t>(m) * K;
                float *       ym = hy + static_cast<size_t>(m) * N;
                for (int32_t n = 0; n < N; n++) {
                    const float * wn = hw + static_cast<size_t>(n) * K;
                    float acc = 0.0f;
                    int32_t k = 0;
#if defined(__aarch64__)
                    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                    for (; k + 8 <= K; k += 8) {
                        v0 = vfmaq_f32(v0, vld1q_f32(wn + k + 0), vld1q_f32(xm + k + 0));
                        v1 = vfmaq_f32(v1, vld1q_f32(wn + k + 4), vld1q_f32(xm + k + 4));
                    }
                    acc = vaddvq_f32(vaddq_f32(v0, v1));
#endif
                    for (; k < K; k++) acc += wn[k] * xm[k];
                    ym[n] = acc;
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, hy, y_cnt * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_MUL_MAT_F32: {
            zy_ops_invalidate_x_cache(d->ops);
            const size_t w_cnt = static_cast<size_t>(op->n) * static_cast<size_t>(op->k);
            const size_t x_cnt = static_cast<size_t>(op->m) * static_cast<size_t>(op->k);
            const size_t y_cnt = static_cast<size_t>(op->m) * static_cast<size_t>(op->n);
            const float * hw = read_buf_f32(d, op->src0_buf, op->src0_off, w_cnt, d->stage_a);
            const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, x_cnt, d->stage_b);
            if (d->stage_c.size() < y_cnt) d->stage_c.resize(y_cnt);
            float * hy = d->stage_c.data();
            const int32_t M = op->m, N = op->n, K = op->k;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if((int64_t)M * N * K >= 262144)
#endif
            for (int32_t m = 0; m < M; m++) {
                const float * xm = hx + static_cast<size_t>(m) * K;
                float *       ym = hy + static_cast<size_t>(m) * N;
                for (int32_t n = 0; n < N; n++) {
                    const float * wn = hw + static_cast<size_t>(n) * K;
                    float acc = 0.0f;
                    int32_t k = 0;
#if defined(__aarch64__)
                    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                    for (; k + 8 <= K; k += 8) {
                        v0 = vfmaq_f32(v0, vld1q_f32(wn + k + 0), vld1q_f32(xm + k + 0));
                        v1 = vfmaq_f32(v1, vld1q_f32(wn + k + 4), vld1q_f32(xm + k + 4));
                    }
                    acc = vaddvq_f32(vaddq_f32(v0, v1));
#endif
                    for (; k < K; k++) acc += wn[k] * xm[k];
                    ym[n] = acc;
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, hy, y_cnt * 4);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_FUSED_HC_MIX_Q8: {
            const int32_t hc     = op->m;
            const int32_t K_down = op->k;
            const int32_t N_down = op->n;
            const int32_t K_up   = op->n1;
            const int32_t n_embd = op->n2;
            const size_t wdb = zy_packed_q8_0_bytes(N_down, K_down);
            const size_t wub = zy_packed_q8_0_bytes(K_down, K_up);
            const uint8_t * sh_dn = find_shadow(op->src0_buf, op->src0_off, wdb);
            const uint8_t * sh_up = find_shadow(op->src1_buf, op->src1_off, wub);
            if (sh_dn != nullptr && sh_up != nullptr) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * xn = read_buf_f32(d, op->src2_buf, op->src2_off, static_cast<size_t>(K_down), d->stage_a);
                if (d->stage_b.size() < static_cast<size_t>(K_down)) d->stage_b.resize(static_cast<size_t>(K_down));
                if (d->stage_c.size() < static_cast<size_t>(n_embd)) d->stage_c.resize(static_cast<size_t>(n_embd));
                if (d->stage_xq.size() < static_cast<size_t>(K_down)) d->stage_xq.resize(static_cast<size_t>(K_down));
                if (d->stage_xs.size() < static_cast<size_t>(K_down >> 5)) d->stage_xs.resize(static_cast<size_t>(K_down >> 5));
                cpu_quant_x_q8_0(xn, d->stage_xq.data(), d->stage_xs.data(), K_down);

                float lo_buf[512];
                cpu_gemv_q8_0_range(sh_dn, d->stage_xq.data(), d->stage_xs.data(), lo_buf, 0, N_down, K_down, op->eps);
                write_buf_thru(d, op->dst1_buf, op->dst1_off, lo_buf, static_cast<size_t>(N_down) * 4u);

                float lo_silu[512];
                fast_silu_f32(lo_buf, lo_silu, static_cast<size_t>(K_up));
                int8_t xq_up[512];
                float  xs_up[16];
                cpu_quant_x_q8_0(lo_silu, xq_up, xs_up, K_up);

                float *     mix = d->stage_c.data();
                const float sp  = op->bias;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                const size_t rb_up = zy_packed_q8_0_row_bytes(K_up);
                const float32x4_t vln2e = vdupq_n_f32(-1.4426950408889634f);
                const float32x4_t vone  = vdupq_n_f32(1.0f);
                const float32x4_t vsp   = vdupq_n_f32(sp);
                const int32_t     n4    = n_embd >> 2;
                /* Fused single-pass 8-core parallel w_up + sigmoid + hc_pre in registers (zero stage_b RAM traffic!) */
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(n4 >= 64)
#endif
                for (int32_t j4 = 0; j4 < n4; j4++) {
                    const int32_t j = j4 << 2;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int32_t h = 0; h < hc; h++) {
                        const size_t off = static_cast<size_t>(h) * static_cast<size_t>(n_embd) + static_cast<size_t>(j);
                        const uint8_t * base = sh_up + off * rb_up;
                        float32x4_t vg = cpu_dot_q8_0_4row_vec(base + 0 * rb_up, base + 1 * rb_up,
                                                               base + 2 * rb_up, base + 3 * rb_up,
                                                               xq_up, xs_up, K_up, 1.0f);
                        float32x4_t vx = vld1q_f32(xn + off);
                        float32x4_t e  = neon_exp2_f32(vmulq_f32(vg, vln2e));
                        acc = vaddq_f32(acc, vdivq_f32(vx, vaddq_f32(vone, e)));
                    }
                    vst1q_f32(mix + j, vmulq_f32(acc, vsp));
                }
                for (int32_t j = n4 << 2; j < n_embd; j++) {
                    float acc = 0.0f;
                    for (int32_t h = 0; h < hc; h++) {
                        const size_t off = static_cast<size_t>(h) * static_cast<size_t>(n_embd) + static_cast<size_t>(j);
                        float g = cpu_dot_q8_0_row(sh_up + off * rb_up, xq_up, xs_up, K_up);
                        acc += xn[off] / (1.0f + std::exp(-g));
                    }
                    mix[j] = acc * sp;
                }
#else
                float * gate = d->stage_b.data();
                cpu_gemv_q8_0_range(sh_up, xq_up, xs_up, gate, 0, K_down, K_up, 1.0f);
                for (int32_t j = 0; j < n_embd; j++) {
                    float acc = 0.0f;
                    for (int32_t h = 0; h < hc; h++) {
                        float g = gate[h * n_embd + j];
                        acc += xn[h * n_embd + j] / (1.0f + std::exp(-g));
                    }
                    mix[j] = acc * sp;
                }
#endif
                write_buf_thru(d, op->dst_buf, op->dst_off, mix, static_cast<size_t>(n_embd) * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t wd  = zy_buf_view(&op->src0_buf->buf, op->src0_off, wdb);
            zy_buf_t wu  = zy_buf_view(&op->src1_buf->buf, op->src1_off, wub);
            zy_buf_t xn  = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(K_down) * 4u);
            zy_buf_t mix = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_embd) * 4u);
            zy_buf_t lo  = zy_buf_view(&op->dst1_buf->buf, op->dst1_off, static_cast<size_t>(N_down) * 4u);
            return from_zy(zy_op_gemv_q8_0_hc_mix(d->ops, &wd, &wu, &xn, &lo, &mix,
                                                  N_down, K_down, K_up, n_embd, hc,
                                                  op->eps, op->bias));
        }

        case ZHOUYI_OP_FUSED_RMSNORM_GEMV_Q8: {
            const size_t wb = zy_packed_q8_0_bytes(op->n, op->k);
            if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, wb)) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, static_cast<size_t>(op->k), d->stage_a);
                const float * hw = op->src2_buf
                    ? read_buf_f32(d, op->src2_buf, op->src2_off, static_cast<size_t>(op->k), d->stage_b)
                    : nullptr;
                if (d->stage_c.size() < static_cast<size_t>(std::max(op->k, op->n))) {
                    d->stage_c.resize(static_cast<size_t>(std::max(op->k, op->n)));
                }
                if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                if (d->stage_xs.size() < static_cast<size_t>(op->k >> 5)) d->stage_xs.resize(static_cast<size_t>(op->k >> 5));
                fast_rmsnorm_f32(hx, hw, d->stage_c.data(), 1, op->k, op->eps);
                cpu_quant_x_q8_0(d->stage_c.data(), d->stage_xq.data(), d->stage_xs.data(), op->k);
                cpu_gemv_q8_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), 0, op->n, op->k);
                write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t w  = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            zy_buf_t x  = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(op->k) * 4);
            zy_buf_t y  = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
            zy_buf_t nw = {};
            if (op->src2_buf != nullptr) {
                nw = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(op->k) * 4);
            }
            return from_zy(zy_op_fused_rmsnorm_gemv_q8_0(d->ops, &w, &x,
                                                         op->src2_buf ? &nw : nullptr, &y,
                                                         op->n, op->k, op->eps));
        }

        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_0:
        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_K:
        case ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q8_0: {
            const bool is_q4k = (op->kind == ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_K);
            const bool is_q8  = (op->kind == ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q8_0);
            const size_t wb = is_q8 ? zy_packed_q8_0_bytes(op->n, op->k)
                                    : (is_q4k ? zy_packed_q4_k_bytes(op->n, op->k) : zy_packed_q4_0_bytes(op->n, op->k));
            {
                const uint8_t * sh_g = find_shadow(op->src0_buf, op->src0_off, wb);
                const uint8_t * sh_u = find_shadow(op->src1_buf, op->src1_off, wb);
                if (sh_g != nullptr && sh_u != nullptr) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src2_buf, op->src2_off, static_cast<size_t>(op->k), d->stage_a);
                    const int32_t nb = op->k >> 5;
                    if (d->stage_b.size() < static_cast<size_t>(op->n)) d->stage_b.resize(static_cast<size_t>(op->n));
                    if (d->stage_c.size() < static_cast<size_t>(op->n)) d->stage_c.resize(static_cast<size_t>(op->n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    if (is_q4k) {
                        if (d->stage_xsum.size() < static_cast<size_t>(nb)) d->stage_xsum.resize(static_cast<size_t>(nb));
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, d->stage_xsum.data());

                        auto run_q4k_swi_cpu = [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                            if (((r0 & 3) == 0) && ((r1 & 3) == 0)) {
                                const size_t rb = zy_packed_q4_k_row_bytes(op->k);
                                const size_t qb = zy_packed_q4_k_qbytes(op->k);
                                const int32_t g0 = r0 >> 2, g1 = r1 >> 2;
                                const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
                                const float32x4_t one  = vdupq_n_f32(1.0f);
                                const int8_t * xqp  = d->stage_xq.data();
                                const float  * xsp  = d->stage_xs.data();
                                const float  * xsmp = d->stage_xsum.data();
                                float * outp = d->stage_c.data();
#ifdef _OPENMP
                                #pragma omp parallel for schedule(static) if((int64_t)(r1 - r0) * op->k >= 65536)
#endif
                                for (int32_t g4 = g0; g4 < g1; g4++) {
                                    const int32_t r = g4 << 2;
                                    const uint8_t * bg = sh_g + static_cast<size_t>(r) * rb;
                                    const uint8_t * bu = sh_u + static_cast<size_t>(r) * rb;
                                    float32x4_t vg = cpu_dot_q4_k_4row_vec(bg + 0 * rb, bg + 1 * rb, bg + 2 * rb, bg + 3 * rb, xqp, xsp, xsmp, op->k, qb);
                                    float32x4_t vu = cpu_dot_q4_k_4row_vec(bu + 0 * rb, bu + 1 * rb, bu + 2 * rb, bu + 3 * rb, xqp, xsp, xsmp, op->k, qb);
                                    vst1q_f32(outp + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, neon_exp2_f32(vmulq_f32(vg, ln2e)))), vu));
                                }
                                return;
                            }
#endif
                            cpu_gemv_q4_k_range(sh_g, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(),
                                                d->stage_b.data(), r0, r1, op->k);
                            cpu_gemv_q4_k_range(sh_u, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(),
                                                d->stage_c.data(), r0, r1, op->k);
                            fast_swiglu_f32(d->stage_b.data() + r0, d->stage_c.data() + r0, d->stage_c.data() + r0, static_cast<size_t>(r1 - r0));
                        };

                        /* Concurrent Dual-Bus NPU + 8xA720 CPU (~50.4 GB/s) for large FUSED_SWIGLU_Q4K (>= 32 MiB total!) */
                        if (!d->is_sim && d->use_large_dual_bus && d->dual_bus_pct > 0 && (2u * wb) >= 32u * 1024u * 1024u &&
                            ((op->dst_buf->buf.dev_addr + op->dst_off) & 63u) == 0 && (op->n & 15) == 0 && op->k <= 4096) {
                            const int32_t n_npu = (((op->n * d->dual_bus_pct) / 100) + 15) & ~15;
                            if (n_npu > 0 && n_npu < op->n) {
                                const size_t w_npu_b = zy_packed_q4_k_bytes(n_npu, op->k);
                                zy_buf_t wg_npu = zy_buf_view(&op->src0_buf->buf, op->src0_off, w_npu_b);
                                zy_buf_t wu_npu = zy_buf_view(&op->src1_buf->buf, op->src1_off, w_npu_b);
                                zy_buf_t x_npu  = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(op->k) * 4u);
                                zy_buf_t y_npu  = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_npu) * 4u);
                                uint64_t jid = 0;
                                zy_status_t st = zy_op_gemv_q4_k_swiglu_submit(d->ops, &wg_npu, &wu_npu, &x_npu, &y_npu, n_npu, op->k, &jid);
                                if (st == ZY_OK) {
                                    run_q4k_swi_cpu(n_npu, op->n);
                                    st = zy_op_gemv_async_wait(d->ops, jid);
                                    if (st != ZY_OK) return from_zy(st);
                                    std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off + static_cast<size_t>(n_npu) * 4u,
                                                d->stage_c.data() + n_npu,
                                                static_cast<size_t>(op->n - n_npu) * 4u);
                                    cpu_read_barrier();
                                    const size_t y_bytes = static_cast<size_t>(op->n) * 4u;
                                    if (y_bytes <= zhouyi_plugin_device::kActCacheMaxBytes) {
                                        fast_nc_copy(d->stage_c.data(),
                                                     static_cast<const uint8_t *>(op->dst_buf->buf.va) + op->dst_off,
                                                     static_cast<size_t>(n_npu) * 4u);
                                        act_cache_put(d, op->dst_buf, op->dst_off, d->stage_c.data(), y_bytes);
                                    } else {
                                        act_cache_invalidate(d, op->dst_buf, op->dst_off, y_bytes);
                                    }
                                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                                }
                            }
                        }

                        run_q4k_swi_cpu(0, op->n);
                    } else if (is_q8) {
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                        if ((op->n & 3) == 0) {
                            const size_t rb = zy_packed_q8_0_row_bytes(op->k);
                            const int32_t n4 = op->n >> 2;
                            const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
                            const float32x4_t one  = vdupq_n_f32(1.0f);
                            const int8_t * xqp = d->stage_xq.data();
                            const float  * xsp = d->stage_xs.data();
                            float * outp = d->stage_c.data();
#ifdef _OPENMP
                            #pragma omp parallel for schedule(static) if((int64_t)op->n * op->k >= 65536)
#endif
                            for (int32_t g4 = 0; g4 < n4; g4++) {
                                const int32_t r = g4 << 2;
                                const uint8_t * bg = sh_g + static_cast<size_t>(r) * rb;
                                const uint8_t * bu = sh_u + static_cast<size_t>(r) * rb;
                                float32x4_t vg = cpu_dot_q8_0_4row_vec(bg + 0 * rb, bg + 1 * rb, bg + 2 * rb, bg + 3 * rb, xqp, xsp, op->k);
                                float32x4_t vu = cpu_dot_q8_0_4row_vec(bu + 0 * rb, bu + 1 * rb, bu + 2 * rb, bu + 3 * rb, xqp, xsp, op->k);
                                vst1q_f32(outp + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, neon_exp2_f32(vmulq_f32(vg, ln2e)))), vu));
                            }
                        } else
#endif
                        {
                            cpu_gemv_q8_0_range(sh_g, d->stage_xq.data(), d->stage_xs.data(), d->stage_b.data(), 0, op->n, op->k);
                            cpu_gemv_q8_0_range(sh_u, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), 0, op->n, op->k);
                            fast_swiglu_f32(d->stage_b.data(), d->stage_c.data(), d->stage_c.data(), static_cast<size_t>(op->n));
                        }
                    } else {
                        if (d->stage_xq_sum8.size() < static_cast<size_t>(nb)) d->stage_xq_sum8.resize(static_cast<size_t>(nb));
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, nullptr, d->stage_xq_sum8.data());
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                        if ((op->n & 3) == 0) {
                            const size_t rb = zy_packed_q4_0_row_bytes(op->k);
                            const size_t qb = zy_packed_q4_0_qbytes(op->k);
                            const int32_t n4 = op->n >> 2;
                            const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
                            const float32x4_t one  = vdupq_n_f32(1.0f);
                            const int8_t  * xqp  = d->stage_xq.data();
                            const float   * xsp  = d->stage_xs.data();
                            const int32_t * xqs8 = d->stage_xq_sum8.data();
                            float * outp = d->stage_c.data();
#ifdef _OPENMP
                            #pragma omp parallel for schedule(static) if((int64_t)op->n * op->k >= 65536)
#endif
                            for (int32_t g4 = 0; g4 < n4; g4++) {
                                const int32_t r = g4 << 2;
                                const uint8_t * bg = sh_g + static_cast<size_t>(r) * rb;
                                const uint8_t * bu = sh_u + static_cast<size_t>(r) * rb;
                                float32x4_t vg = cpu_dot_q4_0_4row_vec(bg + 0 * rb, bg + 1 * rb, bg + 2 * rb, bg + 3 * rb, xqp, xsp, xqs8, op->k, qb);
                                float32x4_t vu = cpu_dot_q4_0_4row_vec(bu + 0 * rb, bu + 1 * rb, bu + 2 * rb, bu + 3 * rb, xqp, xsp, xqs8, op->k, qb);
                                vst1q_f32(outp + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, neon_exp2_f32(vmulq_f32(vg, ln2e)))), vu));
                            }
                        } else
#endif
                        {
                            cpu_gemv_q4_0_range(sh_g, d->stage_xq.data(), d->stage_xs.data(), d->stage_xq_sum8.data(), d->stage_b.data(), 0, op->n, op->k);
                            cpu_gemv_q4_0_range(sh_u, d->stage_xq.data(), d->stage_xs.data(), d->stage_xq_sum8.data(), d->stage_c.data(), 0, op->n, op->k);
                            fast_swiglu_f32(d->stage_b.data(), d->stage_c.data(), d->stage_c.data(), static_cast<size_t>(op->n));
                        }
                    }
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), static_cast<size_t>(op->n) * 4u);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
            }
            act_cache_clear(d);
            zy_buf_t wg  = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb);
            zy_buf_t wu  = zy_buf_view(&op->src1_buf->buf, op->src1_off, wb);
            zy_buf_t x   = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(op->k) * 4);
            zy_buf_t out = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
            zy_status_t st = is_q8 ? zy_op_gemv_q8_0_swiglu(d->ops, &wg, &wu, &x, &out, op->n, op->k)
                                   : (is_q4k ? zy_op_gemv_q4_k_swiglu(d->ops, &wg, &wu, &x, &out, op->n, op->k)
                                             : zy_op_gemv_q4_0_swiglu(d->ops, &wg, &wu, &x, &out, op->n, op->k));
            if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
            /* Fallback if dst unaligned */
            zy_buf_t tg = {0}, tu = {0};
            st = zy_buf_alloc(d->ctx, static_cast<size_t>(op->n) * 4, ZY_MEM_REUSE, &tg);
            if (st == ZY_OK) st = zy_buf_alloc(d->ctx, static_cast<size_t>(op->n) * 4, ZY_MEM_REUSE, &tu);
            if (st == ZY_OK) st = is_q8 ? zy_op_gemv_q8_0(d->ops, &wg, &x, &tg, op->n, op->k)
                                        : (is_q4k ? zy_op_gemv_q4_k(d->ops, &wg, &x, &tg, op->n, op->k)
                                                  : zy_op_gemv_q4_0(d->ops, &wg, &x, &tg, op->n, op->k));
            if (st == ZY_OK) st = is_q8 ? zy_op_gemv_q8_0(d->ops, &wu, &x, &tu, op->n, op->k)
                                        : (is_q4k ? zy_op_gemv_q4_k(d->ops, &wu, &x, &tu, op->n, op->k)
                                                  : zy_op_gemv_q4_0(d->ops, &wu, &x, &tu, op->n, op->k));
            if (st == ZY_OK) st = zy_op_swiglu_f32(d->ops, &tg, &tu, &out, op->n);
            if (tu.va) zy_buf_free(d->ctx, &tu);
            if (tg.va) zy_buf_free(d->ctx, &tg);
            return from_zy(st);
        }

        case ZHOUYI_OP_FUSED_QKV_GEMV_Q4_0:
        case ZHOUYI_OP_FUSED_QKV_GEMV_Q4_K:
        case ZHOUYI_OP_FUSED_QKV_GEMV_Q8_0: {
            const bool is_q4k = (op->kind == ZHOUYI_OP_FUSED_QKV_GEMV_Q4_K);
            const bool is_q8  = (op->kind == ZHOUYI_OP_FUSED_QKV_GEMV_Q8_0);
            auto wb_fn = [&](int32_t nn) -> size_t {
                if (is_q8) return zy_packed_q8_0_bytes(nn, op->k);
                return is_q4k ? zy_packed_q4_k_bytes(nn, op->k) : zy_packed_q4_0_bytes(nn, op->k);
            };
            {
                const uint8_t * sh0 = find_shadow(op->src0_buf, op->src0_off, wb_fn(op->n));
                const uint8_t * sh1 = find_shadow(op->src1_buf, op->src1_off, wb_fn(op->n1));
                const uint8_t * sh2 = (op->n2 > 0 && op->src2_buf != nullptr)
                                          ? find_shadow(op->src2_buf, op->src2_off, wb_fn(op->n2))
                                          : nullptr;
                if (sh0 != nullptr && sh1 != nullptr && (op->n2 == 0 || sh2 != nullptr)) {
                    zy_ops_invalidate_x_cache(d->ops);
                    const int32_t max_n = std::max(op->n, std::max(op->n1, op->n2));
                    const float * hx = read_buf_f32(d, op->src3_buf, op->src3_off, static_cast<size_t>(op->k), d->stage_a);
                    const int32_t nb = op->k >> 5;
                    if (d->stage_c.size() < static_cast<size_t>(max_n)) d->stage_c.resize(static_cast<size_t>(max_n));
                    if (d->stage_xq.size() < static_cast<size_t>(op->k)) d->stage_xq.resize(static_cast<size_t>(op->k));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    if (is_q4k) {
                        if (d->stage_xsum.size() < static_cast<size_t>(nb)) d->stage_xsum.resize(static_cast<size_t>(nb));
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, d->stage_xsum.data());
                    } else {
                        if (d->stage_xq_sum8.size() < static_cast<size_t>(nb)) d->stage_xq_sum8.resize(static_cast<size_t>(nb));
                        cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), op->k, nullptr, d->stage_xq_sum8.data());
                    }
                    auto run_sh = [&](const uint8_t * sh, zhouyi_plugin_buffer * dst_b, size_t dst_o, int32_t nn) {
                        if (is_q8)       cpu_gemv_q8_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_c.data(), 0, nn, op->k);
                        else if (is_q4k) cpu_gemv_q4_k_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xsum.data(), d->stage_c.data(), 0, nn, op->k);
                        else             cpu_gemv_q4_0_range(sh, d->stage_xq.data(), d->stage_xs.data(), d->stage_xq_sum8.data(), d->stage_c.data(), 0, nn, op->k);
                        write_buf_thru(d, dst_b, dst_o, d->stage_c.data(), static_cast<size_t>(nn) * 4u);
                    };
                    run_sh(sh0, op->dst_buf,  op->dst_off,  op->n);
                    run_sh(sh1, op->dst1_buf, op->dst1_off, op->n1);
                    if (op->n2 > 0) run_sh(sh2, op->dst2_buf, op->dst2_off, op->n2);
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
            }
            act_cache_clear(d);
            zy_buf_t w0 = zy_buf_view(&op->src0_buf->buf, op->src0_off, wb_fn(op->n));
            zy_buf_t w1 = zy_buf_view(&op->src1_buf->buf, op->src1_off, wb_fn(op->n1));
            zy_buf_t w2 = {};
            if (op->n2 > 0 && op->src2_buf != nullptr) {
                w2 = zy_buf_view(&op->src2_buf->buf, op->src2_off, wb_fn(op->n2));
            }
            zy_buf_t x  = zy_buf_view(&op->src3_buf->buf, op->src3_off, static_cast<size_t>(op->k) * 4);
            zy_buf_t y0 = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(op->n) * 4);
            zy_buf_t y1 = zy_buf_view(&op->dst1_buf->buf, op->dst1_off, static_cast<size_t>(op->n1) * 4);
            zy_buf_t y2 = {};
            if (op->n2 > 0 && op->dst2_buf != nullptr) {
                y2 = zy_buf_view(&op->dst2_buf->buf, op->dst2_off, static_cast<size_t>(op->n2) * 4);
            }
            zy_status_t st = is_q8
                ? zy_op_gemv_q8_0_qkv(d->ops, &w0, &w1, op->n2 > 0 ? &w2 : nullptr, &x,
                                      &y0, &y1, op->n2 > 0 ? &y2 : nullptr, op->n, op->n1, op->n2, op->k)
                : (is_q4k
                    ? zy_op_gemv_q4_k_qkv(d->ops, &w0, &w1, op->n2 > 0 ? &w2 : nullptr, &x,
                                          &y0, &y1, op->n2 > 0 ? &y2 : nullptr, op->n, op->n1, op->n2, op->k)
                    : zy_op_gemv_q4_0_qkv(d->ops, &w0, &w1, op->n2 > 0 ? &w2 : nullptr, &x,
                                          &y0, &y1, op->n2 > 0 ? &y2 : nullptr, op->n, op->n1, op->n2, op->k));
            if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
            /* Fallback if >2 distinct ASIDs or unaligned outputs */
            auto run1 = [&](const zy_buf_t * ww, zy_buf_t * yy, int32_t nn) -> zy_status_t {
                if (is_q8) return zy_op_gemv_q8_0(d->ops, ww, &x, yy, nn, op->k);
                return is_q4k ? zy_op_gemv_q4_k(d->ops, ww, &x, yy, nn, op->k)
                              : zy_op_gemv_q4_0(d->ops, ww, &x, yy, nn, op->k);
            };
            st = run1(&w0, &y0, op->n);
            if (st == ZY_OK) st = run1(&w1, &y1, op->n1);
            if (st == ZY_OK && op->n2 > 0) st = run1(&w2, &y2, op->n2);
            return from_zy(st);
        }

        case ZHOUYI_OP_MUL_MAT_ID_Q4_K:
        case ZHOUYI_OP_MUL_MAT_ID_Q6_K:
        case ZHOUYI_OP_MUL_MAT_ID_Q4_0:
        case ZHOUYI_OP_MUL_MAT_ID_Q8_0: {
            const int32_t K          = op->k;
            const int32_t N          = op->n;
            const int32_t n_expert   = op->n1;
            const int32_t n_used     = op->n2;
            const int32_t n_tokens   = op->m;
            const int32_t b_ne1      = op->src1_nrows;
            const int32_t ids_stride = op->ids_stride;
            const bool    shared_x   = (b_ne1 == 1);

            size_t exp_w_bytes = 0;
            if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K)      exp_w_bytes = zy_packed_q4_k_bytes(N, K);
            else if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K) exp_w_bytes = zy_packed_q6_k_bytes(N, K);
            else if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_0) exp_w_bytes = zy_packed_q4_0_bytes(N, K);
            else                                            exp_w_bytes = zy_packed_q8_0_bytes(N, K);

            auto dispatch_gemm = [&](const zy_buf_t * we, const zy_buf_t * xe, zy_buf_t * ye, int32_t m_e) -> zy_status_t {
                if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K) return zy_op_gemm_q4_k(d->ops, we, xe, ye, m_e, N, K);
                if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K) return zy_op_gemm_q6_k(d->ops, we, xe, ye, m_e, N, K);
                if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_0) return zy_op_gemm_q4_0(d->ops, we, xe, ye, m_e, N, K);
                return zy_op_gemm_q8_0(d->ops, we, xe, ye, m_e, N, K);
            };

            /* Read expert IDs from cache or Normal-NC buffer into cached host vector */
            const size_t ids_span = static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(ids_stride) + static_cast<size_t>(n_used);
            if (d->moe_ids.size() < ids_span) d->moe_ids.resize(ids_span);
            if (const uint8_t * cached_ids = act_cache_find(d, op->src2_buf, op->src2_off, ids_span * sizeof(int32_t))) {
                std::memcpy(d->moe_ids.data(), cached_ids, ids_span * sizeof(int32_t));
            } else {
                cpu_read_barrier();
                fast_nc_copy(d->moe_ids.data(),
                             static_cast<const uint8_t *>(op->src2_buf->buf.va) + op->src2_off,
                             ids_span * sizeof(int32_t));
            }

            /* Fast Path 1: Decode (n_tokens == 1) -> Cached Q4_K Shadow NEON or Batched NPU MoE GEMV! */
            if (n_tokens == 1) {
                if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K) {
                    const size_t total_w = static_cast<size_t>(n_expert) * exp_w_bytes;
                    if (const uint8_t * sh = find_shadow(op->src0_buf, op->src0_off, total_w)) {
                        for (int32_t s = 0; s < n_used; s++) {
                            if (d->moe_ids[s] >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                        }
                        zy_ops_invalidate_x_cache(d->ops);
                        const size_t x_cnt = static_cast<size_t>(b_ne1) * static_cast<size_t>(K);
                        const size_t y_cnt = static_cast<size_t>(n_used) * static_cast<size_t>(N);
                        const float * hx = read_buf_f32(d, op->src1_buf, op->src1_off, x_cnt, d->stage_a);
                        const int32_t nb = K >> 5;
                        if (d->stage_c.size() < y_cnt) d->stage_c.resize(y_cnt);
                        if (d->stage_xq.size() < x_cnt) d->stage_xq.resize(x_cnt);
                        if (d->stage_xs.size() < static_cast<size_t>(b_ne1) * static_cast<size_t>(nb)) {
                            d->stage_xs.resize(static_cast<size_t>(b_ne1) * static_cast<size_t>(nb));
                        }
                        if (d->stage_xsum.size() < static_cast<size_t>(b_ne1) * static_cast<size_t>(nb)) {
                            d->stage_xsum.resize(static_cast<size_t>(b_ne1) * static_cast<size_t>(nb));
                        }
                        for (int32_t s = 0; s < b_ne1; s++) {
                            cpu_quant_x_q8_0(hx + static_cast<size_t>(s) * static_cast<size_t>(K),
                                             d->stage_xq.data()   + static_cast<size_t>(s) * static_cast<size_t>(K),
                                             d->stage_xs.data()   + static_cast<size_t>(s) * static_cast<size_t>(nb),
                                             K,
                                             d->stage_xsum.data() + static_cast<size_t>(s) * static_cast<size_t>(nb));
                        }
                        const size_t rb = zy_packed_q4_k_row_bytes(K);
                        const size_t qb = zy_packed_q4_k_qbytes(K);
                        float * hy = d->stage_c.data();
                        const int8_t * xq_all   = d->stage_xq.data();
                        const float  * xs_all   = d->stage_xs.data();
                        const float  * xsum_all = d->stage_xsum.data();
                        const int32_t * ids_p   = d->moe_ids.data();
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        if ((N & 3) == 0) {
                            const int32_t n4 = N >> 2;
                            const int32_t total_tiles = n_used * n4;
#ifdef _OPENMP
                            #pragma omp parallel for schedule(static) if(total_tiles >= 32)
#endif
                            for (int32_t ti = 0; ti < total_tiles; ti++) {
                                const int32_t s = ti / n4;
                                const int32_t r = (ti % n4) << 2;
                                const int32_t e = ids_p[s];
                                float * outp = hy + static_cast<size_t>(s) * static_cast<size_t>(N) + static_cast<size_t>(r);
                                if (e < 0) {
                                    vst1q_f32(outp, vdupq_n_f32(0.0f));
                                    continue;
                                }
                                const int32_t xs_idx = shared_x ? 0 : s;
                                const uint8_t * base = sh + static_cast<size_t>(e) * exp_w_bytes + static_cast<size_t>(r) * rb;
                                vst1q_f32(outp, cpu_dot_q4_k_4row_vec(base + 0 * rb, base + 1 * rb, base + 2 * rb, base + 3 * rb,
                                                                      xq_all   + static_cast<size_t>(xs_idx) * static_cast<size_t>(K),
                                                                      xs_all   + static_cast<size_t>(xs_idx) * static_cast<size_t>(nb),
                                                                      xsum_all + static_cast<size_t>(xs_idx) * static_cast<size_t>(nb),
                                                                      K, qb));
                            }
                        } else
#endif
                        {
                            for (int32_t s = 0; s < n_used; s++) {
                                const int32_t e = ids_p[s];
                                float * outp = hy + static_cast<size_t>(s) * static_cast<size_t>(N);
                                if (e < 0) {
                                    std::memset(outp, 0, static_cast<size_t>(N) * sizeof(float));
                                    continue;
                                }
                                const int32_t xs_idx = shared_x ? 0 : s;
                                cpu_gemv_q4_k_range(sh + static_cast<size_t>(e) * exp_w_bytes,
                                                    xq_all   + static_cast<size_t>(xs_idx) * static_cast<size_t>(K),
                                                    xs_all   + static_cast<size_t>(xs_idx) * static_cast<size_t>(nb),
                                                    xsum_all + static_cast<size_t>(xs_idx) * static_cast<size_t>(nb),
                                                    outp, 0, N, K);
                            }
                        }
                        write_buf_thru(d, op->dst_buf, op->dst_off, hy, y_cnt * sizeof(float));
                        return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                    }
                }
                act_cache_clear(d);
                bool has_skip = false;
                for (int32_t s = 0; s < n_used; s++) {
                    if (d->moe_ids[s] < 0) has_skip = true;
                    else if (d->moe_ids[s] >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                }
                if (!has_skip) {
                    zy_buf_t w_all = zy_buf_view(&op->src0_buf->buf, op->src0_off, static_cast<size_t>(n_expert) * exp_w_bytes);
                    zy_buf_t x_all = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(b_ne1) * static_cast<size_t>(K) * 4u);
                    zy_buf_t y_all = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_used) * static_cast<size_t>(N) * 4u);
                    if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K) {
                        zy_status_t st = zy_op_gemv_q4_k_moe(d->ops, &w_all, &x_all, &y_all, d->moe_ids.data(),
                                                             n_expert, n_used, shared_x, N, K);
                        if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
                    } else if (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K) {
                        zy_status_t st = zy_op_gemv_q6_k_moe(d->ops, &w_all, &x_all, &y_all, d->moe_ids.data(),
                                                             n_expert, n_used, shared_x, N, K);
                        if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
                    }
                }
                /* Fallback for skip (-1), Q4_0/Q8_0, or unaligned N/large K */
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = d->moe_ids[s];
                    if (e < 0) {
                        std::memset(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off +
                                        static_cast<size_t>(s) * static_cast<size_t>(N) * 4u,
                                    0, static_cast<size_t>(N) * 4u);
                        cpu_read_barrier();
                        continue;
                    }
                    if (e >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                    zy_buf_t we = zy_buf_view(&op->src0_buf->buf, op->src0_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t xe = zy_buf_view(&op->src1_buf->buf,
                                              op->src1_off + (shared_x ? 0u : static_cast<size_t>(s) * static_cast<size_t>(K) * 4u),
                                              static_cast<size_t>(K) * 4u);
                    zy_buf_t ye = zy_buf_view(&op->dst_buf->buf,
                                              op->dst_off + static_cast<size_t>(s) * static_cast<size_t>(N) * 4u,
                                              static_cast<size_t>(N) * 4u);
                    zy_status_t st = dispatch_gemm(&we, &xe, &ye, 1);
                    if (st != ZY_OK) return from_zy(st);
                }
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            /* Fast Path 2: Prefill (n_tokens > 1) -> Expert-bucketed gather + batched NPU GEMM + bulk 8T NEON scatter! */
            act_cache_clear(d);
            const size_t total_pairs = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_used);
            std::vector<int32_t> cnt(static_cast<size_t>(n_expert), 0);
            bool has_skip = false;
            for (int32_t t = 0; t < n_tokens; t++) {
                const int32_t * row_ids = d->moe_ids.data() + static_cast<size_t>(t) * static_cast<size_t>(ids_stride);
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = row_ids[s];
                    if (e < 0) { has_skip = true; continue; }
                    if (e >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                    cnt[e]++;
                }
            }
            std::vector<int32_t> off(static_cast<size_t>(n_expert) + 1, 0);
            int32_t max_exp_cnt = 0;
            for (int32_t e = 0; e < n_expert; e++) {
                off[e + 1] = off[e] + cnt[e];
                if (cnt[e] > max_exp_cnt) max_exp_cnt = cnt[e];
            }
            const size_t active_pairs = static_cast<size_t>(off[n_expert]);
            std::vector<int32_t> cur = off;
            std::vector<int32_t> pair_tok(active_pairs);
            std::vector<int32_t> pair_slot(active_pairs);
            for (int32_t t = 0; t < n_tokens; t++) {
                const int32_t * row_ids = d->moe_ids.data() + static_cast<size_t>(t) * static_cast<size_t>(ids_stride);
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = row_ids[s];
                    if (e < 0) continue;
                    const int32_t p = cur[e]++;
                    pair_tok[p]  = t;
                    pair_slot[p] = s;
                }
            }

            /* Bulk-read src1 (b) ONCE into cached host RAM @ 17 GB/s */
            const size_t b_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(b_ne1) * static_cast<size_t>(K);
            const size_t y_floats = total_pairs * static_cast<size_t>(N);
            if (d->stage_a.size() < b_floats) d->stage_a.resize(b_floats);
            if (d->stage_c.size() < y_floats) d->stage_c.resize(y_floats);
            if (has_skip) {
                std::memset(d->stage_c.data(), 0, y_floats * sizeof(float));
            }
            if (active_pairs == 0) {
                std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, d->stage_c.data(), y_floats * sizeof(float));
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            fast_nc_copy(d->stage_a.data(),
                         static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off,
                         b_floats * sizeof(float));

            /* Ensure persistent NPU scratch buffers (>= 32 MiB for Y so 256-expert down_exps runs in 1 launch!) */
            const size_t min_x_bytes = std::max<size_t>(16u * 1024u * 1024u, static_cast<size_t>(max_exp_cnt) * static_cast<size_t>(K) * 4u);
            const size_t min_y_bytes = std::max<size_t>(36u * 1024u * 1024u, static_cast<size_t>(max_exp_cnt) * static_cast<size_t>(N) * 4u);
            if (d->moe_x_buf.va == nullptr || d->moe_x_buf.map_bytes < min_x_bytes) {
                if (d->moe_x_buf.va != nullptr) zy_buf_free(d->ctx, &d->moe_x_buf);
                zy_status_t ast = zy_buf_alloc(d->ctx, min_x_bytes, ZY_MEM_REUSE, &d->moe_x_buf);
                if (ast != ZY_OK) return from_zy(ast);
            }
            if (d->moe_y_buf.va == nullptr || d->moe_y_buf.map_bytes < min_y_bytes) {
                if (d->moe_y_buf.va != nullptr) zy_buf_free(d->ctx, &d->moe_y_buf);
                zy_status_t ast = zy_buf_alloc(d->ctx, min_y_bytes, ZY_MEM_REUSE, &d->moe_y_buf);
                if (ast != ZY_OK) return from_zy(ast);
            }

            const size_t max_rows_x = d->moe_x_buf.map_bytes / (static_cast<size_t>(K) * 4u);
            const size_t max_rows_y = d->moe_y_buf.map_bytes / (static_cast<size_t>(N) * 4u);
            const int32_t batch_row_cap = static_cast<int32_t>(std::min(max_rows_x, max_rows_y));
            const float * hb = d->stage_a.data();
            float *       hy = d->stage_c.data();

            /* Fast Path 2a: Multi-Expert Batched 3-Core ALL-GM0 AIFF Engine (up to ~4.8 TFLOP/s!)
             * For Q6_K with small K <= 512, Batched MMA is faster (55 ms vs 67 ms due to Q6_K dequant ratio). */
            const bool use_batched_aiff = (!d->is_sim && (N % 128) == 0 && (K % 256) == 0 && K <= 4096 &&
                                           active_pairs >= 256 &&
                                           (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K ||
                                            (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K && K >= 1024)));
            if (use_batched_aiff) {
                const uint32_t w_base_dev = op->src0_buf->buf.dev_addr + static_cast<uint32_t>(op->src0_off);
                int32_t e0 = 0;
                while (e0 < n_expert) {
                    while (e0 < n_expert && cnt[e0] == 0) e0++;
                    if (e0 >= n_expert) break;

                    std::vector<zy_aiff_moe_job_t> jobs;
                    std::vector<int32_t>           job_base_p;
                    std::vector<size_t>            job_a_off;
                    std::vector<size_t>            job_xs_off;
                    int32_t e1 = e0;
                    int32_t batch_rows = 0;
                    size_t  x_used = 0;
                    const int32_t base_p = off[e0];
                    while (e1 < n_expert) {
                        const int32_t m_e = cnt[e1];
                        if (m_e == 0) { e1++; continue; }
                        size_t need_x = 0;
                        for (int32_t r0 = 0; r0 < m_e; r0 += 256) {
                            const int32_t mc = std::min<int32_t>(256, m_e - r0);
                            const int32_t mp = (mc + 15) & ~15;
                            need_x += static_cast<size_t>(mp) * static_cast<size_t>(K) + static_cast<size_t>(mp >> 2) * 64u;
                        }
                        if (batch_rows > 0 && (x_used + need_x > d->moe_x_buf.map_bytes ||
                                               static_cast<size_t>(batch_rows + m_e) * static_cast<size_t>(N) * 4u > d->moe_y_buf.map_bytes)) {
                            break;
                        }
                        const uint32_t w_e_dev = w_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        for (int32_t r0 = 0; r0 < m_e; r0 += 256) {
                            const int32_t mc = std::min<int32_t>(256, m_e - r0);
                            const int32_t mp = (mc + 15) & ~15;
                            const size_t  a_sz  = static_cast<size_t>(mp) * static_cast<size_t>(K);
                            const size_t  xs_sz = static_cast<size_t>(mp >> 2) * 64u;
                            zy_aiff_moe_job_t jb;
                            jb.w_exp_addr  = w_e_dev;
                            jb.a_exp_addr  = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used);
                            jb.xs_exp_addr = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used + a_sz);
                            jb.y_exp_addr  = d->moe_y_buf.dev_addr + static_cast<uint32_t>(static_cast<size_t>(batch_rows + r0) * static_cast<size_t>(N) * 4u);
                            jb.m_cnt       = static_cast<uint32_t>(mc);
                            jb.m_pad       = static_cast<uint32_t>(mp);
                            jobs.push_back(jb);
                            job_base_p.push_back(off[e1] + r0);
                            job_a_off.push_back(x_used);
                            job_xs_off.push_back(x_used + a_sz);
                            x_used += a_sz + xs_sz;
                        }
                        batch_rows += m_e;
                        e1++;
                    }

                    uint8_t * dx_u8 = static_cast<uint8_t *>(d->moe_x_buf.va);
                    const int32_t n_jb = static_cast<int32_t>(jobs.size());
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1) if(n_jb >= 8)
#endif
                    for (int32_t ji = 0; ji < n_jb; ji++) {
                        pack_x_i8_aiff_job(dx_u8 + job_a_off[ji],
                                           reinterpret_cast<float *>(dx_u8 + job_xs_off[ji]),
                                           hb, pair_tok.data(), pair_slot.data(),
                                           job_base_p[ji], static_cast<int32_t>(jobs[ji].m_cnt),
                                           static_cast<int32_t>(jobs[ji].m_pad), K, shared_x, n_used);
                    }
                    cpu_read_barrier();

                    zy_status_t st = (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K)
                        ? zy_op_gemm_q6_k_moe_aiff(d->ops, op->src0_buf->buf.asid, jobs.data(), n_jb, N, K)
                        : zy_op_gemm_q4_k_moe_aiff(d->ops, op->src0_buf->buf.asid, jobs.data(), n_jb, N, K);
                    if (st != ZY_OK) return from_zy(st);

                    const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                    if (d->moe_hy_batch.size() < batch_y_floats) d->moe_hy_batch.resize(batch_y_floats);
                    cpu_read_barrier();
                    fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, batch_y_floats * sizeof(float));

                    const float * hyb = d->moe_hy_batch.data();
                    float * dst_out = has_skip
                        ? hy
                        : reinterpret_cast<float *>(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                    for (int32_t r = 0; r < batch_rows; r++) {
                        const int32_t p = base_p + r;
                        const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                        std::memcpy(dst_out + y_idx * static_cast<size_t>(N),
                                    hyb + static_cast<size_t>(r) * static_cast<size_t>(N),
                                    static_cast<size_t>(N) * sizeof(float));
                    }
                    e0 = e1;
                }
                if (has_skip) {
                    std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            const bool use_batched_mma = (!d->is_sim && (N % 64) == 0 && (K % 256) == 0 &&
                                          (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q4_K || op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K));
            if (use_batched_mma) {
                const size_t nb_pairs = static_cast<size_t>(K >> 6);
                const uint32_t w_base_dev = op->src0_buf->buf.dev_addr + static_cast<uint32_t>(op->src0_off);
                int32_t e0 = 0;
                while (e0 < n_expert) {
                    while (e0 < n_expert && cnt[e0] == 0) e0++;
                    if (e0 >= n_expert) break;

                    std::vector<zy_moe_mtile_t> mtiles;
                    std::vector<int32_t>        mt_base_p;
                    std::vector<size_t>         mt_x_off;
                    int32_t e1 = e0;
                    int32_t batch_rows = 0;
                    size_t  x_used = 0;
                    const int32_t base_p = off[e0];
                    while (e1 < n_expert) {
                        const int32_t m_e = cnt[e1];
                        if (m_e == 0) { e1++; continue; }
                        size_t need_x = 0;
                        for (int32_t r0 = 0; r0 < m_e; r0 += 64) {
                            const int32_t mc = std::min<int32_t>(64, m_e - r0);
                            need_x += nb_pairs * static_cast<size_t>((mc + 15) >> 4) * 2048u;
                        }
                        if (batch_rows > 0 && (x_used + need_x > d->moe_x_buf.map_bytes ||
                                               static_cast<size_t>(batch_rows + m_e) * static_cast<size_t>(N) * 4u > d->moe_y_buf.map_bytes)) {
                            break;
                        }
                        const uint32_t w_e_dev = w_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        for (int32_t r0 = 0; r0 < m_e; r0 += 64) {
                            const int32_t mc = std::min<int32_t>(64, m_e - r0);
                            const size_t  t_x_sz = nb_pairs * static_cast<size_t>((mc + 15) >> 4) * 2048u;
                            zy_moe_mtile_t mt;
                            mt.w_exp_addr  = w_e_dev;
                            mt.x_tile_addr = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used);
                            mt.y_tile_addr = d->moe_y_buf.dev_addr + static_cast<uint32_t>(static_cast<size_t>(batch_rows + r0) * static_cast<size_t>(N) * 4u);
                            mt.m_cur       = static_cast<uint32_t>(mc);
                            mtiles.push_back(mt);
                            mt_base_p.push_back(off[e1] + r0);
                            mt_x_off.push_back(x_used);
                            x_used += t_x_sz;
                        }
                        batch_rows += m_e;
                        e1++;
                    }

                    uint8_t * dx_u8 = static_cast<uint8_t *>(d->moe_x_buf.va);
                    const int32_t n_mt = static_cast<int32_t>(mtiles.size());
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1) if(n_mt >= 8)
#endif
                    for (int32_t ti = 0; ti < n_mt; ti++) {
                        pack_x_f16_mma_mtile(dx_u8 + mt_x_off[ti], hb, pair_tok.data(), pair_slot.data(),
                                             mt_base_p[ti], static_cast<int32_t>(mtiles[ti].m_cur), K, shared_x, n_used);
                    }
                    cpu_read_barrier();

                    zy_status_t st = (op->kind == ZHOUYI_OP_MUL_MAT_ID_Q6_K)
                        ? zy_op_gemm_q6_k_moe_mma(d->ops, op->src0_buf->buf.asid, mtiles.data(), n_mt, N, K)
                        : zy_op_gemm_q4_k_moe_mma(d->ops, op->src0_buf->buf.asid, mtiles.data(), n_mt, N, K);
                    if (st != ZY_OK) return from_zy(st);

                    const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                    if (d->moe_hy_batch.size() < batch_y_floats) d->moe_hy_batch.resize(batch_y_floats);
                    cpu_read_barrier();
                    fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, batch_y_floats * sizeof(float));

                    const float * hyb = d->moe_hy_batch.data();
                    float * dst_out = has_skip
                        ? hy
                        : reinterpret_cast<float *>(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                    for (int32_t r = 0; r < batch_rows; r++) {
                        const int32_t p = base_p + r;
                        const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                        std::memcpy(dst_out + y_idx * static_cast<size_t>(N),
                                    hyb + static_cast<size_t>(r) * static_cast<size_t>(N),
                                    static_cast<size_t>(N) * sizeof(float));
                    }
                    e0 = e1;
                }
                if (has_skip) {
                    std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            int32_t e0 = 0;
            while (e0 < n_expert) {
                while (e0 < n_expert && cnt[e0] == 0) e0++;
                if (e0 >= n_expert) break;

                int32_t e1 = e0;
                int32_t batch_rows = 0;
                while (e1 < n_expert && (batch_rows == 0 || batch_rows + cnt[e1] <= batch_row_cap)) {
                    batch_rows += cnt[e1];
                    e1++;
                }

                const int32_t base_p = off[e0];
                float * dx = static_cast<float *>(d->moe_x_buf.va);
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                for (int32_t r = 0; r < batch_rows; r++) {
                    const int32_t p = base_p + r;
                    const size_t b_idx = shared_x
                        ? static_cast<size_t>(pair_tok[p])
                        : (static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]));
                    std::memcpy(dx + static_cast<size_t>(r) * static_cast<size_t>(K),
                                hb + b_idx * static_cast<size_t>(K),
                                static_cast<size_t>(K) * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);

                for (int32_t e = e0; e < e1; e++) {
                    const int32_t m_e = cnt[e];
                    if (m_e <= 0) continue;
                    const int32_t loc = off[e] - base_p;
                    zy_buf_t we = zy_buf_view(&op->src0_buf->buf, op->src0_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t xe = zy_buf_view(&d->moe_x_buf, static_cast<size_t>(loc) * static_cast<size_t>(K) * 4u,
                                              static_cast<size_t>(m_e) * static_cast<size_t>(K) * 4u);
                    zy_buf_t ye = zy_buf_view(&d->moe_y_buf, static_cast<size_t>(loc) * static_cast<size_t>(N) * 4u,
                                              static_cast<size_t>(m_e) * static_cast<size_t>(N) * 4u);
                    zy_status_t st = dispatch_gemm(&we, &xe, &ye, m_e);
                    if (st != ZY_OK) return from_zy(st);
                }

                const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                if (d->moe_hy_batch.size() < batch_y_floats) d->moe_hy_batch.resize(batch_y_floats);
                cpu_read_barrier();
                fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, batch_y_floats * sizeof(float));

                const float * hyb = d->moe_hy_batch.data();
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                for (int32_t r = 0; r < batch_rows; r++) {
                    const int32_t p = base_p + r;
                    const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                    std::memcpy(hy + y_idx * static_cast<size_t>(N),
                                hyb + static_cast<size_t>(r) * static_cast<size_t>(N),
                                static_cast<size_t>(N) * sizeof(float));
                }

                e0 = e1;
            }

            std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
            cpu_read_barrier();
            zy_ops_invalidate_x_cache(d->ops);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_FUSED_MOE_SWIGLU_Q4_K: {
            const int32_t K          = op->k;
            const int32_t N          = op->n;
            const int32_t n_expert   = op->n1;
            const int32_t n_used     = op->n2;
            const int32_t n_tokens   = op->m;
            const int32_t ids_stride = op->ids_stride;
            const size_t  exp_w_bytes = zy_packed_q4_k_bytes(N, K);

            const size_t ids_span = static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(ids_stride) + static_cast<size_t>(n_used);
            if (d->moe_ids.size() < ids_span) d->moe_ids.resize(ids_span);
            if (const uint8_t * cached_ids = act_cache_find(d, op->src3_buf, op->src3_off, ids_span * sizeof(int32_t))) {
                std::memcpy(d->moe_ids.data(), cached_ids, ids_span * sizeof(int32_t));
            } else {
                cpu_read_barrier();
                fast_nc_copy(d->moe_ids.data(),
                             static_cast<const uint8_t *>(op->src3_buf->buf.va) + op->src3_off,
                             ids_span * sizeof(int32_t));
            }

            /* Decode (n_tokens == 1): Cached Q4_K Shadow NEON fused Gate+Up+SwiGLU or 1-ioctl NPU launch! */
            if (n_tokens == 1) {
                const size_t total_w = static_cast<size_t>(n_expert) * exp_w_bytes;
                const uint8_t * sh_g = find_shadow(op->src0_buf, op->src0_off, total_w);
                const uint8_t * sh_u = find_shadow(op->src1_buf, op->src1_off, total_w);
                if (sh_g != nullptr && sh_u != nullptr) {
                    for (int32_t s = 0; s < n_used; s++) {
                        if (d->moe_ids[s] >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                    }
                    zy_ops_invalidate_x_cache(d->ops);
                    const float * hx = read_buf_f32(d, op->src2_buf, op->src2_off, static_cast<size_t>(K), d->stage_a);
                    const int32_t nb = K >> 5;
                    const size_t y_cnt = static_cast<size_t>(n_used) * static_cast<size_t>(N);
                    if (d->stage_c.size() < y_cnt) d->stage_c.resize(y_cnt);
                    if (d->stage_xq.size() < static_cast<size_t>(K)) d->stage_xq.resize(static_cast<size_t>(K));
                    if (d->stage_xs.size() < static_cast<size_t>(nb)) d->stage_xs.resize(static_cast<size_t>(nb));
                    if (d->stage_xsum.size() < static_cast<size_t>(nb)) d->stage_xsum.resize(static_cast<size_t>(nb));
                    cpu_quant_x_q8_0(hx, d->stage_xq.data(), d->stage_xs.data(), K, d->stage_xsum.data());

                    const size_t rb = zy_packed_q4_k_row_bytes(K);
                    const size_t qb = zy_packed_q4_k_qbytes(K);
                    float * hy = d->stage_c.data();
                    const int8_t  * xq_p   = d->stage_xq.data();
                    const float   * xs_p   = d->stage_xs.data();
                    const float   * xsum_p = d->stage_xsum.data();
                    const int32_t * ids_p  = d->moe_ids.data();
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    if ((N & 3) == 0) {
                        const int32_t n4 = N >> 2;
                        const int32_t total_tiles = n_used * n4;
                        const float32x4_t ln2e = vdupq_n_f32(-1.4426950408889634f);
                        const float32x4_t one  = vdupq_n_f32(1.0f);
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) if(total_tiles >= 32)
#endif
                        for (int32_t ti = 0; ti < total_tiles; ti++) {
                            const int32_t s = ti / n4;
                            const int32_t r = (ti % n4) << 2;
                            const int32_t e = ids_p[s];
                            float * outp = hy + static_cast<size_t>(s) * static_cast<size_t>(N) + static_cast<size_t>(r);
                            if (e < 0) {
                                vst1q_f32(outp, vdupq_n_f32(0.0f));
                                continue;
                            }
                            const uint8_t * bg = sh_g + static_cast<size_t>(e) * exp_w_bytes + static_cast<size_t>(r) * rb;
                            const uint8_t * bu = sh_u + static_cast<size_t>(e) * exp_w_bytes + static_cast<size_t>(r) * rb;
                            float32x4_t vg = cpu_dot_q4_k_4row_vec(bg + 0 * rb, bg + 1 * rb, bg + 2 * rb, bg + 3 * rb,
                                                                   xq_p, xs_p, xsum_p, K, qb);
                            float32x4_t vu = cpu_dot_q4_k_4row_vec(bu + 0 * rb, bu + 1 * rb, bu + 2 * rb, bu + 3 * rb,
                                                                   xq_p, xs_p, xsum_p, K, qb);
                            float32x4_t ex = neon_exp2_f32(vmulq_f32(vg, ln2e));
                            vst1q_f32(outp, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, ex)), vu));
                        }
                    } else
#endif
                    {
                        if (d->stage_b.size() < static_cast<size_t>(N)) d->stage_b.resize(static_cast<size_t>(N));
                        for (int32_t s = 0; s < n_used; s++) {
                            const int32_t e = ids_p[s];
                            float * outp = hy + static_cast<size_t>(s) * static_cast<size_t>(N);
                            if (e < 0) {
                                std::memset(outp, 0, static_cast<size_t>(N) * sizeof(float));
                                continue;
                            }
                            cpu_gemv_q4_k_range(sh_g + static_cast<size_t>(e) * exp_w_bytes, xq_p, xs_p, xsum_p, d->stage_b.data(), 0, N, K);
                            cpu_gemv_q4_k_range(sh_u + static_cast<size_t>(e) * exp_w_bytes, xq_p, xs_p, xsum_p, outp, 0, N, K);
                            fast_swiglu_f32(d->stage_b.data(), outp, outp, static_cast<size_t>(N));
                        }
                    }
                    write_buf_thru(d, op->dst_buf, op->dst_off, hy, y_cnt * sizeof(float));
                    return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                }
                act_cache_clear(d);
                bool has_skip = false;
                for (int32_t s = 0; s < n_used; s++) {
                    if (d->moe_ids[s] < 0) has_skip = true;
                    else if (d->moe_ids[s] >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                }
                if (!has_skip) {
                    zy_buf_t wg_all = zy_buf_view(&op->src0_buf->buf, op->src0_off, static_cast<size_t>(n_expert) * exp_w_bytes);
                    zy_buf_t wu_all = zy_buf_view(&op->src1_buf->buf, op->src1_off, static_cast<size_t>(n_expert) * exp_w_bytes);
                    zy_buf_t x_all  = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(K) * 4u);
                    zy_buf_t y_all  = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  static_cast<size_t>(n_used) * static_cast<size_t>(N) * 4u);
                    zy_status_t st = zy_op_gemv_q4_k_moe_swiglu(d->ops, &wg_all, &wu_all, &x_all, &y_all,
                                                                d->moe_ids.data(), n_expert, n_used, N, K);
                    if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
                }
                /* Fallback per slot */
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = d->moe_ids[s];
                    if (e < 0) {
                        std::memset(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off +
                                        static_cast<size_t>(s) * static_cast<size_t>(N) * 4u,
                                    0, static_cast<size_t>(N) * 4u);
                        cpu_read_barrier();
                        continue;
                    }
                    zy_buf_t wg = zy_buf_view(&op->src0_buf->buf, op->src0_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t wu = zy_buf_view(&op->src1_buf->buf, op->src1_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t xe = zy_buf_view(&op->src2_buf->buf, op->src2_off, static_cast<size_t>(K) * 4u);
                    zy_buf_t ye = zy_buf_view(&op->dst_buf->buf,  op->dst_off + static_cast<size_t>(s) * static_cast<size_t>(N) * 4u,
                                              static_cast<size_t>(N) * 4u);
                    zy_status_t st = zy_op_gemv_q4_k_swiglu(d->ops, &wg, &wu, &xe, &ye, N, K);
                    if (st != ZY_OK) return from_zy(st);
                }
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            /* Prefill (n_tokens > 1): Gather ONCE, 100% X-cache hit between Gate & Up per expert, in-register NEON SwiGLU! */
            act_cache_clear(d);
            const size_t total_pairs = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_used);
            std::vector<int32_t> cnt(static_cast<size_t>(n_expert), 0);
            bool has_skip = false;
            for (int32_t t = 0; t < n_tokens; t++) {
                const int32_t * row_ids = d->moe_ids.data() + static_cast<size_t>(t) * static_cast<size_t>(ids_stride);
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = row_ids[s];
                    if (e < 0) { has_skip = true; continue; }
                    if (e >= n_expert) return ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT;
                    cnt[e]++;
                }
            }
            std::vector<int32_t> off(static_cast<size_t>(n_expert) + 1, 0);
            int32_t max_exp_cnt = 0;
            for (int32_t e = 0; e < n_expert; e++) {
                off[e + 1] = off[e] + cnt[e];
                if (cnt[e] > max_exp_cnt) max_exp_cnt = cnt[e];
            }
            const size_t active_pairs = static_cast<size_t>(off[n_expert]);
            std::vector<int32_t> cur = off;
            std::vector<int32_t> pair_tok(active_pairs);
            std::vector<int32_t> pair_slot(active_pairs);
            for (int32_t t = 0; t < n_tokens; t++) {
                const int32_t * row_ids = d->moe_ids.data() + static_cast<size_t>(t) * static_cast<size_t>(ids_stride);
                for (int32_t s = 0; s < n_used; s++) {
                    const int32_t e = row_ids[s];
                    if (e < 0) continue;
                    const int32_t p = cur[e]++;
                    pair_tok[p]  = t;
                    pair_slot[p] = s;
                }
            }

            const size_t b_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(K);
            const size_t y_floats = total_pairs * static_cast<size_t>(N);
            if (d->stage_a.size() < b_floats) d->stage_a.resize(b_floats);
            if (d->stage_c.size() < y_floats) d->stage_c.resize(y_floats);
            if (has_skip) std::memset(d->stage_c.data(), 0, y_floats * sizeof(float));
            if (active_pairs == 0) {
                std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, d->stage_c.data(), y_floats * sizeof(float));
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            fast_nc_copy(d->stage_a.data(),
                         static_cast<const uint8_t *>(op->src2_buf->buf.va) + op->src2_off,
                         b_floats * sizeof(float));

            /* moe_y_buf holds BOTH Y_gate (first half) and Y_up (second half) -> 2 * batch_rows * N * 4 bytes */
            const size_t min_x_bytes = std::max<size_t>(16u * 1024u * 1024u, static_cast<size_t>(max_exp_cnt) * static_cast<size_t>(K) * 4u);
            const size_t min_y_bytes = std::max<size_t>(16u * 1024u * 1024u, 2u * static_cast<size_t>(max_exp_cnt) * static_cast<size_t>(N) * 4u);
            if (d->moe_x_buf.va == nullptr || d->moe_x_buf.map_bytes < min_x_bytes) {
                if (d->moe_x_buf.va != nullptr) zy_buf_free(d->ctx, &d->moe_x_buf);
                zy_status_t ast = zy_buf_alloc(d->ctx, min_x_bytes, ZY_MEM_REUSE, &d->moe_x_buf);
                if (ast != ZY_OK) return from_zy(ast);
            }
            if (d->moe_y_buf.va == nullptr || d->moe_y_buf.map_bytes < min_y_bytes) {
                if (d->moe_y_buf.va != nullptr) zy_buf_free(d->ctx, &d->moe_y_buf);
                zy_status_t ast = zy_buf_alloc(d->ctx, min_y_bytes, ZY_MEM_REUSE, &d->moe_y_buf);
                if (ast != ZY_OK) return from_zy(ast);
            }

            const size_t max_rows_x = d->moe_x_buf.map_bytes / (static_cast<size_t>(K) * 4u);
            const size_t max_rows_y = d->moe_y_buf.map_bytes / (2u * static_cast<size_t>(N) * 4u);
            const int32_t batch_row_cap = static_cast<int32_t>(std::min(max_rows_x, max_rows_y));
            const float * hb = d->stage_a.data();
            float *       hy = d->stage_c.data();

            if (!d->is_sim && (N % 128) == 0 && (K % 256) == 0 && K <= 4096 && active_pairs >= 256) {
                const uint32_t wg_base_dev = op->src0_buf->buf.dev_addr + static_cast<uint32_t>(op->src0_off);
                const uint32_t wu_base_dev = op->src1_buf->buf.dev_addr + static_cast<uint32_t>(op->src1_off);
                int32_t e0 = 0;
                while (e0 < n_expert) {
                    while (e0 < n_expert && cnt[e0] == 0) e0++;
                    if (e0 >= n_expert) break;

                    std::vector<zy_aiff_moe_job_t> jb_g, jb_u;
                    std::vector<int32_t>           job_base_p;
                    std::vector<size_t>            job_a_off;
                    std::vector<size_t>            job_xs_off;
                    int32_t e1 = e0;
                    int32_t batch_rows = 0;
                    size_t  x_used = 0;
                    const int32_t base_p = off[e0];
                    while (e1 < n_expert) {
                        const int32_t m_e = cnt[e1];
                        if (m_e == 0) { e1++; continue; }
                        size_t need_x = 0;
                        for (int32_t r0 = 0; r0 < m_e; r0 += 256) {
                            const int32_t mc = std::min<int32_t>(256, m_e - r0);
                            const int32_t mp = (mc + 15) & ~15;
                            need_x += static_cast<size_t>(mp) * static_cast<size_t>(K) + static_cast<size_t>(mp >> 2) * 64u;
                        }
                        if (batch_rows > 0 && (x_used + need_x > d->moe_x_buf.map_bytes ||
                                               2u * static_cast<size_t>(batch_rows + m_e) * static_cast<size_t>(N) * 4u > d->moe_y_buf.map_bytes)) {
                            break;
                        }
                        const uint32_t wg_e_dev = wg_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        const uint32_t wu_e_dev = wu_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        for (int32_t r0 = 0; r0 < m_e; r0 += 256) {
                            const int32_t mc = std::min<int32_t>(256, m_e - r0);
                            const int32_t mp = (mc + 15) & ~15;
                            const size_t  a_sz  = static_cast<size_t>(mp) * static_cast<size_t>(K);
                            const size_t  xs_sz = static_cast<size_t>(mp >> 2) * 64u;
                            zy_aiff_moe_job_t jg;
                            jg.w_exp_addr  = wg_e_dev;
                            jg.a_exp_addr  = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used);
                            jg.xs_exp_addr = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used + a_sz);
                            jg.y_exp_addr  = d->moe_y_buf.dev_addr + static_cast<uint32_t>(static_cast<size_t>(batch_rows + r0) * static_cast<size_t>(N) * 4u);
                            jg.m_cnt       = static_cast<uint32_t>(mc);
                            jg.m_pad       = static_cast<uint32_t>(mp);
                            jb_g.push_back(jg);

                            zy_aiff_moe_job_t ju = jg;
                            ju.w_exp_addr = wu_e_dev;
                            jb_u.push_back(ju);

                            job_base_p.push_back(off[e1] + r0);
                            job_a_off.push_back(x_used);
                            job_xs_off.push_back(x_used + a_sz);
                            x_used += a_sz + xs_sz;
                        }
                        batch_rows += m_e;
                        e1++;
                    }
                    const size_t half_y_bytes = static_cast<size_t>(batch_rows) * static_cast<size_t>(N) * 4u;
                    for (auto & ju : jb_u) ju.y_exp_addr += static_cast<uint32_t>(half_y_bytes);

                    uint8_t * dx_u8 = static_cast<uint8_t *>(d->moe_x_buf.va);
                    const int32_t n_jb = static_cast<int32_t>(jb_g.size());
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1) if(n_jb >= 8)
#endif
                    for (int32_t ji = 0; ji < n_jb; ji++) {
                        pack_x_i8_aiff_job(dx_u8 + job_a_off[ji],
                                           reinterpret_cast<float *>(dx_u8 + job_xs_off[ji]),
                                           hb, pair_tok.data(), pair_slot.data(),
                                           job_base_p[ji], static_cast<int32_t>(jb_g[ji].m_cnt),
                                           static_cast<int32_t>(jb_g[ji].m_pad), K, true, n_used);
                    }
                    cpu_read_barrier();

                    zy_status_t st = zy_op_gemm_q4_k_moe_aiff(d->ops, op->src0_buf->buf.asid, jb_g.data(), n_jb, N, K);
                    if (st != ZY_OK) return from_zy(st);
                    st = zy_op_gemm_q4_k_moe_aiff(d->ops, op->src1_buf->buf.asid, jb_u.data(), n_jb, N, K);
                    if (st != ZY_OK) return from_zy(st);

                    const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                    if (d->moe_hy_batch.size() < 2u * batch_y_floats) d->moe_hy_batch.resize(2u * batch_y_floats);
                    cpu_read_barrier();
                    fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, 2u * half_y_bytes);

                    const float * hg = d->moe_hy_batch.data();
                    const float * hu = d->moe_hy_batch.data() + batch_y_floats;
                    float * dst_out = has_skip
                        ? hy
                        : reinterpret_cast<float *>(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                    for (int32_t r = 0; r < batch_rows; r++) {
                        const int32_t p = base_p + r;
                        const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                        fast_swiglu_f32(hg + static_cast<size_t>(r) * static_cast<size_t>(N),
                                        hu + static_cast<size_t>(r) * static_cast<size_t>(N),
                                        dst_out + y_idx * static_cast<size_t>(N),
                                        static_cast<size_t>(N));
                    }
                    e0 = e1;
                }
                if (has_skip) {
                    std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            if (!d->is_sim && (N % 64) == 0 && (K % 256) == 0) {
                const size_t nb_pairs = static_cast<size_t>(K >> 6);
                const uint32_t wg_base_dev = op->src0_buf->buf.dev_addr + static_cast<uint32_t>(op->src0_off);
                const uint32_t wu_base_dev = op->src1_buf->buf.dev_addr + static_cast<uint32_t>(op->src1_off);
                int32_t e0 = 0;
                while (e0 < n_expert) {
                    while (e0 < n_expert && cnt[e0] == 0) e0++;
                    if (e0 >= n_expert) break;

                    std::vector<zy_moe_mtile_t> mt_g, mt_u;
                    std::vector<int32_t>        mt_base_p;
                    std::vector<size_t>         mt_x_off;
                    int32_t e1 = e0;
                    int32_t batch_rows = 0;
                    size_t  x_used = 0;
                    const int32_t base_p = off[e0];
                    while (e1 < n_expert) {
                        const int32_t m_e = cnt[e1];
                        if (m_e == 0) { e1++; continue; }
                        size_t need_x = 0;
                        for (int32_t r0 = 0; r0 < m_e; r0 += 64) {
                            const int32_t mc = std::min<int32_t>(64, m_e - r0);
                            need_x += nb_pairs * static_cast<size_t>((mc + 15) >> 4) * 2048u;
                        }
                        if (batch_rows > 0 && (x_used + need_x > d->moe_x_buf.map_bytes ||
                                               2u * static_cast<size_t>(batch_rows + m_e) * static_cast<size_t>(N) * 4u > d->moe_y_buf.map_bytes)) {
                            break;
                        }
                        const uint32_t wg_e_dev = wg_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        const uint32_t wu_e_dev = wu_base_dev + static_cast<uint32_t>(static_cast<size_t>(e1) * exp_w_bytes);
                        for (int32_t r0 = 0; r0 < m_e; r0 += 64) {
                            const int32_t mc = std::min<int32_t>(64, m_e - r0);
                            const size_t  t_x_sz = nb_pairs * static_cast<size_t>((mc + 15) >> 4) * 2048u;
                            zy_moe_mtile_t mg_t;
                            mg_t.w_exp_addr  = wg_e_dev;
                            mg_t.x_tile_addr = d->moe_x_buf.dev_addr + static_cast<uint32_t>(x_used);
                            mg_t.y_tile_addr = d->moe_y_buf.dev_addr + static_cast<uint32_t>(static_cast<size_t>(batch_rows + r0) * static_cast<size_t>(N) * 4u);
                            mg_t.m_cur       = static_cast<uint32_t>(mc);
                            mt_g.push_back(mg_t);

                            zy_moe_mtile_t mu_t = mg_t;
                            mu_t.w_exp_addr = wu_e_dev;
                            mt_u.push_back(mu_t);

                            mt_base_p.push_back(off[e1] + r0);
                            mt_x_off.push_back(x_used);
                            x_used += t_x_sz;
                        }
                        batch_rows += m_e;
                        e1++;
                    }
                    const size_t half_y_bytes = static_cast<size_t>(batch_rows) * static_cast<size_t>(N) * 4u;
                    for (auto & mu_t : mt_u) mu_t.y_tile_addr += static_cast<uint32_t>(half_y_bytes);

                    uint8_t * dx_u8 = static_cast<uint8_t *>(d->moe_x_buf.va);
                    const int32_t n_mt = static_cast<int32_t>(mt_g.size());
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1) if(n_mt >= 8)
#endif
                    for (int32_t ti = 0; ti < n_mt; ti++) {
                        pack_x_f16_mma_mtile(dx_u8 + mt_x_off[ti], hb, pair_tok.data(), pair_slot.data(),
                                             mt_base_p[ti], static_cast<int32_t>(mt_g[ti].m_cur), K, true, n_used);
                    }
                    cpu_read_barrier();

                    zy_status_t st = zy_op_gemm_q4_k_moe_mma(d->ops, op->src0_buf->buf.asid, mt_g.data(), n_mt, N, K);
                    if (st != ZY_OK) return from_zy(st);
                    st = zy_op_gemm_q4_k_moe_mma(d->ops, op->src1_buf->buf.asid, mt_u.data(), n_mt, N, K);
                    if (st != ZY_OK) return from_zy(st);

                    const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                    if (d->moe_hy_batch.size() < 2u * batch_y_floats) d->moe_hy_batch.resize(2u * batch_y_floats);
                    cpu_read_barrier();
                    fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, 2u * half_y_bytes);

                    const float * hg = d->moe_hy_batch.data();
                    const float * hu = d->moe_hy_batch.data() + batch_y_floats;
                    float * dst_out = has_skip
                        ? hy
                        : reinterpret_cast<float *>(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                    for (int32_t r = 0; r < batch_rows; r++) {
                        const int32_t p = base_p + r;
                        const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                        fast_swiglu_f32(hg + static_cast<size_t>(r) * static_cast<size_t>(N),
                                        hu + static_cast<size_t>(r) * static_cast<size_t>(N),
                                        dst_out + y_idx * static_cast<size_t>(N),
                                        static_cast<size_t>(N));
                    }
                    e0 = e1;
                }
                if (has_skip) {
                    std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }

            int32_t e0 = 0;
            while (e0 < n_expert) {
                while (e0 < n_expert && cnt[e0] == 0) e0++;
                if (e0 >= n_expert) break;

                int32_t e1 = e0;
                int32_t batch_rows = 0;
                while (e1 < n_expert && (batch_rows == 0 || batch_rows + cnt[e1] <= batch_row_cap)) {
                    batch_rows += cnt[e1];
                    e1++;
                }

                const int32_t base_p = off[e0];
                float * dx = static_cast<float *>(d->moe_x_buf.va);
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                for (int32_t r = 0; r < batch_rows; r++) {
                    const int32_t p = base_p + r;
                    std::memcpy(dx + static_cast<size_t>(r) * static_cast<size_t>(K),
                                hb + static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(K),
                                static_cast<size_t>(K) * sizeof(float));
                }
                cpu_read_barrier();
                zy_ops_invalidate_x_cache(d->ops);

                const size_t half_y_bytes = static_cast<size_t>(batch_rows) * static_cast<size_t>(N) * 4u;
                for (int32_t e = e0; e < e1; e++) {
                    const int32_t m_e = cnt[e];
                    if (m_e <= 0) continue;
                    const int32_t loc = off[e] - base_p;
                    zy_buf_t wg = zy_buf_view(&op->src0_buf->buf, op->src0_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t wu = zy_buf_view(&op->src1_buf->buf, op->src1_off + static_cast<size_t>(e) * exp_w_bytes, exp_w_bytes);
                    zy_buf_t xe = zy_buf_view(&d->moe_x_buf, static_cast<size_t>(loc) * static_cast<size_t>(K) * 4u,
                                              static_cast<size_t>(m_e) * static_cast<size_t>(K) * 4u);
                    zy_buf_t yg = zy_buf_view(&d->moe_y_buf, static_cast<size_t>(loc) * static_cast<size_t>(N) * 4u,
                                              static_cast<size_t>(m_e) * static_cast<size_t>(N) * 4u);
                    zy_buf_t yu = zy_buf_view(&d->moe_y_buf, half_y_bytes + static_cast<size_t>(loc) * static_cast<size_t>(N) * 4u,
                                              static_cast<size_t>(m_e) * static_cast<size_t>(N) * 4u);
                    zy_status_t st = zy_op_gemm_q4_k(d->ops, &wg, &xe, &yg, m_e, N, K);
                    if (st != ZY_OK) return from_zy(st);
                    st = zy_op_gemm_q4_k(d->ops, &wu, &xe, &yu, m_e, N, K);
                    if (st != ZY_OK) return from_zy(st);
                }

                const size_t batch_y_floats = static_cast<size_t>(batch_rows) * static_cast<size_t>(N);
                if (d->moe_hy_batch.size() < 2u * batch_y_floats) d->moe_hy_batch.resize(2u * batch_y_floats);
                cpu_read_barrier();
                fast_nc_copy(d->moe_hy_batch.data(), d->moe_y_buf.va, 2u * half_y_bytes);

                const float * hg = d->moe_hy_batch.data();
                const float * hu = d->moe_hy_batch.data() + batch_y_floats;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(batch_rows >= 256)
#endif
                for (int32_t r = 0; r < batch_rows; r++) {
                    const int32_t p = base_p + r;
                    const size_t y_idx = static_cast<size_t>(pair_tok[p]) * static_cast<size_t>(n_used) + static_cast<size_t>(pair_slot[p]);
                    fast_swiglu_f32(hg + static_cast<size_t>(r) * static_cast<size_t>(N),
                                    hu + static_cast<size_t>(r) * static_cast<size_t>(N),
                                    hy + y_idx * static_cast<size_t>(N),
                                    static_cast<size_t>(N));
                }

                e0 = e1;
            }

            std::memcpy(static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off, hy, y_floats * sizeof(float));
            cpu_read_barrier();
            zy_ops_invalidate_x_cache(d->ops);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_ROPE_F32: {
            const auto & r = op->rope;
            zy_rope_params_t rp = {};
            rp.ne0        = r.ne0;
            rp.ne1        = r.ne1;
            rp.ne2        = r.ne2;
            rp.ne3        = r.ne3;
            rp.nb01       = r.nb01;
            rp.nb02       = r.nb02;
            rp.nb03       = r.nb03;
            rp.nb1        = r.nb1;
            rp.nb2        = r.nb2;
            rp.nb3        = r.nb3;
            rp.n_dims     = r.n_dims;
            rp.mode       = r.mode;
            rp.n_ctx_orig = r.n_ctx_orig;
            rp.n_offs     = r.n_offs;
            for (int i = 0; i < 4; i++) rp.sections[i] = r.sections[i];
            rp.freq_base   = r.freq_base;
            rp.freq_scale  = r.freq_scale;
            rp.ext_factor  = r.ext_factor;
            rp.attn_factor = r.attn_factor;
            rp.beta_fast   = r.beta_fast;
            rp.beta_slow   = r.beta_slow;
            rp.truncate    = r.truncate;

            const size_t src_span = static_cast<size_t>(r.ne0) * 4u +
                static_cast<size_t>(r.ne1 > 1 ? r.ne1 - 1 : 0) * static_cast<size_t>(r.nb01) +
                static_cast<size_t>(r.ne2 > 1 ? r.ne2 - 1 : 0) * static_cast<size_t>(r.nb02) +
                static_cast<size_t>(r.ne3 > 1 ? r.ne3 - 1 : 0) * static_cast<size_t>(r.nb03);
            const size_t dst_span = static_cast<size_t>(r.ne0) * 4u +
                static_cast<size_t>(r.ne1 > 1 ? r.ne1 - 1 : 0) * static_cast<size_t>(r.nb1) +
                static_cast<size_t>(r.ne2 > 1 ? r.ne2 - 1 : 0) * static_cast<size_t>(r.nb2) +
                static_cast<size_t>(r.ne3 > 1 ? r.ne3 - 1 : 0) * static_cast<size_t>(r.nb3);
            const size_t pos_bytes = static_cast<size_t>((r.mode & 8) ? (r.ne2 * 4) : r.ne2) * sizeof(int32_t);
            const size_t ff_bytes  = static_cast<size_t>(((r.mode == 24) ? r.ne0 : r.n_dims) / 2) * sizeof(float);

            zy_buf_t src_v = zy_buf_view(&op->src0_buf->buf, op->src0_off, src_span);
            zy_buf_t pos_v = zy_buf_view(&op->src1_buf->buf, op->src1_off, pos_bytes);
            zy_buf_t dst_v = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  dst_span);
            zy_buf_t ff_v  = {};
            if (op->src2_buf != nullptr) {
                ff_v = zy_buf_view(&op->src2_buf->buf, op->src2_off, ff_bytes);
            }
            cpu_read_barrier();
            act_cache_clear(d);
            zy_status_t st = zy_op_rope_f32(d->ops, &src_v, &pos_v,
                                            op->src2_buf ? &ff_v : nullptr, &dst_v, &rp);
            cpu_read_barrier();
            return from_zy(st);
        }

        case ZHOUYI_OP_FLASH_ATTN_EXT: {
            const auto & f = op->fattn;
            zy_flash_attn_params_t fp = {};
            fp.dk   = f.dk;   fp.dv   = f.dv;
            fp.n_q  = f.n_q;  fp.n_kv = f.n_kv;
            fp.h_q  = f.h_q;  fp.h_k  = f.h_k;  fp.h_v  = f.h_v;
            fp.b_q  = f.b_q;  fp.b_k  = f.b_k;  fp.b_v  = f.b_v;
            fp.m_h  = f.m_h;  fp.m_b  = f.m_b;
            fp.nbq1 = f.nbq1; fp.nbq2 = f.nbq2; fp.nbq3 = f.nbq3;
            fp.nbk1 = f.nbk1; fp.nbk2 = f.nbk2; fp.nbk3 = f.nbk3;
            fp.nbv1 = f.nbv1; fp.nbv2 = f.nbv2; fp.nbv3 = f.nbv3;
            fp.nbm1 = f.nbm1; fp.nbm2 = f.nbm2; fp.nbm3 = f.nbm3;
            fp.k_is_f32 = f.k_is_f32;
            fp.v_is_f32 = f.v_is_f32;
            fp.scale         = f.scale;
            fp.max_bias      = f.max_bias;
            fp.logit_softcap = f.logit_softcap;

            const size_t q_span = static_cast<size_t>(f.dk) * 4u +
                static_cast<size_t>(f.n_q > 1 ? f.n_q - 1 : 0) * static_cast<size_t>(f.nbq1) +
                static_cast<size_t>(f.h_q > 1 ? f.h_q - 1 : 0) * static_cast<size_t>(f.nbq2) +
                static_cast<size_t>(f.b_q > 1 ? f.b_q - 1 : 0) * static_cast<size_t>(f.nbq3);
            const size_t k_span = static_cast<size_t>(f.dk) * (f.k_is_f32 ? 4u : 2u) +
                static_cast<size_t>(f.n_kv > 1 ? f.n_kv - 1 : 0) * static_cast<size_t>(f.nbk1) +
                static_cast<size_t>(f.h_k  > 1 ? f.h_k  - 1 : 0) * static_cast<size_t>(f.nbk2) +
                static_cast<size_t>(f.b_k  > 1 ? f.b_k  - 1 : 0) * static_cast<size_t>(f.nbk3);
            const size_t v_span = static_cast<size_t>(f.dv) * (f.v_is_f32 ? 4u : 2u) +
                static_cast<size_t>(f.n_kv > 1 ? f.n_kv - 1 : 0) * static_cast<size_t>(f.nbv1) +
                static_cast<size_t>(f.h_v  > 1 ? f.h_v  - 1 : 0) * static_cast<size_t>(f.nbv2) +
                static_cast<size_t>(f.b_v  > 1 ? f.b_v  - 1 : 0) * static_cast<size_t>(f.nbv3);
            const size_t d_span = static_cast<size_t>(f.b_q) * static_cast<size_t>(f.n_q) *
                static_cast<size_t>(f.h_q) * static_cast<size_t>(f.dv) * 4u;

            zy_buf_t q_v = zy_buf_view(&op->src0_buf->buf, op->src0_off, q_span);
            zy_buf_t k_v = zy_buf_view(&op->src1_buf->buf, op->src1_off, k_span);
            zy_buf_t v_v = zy_buf_view(&op->src2_buf->buf, op->src2_off, v_span);
            zy_buf_t d_v = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  d_span);
            zy_buf_t m_v = {};
            if (op->src3_buf != nullptr) {
                const size_t m_span = static_cast<size_t>(f.n_kv) * 2u +
                    static_cast<size_t>(f.n_q > 1 ? f.n_q - 1 : 0) * static_cast<size_t>(f.nbm1) +
                    static_cast<size_t>(f.m_h > 1 ? f.m_h - 1 : 0) * static_cast<size_t>(f.nbm2) +
                    static_cast<size_t>(f.m_b > 1 ? f.m_b - 1 : 0) * static_cast<size_t>(f.nbm3);
                m_v = zy_buf_view(&op->src3_buf->buf, op->src3_off, m_span);
            }
            cpu_read_barrier();
            act_cache_clear(d);
            if (f.n_q < 8 && !d->is_sim) {
                /* Multi-threaded OpenMP ARM64 NEON Decode FlashAttention (avoids 1-core Normal-NC stall!) */
                const int32_t rk2 = f.h_q / f.h_k;
                const int32_t rk3 = f.b_q / f.b_k;
                const int32_t rv2 = f.h_q / f.h_v;
                const int32_t rv3 = f.b_q / f.b_v;
                const float scale = (f.logit_softcap != 0.0f) ? (f.scale / f.logit_softcap) : f.scale;
                std::vector<float> slopes(static_cast<size_t>(f.h_q), 1.0f);
                if (f.max_bias > 0.0f) {
                    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(f.h_q))));
                    const float m0 = std::pow(2.0f, -f.max_bias / static_cast<float>(n_head_log2));
                    const float m1 = std::pow(2.0f, -(f.max_bias * 0.5f) / static_cast<float>(n_head_log2));
                    for (int32_t h = 0; h < f.h_q; h++) {
                        slopes[h] = (static_cast<uint32_t>(h) < n_head_log2)
                                        ? std::pow(m0, static_cast<float>(h + 1))
                                        : std::pow(m1, static_cast<float>(2 * (static_cast<uint32_t>(h) - n_head_log2) + 1));
                    }
                }
                const uint8_t * qb = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
                const uint8_t * kb = static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off;
                const uint8_t * vb = static_cast<const uint8_t *>(op->src2_buf->buf.va) + op->src2_off;
                const uint8_t * mb = op->src3_buf ? (static_cast<const uint8_t *>(op->src3_buf->buf.va) + op->src3_off) : nullptr;
                uint8_t       * db = static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off;
                const size_t k_rb = static_cast<size_t>(f.dk) * (f.k_is_f32 ? 4u : 2u);
                const size_t v_rb = static_cast<size_t>(f.dv) * (f.v_is_f32 ? 4u : 2u);
                const int32_t total_q = f.b_q * f.h_q * f.n_q;

                /* Bulk-stage K, V (and optional mask) ONCE per KV head into cached RAM (avoids 7x GQA Normal-NC stalls!) */
                const size_t k_head_bytes = static_cast<size_t>(f.n_kv) * k_rb;
                const size_t v_head_bytes = static_cast<size_t>(f.n_kv) * v_rb;
                const int32_t total_kh = f.b_k * f.h_k;
                const int32_t total_vh = f.b_v * f.h_v;
                if (d->fa_k_stage.size() < static_cast<size_t>(total_kh) * k_head_bytes) {
                    d->fa_k_stage.resize(static_cast<size_t>(total_kh) * k_head_bytes);
                }
                if (d->fa_v_stage.size() < static_cast<size_t>(total_vh) * v_head_bytes) {
                    d->fa_v_stage.resize(static_cast<size_t>(total_vh) * v_head_bytes);
                }
                uint8_t * ks_all = d->fa_k_stage.data();
                uint8_t * vs_all = d->fa_v_stage.data();
                const int32_t total_kv_rows = (total_kh + total_vh) * f.n_kv;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(total_kv_rows >= 64)
#endif
                for (int32_t idx = 0; idx < total_kv_rows; idx++) {
                    if (idx < total_kh * f.n_kv) {
                        const int32_t ic  = idx % f.n_kv;
                        const int32_t kh_i = idx / f.n_kv;
                        const int32_t ik2 = kh_i % f.h_k;
                        const int32_t ik3 = kh_i / f.h_k;
                        const uint8_t * src_k = kb + (size_t)ik3 * (size_t)f.nbk3 + (size_t)ik2 * (size_t)f.nbk2 + (size_t)ic * (size_t)f.nbk1;
                        std::memcpy(ks_all + ((size_t)kh_i * (size_t)f.n_kv + (size_t)ic) * k_rb, src_k, k_rb);
                    } else {
                        const int32_t v_idx = idx - total_kh * f.n_kv;
                        const int32_t ic  = v_idx % f.n_kv;
                        const int32_t vh_i = v_idx / f.n_kv;
                        const int32_t iv2 = vh_i % f.h_v;
                        const int32_t iv3 = vh_i / f.h_v;
                        const uint8_t * src_v = vb + (size_t)iv3 * (size_t)f.nbv3 + (size_t)iv2 * (size_t)f.nbv2 + (size_t)ic * (size_t)f.nbv1;
                        std::memcpy(vs_all + ((size_t)vh_i * (size_t)f.n_kv + (size_t)ic) * v_rb, src_v, v_rb);
                    }
                }
                uint16_t * ms_all = nullptr;
                if (mb) {
                    const size_t m_rows = static_cast<size_t>(f.m_b) * static_cast<size_t>(f.m_h) * static_cast<size_t>(f.n_q);
                    if (d->fa_m_stage.size() < m_rows * static_cast<size_t>(f.n_kv)) {
                        d->fa_m_stage.resize(m_rows * static_cast<size_t>(f.n_kv));
                    }
                    ms_all = d->fa_m_stage.data();
                    for (int32_t im3 = 0; im3 < f.m_b; im3++) {
                        for (int32_t im2 = 0; im2 < f.m_h; im2++) {
                            for (int32_t im1 = 0; im1 < f.n_q; im1++) {
                                const size_t m_idx = ((size_t)im3 * (size_t)f.m_h + (size_t)im2) * (size_t)f.n_q + (size_t)im1;
                                std::memcpy(ms_all + m_idx * static_cast<size_t>(f.n_kv),
                                            mb + (size_t)im3 * (size_t)f.nbm3 + (size_t)im2 * (size_t)f.nbm2 + (size_t)im1 * (size_t)f.nbm1,
                                            static_cast<size_t>(f.n_kv) * sizeof(uint16_t));
                            }
                        }
                    }
                }

                const size_t d_floats = static_cast<size_t>(f.b_q) * static_cast<size_t>(f.n_q) * static_cast<size_t>(f.h_q) * static_cast<size_t>(f.dv);
                if (d->stage_c.size() < d_floats) d->stage_c.resize(d_floats);
                float * hd = d->stage_c.data();

#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(total_q >= 4 && f.n_kv >= 32)
#endif
                for (int32_t qi = 0; qi < total_q; qi++) {
                    const int32_t iq1 = qi % f.n_q;
                    const int32_t t   = qi / f.n_q;
                    const int32_t iq2 = t % f.h_q;
                    const int32_t iq3 = t / f.h_q;
                    const int32_t ik2 = iq2 / rk2, ik3 = iq3 / rk3;
                    const int32_t iv2 = iq2 / rv2, iv3 = iq3 / rv3;
                    const float   slope = slopes[iq2];

                    float q_row[256];
                    float o_row[256];
                    std::memcpy(q_row, qb + (size_t)iq3 * (size_t)f.nbq3 + (size_t)iq2 * (size_t)f.nbq2 + (size_t)iq1 * (size_t)f.nbq1,
                                static_cast<size_t>(f.dk) * sizeof(float));
                    std::memset(o_row, 0, static_cast<size_t>(f.dv) * sizeof(float));

                    const uint16_t * mp = ms_all ? (ms_all + (((size_t)(iq3 % f.m_b) * (size_t)f.m_h + (size_t)(iq2 % f.m_h)) * (size_t)f.n_q + (size_t)iq1) * (size_t)f.n_kv) : nullptr;
                    const uint8_t * kh = ks_all + ((size_t)ik3 * (size_t)f.h_k + (size_t)ik2) * k_head_bytes;
                    const uint8_t * vh = vs_all + ((size_t)iv3 * (size_t)f.h_v + (size_t)iv2) * v_head_bytes;

                    float M = -INFINITY;
                    float S = 0.0f;
                    for (int32_t ic = 0; ic < f.n_kv; ic++) {
                        float mv = 0.0f;
                        if (mp) {
                            const uint16_t u = mp[ic];
                            if (u == 0xFC00u) continue;
                            if (u != 0u) {
                                mv = zy_f16_to_f32(u) * slope;
                                if (mv == -INFINITY) continue;
                            }
                        }
                        const uint8_t * kr = kh + (size_t)ic * k_rb;
                        float s = 0.0f;
                        int32_t j = 0;
                        if (!f.k_is_f32) {
                            const uint16_t * k16 = reinterpret_cast<const uint16_t *>(kr);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                            for (; j + 8 <= f.dk; j += 8) {
                                float16x8_t kv = vld1q_f16(reinterpret_cast<const __fp16 *>(k16 + j));
                                a0 = vfmaq_f32(a0, vld1q_f32(q_row + j),     vcvt_f32_f16(vget_low_f16(kv)));
                                a1 = vfmaq_f32(a1, vld1q_f32(q_row + j + 4), vcvt_f32_f16(vget_high_f16(kv)));
                            }
                            s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
                            for (; j < f.dk; j++) s += q_row[j] * zy_f16_to_f32(k16[j]);
                        } else {
                            const float * k32 = reinterpret_cast<const float *>(kr);
#if defined(__aarch64__)
                            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                            for (; j + 8 <= f.dk; j += 8) {
                                a0 = vfmaq_f32(a0, vld1q_f32(q_row + j),     vld1q_f32(k32 + j));
                                a1 = vfmaq_f32(a1, vld1q_f32(q_row + j + 4), vld1q_f32(k32 + j + 4));
                            }
                            s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
                            for (; j < f.dk; j++) s += q_row[j] * k32[j];
                        }
                        s *= scale;
                        if (f.logit_softcap != 0.0f) s = f.logit_softcap * std::tanh(s);
                        s += mv;

                        float ms = 1.0f, vs = 1.0f;
                        if (s > M) {
                            ms = (M == -INFINITY) ? 0.0f : std::exp(M - s);
                            M = s;
                            for (int32_t dd = 0; dd < f.dv; dd++) o_row[dd] *= ms;
                        } else {
                            vs = std::exp(s - M);
                        }
                        const uint8_t * vr = vh + (size_t)ic * v_rb;
                        j = 0;
                        if (!f.v_is_f32) {
                            const uint16_t * v16 = reinterpret_cast<const uint16_t *>(vr);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                            float32x4_t vw = vdupq_n_f32(vs);
                            for (; j + 8 <= f.dv; j += 8) {
                                float16x8_t vv = vld1q_f16(reinterpret_cast<const __fp16 *>(v16 + j));
                                vst1q_f32(o_row + j,     vfmaq_f32(vld1q_f32(o_row + j),     vcvt_f32_f16(vget_low_f16(vv)),  vw));
                                vst1q_f32(o_row + j + 4, vfmaq_f32(vld1q_f32(o_row + j + 4), vcvt_f32_f16(vget_high_f16(vv)), vw));
                            }
#endif
                            for (; j < f.dv; j++) o_row[j] += vs * zy_f16_to_f32(v16[j]);
                        } else {
                            const float * v32 = reinterpret_cast<const float *>(vr);
#if defined(__aarch64__)
                            float32x4_t vw = vdupq_n_f32(vs);
                            for (; j + 8 <= f.dv; j += 8) {
                                vst1q_f32(o_row + j,     vfmaq_f32(vld1q_f32(o_row + j),     vld1q_f32(v32 + j),     vw));
                                vst1q_f32(o_row + j + 4, vfmaq_f32(vld1q_f32(o_row + j + 4), vld1q_f32(v32 + j + 4), vw));
                            }
#endif
                            for (; j < f.dv; j++) o_row[j] += vs * v32[j];
                        }
                        S = S * ms + vs;
                    }
                    const float s_inv = (S == 0.0f) ? 0.0f : (1.0f / S);
                    for (int32_t dd = 0; dd < f.dv; dd++) o_row[dd] *= s_inv;
                    const size_t dst_idx = ((size_t)iq3 * (size_t)f.n_q * (size_t)f.h_q + (size_t)iq1 * (size_t)f.h_q + (size_t)iq2) * (size_t)f.dv;
                    std::memcpy(hd + dst_idx, o_row, static_cast<size_t>(f.dv) * sizeof(float));
                }
                write_buf_thru(d, op->dst_buf, op->dst_off, hd, d_floats * sizeof(float));
                (void)db;
                zy_ops_invalidate_x_cache(d->ops);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            zy_status_t st = zy_op_flash_attn_ext(d->ops, &q_v, &k_v, &v_v,
                                                  op->src3_buf ? &m_v : nullptr, &d_v, &fp);
            cpu_read_barrier();
            return from_zy(st);
        }

        case ZHOUYI_OP_SET_ROWS: {
            const auto & sr = op->set_rows;
            const uint8_t * sb = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
            const uint8_t * ib = static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off;
            uint8_t       * db = static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off;
            const size_t s_rb = static_cast<size_t>(sr.nc) * (sr.src_is_f16 ? 2u : 4u);
            const size_t d_rb = static_cast<size_t>(sr.nc) * (sr.dst_is_f16 ? 2u : 4u);
            const int32_t total_r = sr.ne03 * sr.ne02 * sr.nr;
            cpu_read_barrier();
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(total_r >= 64)
#endif
            for (int32_t ri = 0; ri < total_r; ri++) {
                const int32_t i   = ri % sr.nr;
                const int32_t t   = ri / sr.nr;
                const int32_t i02 = t % sr.ne02;
                const int32_t i03 = t / sr.ne02;
                const int32_t i11 = i02 % sr.ne11;
                const int32_t i12 = i03 % sr.ne12;
                const uint8_t * ip = ib + (size_t)i * (size_t)sr.nb10 + (size_t)i11 * (size_t)sr.nb11 + (size_t)i12 * (size_t)sr.nb12;
                int64_t row_idx = 0;
                if (sr.idx_is_i64) {
                    std::memcpy(&row_idx, ip, sizeof(int64_t));
                } else {
                    int32_t tmp32 = 0;
                    std::memcpy(&tmp32, ip, sizeof(int32_t));
                    row_idx = tmp32;
                }
                const uint8_t * src_p = sb + (size_t)i * (size_t)sr.nb01 + (size_t)i02 * (size_t)sr.nb02 + (size_t)i03 * (size_t)sr.nb03;
                uint8_t       * dst_p = db + (size_t)row_idx * (size_t)sr.nb1 + (size_t)i02 * (size_t)sr.nb2 + (size_t)i03 * (size_t)sr.nb3;
                if (sr.src_is_f16 == sr.dst_is_f16) {
                    std::memcpy(dst_p, src_p, s_rb);
                } else if (!sr.src_is_f16 && sr.dst_is_f16) {
                    /* F32 -> F16 (primary KV cache scatter path!) */
                    float    tmp_f[2048];
                    uint16_t tmp_h[2048];
                    std::vector<float>    dyn_f;
                    std::vector<uint16_t> dyn_h;
                    float    * pf = (sr.nc <= 2048) ? tmp_f : (dyn_f.resize(sr.nc), dyn_f.data());
                    uint16_t * ph = (sr.nc <= 2048) ? tmp_h : (dyn_h.resize(sr.nc), dyn_h.data());
                    std::memcpy(pf, src_p, s_rb);
                    int32_t j = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (; j + 8 <= sr.nc; j += 8) {
                        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(pf + j));
                        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(pf + j + 4));
                        vst1q_f16(reinterpret_cast<__fp16 *>(ph + j), vcombine_f16(h0, h1));
                    }
#endif
                    for (; j < sr.nc; j++) ph[j] = zy_f32_to_f16(pf[j]);
                    std::memcpy(dst_p, ph, d_rb);
                } else {
                    /* F16 -> F32 */
                    uint16_t tmp_h[2048];
                    float    tmp_f[2048];
                    std::vector<uint16_t> dyn_h;
                    std::vector<float>    dyn_f;
                    uint16_t * ph = (sr.nc <= 2048) ? tmp_h : (dyn_h.resize(sr.nc), dyn_h.data());
                    float    * pf = (sr.nc <= 2048) ? tmp_f : (dyn_f.resize(sr.nc), dyn_f.data());
                    std::memcpy(ph, src_p, s_rb);
                    int32_t j = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (; j + 8 <= sr.nc; j += 8) {
                        float16x8_t hv = vld1q_f16(reinterpret_cast<const __fp16 *>(ph + j));
                        vst1q_f32(pf + j,     vcvt_f32_f16(vget_low_f16(hv)));
                        vst1q_f32(pf + j + 4, vcvt_f32_f16(vget_high_f16(hv)));
                    }
#endif
                    for (; j < sr.nc; j++) pf[j] = zy_f16_to_f32(ph[j]);
                    std::memcpy(dst_p, pf, d_rb);
                }
            }
            cpu_read_barrier();
            act_cache_invalidate_buf(d, op->dst_buf);
            zy_ops_invalidate_x_cache(d->ops);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_SIGMOID_F32: {
            const size_t total = static_cast<size_t>(op->n);
            if (total <= 16384) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * hx = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
                if (d->stage_c.size() < total) d->stage_c.resize(total);
                fast_sigmoid_f32(hx, d->stage_c.data(), total);
                write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), total * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4u);
            zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4u);
            return from_zy(zy_op_sigmoid_f32(d->ops, &x, &y, op->n));
        }

        case ZHOUYI_OP_SCALE_F32: {
            const size_t total = static_cast<size_t>(op->n);
            if (total <= 16384) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * hx = read_buf_f32(d, op->src0_buf, op->src0_off, total, d->stage_a);
                if (d->stage_c.size() < total) d->stage_c.resize(total);
                fast_scale_f32(hx, d->stage_c.data(), total, op->eps, op->bias);
                write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), total * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, total * 4u);
            zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  total * 4u);
            return from_zy(zy_op_scale_f32(d->ops, &x, &y, op->n, op->eps, op->bias));
        }

        case ZHOUYI_OP_DSV4_HC_PRE_F32: {
            const int32_t n_embd = op->k;
            const int32_t hc     = op->n;
            const int32_t n_tok  = op->m;
            const bool    gated  = (op->n1 != 0);
            const size_t  x_cnt  = static_cast<size_t>(n_embd) * static_cast<size_t>(hc) * static_cast<size_t>(n_tok);
            const size_t  w_cnt  = gated ? x_cnt : (static_cast<size_t>(hc) * static_cast<size_t>(n_tok));
            const size_t  y_cnt  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_tok);
            if (n_tok <= 4) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * px = read_buf_f32(d, op->src0_buf, op->src0_off, x_cnt, d->stage_a);
                const float * pw = read_buf_f32(d, op->src1_buf, op->src1_off, w_cnt, d->stage_b);
                if (d->stage_c.size() < y_cnt) d->stage_c.resize(y_cnt);
                float * py = d->stage_c.data();
                const float sc = op->eps;
                for (int32_t it = 0; it < n_tok; it++) {
                    const float * xt = px + static_cast<size_t>(it) * static_cast<size_t>(hc) * static_cast<size_t>(n_embd);
                    float *       yo = py + static_cast<size_t>(it) * static_cast<size_t>(n_embd);
                    if (gated) {
                        const float * gt = pw + static_cast<size_t>(it) * static_cast<size_t>(hc) * static_cast<size_t>(n_embd);
                        int32_t i0 = 0;
#if defined(__aarch64__)
                        const float32x4_t vln2e = vdupq_n_f32(-1.4426950408889634f);
                        const float32x4_t vone  = vdupq_n_f32(1.0f);
                        const float32x4_t vsc   = vdupq_n_f32(sc);
                        for (; i0 + 4 <= n_embd; i0 += 4) {
                            float32x4_t acc = vdupq_n_f32(0.0f);
                            for (int32_t ih = 0; ih < hc; ih++) {
                                const size_t off = static_cast<size_t>(ih) * static_cast<size_t>(n_embd) + static_cast<size_t>(i0);
                                float32x4_t e = neon_exp2_f32(vmulq_f32(vld1q_f32(gt + off), vln2e));
                                acc = vaddq_f32(acc, vdivq_f32(vld1q_f32(xt + off), vaddq_f32(vone, e)));
                            }
                            vst1q_f32(yo + i0, vmulq_f32(acc, vsc));
                        }
#endif
                        for (; i0 < n_embd; i0++) {
                            float sum = 0.0f;
                            for (int32_t ih = 0; ih < hc; ih++) {
                                const size_t off = static_cast<size_t>(ih) * static_cast<size_t>(n_embd) + static_cast<size_t>(i0);
                                sum += xt[off] / (1.0f + std::exp(-gt[off]));
                            }
                            yo[i0] = sc * sum;
                        }
                    } else {
                        const float * wt = pw + static_cast<size_t>(it) * static_cast<size_t>(hc);
                        int32_t i0 = 0;
#if defined(__aarch64__)
                        const float32x4_t vsc = vdupq_n_f32(sc);
                        const float32x4_t vw0 = vdupq_n_f32(wt[0]);
                        for (; i0 + 4 <= n_embd; i0 += 4) {
                            float32x4_t acc = vmulq_f32(vld1q_f32(xt + i0), vw0);
                            for (int32_t ih = 1; ih < hc; ih++) {
                                acc = vfmaq_f32(acc, vld1q_f32(xt + static_cast<size_t>(ih) * static_cast<size_t>(n_embd) + i0), vdupq_n_f32(wt[ih]));
                            }
                            vst1q_f32(yo + i0, vmulq_f32(acc, vsc));
                        }
#endif
                        for (; i0 < n_embd; i0++) {
                            float sum = xt[i0] * wt[0];
                            for (int32_t ih = 1; ih < hc; ih++) sum += xt[static_cast<size_t>(ih) * static_cast<size_t>(n_embd) + i0] * wt[ih];
                            yo[i0] = sum * sc;
                        }
                    }
                }
                write_buf_thru(d, op->dst_buf, op->dst_off, py, y_cnt * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, x_cnt * 4u);
            zy_buf_t w = zy_buf_view(&op->src1_buf->buf, op->src1_off, w_cnt * 4u);
            zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  y_cnt * 4u);
            return from_zy(zy_op_dsv4_hc_pre_f32(d->ops, &x, &w, &y, op->k, op->n, op->m, op->eps, gated));
        }

        case ZHOUYI_OP_DSV4_HC_POST_F32: {
            const int32_t n_embd = op->k;
            const int32_t hc     = op->n;
            const int32_t n_tok  = op->m;
            const size_t  x_cnt  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_tok);
            const size_t  r_cnt  = static_cast<size_t>(n_embd) * static_cast<size_t>(hc) * static_cast<size_t>(n_tok);
            const size_t  p_cnt  = static_cast<size_t>(hc) * static_cast<size_t>(n_tok);
            if (n_tok <= 4 && p_cnt <= 64) {
                zy_ops_invalidate_x_cache(d->ops);
                const float * px = read_buf_f32(d, op->src0_buf, op->src0_off, x_cnt, d->stage_a);
                const float * pr = read_buf_f32(d, op->src1_buf, op->src1_off, r_cnt, d->stage_b);
                float p_local[64];
                const float * pp = p_local;
                if (const uint8_t * cp = act_cache_find(d, op->src2_buf, op->src2_off, p_cnt * 4u)) {
                    pp = reinterpret_cast<const float *>(cp);
                } else {
                    cpu_read_barrier();
                    std::memcpy(p_local, static_cast<const uint8_t *>(op->src2_buf->buf.va) + op->src2_off, p_cnt * 4u);
                }
                if (d->stage_c.size() < r_cnt) d->stage_c.resize(r_cnt);
                float * py = d->stage_c.data();
                for (int32_t it = 0; it < n_tok; it++) {
                    const float * xt = px + static_cast<size_t>(it) * static_cast<size_t>(n_embd);
                    const float * pt = pp + static_cast<size_t>(it) * static_cast<size_t>(hc);
                    for (int32_t ih = 0; ih < hc; ih++) {
                        const float p = pt[ih];
                        const float * rt = pr + (static_cast<size_t>(it) * static_cast<size_t>(hc) + static_cast<size_t>(ih)) * static_cast<size_t>(n_embd);
                        float *       yt = py + (static_cast<size_t>(it) * static_cast<size_t>(hc) + static_cast<size_t>(ih)) * static_cast<size_t>(n_embd);
                        int32_t i0 = 0;
#if defined(__aarch64__)
                        const float32x4_t vp = vdupq_n_f32(p);
                        for (; i0 + 16 <= n_embd; i0 += 16) {
                            vst1q_f32(yt + i0 +  0, vfmaq_f32(vld1q_f32(rt + i0 +  0), vld1q_f32(xt + i0 +  0), vp));
                            vst1q_f32(yt + i0 +  4, vfmaq_f32(vld1q_f32(rt + i0 +  4), vld1q_f32(xt + i0 +  4), vp));
                            vst1q_f32(yt + i0 +  8, vfmaq_f32(vld1q_f32(rt + i0 +  8), vld1q_f32(xt + i0 +  8), vp));
                            vst1q_f32(yt + i0 + 12, vfmaq_f32(vld1q_f32(rt + i0 + 12), vld1q_f32(xt + i0 + 12), vp));
                        }
#endif
                        for (; i0 < n_embd; i0++) yt[i0] = rt[i0] + xt[i0] * p;
                    }
                }
                write_buf_thru(d, op->dst_buf, op->dst_off, py, r_cnt * 4u);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            act_cache_clear(d);
            zy_buf_t x    = zy_buf_view(&op->src0_buf->buf, op->src0_off, x_cnt * 4u);
            zy_buf_t res  = zy_buf_view(&op->src1_buf->buf, op->src1_off, r_cnt * 4u);
            zy_buf_t post = zy_buf_view(&op->src2_buf->buf, op->src2_off, p_cnt * 4u);
            zy_buf_t y    = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  r_cnt * 4u);
            return from_zy(zy_op_dsv4_hc_post_f32(d->ops, &x, &res, &post, &y, op->k, op->n, op->m));
        }

        case ZHOUYI_OP_SOFTPLUS_F32: {
            const size_t cnt = static_cast<size_t>(op->n);
            zy_ops_invalidate_x_cache(d->ops);
            const float * px = read_buf_f32(d, op->src0_buf, op->src0_off, cnt, d->stage_a);
            if (d->stage_c.size() < cnt) d->stage_c.resize(cnt);
            float * py = d->stage_c.data();
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(cnt >= 8192)
#endif
            for (size_t i = 0; i < cnt; i++) {
                const float v = px[i];
                py[i] = (v > 20.0f) ? v : std::log1p(std::exp(v));
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, py, cnt * 4u);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_L2_NORM_F32: {
            const auto & l = op->l2_norm;
            const int64_t nrows = static_cast<int64_t>(l.ne1) * l.ne2 * l.ne3;
            if (!d->is_sim && nrows > 64) {
                act_cache_clear(d);
                const size_t src_span = static_cast<size_t>(l.ne0) * 4u +
                                        static_cast<size_t>(l.ne1 - 1) * l.nb01 +
                                        static_cast<size_t>(l.ne2 - 1) * l.nb02 +
                                        static_cast<size_t>(l.ne3 - 1) * l.nb03;
                const size_t dst_span = static_cast<size_t>(l.ne0) * 4u +
                                        static_cast<size_t>(l.ne1 - 1) * l.nb1 +
                                        static_cast<size_t>(l.ne2 - 1) * l.nb2 +
                                        static_cast<size_t>(l.ne3 - 1) * l.nb3;
                zy_buf_t x = zy_buf_view(&op->src0_buf->buf, op->src0_off, src_span);
                zy_buf_t y = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  dst_span);
                zy_status_t st = zy_op_l2_norm_f32(d->ops, &x, &y,
                                                   l.ne0, l.ne1, l.ne2, l.ne3,
                                                   l.nb01, l.nb02, l.nb03,
                                                   l.nb1, l.nb2, l.nb3, l.eps);
                if (st == ZY_OK) return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
            }
            /* Fast multi-threaded CPU NEON path (Decode, sim, or unaligned strides) */
            zy_ops_invalidate_x_cache(d->ops);
            const size_t src_span = static_cast<size_t>(l.ne0) * 4u +
                                    static_cast<size_t>(l.ne1 - 1) * l.nb01 +
                                    static_cast<size_t>(l.ne2 - 1) * l.nb02 +
                                    static_cast<size_t>(l.ne3 - 1) * l.nb03;
            const size_t dst_span = static_cast<size_t>(l.ne0) * 4u +
                                    static_cast<size_t>(l.ne1 - 1) * l.nb1 +
                                    static_cast<size_t>(l.ne2 - 1) * l.nb2 +
                                    static_cast<size_t>(l.ne3 - 1) * l.nb3;
            const uint8_t * sb = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
            if (const uint8_t * cp = act_cache_find(d, op->src0_buf, op->src0_off, src_span)) {
                sb = cp;
            } else {
                const size_t nf = (src_span + 3u) / 4u;
                if (d->stage_a.size() < nf) d->stage_a.resize(nf);
                cpu_read_barrier();
                std::memcpy(d->stage_a.data(), sb, src_span);
                sb = reinterpret_cast<const uint8_t *>(d->stage_a.data());
            }
            const bool dst_contig = (l.nb1 == l.ne0 * 4 && l.nb2 == l.ne1 * l.nb1 && l.nb3 == l.ne2 * l.nb2);
            uint8_t * db = static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off;
            if (dst_contig) {
                if (d->stage_c.size() < static_cast<size_t>(nrows) * l.ne0) {
                    d->stage_c.resize(static_cast<size_t>(nrows) * l.ne0);
                }
                db = reinterpret_cast<uint8_t *>(d->stage_c.data());
            }
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(nrows >= 128)
#endif
            for (int64_t r = 0; r < nrows; r++) {
                const int32_t i1 = static_cast<int32_t>(r % l.ne1);
                const int64_t t  = r / l.ne1;
                const int32_t i2 = static_cast<int32_t>(t % l.ne2);
                const int32_t i3 = static_cast<int32_t>(t / l.ne2);
                const float * px = reinterpret_cast<const float *>(sb + (size_t)i1 * l.nb01 + (size_t)i2 * l.nb02 + (size_t)i3 * l.nb03);
                float       * py = reinterpret_cast<float *>(db + (size_t)i1 * l.nb1  + (size_t)i2 * l.nb2  + (size_t)i3 * l.nb3);
                float sum = 0.0f;
                int32_t j = 0;
#if defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                for (; j + 8 <= l.ne0; j += 8) {
                    float32x4_t a0 = vld1q_f32(px + j + 0);
                    float32x4_t a1 = vld1q_f32(px + j + 4);
                    v0 = vfmaq_f32(v0, a0, a0);
                    v1 = vfmaq_f32(v1, a1, a1);
                }
                sum = vaddvq_f32(vaddq_f32(v0, v1));
#endif
                for (; j < l.ne0; j++) sum += px[j] * px[j];
                float denom = std::sqrt(sum);
                if (denom < l.eps) denom = l.eps;
                const float sc = 1.0f / denom;
                j = 0;
#if defined(__aarch64__)
                float32x4_t vsc = vdupq_n_f32(sc);
                for (; j + 8 <= l.ne0; j += 8) {
                    vst1q_f32(py + j + 0, vmulq_f32(vld1q_f32(px + j + 0), vsc));
                    vst1q_f32(py + j + 4, vmulq_f32(vld1q_f32(px + j + 4), vsc));
                }
#endif
                for (; j < l.ne0; j++) py[j] = px[j] * sc;
            }
            if (dst_contig) {
                write_buf_thru(d, op->dst_buf, op->dst_off, db, dst_span);
            } else {
                act_cache_invalidate(d, op->dst_buf, op->dst_off, dst_span);
                cpu_read_barrier();
            }
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_SSM_CONV_F32: {
            const int32_t nc  = op->k;
            const int32_t ncs = op->n1;
            const int32_t nr  = op->n;
            const int32_t n_t = op->m;
            const int32_t n_s = op->n2;
            const size_t  s0_cnt = static_cast<size_t>(ncs) * nr * n_s;
            const size_t  s1_cnt = static_cast<size_t>(nc) * nr;
            const size_t  y_cnt  = static_cast<size_t>(nr) * n_t * n_s;
            if (!d->is_sim && n_t > 4) {
                act_cache_clear(d);
                zy_buf_t s0 = zy_buf_view(&op->src0_buf->buf, op->src0_off, s0_cnt * 4u);
                zy_buf_t s1 = zy_buf_view(&op->src1_buf->buf, op->src1_off, s1_cnt * 4u);
                zy_buf_t y  = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  y_cnt * 4u);
                zy_status_t st = zy_op_ssm_conv_f32(d->ops, &s0, &s1, &y, nc, ncs, nr, n_t, n_s);
                if (st == ZY_OK) return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
            }
            zy_ops_invalidate_x_cache(d->ops);
            const float * ps0 = read_buf_f32(d, op->src0_buf, op->src0_off, s0_cnt, d->stage_a);
            const float * ps1 = read_buf_f32(d, op->src1_buf, op->src1_off, s1_cnt, d->stage_b);
            if (d->stage_c.size() < y_cnt) d->stage_c.resize(y_cnt);
            float * py = d->stage_c.data();
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(nr * n_t * n_s >= 4096)
#endif
            for (int32_t i1 = 0; i1 < nr; i1++) {
                const float * c = ps1 + static_cast<size_t>(i1) * nc;
                for (int32_t i3 = 0; i3 < n_s; i3++) {
                    const float * s_row = ps0 + (static_cast<size_t>(i3) * nr + i1) * ncs;
                    if (nc == 4) {
                        const float w0 = c[0], w1 = c[1], w2 = c[2], w3 = c[3];
                        for (int32_t i2 = 0; i2 < n_t; i2++) {
                            const float * s = s_row + i2;
                            py[(static_cast<size_t>(i3) * n_t + i2) * nr + i1] =
                                s[0] * w0 + s[1] * w1 + s[2] * w2 + s[3] * w3;
                        }
                    } else {
                        for (int32_t i2 = 0; i2 < n_t; i2++) {
                            const float * s = s_row + i2;
                            float sum = 0.0f;
                            for (int32_t i0 = 0; i0 < nc; i0++) sum += s[i0] * c[i0];
                            py[(static_cast<size_t>(i3) * n_t + i2) * nr + i1] = sum;
                        }
                    }
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, py, y_cnt * 4u);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_GATED_DELTA_NET_F32: {
            const auto & g = op->gdn;
            zy_gdn_params_t p = {};
            p.S_v       = g.S_v;
            p.H         = g.H;
            p.H_q       = g.H_q;
            p.H_k       = g.H_k;
            p.n_tokens  = g.n_tokens;
            p.n_seqs    = g.n_seqs;
            p.rq3       = g.rq3;
            p.rk3       = g.rk3;
            p.kda       = g.kda;
            p.nbq1      = g.nbq1; p.nbq2 = g.nbq2; p.nbq3 = g.nbq3;
            p.nbk1      = g.nbk1; p.nbk2 = g.nbk2; p.nbk3 = g.nbk3;
            p.nbv1      = g.nbv1; p.nbv2 = g.nbv2; p.nbv3 = g.nbv3;
            p.nbg1      = g.nbg1; p.nbg2 = g.nbg2; p.nbg3 = g.nbg3;
            p.nbb1      = g.nbb1; p.nbb2 = g.nbb2; p.nbb3 = g.nbb3;
            p.s_seq_str = g.s_seq_str;
            p.scale     = g.scale;

            const size_t dst_bytes = (static_cast<size_t>(g.S_v) * g.H * g.n_tokens * g.n_seqs +
                                      static_cast<size_t>(g.S_v) * g.S_v * g.H * g.n_seqs) * 4u;
            if (!d->is_sim) {
                act_cache_clear(d);
                zy_buf_t bq   = zy_buf_view(&op->src0_buf->buf, op->src0_off, op->src0_buf->buf.map_bytes - op->src0_off);
                zy_buf_t bk   = zy_buf_view(&op->src1_buf->buf, op->src1_off, op->src1_buf->buf.map_bytes - op->src1_off);
                zy_buf_t bv   = zy_buf_view(&op->src2_buf->buf, op->src2_off, op->src2_buf->buf.map_bytes - op->src2_off);
                zy_buf_t bg   = zy_buf_view(&op->src3_buf->buf, op->src3_off, op->src3_buf->buf.map_bytes - op->src3_off);
                zy_buf_t bb   = zy_buf_view(&op->src4_buf->buf, op->src4_off, op->src4_buf->buf.map_bytes - op->src4_off);
                zy_buf_t bsin = zy_buf_view(&op->src5_buf->buf, op->src5_off, op->src5_buf->buf.map_bytes - op->src5_off);
                zy_buf_t bdst = zy_buf_view(&op->dst_buf->buf,  op->dst_off,  dst_bytes);
                zy_status_t st = zy_op_gated_delta_net_f32(d->ops, &bq, &bk, &bv, &bg, &bb, &bsin, &bdst, &p);
                if (st == ZY_OK) return ZHOUYI_PLUGIN_STATUS_SUCCESS;
                if (st != ZY_ERR_UNSUPPORTED) return from_zy(st);
            }

            /* Fast OpenMP + NEON CPU fallback (sim or unaligned / small S_v tests) */
            zy_ops_invalidate_x_cache(d->ops);
            cpu_read_barrier();
            const uint8_t * qb = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
            const uint8_t * kb = static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off;
            const uint8_t * vb = static_cast<const uint8_t *>(op->src2_buf->buf.va) + op->src2_off;
            const uint8_t * gb = static_cast<const uint8_t *>(op->src3_buf->buf.va) + op->src3_off;
            const uint8_t * bb = static_cast<const uint8_t *>(op->src4_buf->buf.va) + op->src4_off;
            const uint8_t * sb = static_cast<const uint8_t *>(op->src5_buf->buf.va) + op->src5_off;
            if (d->stage_c.size() < dst_bytes / 4u) d->stage_c.resize(dst_bytes / 4u);
            float * attn_out  = d->stage_c.data();
            float * state_out = attn_out + static_cast<size_t>(g.S_v) * g.H * g.n_tokens * g.n_seqs;
            const int32_t total_hs = g.n_seqs * g.H;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(total_hs >= 4)
#endif
            for (int32_t ir = 0; ir < total_hs; ir++) {
                const int32_t iv1 = ir % g.H;
                const int32_t iv3 = ir / g.H;
                const int32_t iq1 = iv1 % g.H_q;
                const int32_t ik1 = iv1 % g.H_k;
                const int32_t iq3 = iv3 / g.rq3;
                const int32_t ik3 = iv3 / g.rk3;
                float * so = state_out + static_cast<size_t>(ir) * g.S_v * g.S_v;
                const float * si = reinterpret_cast<const float *>(sb + (size_t)iv3 * g.s_seq_str + (size_t)iv1 * g.S_v * g.S_v * 4u);
                std::memcpy(so, si, static_cast<size_t>(g.S_v) * g.S_v * sizeof(float));
                float decay[512];
                float * ad = attn_out + (static_cast<size_t>(iv3) * g.n_tokens * g.H + iv1) * g.S_v;
                for (int32_t t = 0; t < g.n_tokens; t++) {
                    const float * q_d = reinterpret_cast<const float *>(qb + (size_t)iq3 * g.nbq3 + (size_t)t * g.nbq2 + (size_t)iq1 * g.nbq1);
                    const float * k_d = reinterpret_cast<const float *>(kb + (size_t)ik3 * g.nbk3 + (size_t)t * g.nbk2 + (size_t)ik1 * g.nbk1);
                    const float * v_d = reinterpret_cast<const float *>(vb + (size_t)iv3 * g.nbv3 + (size_t)t * g.nbv2 + (size_t)iv1 * g.nbv1);
                    const float * g_d = reinterpret_cast<const float *>(gb + (size_t)iv3 * g.nbg3 + (size_t)t * g.nbg2 + (size_t)iv1 * g.nbg1);
                    const float beta_val = *reinterpret_cast<const float *>(bb + (size_t)iv3 * g.nbb3 + (size_t)t * g.nbb2 + (size_t)iv1 * g.nbb1);
                    if (g.kda) {
                        for (int32_t i = 0; i < g.S_v; i++) decay[i] = std::exp(g_d[i]);
                    }
                    const float dec = g.kda ? 1.0f : std::exp(g_d[0]);
                    for (int32_t j = 0; j < g.S_v; j++) {
                        float * sr = so + static_cast<size_t>(j) * g.S_v;
                        float dk = 0.0f;
                        int32_t i = 0;
#if defined(__aarch64__)
                        float32x4_t vdk = vdupq_n_f32(0.0f);
                        if (g.kda) {
                            for (; i + 4 <= g.S_v; i += 4) {
                                float32x4_t vs = vmulq_f32(vld1q_f32(sr + i), vld1q_f32(decay + i));
                                vst1q_f32(sr + i, vs);
                                vdk = vfmaq_f32(vdk, vs, vld1q_f32(k_d + i));
                            }
                        } else {
                            float32x4_t vd = vdupq_n_f32(dec);
                            for (; i + 4 <= g.S_v; i += 4) {
                                float32x4_t vs = vmulq_f32(vld1q_f32(sr + i), vd);
                                vst1q_f32(sr + i, vs);
                                vdk = vfmaq_f32(vdk, vs, vld1q_f32(k_d + i));
                            }
                        }
                        dk = vaddvq_f32(vdk);
#endif
                        for (; i < g.S_v; i++) {
                            float sv = sr[i] * (g.kda ? decay[i] : dec);
                            sr[i] = sv;
                            dk += sv * k_d[i];
                        }
                        const float dj = (v_d[j] - dk) * beta_val;
                        float dq = 0.0f;
                        i = 0;
#if defined(__aarch64__)
                        float32x4_t vdq = vdupq_n_f32(0.0f);
                        float32x4_t vdj = vdupq_n_f32(dj);
                        for (; i + 4 <= g.S_v; i += 4) {
                            float32x4_t vs = vfmaq_f32(vld1q_f32(sr + i), vdj, vld1q_f32(k_d + i));
                            vst1q_f32(sr + i, vs);
                            vdq = vfmaq_f32(vdq, vs, vld1q_f32(q_d + i));
                        }
                        dq = vaddvq_f32(vdq);
#endif
                        for (; i < g.S_v; i++) {
                            float sv = sr[i] + dj * k_d[i];
                            sr[i] = sv;
                            dq += sv * q_d[i];
                        }
                        ad[j] = dq * g.scale;
                    }
                    ad += g.S_v * g.H;
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_c.data(), dst_bytes);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_FILL: {
            const auto & l = op->l2_norm;
            const bool is_f16 = (op->n1 != 0);
            const size_t elem_sz = is_f16 ? 2u : 4u;
            const size_t dst_span = static_cast<size_t>(l.ne0) * elem_sz +
                                    static_cast<size_t>(l.ne1 - 1) * l.nb1 +
                                    static_cast<size_t>(l.ne2 - 1) * l.nb2 +
                                    static_cast<size_t>(l.ne3 - 1) * l.nb3;
            zy_ops_invalidate_x_cache(d->ops);
            act_cache_invalidate(d, op->dst_buf, op->dst_off, dst_span);
            uint8_t * db = static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off;
            const bool is_zero = (l.eps == 0.0f);
            const bool contig = (l.nb1 == static_cast<int32_t>(l.ne0 * elem_sz) &&
                                 l.nb2 == l.ne1 * l.nb1 && l.nb3 == l.ne2 * l.nb2);
            if (is_zero && contig) {
                std::memset(db, 0, dst_span);
            } else if (is_f16) {
                const uint16_t val = zy_f32_to_f16(l.eps);
                for (int32_t i3 = 0; i3 < l.ne3; i3++) {
                    for (int32_t i2 = 0; i2 < l.ne2; i2++) {
                        for (int32_t i1 = 0; i1 < l.ne1; i1++) {
                            uint16_t * p = reinterpret_cast<uint16_t *>(db + (size_t)i3 * l.nb3 + (size_t)i2 * l.nb2 + (size_t)i1 * l.nb1);
                            if (is_zero) std::memset(p, 0, static_cast<size_t>(l.ne0) * 2u);
                            else for (int32_t i0 = 0; i0 < l.ne0; i0++) p[i0] = val;
                        }
                    }
                }
            } else {
                const float val = l.eps;
                for (int32_t i3 = 0; i3 < l.ne3; i3++) {
                    for (int32_t i2 = 0; i2 < l.ne2; i2++) {
                        for (int32_t i1 = 0; i1 < l.ne1; i1++) {
                            float * p = reinterpret_cast<float *>(db + (size_t)i3 * l.nb3 + (size_t)i2 * l.nb2 + (size_t)i1 * l.nb1);
                            if (is_zero) std::memset(p, 0, static_cast<size_t>(l.ne0) * 4u);
                            else for (int32_t i0 = 0; i0 < l.ne0; i0++) p[i0] = val;
                        }
                    }
                }
            }
            cpu_read_barrier();
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_CPY: {
            const auto & c = op->cpy;
            const size_t s_es = (c.src_type == 1) ? 2u : 4u;
            const size_t d_es = (c.dst_type == 1) ? 2u : 4u;
            const size_t n_el = static_cast<size_t>(c.sne[0]) * c.sne[1] * c.sne[2] * c.sne[3];
            const size_t s_span = static_cast<size_t>(c.sne[0] - 1) * c.snb[0] +
                                  static_cast<size_t>(c.sne[1] - 1) * c.snb[1] +
                                  static_cast<size_t>(c.sne[2] - 1) * c.snb[2] +
                                  static_cast<size_t>(c.sne[3] - 1) * c.snb[3] + s_es;
            const size_t d_span = static_cast<size_t>(c.dne[0] - 1) * c.dnb[0] +
                                  static_cast<size_t>(c.dne[1] - 1) * c.dnb[1] +
                                  static_cast<size_t>(c.dne[2] - 1) * c.dnb[2] +
                                  static_cast<size_t>(c.dne[3] - 1) * c.dnb[3] + d_es;
            const bool s_contig = (c.snb[0] == static_cast<int32_t>(s_es) &&
                                   c.snb[1] == c.sne[0] * c.snb[0] &&
                                   c.snb[2] == c.sne[1] * c.snb[1] &&
                                   c.snb[3] == c.sne[2] * c.snb[2]);
            const bool d_contig = (c.dnb[0] == static_cast<int32_t>(d_es) &&
                                   c.dnb[1] == c.dne[0] * c.dnb[0] &&
                                   c.dnb[2] == c.dne[1] * c.dnb[1] &&
                                   c.dnb[3] == c.dne[2] * c.dnb[2]);
            zy_ops_invalidate_x_cache(d->ops);
            const uint8_t * sb = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
            if (const uint8_t * cp = act_cache_find(d, op->src0_buf, op->src0_off, s_span)) {
                sb = cp;
            } else {
                cpu_read_barrier();
            }
            uint8_t * db = static_cast<uint8_t *>(op->dst_buf->buf.va) + op->dst_off;
            if (s_contig && d_contig && c.src_type == c.dst_type) {
                if (n_el * d_es <= zhouyi_plugin_device::kActCacheMaxBytes) {
                    if (d->stage_a.size() * 4u < n_el * d_es) d->stage_a.resize((n_el * d_es + 3u) / 4u);
                    std::memcpy(d->stage_a.data(), sb, n_el * d_es);
                    write_buf_thru(d, op->dst_buf, op->dst_off, d->stage_a.data(), n_el * d_es);
                } else {
                    act_cache_invalidate(d, op->dst_buf, op->dst_off, n_el * d_es);
                    std::memcpy(db, sb, n_el * d_es);
                    cpu_read_barrier();
                }
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            /* Stage src to cached RAM if strided on Normal-NC */
            if (sb == static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off && s_span <= 32u * 1024u * 1024u) {
                if (d->stage_a.size() * 4u < s_span) d->stage_a.resize((s_span + 3u) / 4u);
                std::memcpy(d->stage_a.data(), sb, s_span);
                sb = reinterpret_cast<const uint8_t *>(d->stage_a.data());
            }
            if (d_contig) {
                if (d->stage_c.size() * 4u < n_el * d_es) d->stage_c.resize((n_el * d_es + 3u) / 4u);
                uint8_t * out_p = reinterpret_cast<uint8_t *>(d->stage_c.data());
                const int64_t n_rows = static_cast<int64_t>(c.sne[1]) * c.sne[2] * c.sne[3];
                const int32_t ne0 = c.sne[0];
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(n_rows >= 256)
#endif
                for (int64_t r = 0; r < n_rows; r++) {
                    const int32_t i1 = static_cast<int32_t>(r % c.sne[1]);
                    const int64_t t  = r / c.sne[1];
                    const int32_t i2 = static_cast<int32_t>(t % c.sne[2]);
                    const int32_t i3 = static_cast<int32_t>(t / c.sne[2]);
                    const uint8_t * sr = sb + (size_t)i1 * c.snb[1] + (size_t)i2 * c.snb[2] + (size_t)i3 * c.snb[3];
                    uint8_t * dr = out_p + static_cast<size_t>(r) * ne0 * d_es;
                    if (c.snb[0] == static_cast<int32_t>(s_es) && c.src_type == c.dst_type) {
                        std::memcpy(dr, sr, static_cast<size_t>(ne0) * d_es);
                    } else {
                        for (int32_t i0 = 0; i0 < ne0; i0++) {
                            const uint8_t * sp = sr + (size_t)i0 * c.snb[0];
                            if (c.src_type == c.dst_type) {
                                std::memcpy(dr + (size_t)i0 * d_es, sp, d_es);
                            } else if (c.src_type == 0 && c.dst_type == 1) {
                                float v; std::memcpy(&v, sp, 4);
                                reinterpret_cast<uint16_t *>(dr)[i0] = zy_f32_to_f16(v);
                            } else if (c.src_type == 1 && c.dst_type == 0) {
                                uint16_t h; std::memcpy(&h, sp, 2);
                                reinterpret_cast<float *>(dr)[i0] = zy_f16_to_f32(h);
                            }
                        }
                    }
                }
                write_buf_thru(d, op->dst_buf, op->dst_off, out_p, n_el * d_es);
                return ZHOUYI_PLUGIN_STATUS_SUCCESS;
            }
            /* General strided dst: element-by-element linear index mapping */
            act_cache_invalidate(d, op->dst_buf, op->dst_off, d_span);
            const int64_t s12 = static_cast<int64_t>(c.sne[0]) * c.sne[1];
            const int64_t s123 = s12 * c.sne[2];
            const int64_t d12 = static_cast<int64_t>(c.dne[0]) * c.dne[1];
            const int64_t d123 = d12 * c.dne[2];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_el >= 16384)
#endif
            for (size_t idx = 0; idx < n_el; idx++) {
                const int32_t si3 = static_cast<int32_t>(idx / s123);
                const int64_t sr3 = static_cast<int64_t>(idx % s123);
                const int32_t si2 = static_cast<int32_t>(sr3 / s12);
                const int64_t sr2 = sr3 % s12;
                const int32_t si1 = static_cast<int32_t>(sr2 / c.sne[0]);
                const int32_t si0 = static_cast<int32_t>(sr2 % c.sne[0]);

                const int32_t di3 = static_cast<int32_t>(idx / d123);
                const int64_t dr3 = static_cast<int64_t>(idx % d123);
                const int32_t di2 = static_cast<int32_t>(dr3 / d12);
                const int64_t dr2 = dr3 % d12;
                const int32_t di1 = static_cast<int32_t>(dr2 / c.dne[0]);
                const int32_t di0 = static_cast<int32_t>(dr2 % c.dne[0]);

                const uint8_t * sp = sb + (size_t)si0 * c.snb[0] + (size_t)si1 * c.snb[1] + (size_t)si2 * c.snb[2] + (size_t)si3 * c.snb[3];
                uint8_t * dp = db + (size_t)di0 * c.dnb[0] + (size_t)di1 * c.dnb[1] + (size_t)di2 * c.dnb[2] + (size_t)di3 * c.dnb[3];
                if (c.src_type == c.dst_type) {
                    std::memcpy(dp, sp, d_es);
                } else if (c.src_type == 0 && c.dst_type == 1) {
                    float v; std::memcpy(&v, sp, 4);
                    uint16_t h = zy_f32_to_f16(v);
                    std::memcpy(dp, &h, 2);
                } else if (c.src_type == 1 && c.dst_type == 0) {
                    uint16_t h; std::memcpy(&h, sp, 2);
                    float v = zy_f16_to_f32(h);
                    std::memcpy(dp, &v, 4);
                }
            }
            cpu_read_barrier();
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        case ZHOUYI_OP_CONCAT: {
            const auto & c = op->cpy;
            const size_t es = (c.dst_type == 1) ? 2u : 4u;
            const size_t s0_span = static_cast<size_t>(c.sne[0] - 1) * c.snb[0] +
                                   static_cast<size_t>(c.sne[1] - 1) * c.snb[1] +
                                   static_cast<size_t>(c.sne[2] - 1) * c.snb[2] +
                                   static_cast<size_t>(c.sne[3] - 1) * c.snb[3] + es;
            const size_t s1_span = static_cast<size_t>(c.s1ne[0] - 1) * c.s1nb[0] +
                                   static_cast<size_t>(c.s1ne[1] - 1) * c.s1nb[1] +
                                   static_cast<size_t>(c.s1ne[2] - 1) * c.s1nb[2] +
                                   static_cast<size_t>(c.s1ne[3] - 1) * c.s1nb[3] + es;
            const size_t n_el = static_cast<size_t>(c.dne[0]) * c.dne[1] * c.dne[2] * c.dne[3];
            zy_ops_invalidate_x_cache(d->ops);
            const uint8_t * b0 = static_cast<const uint8_t *>(op->src0_buf->buf.va) + op->src0_off;
            if (const uint8_t * cp = act_cache_find(d, op->src0_buf, op->src0_off, s0_span)) {
                b0 = cp;
            } else {
                if (d->stage_a.size() * 4u < s0_span) d->stage_a.resize((s0_span + 3u) / 4u);
                cpu_read_barrier();
                std::memcpy(d->stage_a.data(), b0, s0_span);
                b0 = reinterpret_cast<const uint8_t *>(d->stage_a.data());
            }
            const uint8_t * b1 = static_cast<const uint8_t *>(op->src1_buf->buf.va) + op->src1_off;
            if (const uint8_t * cp = act_cache_find(d, op->src1_buf, op->src1_off, s1_span)) {
                b1 = cp;
            } else {
                if (d->stage_b.size() * 4u < s1_span) d->stage_b.resize((s1_span + 3u) / 4u);
                cpu_read_barrier();
                std::memcpy(d->stage_b.data(), b1, s1_span);
                b1 = reinterpret_cast<const uint8_t *>(d->stage_b.data());
            }
            if (d->stage_c.size() * 4u < n_el * es) d->stage_c.resize((n_el * es + 3u) / 4u);
            uint8_t * out_p = reinterpret_cast<uint8_t *>(d->stage_c.data());
            const int32_t dim = c.concat_dim;
            const int64_t n_rows = static_cast<int64_t>(c.dne[1]) * c.dne[2] * c.dne[3];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_rows >= 256)
#endif
            for (int64_t r = 0; r < n_rows; r++) {
                const int32_t i1 = static_cast<int32_t>(r % c.dne[1]);
                const int64_t t  = r / c.dne[1];
                const int32_t i2 = static_cast<int32_t>(t % c.dne[2]);
                const int32_t i3 = static_cast<int32_t>(t / c.dne[2]);
                uint8_t * dr = out_p + (size_t)i1 * c.dnb[1] + (size_t)i2 * c.dnb[2] + (size_t)i3 * c.dnb[3];
                if (dim == 0) {
                    const uint8_t * p0 = b0 + (size_t)i1 * c.snb[1]  + (size_t)i2 * c.snb[2]  + (size_t)i3 * c.snb[3];
                    const uint8_t * p1 = b1 + (size_t)i1 * c.s1nb[1] + (size_t)i2 * c.s1nb[2] + (size_t)i3 * c.s1nb[3];
                    if (c.snb[0] == static_cast<int32_t>(es)) {
                        std::memcpy(dr, p0, static_cast<size_t>(c.sne[0]) * es);
                    } else {
                        for (int32_t i0 = 0; i0 < c.sne[0]; i0++) std::memcpy(dr + i0 * es, p0 + (size_t)i0 * c.snb[0], es);
                    }
                    uint8_t * dr1 = dr + static_cast<size_t>(c.sne[0]) * es;
                    if (c.s1nb[0] == static_cast<int32_t>(es)) {
                        std::memcpy(dr1, p1, static_cast<size_t>(c.s1ne[0]) * es);
                    } else {
                        for (int32_t i0 = 0; i0 < c.s1ne[0]; i0++) std::memcpy(dr1 + i0 * es, p1 + (size_t)i0 * c.s1nb[0], es);
                    }
                } else {
                    const bool in0 = (dim == 1) ? (i1 < c.sne[1]) : ((dim == 2) ? (i2 < c.sne[2]) : (i3 < c.sne[3]));
                    const int32_t j1 = (dim == 1 && !in0) ? (i1 - c.sne[1]) : i1;
                    const int32_t j2 = (dim == 2 && !in0) ? (i2 - c.sne[2]) : i2;
                    const int32_t j3 = (dim == 3 && !in0) ? (i3 - c.sne[3]) : i3;
                    const uint8_t * ps = in0
                        ? (b0 + (size_t)j1 * c.snb[1]  + (size_t)j2 * c.snb[2]  + (size_t)j3 * c.snb[3])
                        : (b1 + (size_t)j1 * c.s1nb[1] + (size_t)j2 * c.s1nb[2] + (size_t)j3 * c.s1nb[3]);
                    const int32_t sb0 = in0 ? c.snb[0] : c.s1nb[0];
                    if (sb0 == static_cast<int32_t>(es)) {
                        std::memcpy(dr, ps, static_cast<size_t>(c.dne[0]) * es);
                    } else {
                        for (int32_t i0 = 0; i0 < c.dne[0]; i0++) std::memcpy(dr + i0 * es, ps + (size_t)i0 * sb0, es);
                    }
                }
            }
            write_buf_thru(d, op->dst_buf, op->dst_off, out_p, n_el * es);
            return ZHOUYI_PLUGIN_STATUS_SUCCESS;
        }

        default:
            return ZHOUYI_PLUGIN_STATUS_UNSUPPORTED;
    }
}

const zhouyi_plugin_v1 k_plugin = {
    /* .api_version         = */ FLAGOS_ZHOUYI_PLUGIN_API_VERSION,
    /* .struct_size         = */ sizeof(zhouyi_plugin_v1),
    /* .device_count        = */ pl_device_count,
    /* .device_open         = */ pl_device_open,
    /* .device_close        = */ pl_device_close,
    /* .device_info         = */ pl_device_info,
    /* .device_memory       = */ pl_device_memory,
    /* .buffer_alloc        = */ pl_buffer_alloc,
    /* .buffer_alloc_weight = */ pl_buffer_alloc_weight,
    /* .buffer_free         = */ pl_buffer_free,
    /* .buffer_base         = */ pl_buffer_base,
    /* .buffer_clear        = */ pl_buffer_clear,
    /* .mem_write           = */ pl_mem_write,
    /* .mem_read            = */ pl_mem_read,
    /* .mem_fill            = */ pl_mem_fill,
    /* .mem_copy_d2d        = */ pl_mem_copy_d2d,
    /* .packed_q8_0_bytes   = */ pl_packed_q8_0_bytes,
    /* .packed_q4_0_bytes   = */ pl_packed_q4_0_bytes,
    /* .packed_q4_k_bytes   = */ pl_packed_q4_k_bytes,
    /* .packed_q6_k_bytes   = */ pl_packed_q6_k_bytes,
    /* .pack_q8_0_from_ggml = */ pl_pack_q8_0_from_ggml,
    /* .unpack_q8_0_to_ggml = */ pl_unpack_q8_0_to_ggml,
    /* .pack_q4_0_from_ggml = */ pl_pack_q4_0_from_ggml,
    /* .unpack_q4_0_to_ggml = */ pl_unpack_q4_0_to_ggml,
    /* .pack_q4_k_from_ggml = */ pl_pack_q4_k_from_ggml,
    /* .unpack_q4_k_to_ggml = */ pl_unpack_q4_k_to_ggml,
    /* .pack_q6_k_from_ggml = */ pl_pack_q6_k_from_ggml,
    /* .unpack_q6_k_to_ggml = */ pl_unpack_q6_k_to_ggml,
    /* .pack_q4_1_from_ggml = */ pl_pack_q4_1_from_ggml,
    /* .unpack_q4_1_to_ggml = */ pl_unpack_q4_1_to_ggml,
    /* .pack_bf16_from_ggml = */ pl_pack_bf16_from_ggml,
    /* .unpack_bf16_to_ggml = */ pl_unpack_bf16_to_ggml,
    /* .pack_q4_0_from_q8_0 = */ pl_pack_q4_0_from_q8_0,
    /* .unpack_q4_0_to_q8_0 = */ pl_unpack_q4_0_to_q8_0,
    /* .pack_q5_k_from_ggml = */ pl_pack_q5_k_from_ggml,
    /* .unpack_q5_k_to_ggml = */ pl_unpack_q5_k_to_ggml,
    /* .stream_create       = */ pl_stream_create,
    /* .stream_destroy      = */ pl_stream_destroy,
    /* .stream_synchronize  = */ pl_stream_synchronize,
    /* .execute_op          = */ pl_execute_op,
};

}  // namespace

extern "C" FLAGOS_ZHOUYI_PLUGIN_EXPORT const zhouyi_plugin_v1 * flagos_zhouyi_plugin_v1(void) {
    return &k_plugin;
}
