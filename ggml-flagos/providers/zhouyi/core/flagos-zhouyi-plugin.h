#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLAGOS_ZHOUYI_PLUGIN_API_VERSION 1u
#define FLAGOS_ZHOUYI_PLUGIN_ENTRY       "flagos_zhouyi_plugin_v1"

#if defined(_WIN32)
#    define FLAGOS_ZHOUYI_PLUGIN_EXPORT __declspec(dllexport)
#else
#    define FLAGOS_ZHOUYI_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

enum zhouyi_plugin_status {
    ZHOUYI_PLUGIN_STATUS_SUCCESS          = 0,
    ZHOUYI_PLUGIN_STATUS_FAILED           = 1,
    ZHOUYI_PLUGIN_STATUS_UNSUPPORTED      = 2,
    ZHOUYI_PLUGIN_STATUS_ALLOC_FAILED     = 3,
    ZHOUYI_PLUGIN_STATUS_INVALID_ARGUMENT = 4,
};

enum zhouyi_op_kind {
    ZHOUYI_OP_ADD_F32               = 0,
    ZHOUYI_OP_MUL_F32               = 1,
    ZHOUYI_OP_SILU_F32              = 2,
    ZHOUYI_OP_SWIGLU_F32            = 3, /* fused silu(src0) * src1 */
    ZHOUYI_OP_RMS_NORM_F32          = 4,
    ZHOUYI_OP_MUL_MAT_Q8_0          = 5, /* W packed Q8_0 [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_MUL_MAT_Q4_0          = 6, /* W packed Q4_0 [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_MUL_MAT_Q4_K          = 7, /* W packed Q4_K [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_MUL_MAT_Q6_K          = 8, /* W packed Q6_K [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_MUL_MAT_F16           = 9, /* W f16 [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_MUL_MAT_F32           = 10, /* W f32 [N, K], X f32 [M, K] -> Y f32 [M, N] */
    ZHOUYI_OP_FUSED_RMSNORM_GEMV_Q8  = 11, /* fused RMSNorm(x, nw, eps) + Q8_0 GEMV */
    ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_0 = 12, /* fused silu(W_gate * x) * (W_up * x) Q4_0 GEMV */
    ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q4_K = 13, /* fused silu(W_gate * x) * (W_up * x) Q4_K GEMV */
    ZHOUYI_OP_FUSED_QKV_GEMV_Q4_0    = 14, /* fused 2/3-way shared-X Q4_0 GEMV (Q+K+V) */
    ZHOUYI_OP_FUSED_QKV_GEMV_Q4_K    = 15, /* fused 2/3-way shared-X Q4_K GEMV (Q+K+V / QKV+Z) */
    ZHOUYI_OP_MUL_MAT_ID_Q4_K        = 16, /* MoE routed MUL_MAT_ID Q4_K */
    ZHOUYI_OP_MUL_MAT_ID_Q6_K        = 17, /* MoE routed MUL_MAT_ID Q6_K */
    ZHOUYI_OP_MUL_MAT_ID_Q4_0        = 18, /* MoE routed MUL_MAT_ID Q4_0 */
    ZHOUYI_OP_MUL_MAT_ID_Q8_0        = 19, /* MoE routed MUL_MAT_ID Q8_0 */
    ZHOUYI_OP_FUSED_MOE_SWIGLU_Q4_K  = 20, /* Fused MoE Gate + Up + SwiGLU Q4_K (Decode + Prefill!) */
    ZHOUYI_OP_ROPE_F32               = 21, /* Native RoPE (NORMAL / NEOX / MROPE / IMROPE / VISION) */
    ZHOUYI_OP_FLASH_ATTN_EXT         = 22, /* Native FlashAttention-2 (FP16 MMA on 12 TECs) */
    ZHOUYI_OP_SET_ROWS               = 23, /* KV-cache scatter SET_ROWS (F32/F16 -> F16/F32) */
    ZHOUYI_OP_SIGMOID_F32            = 24, /* Native Sigmoid F32 */
    ZHOUYI_OP_SCALE_F32              = 25, /* Native Scale+Bias F32 */
    ZHOUYI_OP_DSV4_HC_PRE_F32        = 26, /* Native Fused DSV4/Qwen4 HC Pre-Mix F32 */
    ZHOUYI_OP_DSV4_HC_POST_F32       = 27, /* Native Fused DSV4/Qwen4 HC Post-Combine F32 */
    ZHOUYI_OP_FUSED_SWIGLU_GEMV_Q8_0 = 28, /* fused silu(W_gate * x) * (W_up * x) Q8_0/BF16 GEMV */
    ZHOUYI_OP_FUSED_QKV_GEMV_Q8_0    = 29, /* fused 2/3-way shared-X Q8_0/BF16 GEMV (Q+K+V / Indexer) */
    ZHOUYI_OP_FUSED_HC_MIX_Q8        = 30, /* 1-ioctl fused HC_DOWN*s + SILU + HC_UP + DSV4_HC_PRE */
    ZHOUYI_OP_SSM_CONV_F32           = 31, /* 1D causal SSM convolution F32 */
    ZHOUYI_OP_GATED_DELTA_NET_F32    = 32, /* LSRAM-pinned Gated DeltaNet linear recurrence F32 */
    ZHOUYI_OP_L2_NORM_F32            = 33, /* Strided L2 normalization F32 */
    ZHOUYI_OP_SOFTPLUS_F32           = 34, /* Unary softplus F32 */
    ZHOUYI_OP_FILL                   = 35, /* Strided tensor fill (F32/F16) */
    ZHOUYI_OP_CPY                    = 36, /* Strided / reshaped copy or cast (F32/F16/I32) */
    ZHOUYI_OP_CONCAT                 = 37, /* Tensor concatenation along dim 0..3 (F32/F16/I32) */
};

typedef struct zhouyi_plugin_device zhouyi_plugin_device;
typedef struct zhouyi_plugin_buffer zhouyi_plugin_buffer;
typedef struct zhouyi_plugin_stream zhouyi_plugin_stream;

struct zhouyi_device_info {
    uint32_t struct_size;
    uint32_t ordinal;
    uint32_t core_cnt;
    uint32_t tec_cnt;
    uint32_t gm0_bytes;
    uint32_t is_simulated;
    uint64_t total_mem_bytes;
    uint64_t uuid_hi;
    uint64_t uuid_lo;
    char     name[128];
    char     arch[32];
    char     runtime[64];
};

struct zhouyi_rope_desc {
    int32_t ne0, ne1, ne2, ne3;
    int32_t nb01, nb02, nb03;
    int32_t nb1, nb2, nb3;
    int32_t n_dims;
    int32_t mode;
    int32_t n_ctx_orig;
    int32_t n_offs;
    int32_t sections[4];
    float   freq_base;
    float   freq_scale;
    float   ext_factor;
    float   attn_factor;
    float   beta_fast;
    float   beta_slow;
    bool    truncate;
};

struct zhouyi_flash_attn_desc {
    int32_t dk, dv;
    int32_t n_q, n_kv;
    int32_t h_q, h_k, h_v;
    int32_t b_q, b_k, b_v;
    int32_t m_h, m_b;
    int32_t nbq1, nbq2, nbq3;
    int32_t nbk1, nbk2, nbk3;
    int32_t nbv1, nbv2, nbv3;
    int32_t nbm1, nbm2, nbm3;
    int32_t k_is_f32;
    int32_t v_is_f32;
    float   scale;
    float   max_bias;
    float   logit_softcap;
};

struct zhouyi_set_rows_desc {
    int32_t nc, nr, ne02, ne03;
    int32_t ne1, ne11, ne12;
    int32_t nb01, nb02, nb03;
    int32_t nb10, nb11, nb12;
    int32_t nb1, nb2, nb3;
    int32_t src_is_f16;
    int32_t dst_is_f16;
    int32_t idx_is_i64;
};

struct zhouyi_gdn_desc {
    int32_t S_v, H, H_q, H_k, n_tokens, n_seqs;
    int32_t rq3, rk3, kda;
    int32_t nbq1, nbq2, nbq3;
    int32_t nbk1, nbk2, nbk3;
    int32_t nbv1, nbv2, nbv3;
    int32_t nbg1, nbg2, nbg3;
    int32_t nbb1, nbb2, nbb3;
    int32_t s_seq_str;
    float   scale;
};

struct zhouyi_l2_norm_desc {
    int32_t ne0, ne1, ne2, ne3;
    int32_t nb01, nb02, nb03;
    int32_t nb1, nb2, nb3;
    float   eps;
};

struct zhouyi_cpy_desc {
    int32_t sne[4];
    int32_t snb[4];
    int32_t dne[4];
    int32_t dnb[4];
    int32_t src_type;  /* 0=F32, 1=F16, 2=I32 */
    int32_t dst_type;  /* 0=F32, 1=F16, 2=I32 */
    int32_t concat_dim;
    int32_t s1ne[4];
    int32_t s1nb[4];
};

struct zhouyi_op_desc {
    enum zhouyi_op_kind    kind;
    zhouyi_plugin_buffer * src0_buf;
    size_t                 src0_off;
    zhouyi_plugin_buffer * src1_buf;
    size_t                 src1_off;
    zhouyi_plugin_buffer * src2_buf;
    size_t                 src2_off;
    zhouyi_plugin_buffer * src3_buf;
    size_t                 src3_off;
    zhouyi_plugin_buffer * src4_buf;
    size_t                 src4_off;
    zhouyi_plugin_buffer * src5_buf;
    size_t                 src5_off;
    zhouyi_plugin_buffer * dst_buf;
    size_t                 dst_off;
    zhouyi_plugin_buffer * dst1_buf;
    size_t                 dst1_off;
    zhouyi_plugin_buffer * dst2_buf;
    size_t                 dst2_off;
    int32_t                m;
    int32_t                n;
    int32_t                n1;
    int32_t                n2;
    int32_t                k;
    int32_t                src1_nrows; /* for broadcast ADD/MUL or MUL_MAT_ID b->ne[1] */
    int32_t                ids_stride; /* for MUL_MAT_ID: ids->nb[1] / sizeof(int32_t) */
    float                  eps;
    float                  bias;
    struct zhouyi_rope_desc       rope;
    struct zhouyi_flash_attn_desc fattn;
    struct zhouyi_set_rows_desc   set_rows;
    struct zhouyi_gdn_desc        gdn;
    struct zhouyi_l2_norm_desc    l2_norm;
    struct zhouyi_cpy_desc        cpy;
};

typedef struct zhouyi_plugin_v1 {
    uint32_t api_version;
    uint32_t struct_size;

    /* Device enumeration & lifecycle */
    enum zhouyi_plugin_status (*device_count)(uint32_t * out_count);
    enum zhouyi_plugin_status (*device_open)(uint32_t ordinal, zhouyi_plugin_device ** out_dev);
    void (*device_close)(zhouyi_plugin_device * dev);
    enum zhouyi_plugin_status (*device_info)(zhouyi_plugin_device * dev, struct zhouyi_device_info * out_info);
    enum zhouyi_plugin_status (*device_memory)(zhouyi_plugin_device * dev, size_t * out_free, size_t * out_total);

    /* Buffer lifecycle & plain transfers */
    enum zhouyi_plugin_status (*buffer_alloc)(zhouyi_plugin_device * dev, size_t size, zhouyi_plugin_buffer ** out_buf);
    enum zhouyi_plugin_status (*buffer_alloc_weight)(zhouyi_plugin_device * dev, size_t size, zhouyi_plugin_buffer ** out_buf);
    void (*buffer_free)(zhouyi_plugin_buffer * buf);
    void * (*buffer_base)(zhouyi_plugin_buffer * buf);
    enum zhouyi_plugin_status (*buffer_clear)(zhouyi_plugin_buffer * buf, uint8_t value, size_t size);
    enum zhouyi_plugin_status (*mem_write)(zhouyi_plugin_buffer * buf, size_t off, const void * src, size_t size);
    enum zhouyi_plugin_status (*mem_read)(zhouyi_plugin_buffer * buf, size_t off, void * dst, size_t size);
    enum zhouyi_plugin_status (*mem_fill)(zhouyi_plugin_buffer * buf, size_t off, uint8_t value, size_t size);
    enum zhouyi_plugin_status (*mem_copy_d2d)(zhouyi_plugin_buffer * dst, size_t doff,
                                              zhouyi_plugin_buffer * src, size_t soff, size_t size);

    /* Offline weight packing/unpacking for Q8_0 / Q4_0 / Q4_K / Q6_K */
    size_t (*packed_q8_0_bytes)(int32_t n, int32_t k);
    size_t (*packed_q4_0_bytes)(int32_t n, int32_t k);
    size_t (*packed_q4_k_bytes)(int32_t n, int32_t k);
    size_t (*packed_q6_k_bytes)(int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q8_0_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q8_0_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q4_0_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q4_0_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q4_k_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q4_k_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q6_k_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q6_k_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q4_1_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q4_1_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_bf16_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_bf16_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q4_0_from_q8_0)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q4_0_to_q8_0)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*pack_q5_k_from_ggml)(zhouyi_plugin_buffer * dst, size_t dst_off,
                                                     const void * ggml_src, int32_t n, int32_t k);
    enum zhouyi_plugin_status (*unpack_q5_k_to_ggml)(const zhouyi_plugin_buffer * src, size_t src_off,
                                                     void * ggml_dst, int32_t n, int32_t k);

    /* Stream & op execution */
    enum zhouyi_plugin_status (*stream_create)(zhouyi_plugin_device * dev, zhouyi_plugin_stream ** out_stream);
    void (*stream_destroy)(zhouyi_plugin_stream * stream);
    enum zhouyi_plugin_status (*stream_synchronize)(zhouyi_plugin_stream * stream);
    enum zhouyi_plugin_status (*execute_op)(zhouyi_plugin_stream * stream, const struct zhouyi_op_desc * op);
} zhouyi_plugin_v1;

typedef const zhouyi_plugin_v1 * (*flagos_zhouyi_plugin_entry_fn)(void);

#ifdef __cplusplus
}
#endif
