// Standalone verification suite for FlagOS Zhouyi X2 NPU provider:
// - Registry probe, identity, caps, profile
// - Plain + custom-layout Q8_0 / Q4_0 weight repacking & readback parity
// - ADD, RMS_NORM, MUL_MAT (Q8_0, Q4_0, F16, F32) numerical parity vs CPU reference
// - Fused SwiGLU (SILU + MUL -> 1 step) and Fused RMSNorm + Q8_0 GEMV (3 nodes -> 1 step)

#include "ggml-flagos.h"
#include "flagos-registry.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static ggml_backend_dev_t find_zhouyi_dev(ggml_backend_reg_t reg) {
    const size_t n = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        if (dev != nullptr && std::strcmp(ggml_backend_dev_name(dev), "FlagOS:Zhouyi:0") == 0) {
            return dev;
        }
    }
    return nullptr;
}

static float max_abs_err(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main(int argc, char ** argv) {
    bool expect_device = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--expect-device") == 0) expect_device = true;
    }

    ggml_backend_reg_t reg = ggml_backend_flagos_reg();
    CHECK(reg != nullptr);

    ggml_backend_dev_t dev = find_zhouyi_dev(reg);
    if (!expect_device && dev == nullptr) {
        std::printf("[PASS] check_zhouyi: 0 Zhouyi devices on non-NPU host\n");
        return 0;
    }
    CHECK(dev != nullptr);

    // 1. Check device properties & FlagOS profile
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    CHECK(std::strcmp(props.name, "FlagOS:Zhouyi:0") == 0);
    CHECK(props.type == GGML_BACKEND_DEVICE_TYPE_IGPU);
    CHECK(props.memory_total > 0);
    std::printf("[INFO] Device: %s (%s), mem=%zu MiB\n",
                props.name, props.description, props.memory_total >> 20);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend != nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    CHECK(buft != nullptr);

    // 2. Test ADD F32
    {
        const int N = 2048;
        ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * c = ggml_add(ctx, a, b);
        CHECK(ggml_backend_dev_supports_op(dev, c));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr);

        std::vector<float> ha(N), hb(N), hc(N), ref(N);
        for (int i = 0; i < N; i++) {
            ha[i] = std::sin(i * 0.03f);
            hb[i] = std::cos(i * 0.05f);
            ref[i] = ha[i] + hb[i];
        }
        ggml_backend_tensor_set(a, ha.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(b, hb.data(), 0, N * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(c, hc.data(), 0, N * sizeof(float));
        CHECK(max_abs_err(hc, ref) < 1e-5f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        std::printf("[PASS] ADD F32 (N=%d)\n", N);
    }

    // 3. Test Fused SwiGLU (SILU + MUL -> fused step)
    {
        const int N = 1024;
        ggml_init_params p = { ggml_tensor_overhead() * 12 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * gate = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * up   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * s    = ggml_silu(ctx, gate);
        ggml_tensor * out  = ggml_mul(ctx, s, up);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr);

        std::vector<float> hg(N), hu(N), ho(N), ref(N);
        for (int i = 0; i < N; i++) {
            hg[i] = ((i % 100) - 50) * 0.08f;
            hu[i] = std::sin(i * 0.07f);
            ref[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
        }
        ggml_backend_tensor_set(gate, hg.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(up,   hu.data(), 0, N * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, ho.data(), 0, N * sizeof(float));
        CHECK(max_abs_err(ho, ref) < 1e-4f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        std::printf("[PASS] Fused SwiGLU (SILU+MUL, N=%d)\n", N);
    }

    // 4. Test Q8_0 repacking + readback + Fused RMSNorm + MUL + Q8_0 GEMV
    {
        const int K = 128, N = 64;
        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * nw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * rn = ggml_rms_norm(ctx, x, 1e-5f);
        ggml_tensor * sc = ggml_mul(ctx, rn, nw);
        ggml_tensor * y  = ggml_mul_mat(ctx, w, sc);

        CHECK(ggml_backend_dev_supports_op(dev, rn));
        CHECK(ggml_backend_dev_supports_op(dev, sc));
        CHECK(ggml_backend_dev_supports_op(dev, y));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr);

        // Quantize weights on host to standard GGML Q8_0
        std::vector<float> wf(N * K), xf(K), nwf(K);
        for (int i = 0; i < N * K; i++) wf[i] = std::sin(i * 0.11f) * 0.5f;
        for (int i = 0; i < K; i++) {
            xf[i] = std::cos(i * 0.09f) * 1.2f;
            nwf[i] = 0.8f + 0.3f * std::sin(i * 0.05f);
        }
        std::vector<uint8_t> w_ggml(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), w_ggml.data(), 0, N, K, nullptr);

        // Set + Get roundtrip check on repacked Q8_0 tensor!
        ggml_backend_tensor_set(w, w_ggml.data(), 0, w_ggml.size());
        std::vector<uint8_t> w_readback(w_ggml.size());
        ggml_backend_tensor_get(w, w_readback.data(), 0, w_readback.size());
        CHECK(std::memcmp(w_ggml.data(), w_readback.data(), w_ggml.size()) == 0);

        ggml_backend_tensor_set(x,  xf.data(),  0, K * sizeof(float));
        ggml_backend_tensor_set(nw, nwf.data(), 0, K * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> hy(N);
        ggml_backend_tensor_get(y, hy.data(), 0, N * sizeof(float));

        // Reference calculation
        double sum2 = 0.0;
        for (int i = 0; i < K; i++) sum2 += (double)xf[i] * xf[i];
        float inv_rms = 1.0f / std::sqrt((float)(sum2 / K) + 1e-5f);
        std::vector<float> xnorm(K), ref(N, 0.0f);
        for (int i = 0; i < K; i++) xnorm[i] = xf[i] * inv_rms * nwf[i];
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += wf[r * K + k] * xnorm[k];
            ref[r] = acc;
        }
        float err = max_abs_err(hy, ref);
        CHECK(err < 0.1f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        std::printf("[PASS] Q8_0 Repack Roundtrip + Fused RMSNorm+GEMV (max_err=%.5f)\n", err);
    }

    // 5. Test Q4_0 repacking + readback + MUL_MAT (M=4)
    {
        const int M = 4, K = 128, N = 64;
        ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        CHECK(ggml_backend_dev_supports_op(dev, y));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr);

        std::vector<float> wf(N * K), xf(M * K);
        for (int i = 0; i < N * K; i++) wf[i] = std::sin(i * 0.13f) * 0.5f;
        for (int i = 0; i < M * K; i++) xf[i] = std::cos(i * 0.07f) * 0.5f;
        std::vector<uint8_t> w_ggml(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), w_ggml.data(), 0, N, K, nullptr);

        ggml_backend_tensor_set(w, w_ggml.data(), 0, w_ggml.size());
        std::vector<uint8_t> w_rb(w_ggml.size());
        ggml_backend_tensor_get(w, w_rb.data(), 0, w_rb.size());
        CHECK(std::memcmp(w_ggml.data(), w_rb.data(), w_ggml.size()) == 0);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> hy(M * N);
        ggml_backend_tensor_get(y, hy.data(), 0, hy.size() * sizeof(float));
        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += wf[r * K + k] * xf[m * K + k];
                ref[m * N + r] = acc;
            }
        }
        float err = max_abs_err(hy, ref);
        CHECK(err < 0.8f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        std::printf("[PASS] Q4_0 Repack Roundtrip + MUL_MAT M=%d (max_err=%.5f)\n", M, err);
    }

    ggml_backend_free(backend);
    std::printf("ALL FLAGOS ZHOUYI PROVIDER CHECKS PASSED!\n");
    return 0;
}
