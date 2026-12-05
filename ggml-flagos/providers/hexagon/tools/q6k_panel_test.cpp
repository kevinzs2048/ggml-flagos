// Q6_K panel reader check: FlagMega's kq_repack_unit<q6_k> (copied from kquant_hvx.h) forward, provider reader back,
// against FlagMega's decode<q6_k> on the GGUF rows. Random codes and scales, sane FP16 d.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef uint16_t ggml_fp16_t;
static float GGML_FP16_TO_FP32(ggml_fp16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return (float) f; }
static float load_f16(const unsigned char * p) { ggml_fp16_t h; std::memcpy(&h, p, 2); return GGML_FP16_TO_FP32(h); }
static float decode_q6k(const unsigned char * row, int64_t feature) {
    const unsigned char *block = row + (feature / 256) * 210;
    const int group = (int)((feature % 256) / 32), lane = (int)(feature % 32);
    const unsigned low = (block[(group / 4) * 64 + (group % 2) * 32 + lane] >> (4 * ((group / 2) % 2))) & 15;
    const unsigned high = (block[128 + (group / 4) * 32 + lane] >> (2 * (group % 4))) & 3;
    const int code = (int)(low | (high << 4)) - 32;
    const float scale = (float)(signed char) block[192 + (feature % 256) / 16];
    return (load_f16(block + 208) * scale) * (float) code;
}
static void kq_repack_unit_q6k(const unsigned char *rows, int64_t row_bytes, int64_t unit, unsigned char *target) {
    memset(target, 0, 13440);
    for (int c = 0; c < 32; ++c) {
        const unsigned char *row = rows + c * row_bytes;
            for (int b = 0; b < 2; ++b) {
                const unsigned char *block = row + (2 * unit + b) * 210;
                unsigned char *out = target + b * 6656;
                auto code = [&](int column) -> unsigned {
                    const int g = column / 32, l = column % 32;
                    const unsigned low = (block[(g / 4) * 64 + (g % 2) * 32 + l] >> (4 * ((g / 2) % 2))) & 15;
                    const unsigned high = (block[128 + (g / 4) * 32 + l] >> (2 * (g % 4))) & 3;
                    return low | (high << 4);
                };
                for (int t = 0; t < 4; ++t)
                    for (int j = 0; j < 32; ++j) {
                        const unsigned a = code(64 * t + j), h = code(64 * t + 32 + j);
                        const int p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                        out[t * 1024 + v * 128 + lane] = static_cast<unsigned char>((a & 15) | ((h & 15) << 4));
                        out[4096 + t * 512 + (v / 2) * 128 + lane] |=
                            static_cast<unsigned char>(((a >> 4) | ((h >> 4) << 2)) << (4 * (v % 2)));
                    }
                for (int j = 0; j < 16; ++j) out[6144 + j * 32 + c] = block[192 + j];
                target[13312 + (2 * c + b) * 2] = block[208];
                target[13312 + (2 * c + b) * 2 + 1] = block[209];
            }
    }
}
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


int main() {
    const int64_t k = 2560, rows = 96, row_bytes = k / 256 * 210;
    std::vector<unsigned char> gguf(rows * row_bytes), panels;
    srand(7);
    for (auto & x : gguf) x = (unsigned char) rand();
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < k / 256; ++b) {  // d in [0.001, 0.05)
            _Float16 d = (_Float16)(0.001f + 0.049f * (rand() / (float) RAND_MAX));
            std::memcpy(&gguf[r * row_bytes + b * 210 + 208], &d, 2);
        }
    panels = gguf;
    for (int64_t p = 0; p < rows / 32; ++p)
        for (int64_t u = 0; u < k / 512; ++u)
            kq_repack_unit_q6k(gguf.data() + p * 32 * row_bytes, row_bytes, u, panels.data() + p * 32 * row_bytes + u * 13440);
    long bad = 0, n = 0;
    std::vector<float> out(k);
    for (int64_t r = 0; r < rows; ++r) {
        q6_k_panel_row(reinterpret_cast<const char *>(panels.data()), k, r, out.data());
        for (int64_t f = 0; f < k; ++f, ++n) {
            const float ref = decode_q6k(gguf.data() + r * row_bytes, f);
            if (std::memcmp(&ref, &out[f], 4) != 0 && bad++ < 3) printf("row %ld f %ld: %g vs %g\n", (long) r, (long) f, ref, out[f]);
        }
    }
    printf("q6_k panel reader: %ld of %ld values differ\n", bad, n);
    return bad != 0;
}
