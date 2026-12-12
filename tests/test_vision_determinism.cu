// GPU determinism and accuracy regression test for vision_layernorm and VisionCublas.
// Guards against shared-memory WAR hazards in multi-warp LayerNorm reductions and
// non-deterministic cuBLASLt split-K INPLACE reductions on Blackwell GPUs.

#include "core/arena.h"
#include "core/device.h"
#include "kernels/vision/vision.h"
#include "kernels/vision/vision_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

std::uint64_t fnv1a64(const void* data, std::size_t bytes) noexcept {
    const auto* p   = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_vision_attention_rows() {
    using namespace vision_dims;
    using B = __nv_bfloat16;
    constexpr int width = kVisionHidden;
    for (int n : {4, 68, 324, 784, 1024, 1764}) {
        const auto count = std::size_t(n) * width;
        const auto bytes = count * sizeof(B);
        DeviceBuffer q(bytes), k(bytes), v(bytes), y(bytes);
        std::vector<B> input(count), full(count), half(count);
        auto run = [&](int first, int rows) {
            vision_flash_attention_bf16(static_cast<B*>(q.p), static_cast<B*>(k.p),
                                        static_cast<B*>(v.p), static_cast<B*>(y.p), n,
                                        first, rows, nullptr);
        };
        // At zero logits every output must average both halves of V, including a partial tile.
        CUDA_CHECK(cudaMemset(q.p, 0, bytes));
        CUDA_CHECK(cudaMemset(k.p, 0, bytes));
        for (int h = 0; h < kVisionHeads; ++h) {
            for (int i = 0; i < n; ++i) {
                for (int d = 0; d < kVisionHeadDim; ++d) {
                    const int col = h * kVisionHeadDim + d;
                    const float value = 2 + col % 23 + (i < n / 2 ? -1 : 1);
                    input[(h * n + i) * kVisionHeadDim + d] = __float2bfloat16_rn(value);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(v.p, input.data(), bytes, cudaMemcpyHostToDevice));
        run(0, n);
        CUDA_CHECK(cudaMemcpy(full.data(), y.p, bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < count; ++i) {
            require(__bfloat162float(full[i]) == 2 + (i % width) % 23, "incorrect vision V mean");
        }

        for (auto* buf : {&q, &k, &v}) {
            unsigned seed = buf == &q ? 17 : buf == &k ? 23 : 41;
            for (auto& x : input) {
                seed = 1664525u * seed + 1013904223u;
                x = __float2bfloat16_rn(static_cast<int>(seed >> 24) / 64.f - 2.f);
            }
            CUDA_CHECK(cudaMemcpy(buf->p, input.data(), bytes, cudaMemcpyHostToDevice));
        }
        run(0, n);
        CUDA_CHECK(cudaMemcpy(full.data(), y.p, bytes, cudaMemcpyDeviceToHost));
        for (int first : {0, n / 2}) {
            CUDA_CHECK(cudaMemset(y.p, 0xff, bytes));
            run(first, n / 2);
            CUDA_CHECK(cudaMemcpy(half.data(), y.p, bytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                const bool local = i >= first && i < first + n / 2;
                for (int d = 0; d < width; ++d) {
                    const int p = i * width + d;
                    const auto bits = local ? __bfloat16_as_ushort(full[p]) : 0xffffu;
                    require(__bfloat16_as_ushort(half[p]) == bits, "incorrect or out-of-range attention write");
                }
            }
        }
        run(n, 0);
        for (int first : {-1, n / 2 + 1}) {
            try {
                run(first, n / 2);
                require(false, "accepted invalid vision row range");
            } catch (const std::invalid_argument&) {
            }
        }
    }
    std::puts("  Vision attention: all keys, exact split queries and untouched peer rows");
}

void test_vision_layernorm_determinism_and_accuracy() {
    constexpr int32_t kRows = 4056;
    constexpr int32_t kDim  = vision_dims::kVisionHidden;  // 1152

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kRows) * kDim);
    std::vector<__nv_bfloat16> h_w(kDim);
    std::vector<__nv_bfloat16> h_b(kDim);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const float v = static_cast<float>(static_cast<int>((i * 2654435761u) % 2001u) - 1000) * 0.01f;
        h_x[i]        = __float2bfloat16_rn(v);
    }
    for (int32_t d = 0; d < kDim; ++d) {
        h_w[d] = __float2bfloat16_rn(0.8f + 0.0005f * static_cast<float>(d));
        h_b[d] = __float2bfloat16_rn(-0.1f + 0.0002f * static_cast<float>(d));
    }

    DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_w(h_w.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_b(h_b.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_out(h_x.size() * sizeof(__nv_bfloat16));

    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.p, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_out(h_x.size());
    std::uint64_t ref_hash = 0;
    for (int iter = 0; iter < 100; ++iter) {
        vision_layernorm(static_cast<const __nv_bfloat16*>(d_x.p),
                         static_cast<const __nv_bfloat16*>(d_w.p),
                         static_cast<const __nv_bfloat16*>(d_b.p),
                         static_cast<__nv_bfloat16*>(d_out.p), kRows, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
        const std::uint64_t h = fnv1a64(h_out.data(), h_out.size() * sizeof(__nv_bfloat16));
        if (iter == 0) {
            ref_hash = h;
        } else {
            require(h == ref_hash, "vision_layernorm must be bit-identical across 100 launches");
        }
    }

    // Spot-check numerical accuracy against CPU FP32 reference on 16 strided rows.
    float max_err = 0.0f;
    for (int32_t r = 0; r < kRows; r += 256) {
        double sum = 0.0;
        for (int32_t d = 0; d < kDim; ++d) {
            sum += static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(r) * kDim + d]));
        }
        const double mean = sum / static_cast<double>(kDim);
        double var        = 0.0;
        for (int32_t d = 0; d < kDim; ++d) {
            const double diff =
                static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(r) * kDim + d])) - mean;
            var += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(kDim) +
                                               static_cast<double>(vision_dims::kVisionLayerNormEps));
        for (int32_t d = 0; d < kDim; ++d) {
            const double xv = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(r) * kDim + d]));
            const double wv = static_cast<double>(__bfloat162float(h_w[d]));
            const double bv = static_cast<double>(__bfloat162float(h_b[d]));
            const float ref = __bfloat162float(__float2bfloat16_rn(static_cast<float>((xv - mean) * inv_std * wv + bv)));
            const float got = __bfloat162float(h_out[static_cast<std::size_t>(r) * kDim + d]);
            max_err         = std::max(max_err, std::fabs(got - ref));
        }
    }
    require(max_err <= 0.02f, "vision_layernorm accuracy within BF16 rounding tolerance");
    std::printf("  vision_layernorm: 100x4056 launches bit-exact (hash=%016llx, max_err=%.5f)\n",
                static_cast<unsigned long long>(ref_hash), max_err);
}

void test_vision_cublas_determinism() {
    VisionCublas cublas;
    DeviceBuffer ws(kVisionCublasWorkspaceBytes);

    struct Shape {
        int32_t m, n, k;
    };
    const Shape shapes[] = {
        {1056, 1152, 1536},
        {1056, 3456, 1152},
        {1056, 4304, 1152},
        {264, 4608, 4608},
        {264, 2048, 4608},
    };
    constexpr std::size_t kMaxW = 4608ULL * 4608ULL;
    constexpr std::size_t kMaxX = 1056ULL * 4608ULL;
    constexpr std::size_t kMaxO = 1056ULL * 4608ULL;

    std::vector<__nv_bfloat16> h_w(kMaxW), h_x(kMaxX);
    for (std::size_t i = 0; i < kMaxW; ++i) {
        h_w[i] = __float2bfloat16_rn(static_cast<float>(static_cast<int>((i * 1315423911u) % 2001u) - 1000) * 0.001f);
    }
    for (std::size_t i = 0; i < kMaxX; ++i) {
        h_x[i] = __float2bfloat16_rn(static_cast<float>(static_cast<int>((i * 2654435761u) % 2001u) - 1000) * 0.001f);
    }
    DeviceBuffer d_w(kMaxW * sizeof(__nv_bfloat16));
    DeviceBuffer d_x(kMaxX * sizeof(__nv_bfloat16));
    DeviceBuffer d_o(kMaxO * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

    for (const auto& s : shapes) {
        const std::size_t out_bytes = static_cast<std::size_t>(s.m) * s.n * sizeof(__nv_bfloat16);
        std::vector<std::uint8_t> h_o(out_bytes);
        std::uint64_t ref_hash = 0;
        for (int iter = 0; iter < 10; ++iter) {
            cublas.gemm_bf16(static_cast<const __nv_bfloat16*>(d_x.p),
                             static_cast<const __nv_bfloat16*>(d_w.p),
                             static_cast<__nv_bfloat16*>(d_o.p), s.m, s.n, s.k, ws.p, ws.bytes,
                             nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_o.data(), d_o.p, out_bytes, cudaMemcpyDeviceToHost));
            const std::uint64_t h = fnv1a64(h_o.data(), out_bytes);
            if (iter == 0) {
                ref_hash = h;
            } else {
                require(h == ref_hash, "VisionCublas::gemm_bf16 must be bit-identical");
            }
        }
    }
    std::printf("  VisionCublas: 5 ViT/merger shapes x10 launches bit-exact\n");
}

}  // namespace

int main() {
    std::printf("[test_vision_determinism]\n");
    test_vision_layernorm_determinism_and_accuracy();
    test_vision_cublas_determinism();
    test_vision_attention_rows();
    std::printf("PASS\n");
    return 0;
}
