// GR down [256,8192] -> r = bf16(silu(acc / 4)), ld 256.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<256, 8192>;
constexpr auto kKind = LinearEpilogue::SiluQuarter;
// K = 8192 = 16 phases of 512; eight K-slice warps per two-row CTA -> 128 CTAs.
using Gemv = Fp8GemvSchedule<1, 2, 16, 1, Fp8CodeCache::Default, 2, 4, 8>;
using C2   = Fp8SimtSchedule<1, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 8>;
using C4   = Fp8SimtSchedule<1, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 8>;
using C8   = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 8>;
using C16  = Fp8SimtSchedule<1, 2, 16, 16, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1, 8>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_simt<Geometry, kKind, 16, C16>;
}

using Gemm = Fp8A16GemmSchedule<32, 64, 64, 32, 16, 2, 4, Cache::cg, Cache::cg, true>;
#ifdef QWENGINE_GB10_GR_DOWN_TILE
// At 17-64 tokens the generic GEMM launches just 8-16 CTAs for this projection.
// Each CTA here owns 16 rows and shares the packed weights across four token warps.
// Keep K in order so the FP32 MMA sums match the tiled A16 path bit for bit.
constexpr int kRows    = 16;
constexpr int kTokens  = 32;
constexpr int kTileK   = 128;
constexpr int kStages  = 4;
constexpr int kThreads = 128;
constexpr int kK       = Geometry::kInputRows;
static_assert(kK % kTileK == 0 && Geometry::kOutputRows % kRows == 0);

struct alignas(16) GrTile {
    // Offset successive rows by four banks so lanes reading the same pair in eight
    // different rows don't all hit the same bank.
    std::uint8_t codes[kRows][kTileK + 16];
    __nv_bfloat16 x[kTokens][kTileK];
};

__global__ __launch_bounds__(kThreads, 2) void gr_down_a16_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, int tokens, OutSiluQuarter output) {
    constexpr int kTiles = kK / kTileK;
    __shared__ GrTile tiles[kStages];
    const int tid       = threadIdx.x;
    const int warp      = tid / 32;
    const int lane      = tid % 32;
    const int row0      = blockIdx.x * kRows;
    const int token0    = blockIdx.y * kTokens;
    const int group     = lane / 4;
    const int pair      = 2 * (lane % 4);

    auto stage = [&](int i) {
        if (i < kTiles) {
            GrTile& tile = tiles[i % kStages];
            static_assert(kRows * kTileK / 16 == kThreads);
            const int row = tid / (kTileK / 16);
            const int col = tid % (kTileK / 16) * 16;
            cp_async<16, Cache::cg>(&tile.codes[row][col],
                                    codes + (row0 + row) * kK + i * kTileK + col);
#pragma unroll
            for (int j = tid; j < kTokens * kTileK / 8; j += kThreads) {
                const int t     = j / (kTileK / 8);
                const int k     = j % (kTileK / 8) * 8;
                const bool live = token0 + t < tokens;
                cp_async_zfill<16, Cache::cg>(&tile.x[t][fp8_a16_shared_col_64(t, k)],
                                              x + (live ? token0 + t : 0) * kK + i * kTileK + k,
                                              live ? 16 : 0);
            }
        }
        // Empty groups keep the same wait distance while draining the pipeline.
        cp_commit();
    };

#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) stage(i);

    float sum[4] = {};
#pragma unroll 1
    for (int i = 0; i < kTiles; ++i) {
        cp_wait<kStages - 2>();
        __syncthreads();  // Publish this tile and retire all readers of the previous one.
        stage(i + kStages - 1);
        const GrTile& tile = tiles[i % kStages];
#pragma unroll
        for (int k = 0; k < kTileK; k += 16) {
            const int t = warp * 8 + (lane & 7);
            unsigned b0, b1;
            ldmatrix_x2(b0, b1, smem_addr(&tile.x[t][fp8_a16_shared_col_64(t, k + (lane & 8))]));
            unsigned a[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const auto* p = &tile.codes[group + (n & 1) * 8][k + pair + (n >> 1) * 8];
                a[n] = fp8_e4m3x2_to_bf16x2_bits(*reinterpret_cast<const std::uint16_t*>(p));
            }
            mma_bf16(sum[0], sum[1], sum[2], sum[3], a[0], a[1], a[2], a[3], b0, b1);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row   = row0 + group + (i >> 1) * 8;
        const int token = token0 + warp * 8 + pair + (i & 1);
        if (token < tokens) output.store(row, token, sum[i] * __bfloat162float(scales[row]));
    }
}

void launch_a16(const Fp8Call& call) {
    if (call.tokens <= kFp8A16MaxVerifyTokens) return select_a16(call.tokens)(call);
    if (call.tokens > 256) return launch_fp8_a16_gemm<Geometry, kKind, Gemm>(call);
    const dim3 grid(Geometry::kOutputRows / kRows, div_up(call.tokens, kTokens));
    const auto out = EpilogueTraits<kKind>::make(*call.epilogue, Geometry::kOutputRows);
    gr_down_a16_kernel<<<grid, kThreads, 0, call.stream>>>(call.x, call.codes, call.scales,
                                                          call.tokens, out);
    CUDA_CHECK(cudaGetLastError());
}
#else
using GemmSmall = Fp8A16GemmSchedule<32, 32, 128, 32, 8, 2, 4, Cache::cg, Cache::cg, true>;
constexpr auto launch_a16 = launch_fp8_a16_any<Geometry, kKind,
                                               launch_fp8_a16_chunks<16, select_a16, Geometry>,
                                               GemmSmall, Gemm, 256>;
#endif
} // namespace

const Fp8ShapeEntry kFp8N256K8192{
    256, 8192, kKind, launch_a16,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 1024, Fp8A8Rows64Schedule>,
    256};
} // namespace qwengine::kernels::detail
