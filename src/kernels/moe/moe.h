#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][2*inter_dim][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][2*inter_dim][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][inter_dim/2]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][inter_dim/16]
    const float* w2_factor            = nullptr;  // [256]
    std::int32_t inter_dim            = dims::kExpertInter;  // 512 (TP=1) or 256 (TP=2)
    bool tiled = false;  // TP=2 only. Codes and scales use 16-row tiles (nvfp4_layout.h).
};

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= kMoeDecodeMaxTokens (24), CUDA-graph capturable, deterministic,
// PDL-capable). M <= 8 uses one group. For wider windows, GB10 TP=2 down
// projections pack eight assignments of each expert per MMA tile. Other
// projections group columns by token and share weights across groups.

inline constexpr std::int32_t kMoeDecodeMaxTokens = 24;

struct MoeDecodeWorkspace {
    std::int32_t* idx   = nullptr;  // [max_m][8]
    float* wts          = nullptr;  // [max_m][8]
    __nv_bfloat16* act  = nullptr;  // [max_m][8][512]
};

std::size_t moe_decode_workspace_bytes(std::int32_t max_m = kMoeDecodeMaxTokens);
MoeDecodeWorkspace make_moe_decode_workspace(void* base,
                                             std::int32_t max_m = kMoeDecodeMaxTokens);  // 256-byte aligned

// Softmax + top-8 + renormalize over router_logits [M][router_ld] (router_ld = 257).
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream);

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][8][512].
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream);

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream);

// Short TP=2 verify windows can overlap the routed branch on the auxiliary stream.
bool moe_route_on_aux_tp2(std::int32_t M) noexcept;

// TP=2 partial output mode: sums routed_partial + y_shared in FP32 and writes BF16 [M][2048]
// directly to `y_partial_out` without touching X or inj. With pdl, the caller must have
// published idx before the producer triggers. The outgoing AllReduce remains serialized.
void moe_down_combine_decode_partial(const __nv_bfloat16* act, std::int32_t M,
                                     const std::int32_t* idx, const float* wts,
                                     const Nvfp4Experts& experts, const float* y_shared,
                                     __nv_bfloat16* y_partial_out, bool pdl, cudaStream_t stream);

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped BF16 tensor-core GEMMs over on-the-fly decoded NVFP4.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [T * 8]
    std::int32_t* pair_dst   = nullptr;  // [T * 8]
    __nv_bfloat16* act       = nullptr;  // [T * 8][512]
    __nv_bfloat16* down      = nullptr;  // [T * 8][2048]
    std::uint8_t* fp4_buf    = nullptr;  // dynamic 2-term NVFP4 activation scratch

    // Only the compact TP=2 TM64 path can consume the shared projection.
    [[nodiscard]] bool supports_compact_tp2(std::int32_t tokens, std::int32_t inter) const noexcept {
        return tokens >= 512 && inter == 256 && fp4_buf != nullptr;
    }
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

// Optional fused next-layer GR norm: computes Xn and inj_out straight from the updated X
// registers inside the MoE combine kernel, avoiding the 128 MiB DRAM re-read of X between layers.
struct MoeNextGrNorm {
    const float* hc_norm        = nullptr;  // FP32 [4 * kHidden]
    const __nv_bfloat16* inject = nullptr;  // BF16 [4][4 * kHidden]
    __nv_bfloat16* Xn           = nullptr;  // BF16 [T][4 * kHidden]
    float* inj_out              = nullptr;  // FP32 [T][4] (may alias `inj`)
};

// TP=2 shared Down, quantized once and consumed with each routed column range.
// Keep both A8 buffers alive until the last reduction on the caller's stream.
struct MoeSharedProjection {
    const std::uint8_t* codes;  // [T][256], 16-byte aligned
    const float* scales;        // [4][T]
    Fp8RowWeight weight;        // [2048][256]
};

// When `y_partial_out != nullptr` (requires `X == nullptr` and `next_gr == nullptr`), writes
// BF16 [T][2048] (`routed_partial + y_shared`) directly to `y_partial_out` for TP=2 AllReduce.
// For compact TP=2 at T >= 512, projection can replace y_shared. The shared gate is
// router_logits[t][kExperts]. Wait on y_shared_ready before reading either input.
// TP=2 prefill can reduce a column range at a time and recycle `ws.down` between ranges.
// Zero host syncs; CUDA-graph capturable (used for batched decode M = 9..256 as well as prefill).
void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 const MoeNextGrNorm* next_gr = nullptr, __nv_bfloat16* y_partial_out = nullptr,
                 cudaEvent_t y_shared_ready = nullptr,
                 const MoeSharedProjection* projection = nullptr);

// Split entrypoints for overlapping shared-expert GEMMs on `aux_stream` with routed MoE:
//   1. `moe_prefill_routed` computes routing + grouped Up/Down into `ws.down` and `ws.wts`.
//   2. `moe_prefill_combine` combines `ws.down`, `ws.wts`, and `y_shared` into `X` or `y_partial_out`.
void moe_prefill_routed(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                        std::int32_t T, const Nvfp4Experts& experts, const MoePrefillWorkspace& ws,
                        cudaStream_t stream);

void moe_prefill_combine(std::int32_t T, const float* y_shared, const float* inj, float* X,
                         const MoePrefillWorkspace& ws, cudaStream_t stream,
                         const MoeNextGrNorm* next_gr = nullptr,
                         __nv_bfloat16* y_partial_out = nullptr);

}  // namespace qwengine::kernels
