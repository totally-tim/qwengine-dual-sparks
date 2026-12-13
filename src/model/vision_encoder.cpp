#include "model/vision_encoder.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/host_memory.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

struct TensorPlan {
    std::string name;
    int64_t expected_elems        = 0;
    std::size_t offset            = 0;
    const __nv_bfloat16** dst_ptr = nullptr;
};

}  // namespace

std::unique_ptr<VisionEncoder> VisionEncoder::try_load(const SafetensorsModel& sf,
                                                       cudaStream_t stream) {
    if (!sf.contains("model.visual.patch_embed.proj.weight")) {
        return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<VisionEncoder> enc(new VisionEncoder());

    std::vector<TensorPlan> plan;
    plan.reserve(340);
    std::size_t cur = 0;

    auto add = [&](std::string name, int64_t elems, const __nv_bfloat16** dst) {
        const std::size_t off = align_up(cur);
        cur                   = off + static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16);
        plan.push_back(TensorPlan{std::move(name), elems, off, dst});
    };

    add("model.visual.patch_embed.proj.weight",
        int64_t(vision_dims::kVisionHidden) * vision_dims::kVisionPatchDim, &enc->patch_proj_w_);
    add("model.visual.patch_embed.proj.bias", vision_dims::kVisionHidden, &enc->patch_proj_b_);
    add("model.visual.pos_embed.weight", int64_t(vision_dims::kVisionPosEmbed) * vision_dims::kVisionHidden,
        &enc->pos_embed_w_);

    for (int32_t i = 0; i < vision_dims::kVisionDepth; ++i) {
        const std::string pfx = "model.visual.blocks." + std::to_string(i) + ".";
        auto& b               = enc->blocks_[static_cast<std::size_t>(i)];
        add(pfx + "norm1.weight", vision_dims::kVisionHidden, &b.norm1_w);
        add(pfx + "norm1.bias", vision_dims::kVisionHidden, &b.norm1_b);
        add(pfx + "attn.qkv.weight", int64_t(vision_dims::kVisionQkvRows) * vision_dims::kVisionHidden, &b.qkv_w);
        add(pfx + "attn.qkv.bias", vision_dims::kVisionQkvRows, &b.qkv_b);
        add(pfx + "attn.proj.weight", int64_t(vision_dims::kVisionHidden) * vision_dims::kVisionHidden,
            &b.proj_w);
        add(pfx + "attn.proj.bias", vision_dims::kVisionHidden, &b.proj_b);
        add(pfx + "norm2.weight", vision_dims::kVisionHidden, &b.norm2_w);
        add(pfx + "norm2.bias", vision_dims::kVisionHidden, &b.norm2_b);
        add(pfx + "mlp.linear_fc1.weight", int64_t(vision_dims::kVisionInter) * vision_dims::kVisionHidden,
            &b.fc1_w);
        add(pfx + "mlp.linear_fc1.bias", vision_dims::kVisionInter, &b.fc1_b);
        add(pfx + "mlp.linear_fc2.weight", int64_t(vision_dims::kVisionHidden) * vision_dims::kVisionInter,
            &b.fc2_w);
        add(pfx + "mlp.linear_fc2.bias", vision_dims::kVisionHidden, &b.fc2_b);
    }

    add("model.visual.merger.norm.weight", vision_dims::kVisionHidden, &enc->merger_norm_w_);
    add("model.visual.merger.norm.bias", vision_dims::kVisionHidden, &enc->merger_norm_b_);
    add("model.visual.merger.linear_fc1.weight",
        int64_t(vision_dims::kVisionMergerDim) * vision_dims::kVisionMergerDim, &enc->merger_fc1_w_);
    add("model.visual.merger.linear_fc1.bias", vision_dims::kVisionMergerDim, &enc->merger_fc1_b_);
    add("model.visual.merger.linear_fc2.weight",
        int64_t(vision_dims::kVisionOutHidden) * vision_dims::kVisionMergerDim, &enc->merger_fc2_w_);
    add("model.visual.merger.linear_fc2.bias", vision_dims::kVisionOutHidden, &enc->merger_fc2_b_);

    const std::size_t total_bytes = align_up(cur);
    enc->weights_buf_             = DeviceBuffer(total_bytes);
    auto* dev_base                = static_cast<unsigned char*>(enc->weights_buf_.p);

    // Stage into host buffer then single H2D copy.
    std::vector<unsigned char> host_stage(total_bytes, 0);
    for (const auto& item : plan) {
        const auto ref = sf.at(item.name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("vision: expected BF16 for " + item.name + ", got " +
                                     ref->dtype);
        }
        if (ref->numel() != item.expected_elems) {
            throw std::runtime_error("vision: shape mismatch for " + item.name + ": expected " +
                                     std::to_string(item.expected_elems) + " elems, got " +
                                     std::to_string(ref->numel()));
        }
        ref.file->read(*ref.tensor, host_stage.data() + item.offset);
        *item.dst_ptr = reinterpret_cast<const __nv_bfloat16*>(dev_base + item.offset);
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_base, host_stage.data(), total_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    enc->cublas_ws_ = DeviceBuffer(kernels::kVisionCublasWorkspaceBytes);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Vision encoder loaded ({} tensors, {:.1f} MiB BF16) in {:.2f} s", plan.size(),
                 static_cast<double>(total_bytes) / double(1 << 20), secs);
    return enc;
}

void VisionEncoder::encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                                 __nv_bfloat16* out_dev, cudaStream_t stream,
                                 const comm::DeviceCommHandle& handle, VisionSlice slice) {
    using namespace vision_dims;
    if (grid_h <= 0 || grid_w <= 0 || grid_h % kVisionSpatialMerge || grid_w % kVisionSpatialMerge ||
        int64_t(grid_h) * grid_w > kVisionMaxPatches) {
        throw std::invalid_argument("vision: invalid patch grid");
    }
    const int32_t n = grid_h * grid_w;
    // Q, K and V are live together only inside attention. Outside it, reuse Q for
    // normalized inputs and K for projection results. The wider slice holds patches,
    // packed QKV, attention output, or MLP intermediates in stream order.
    static_assert(kVisionInter >= std::max({kVisionPatchDim, kVisionQkvRows,
                                            kVisionMergerDim / kVisionMergeUnit}));
    const auto cap = static_cast<std::size_t>(std::max(n, 4096));
    const auto size = cap * (4 * kVisionHidden + kVisionInter) * sizeof(__nv_bfloat16);
    if (slice.parts < 1 || slice.parts > n || slice.begin < 0 || slice.begin >= slice.end ||
        slice.end > kVisionDepth * slice.parts || (slice.begin && size > scratch_buf_.bytes) ||
        (slice.final() && !out_dev)) {
        throw std::invalid_argument("vision: invalid layer interval or output");
    }
    if (size > scratch_buf_.bytes) scratch_buf_ = DeviceBuffer(size);
    auto* residual = static_cast<__nv_bfloat16*>(scratch_buf_.p);
    auto* q = residual + cap * kVisionHidden;
    auto* k = q + cap * kVisionHidden;
    auto* v = k + cap * kVisionHidden;
    auto* wide = v + cap * kVisionHidden;
    auto* norm = q;
    auto* projected = k;

    // Every exchange uses an even number of slots, ending on 129 just like text prefill.
    // The full grid and each half consist of whole, aligned hidden rows.
    const auto exchange = [&](const __nv_bfloat16* local, __nv_bfloat16* peer, int count) {
        constexpr auto cap = comm::kLargeSlotBytes / sizeof(*local);
        const auto half = std::size_t(count) * kVisionHidden / 2;
        for (std::size_t offset = 0; offset < half; offset += cap) {
            const auto part = std::min(cap, half - offset);
            for (std::uint32_t lane = 0; lane < 2; ++lane) {
                const auto slot = comm::kSmallSlots + lane;
                const auto start = offset + lane * half;
                auto* dst = peer ? peer + start : handle.rx_buf_as<__nv_bfloat16>(slot);
                comm::launch_tp2_exchange_bytes(stream, handle, slot, local + start, dst,
                                                part * sizeof(*local));
            }
        }
    };

    if (slice.begin == 0) {
        // Project on the producer. This reduces the first transfer from 1536 to 1152 BF16s per patch.
        if (handle.rank == 0) {
            if (!patches_bf16_host) throw std::invalid_argument("vision: missing image patches");
            const auto bytes = std::size_t(n) * kVisionPatchDim * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpyAsync(wide, patches_bf16_host, bytes, cudaMemcpyHostToDevice, stream));
            cublas_.gemm_bf16(wide, patch_proj_w_, residual, n, kVisionHidden, kVisionPatchDim,
                              cublas_ws_.p, cublas_ws_.bytes, stream);
            kernels::vision_pos_embed_add(residual, patch_proj_b_, pos_embed_w_, grid_h, grid_w, stream);
        } else {
            CUDA_CHECK(cudaMemsetAsync(wide, 0, std::size_t(n) * kVisionHidden * sizeof(*wide), stream));
        }
        if (handle.world_size == 2) {
            if (handle.rank == 0) exchange(residual, nullptr, n);
            else exchange(wide, residual, n);
        }
    }

    // Small images take less time to replicate than to synchronize at every layer.
    const bool split = handle.world_size == 2 && n >= 768;
    const int rows = split ? n / 2 : n;
    const int first = split ? rows * handle.rank : 0;
    auto* x = residual + first * kVisionHidden;
    auto* attention = wide + first * kVisionHidden;

    for (int32_t l = slice.begin / slice.parts; l * slice.parts < slice.end; ++l) {
        const auto& b = blocks_[static_cast<std::size_t>(l)];

        // Keep QKV and the completed query rows in the vision workspace across turns.
        const int lo = std::max(0, slice.begin - l * slice.parts);
        const int hi = std::min(slice.parts, slice.end - l * slice.parts);
        if (lo == 0) {
            kernels::vision_layernorm(residual, b.norm1_w, b.norm1_b, norm, n, stream);
            cublas_.gemm_bf16(norm, b.qkv_w, wide, n, kVisionQkvRows, kVisionHidden,
                              cublas_ws_.p, cublas_ws_.bytes, stream);
            kernels::vision_qkv_rope_split(wide, b.qkv_b, q, k, v, grid_h, grid_w, stream);
        }
        const int begin = static_cast<int>(int64_t(lo) * rows / slice.parts);
        const int end = static_cast<int>(int64_t(hi) * rows / slice.parts);
        kernels::vision_flash_attention_bf16(q, k, v, wide, n, first + begin, end - begin, stream);
        if (hi < slice.parts) return;

        cublas_.gemm_bf16(attention, b.proj_w, projected, rows, kVisionHidden, kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_residual_add(x, projected, b.proj_b, rows, kVisionHidden, stream);

        // These operations are independent per query. Exchange the residual once, just before
        // the next layer (or merger) needs the entire image.
        kernels::vision_layernorm(x, b.norm2_w, b.norm2_b, norm, rows, stream);
        cublas_.gemm_bf16(norm, b.fc1_w, wide, rows, kVisionInter, kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_gelu(wide, b.fc1_b, wide, rows, kVisionInter,
                                  /*tanh_approx=*/true, stream);
        cublas_.gemm_bf16(wide, b.fc2_w, projected, rows, kVisionHidden, kVisionInter,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_residual_add(x, projected, b.fc2_b, rows, kVisionHidden, stream);
        if (split) exchange(x, residual + (rows - first) * kVisionHidden, rows);
    }

    if (!slice.final()) return;

    // Patch merger: norm(x [N, 1152]) -> reshape [N/4, 4608] -> fc1 -> exact GELU -> fc2 -> [N/4, 2048].
    const int32_t n_tokens = n / kVisionMergeUnit;
    kernels::vision_layernorm(residual, merger_norm_w_, merger_norm_b_, norm, n, stream);
    cublas_.gemm_bf16(norm, merger_fc1_w_, wide, n_tokens, kVisionMergerDim,
                      kVisionMergerDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_gelu(wide, merger_fc1_b_, wide, n_tokens, kVisionMergerDim,
                              /*tanh_approx=*/false, stream);
    cublas_.gemm_bf16(wide, merger_fc2_w_, out_dev, n_tokens, kVisionOutHidden,
                      kVisionMergerDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_add(out_dev, merger_fc2_b_, out_dev, n_tokens, kVisionOutHidden,
                             stream);

    // Keep a small reusable workspace. Release large-image scratch after its last read.
    if (scratch_buf_.bytes > 8192 * (4 * kVisionHidden + kVisionInter) * sizeof(__nv_bfloat16)) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        discard_image();
    }
}

}  // namespace qwengine::model
