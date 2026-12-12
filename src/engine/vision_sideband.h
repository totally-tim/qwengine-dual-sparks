#pragma once

#include "cache/scheduler.h"
#include "kernels/vision/vision_dims.h"
#include "model/vision_input.h"
#include "text/frontend.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace qwengine::engine {

// Only the final image in one chunk can also be the first image in the next.
// A different request or a discontinuity requires a fresh encode on both ranks.
struct VisionTail {
    std::uint64_t request = 0;
    std::uint32_t next    = 0;
    std::int32_t offset   = 0;
    std::int32_t grid_h   = 0;
    std::int32_t grid_w   = 0;

    bool matches(const cache::StepPlan::PrefillChunkPlan& pf, const model::VisionImageInput& img) const {
        return request != 0 && request == pf.request_id && next == pf.start_pos &&
               img.token_offset == offset && img.grid_h == grid_h && img.grid_w == grid_w;
    }
};

// The control frame carries positions and shape metadata. Rank 0 borrows the prepared
// patches until encode_vision completes. The other rank receives them through the GPU link.
struct VisionChunkSideband {
    using Chunk = cache::StepPlan::PrefillChunkPlan;

    std::int32_t rope_delta = 0;
    std::vector<std::int32_t> mrope_t, mrope_h, mrope_w;  // T positions plus the block start
    std::vector<model::VisionImageInput> images;
    bool reuse_first = false;

    static VisionChunkSideband build(const text::PreparedText& prompt, const Chunk& pf,
                                     const VisionTail& previous);
    [[nodiscard]] std::vector<std::uint8_t> serialize() const;
    static VisionChunkSideband read(std::span<const std::uint8_t> bytes, const Chunk& pf,
                                    const VisionTail& previous);

    [[nodiscard]] VisionTail tail(const Chunk& pf) const {
        if (images.empty()) return {};
        const auto& last = images.back();
        const auto next = pf.start_pos + static_cast<std::uint32_t>(pf.tokens.size());
        if (std::uint32_t(last.token_offset + last.token_count) <= next) return {};
        return {pf.request_id, next, last.token_offset, last.grid_h, last.grid_w};
    }

private:
    void validate(const Chunk& pf) const {
        using namespace vision_dims;
        const auto end = std::int64_t(pf.start_pos) + std::int64_t(pf.tokens.size());
        std::int64_t last_end = 0;
        std::int64_t total = 0;
        for (const auto& im : images) {
            const auto patches = std::int64_t(im.grid_h) * im.grid_w;
            const auto hi      = std::int64_t(im.token_offset) + im.token_count;
            if (im.grid_h <= 0 || im.grid_w <= 0 || im.grid_h % kVisionSpatialMerge ||
                im.grid_w % kVisionSpatialMerge || patches > kVisionMaxPatches - total ||
                patches != std::int64_t(im.token_count) * kVisionMergeUnit ||
                im.token_offset < last_end || im.token_offset >= end || hi <= pf.start_pos ||
                hi > std::numeric_limits<std::int32_t>::max()) {
                throw std::runtime_error("invalid vision patch dimensions or span");
            }
            total += patches;
            last_end = hi;
        }
    }
};

inline VisionChunkSideband VisionChunkSideband::build(const text::PreparedText& prompt,
                                                      const Chunk& pf, const VisionTail& previous) {
    const auto start_pos = pf.start_pos;
    const auto T = static_cast<std::uint32_t>(pf.tokens.size());
    VisionChunkSideband sb;
    sb.rope_delta = prompt.mrope_delta;
    const std::size_t ld = static_cast<std::size_t>(T) + 1u;
    sb.mrope_t.resize(ld);
    sb.mrope_h.resize(ld);
    sb.mrope_w.resize(ld);

    auto mrope_at = [&](const std::vector<std::int32_t>& arr, std::uint32_t pos) -> std::int32_t {
        if (pos < arr.size()) return arr[pos];
        return static_cast<std::int32_t>(pos) + prompt.mrope_delta;
    };
    for (std::uint32_t i = 0; i < T; ++i) {
        sb.mrope_t[i] = mrope_at(prompt.mrope_t, start_pos + i);
        sb.mrope_h[i] = mrope_at(prompt.mrope_h, start_pos + i);
        sb.mrope_w[i] = mrope_at(prompt.mrope_w, start_pos + i);
    }
    const std::uint32_t blk_start = (start_pos / 4u) * 4u;
    sb.mrope_t[T]                 = mrope_at(prompt.mrope_t, blk_start);
    sb.mrope_h[T]                 = mrope_at(prompt.mrope_h, blk_start);
    sb.mrope_w[T]                 = mrope_at(prompt.mrope_w, blk_start);

    for (const auto& pi : prompt.images) {
        if (std::int64_t(pi.token_offset) + pi.token_count <= start_pos ||
            pi.token_offset >= std::int64_t(start_pos) + T) continue;
        const auto& im = pi.image;
        if (pi.token_count <= 0 || im.patches_bf16.size() !=
                std::size_t(pi.token_count) * vision_dims::kVisionMergeUnit * vision_dims::kVisionPatchDim) {
            throw std::runtime_error("wrong number of image patches");
        }
        sb.images.push_back({im.grid_h, im.grid_w, im.patches_bf16.data(), pi.token_offset, pi.token_count});
    }
    sb.validate(pf);
    sb.reuse_first = !sb.images.empty() && previous.matches(pf, sb.images.front());
    return sb;
}

inline std::vector<std::uint8_t> VisionChunkSideband::serialize() const {
    // All fields on this same-architecture link are 32-bit words.
    std::vector<std::uint8_t> buf;
    buf.reserve((4 + 3 * mrope_t.size() + 4 * images.size()) * sizeof(std::int32_t));
    auto append = [&](const void* src, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(src);
        buf.insert(buf.end(), p, p + n);
    };
    auto word = [&](std::int32_t v) { append(&v, sizeof(v)); };
    word(rope_delta);
    word(static_cast<std::int32_t>(mrope_t.size()));
    for (const auto* axis : {&mrope_t, &mrope_h, &mrope_w}) {
        append(axis->data(), sizeof(std::int32_t) * axis->size());
    }
    word(static_cast<std::int32_t>(images.size()));
    word(reuse_first);
    for (const auto& img : images) {
        word(img.grid_h);
        word(img.grid_w);
        word(img.token_offset);
        word(img.token_count);
    }
    return buf;
}

inline VisionChunkSideband VisionChunkSideband::read(std::span<const std::uint8_t> bytes,
                                                      const Chunk& pf, const VisionTail& previous) {
    auto take = [&](void* dst, std::size_t n) {
        if (n > bytes.size()) throw std::runtime_error("truncated vision metadata");
        std::memcpy(dst, bytes.data(), n);
        bytes = bytes.subspan(n);
    };
    auto word = [&] {
        std::int32_t v;
        take(&v, sizeof(v));
        return v;
    };

    VisionChunkSideband sb;
    sb.rope_delta = word();
    const auto len = static_cast<std::size_t>(word());
    if (len != pf.tokens.size() + 1 || len > bytes.size() / (3 * sizeof(std::int32_t))) {
        throw std::runtime_error("invalid vision position count");
    }
    for (auto* axis : {&sb.mrope_t, &sb.mrope_h, &sb.mrope_w}) {
        axis->resize(len);
        take(axis->data(), sizeof(std::int32_t) * len);
    }
    const auto count = static_cast<std::size_t>(word());
    const auto reuse = word();
    if (count > pf.tokens.size() || bytes.size() != count * 4 * sizeof(std::int32_t)) {
        throw std::runtime_error("invalid vision image count or trailing bytes");
    }
    sb.images.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        sb.images.push_back({word(), word(), nullptr, word(), word()});
    }
    sb.validate(pf);
    sb.reuse_first = !sb.images.empty() && previous.matches(pf, sb.images.front());
    if (reuse != int(sb.reuse_first)) throw std::runtime_error("inconsistent image continuation");
    return sb;
}

}  // namespace qwengine::engine
