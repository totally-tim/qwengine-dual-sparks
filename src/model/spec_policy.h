#pragma once

#include "cache/kv_allocator.h"
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace qwengine::model {

inline constexpr std::array<int, 9> kTreeBuckets = {3, 4, 5, 6, 7, 8, 10, 12, 16};

// A complete prompt continuation fills the default tree with a single path.
// The linear verifier can consume that path without predicting unused siblings.
inline bool full_lookup_chain(kernels::SpecTreeMode mode, int max_nodes,
                              bool confident, int count) noexcept {
    return mode == kernels::SpecTreeMode::Auto && max_nodes == kernels::kSpecTreeMaxDepth &&
           confident && count == kernels::kSpecTreeMaxDepth - 1;
}

// Only B=1 TP2 point-mass lookup may exceed the ordinary eight-row limit.
inline constexpr int kMaxLinearLookupTokens = 16;

// Only consider this after the scheduler authorizes eight rows. Its KV allocation
// and page-aligned checkpoints also cover a longer pass ending on that same page.
inline int wide_lookup_width(std::int64_t pos, int capacity, std::uint32_t budget) noexcept {
    static_assert(dims::kIndexerBlock == 4 && dims::kIndexerRawRing == 16 &&
                  kMaxLinearLookupTokens == 16 && dims::kMaxStepTokens == 8);
    if (pos < 0 || pos > capacity) return 0;
    // At least the anchor commits. Only phases 1 and 2 can still need keys
    // preceding it on rollback, at most two of them (see qsa.h).
    const int phase = static_cast<int>(pos % dims::kIndexerBlock);
    const int width = (phase == 0 || phase == 3) ? kMaxLinearLookupTokens : 14;
    if (budget < static_cast<unsigned>(width) || pos + width > capacity ||
        (pos + width - 1) / cache::kPageSize != (pos + dims::kMaxStepTokens - 1) / cache::kPageSize) {
        return 0;
    }
    return width;
}

// A further TP2 row costs about 0.9 ms at 200 tokens/s. Price it against
// 0.18 accepted tokens. The top choice is overconfident when the draft has
// a sizable residual tail. Its siblings already have small conditional mass.
inline int greedy_tree_budget(const kernels::SpecTreeDesc& tree) noexcept {
    float reach[kernels::kSpecTreeMaxNodes] = {1.0f};
    float best = 0.0f;
    float value = 0.0f;
    int width = 3;
    auto mass = [&](int j) {
        return j == 0 ? 1.0f : tree.expected_gain[j] - tree.expected_gain[j - 1];
    };
    for (int i = 1; i < tree.num_nodes; ++i) {
        const int p = tree.parent[i];
        const float q = mass(p) > 0.0f ? std::clamp(mass(i) / mass(p), 0.0f, 1.0f) : 0.0f;
        const float scale = tree.children[p][0] == i ? 1.0f - 0.667f * std::sqrt(1.0f - q) : 1.0f;
        reach[i] = reach[p] * (q * scale);
        if (i <= 2) continue;
        value += reach[i] - 0.18f;
        if (value > best) {
            best = value;
            width = i + 1;
        }
    }
    return width;
}

// Each expected gain is published before its corresponding child is sampled.
// For a soft proposal the decision to include that child cannot consult gains
// from later children, which already depend on the draw.
inline int select_tree_bucket(const kernels::SpecTreeDesc& tree, int min_m, int max_m,
                              float lat_slope, bool soft) noexcept {
    // Measured B=1 step latency on 2x DGX Spark, relative to M=8.
    static constexpr float kLatRel[kernels::kSpecTreeMaxNodes + 1] = {
        1.000f,
        0.634f, 0.686f, 0.737f, 0.789f, 0.846f, 0.897f, 0.949f, 1.000f,
        1.074f, 1.143f, 1.214f, 1.286f, 1.331f, 1.374f, 1.417f, 1.457f,
    };
    if (min_m >= max_m) return max_m;

    int best_m = min_m;
    float best_score = -1.0f;
    for (const int m : kTreeBuckets) {
        if (m < min_m || m > max_m) continue;
        const float rel = std::max(0.25f, 1.0f + lat_slope * (kLatRel[m] - 1.0f));
        if (soft && best_score >= 0.0f) {
            if (best_m >= tree.num_nodes) break;
            // For a multi-node step (e.g. 8 -> 10), project the first marginal
            // over the bucket. Once chosen, the entire prefix is kept.
            const float current = tree.expected_gain[best_m - 1];
            const float next = tree.expected_gain[best_m] - current;
            if ((1.0f + current + (m - best_m) * next) / rel <= best_score) break;
        }
        const int idx = std::min(m, tree.num_nodes) - 1;
        const float score = (1.0f + (idx >= 0 ? tree.expected_gain[idx] : 0.0f)) / rel;
        if (soft || score > best_score) {
            best_score = score;
            best_m = m;
        }
    }
    return best_m;
}

// A sampled row can influence a later width decision through earlier draws.
// Dropping it to T=1 only when that decision overflows its context would
// condition those draws. A forced prefix sets a draw-independent lower bound.
inline int fit_batch_width(int width, int soft_room, int forced_drafts) noexcept {
    return std::max(forced_drafts + 1, std::min(width, soft_room));
}

// The second draft distribution depends on the first token. Only the first
// concentration is known before choosing the source of a sampled chain.
inline bool prefer_lookup(float prob, int lookup_len, std::span<const float> expected,
                          int limit, bool soft, bool greedy) noexcept {
    double lookup_gain = 0.0;
    double mass = 1.0;
    for (int j = 0; j < lookup_len; ++j) {
        mass *= prob;
        lookup_gain += mass;
    }
    double draft_gain = 0.0;
    mass = 1.0;
    const int n = soft ? limit : static_cast<int>(expected.size());
    for (int j = 0; j < n; ++j) {
        mass *= expected[soft ? 0 : j];
        draft_gain += mass;
    }
    return lookup_gain > draft_gain + (greedy ? 0.15 : 0.40);
}

}  // namespace qwengine::model
