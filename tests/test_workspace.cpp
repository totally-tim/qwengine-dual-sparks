// Check the actual model layout without allocating weights or running kernels.
#include "model/workspace.h"

#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace qwengine;
using model::WorkspaceBuffer;
using model::WorkspaceOptions;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void layout(WorkspaceOptions options, bool reuse) {
    const auto bytes = WorkspaceBuffer::device_bytes(options);
    std::unique_ptr<void, decltype(&std::free)> host(std::aligned_alloc(256, bytes), std::free);
    check(host != nullptr, "host allocation failed");
    bool rejected = false;
    try {
        (void)WorkspaceBuffer::view(options, host.get(), bytes - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "accepted a short workspace");

    auto w = WorkspaceBuffer::view(options, host.get(), bytes);
    const auto t = std::size_t(w.options.max_tokens);
    const auto tp = w.options.tp_size;
    const auto addr = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
    const auto score = addr(w.score_ws);
    const auto limit = addr(host.get()) + bytes;
    const auto rows = std::min<std::size_t>(t, kernels::kIndexerQueryChunk);
    const auto stride = (options.max_blocks + 3) & ~3;
    check(w.score_ws_bytes == rows * stride * sizeof(float), "wrong logical score size");

    struct Range { std::uintptr_t begin, end; };
    std::vector<Range> reserved;
    const auto reserve = [&](const void* p, std::size_t size) {
        const auto start = addr(p);
        check(start >= addr(host.get()) && start <= limit && size <= limit - start &&
                  start % 256 == 0, "workspace range or alignment");
        for (const auto& range : reserved) {
            check(start + size <= range.begin || start >= range.end, "overlapping live ranges");
        }
        reserved.push_back({start, start + size});
    };
    reserve(w.score_ws, w.score_ws_bytes);
    const auto phase = [&](const void* p, std::size_t size) {
        if (!size) {
            check(!p, "unexpected empty workspace");
        } else if (reuse && size <= w.score_ws_bytes) {
            check(addr(p) == score, "expected score reuse");
        } else {
            reserve(p, size);
        }
    };
    const auto next = [&](const void* p, std::size_t bytes, const void* q) {
        check(addr(p) + bytes <= addr(q) && addr(q) % 256 == 0, "overlapping expert temporaries");
    };
    next(w.router, t * dims::kRouterStride * sizeof(*w.router), w.shared_h);
    next(w.shared_h, t * (dims::kSharedInter / tp) * sizeof(*w.shared_h), w.y_shared);
    next(w.y_shared, t * dims::kHidden * sizeof(*w.y_shared), w.moe_decode.idx);
    next(w.moe_decode.idx, kernels::moe_decode_workspace_bytes(), w.moe_prefill.idx);
    const auto moe_bytes = addr(w.moe_prefill.idx) - addr(w.router) +
                           kernels::moe_prefill_workspace_bytes(w.options.max_tokens);
    phase(w.router, moe_bytes);
    phase(w.E, t * (2 * dims::kHidden + dims::kStreamHidden) * sizeof(*w.E));
    check(w.K == w.E + t * dims::kHidden && w.V == w.K + t * dims::kStreamHidden,
          "PLE projections overlap");
    phase(w.logits, std::size_t(w.options.logit_rows) * (dims::kVocab / tp) * sizeof(float));
    phase(w.gdn_ws, w.gdn_ws_bytes);
    if (options.has_dflash) {
        phase(w.dflash_attn_ws, kernels::dflash_attn_workspace_bytes_batched(options.max_running));
        reserve(w.dflash_attn_out, std::size_t(options.max_running) * kernels::kDflashBlockSize *
                                      kernels::kDflashHidden * sizeof(*w.dflash_attn_out));
        reserve(w.dflash_feat, std::size_t(w.dflash_max_ctx_rows) * kernels::kDflashNumTaps *
                                  kernels::kDflashHidden * sizeof(*w.dflash_feat));
    }
    reserve(w.X, t * dims::kStreamHidden * sizeof(*w.X));
    reserve(w.X_mtp, t * dims::kStreamHidden * sizeof(*w.X_mtp));
    reserve(w.mix, t * dims::kHidden * sizeof(*w.mix));
    reserve(w.c_record, t * dims::kStreamHidden * sizeof(*w.c_record));
    reserve(w.qkv, t * (dims::kQsaQkvRows / tp) * sizeof(*w.qkv));
    reserve(w.selected, t * dims::kIndexerTopBlocks * sizeof(*w.selected));
    reserve(w.counts, t * sizeof(*w.counts));
    reserve(w.local_topk, std::size_t(w.options.max_decode_tokens) * 32 * sizeof(*w.local_topk));
    reserve(w.ple_ws, w.ple_ws_bytes);
    reserve(w.attn_ws, w.attn_ws_bytes);
    if (w.linear_ws_bytes) reserve(w.linear_ws, w.linear_ws_bytes);
    for (const void* p : {w.hid_n, w.h, w.emb, w.e, w.emb_n}) {
        check(bool(p) == (tp == 1), "wrong MTP allocation");
    }
    std::printf("tp=%d blocks=%d bytes=%zu score=%zu reuse=%d\n", tp, options.max_blocks,
                bytes, w.score_ws_bytes, int(reuse));
}
}  // namespace

int run_checks() {
    WorkspaceOptions options;
    options.max_tokens = 2048;
    options.max_running = 32;
    options.has_dflash = true;
    options.tp_size = 2;
    for (const int blocks : {1024, 16384, 65536, 124156, 124160, 262144}) {
        options.max_blocks = blocks;
        layout(options, true);
    }
    auto small = options;
    small.max_tokens = 8;
    small.max_running = 1;
    layout(small, true);  // Normalized to 16 rows, no full GDN chunks.
    small.max_running = 64;
    layout(small, true);  // 512 decode rows.
    auto alternate = options;
    alternate.kv_format = qwengine::kernels::QsaKvFormat::K8V4;
    layout(alternate, false);
    alternate = options;
    alternate.tp_size = 1;
    layout(alternate, false);
    alternate = options;
    alternate.has_loop = true;
    layout(alternate, false);
    alternate = options;
    alternate.dense_bf16 = true;
    layout(alternate, false);
    alternate = options;
    alternate.has_dflash = false;
    layout(alternate, false);
    alternate = options;
    alternate.kv_format = qwengine::kernels::QsaKvFormat::BF16;
    layout(alternate, false);
    return 0;
}

int main() {
    try {
        return run_checks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "workspace check failed. %s\n", e.what());
        return 1;
    }
}
