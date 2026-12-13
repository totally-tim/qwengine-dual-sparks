// GPU correctness & microbenchmark suite for QSA indexer_score_topk, qsa_attention (K8V4/K8V8),
// and GDN/PLE checkpoint save kernels across 32K -> 988K contexts.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/qsa.h"
#include "comm/comm_protocol.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void cpu_hadamard_256(float* x) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) x[i] *= inv;
}

std::vector<int32_t> make_permuted_block_table(int32_t num_pages, uint32_t seed) {
    std::vector<int32_t> bt(static_cast<std::size_t>(num_pages));
    std::iota(bt.begin(), bt.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(bt.begin(), bt.end(), rng);
    return bt;
}

// Reference top-512 indexer score + tie-break (exact ties -> lower block id, output sorted asc).
void cpu_indexer_reference(const std::vector<__nv_bfloat16>& q_idx,
                           const std::vector<__nv_bfloat16>& block_keys,
                           const std::vector<int32_t>& positions,
                           const std::vector<int32_t>* block_table, int32_t max_blocks,
                           int32_t token, std::vector<int32_t>& out_sel, int32_t& out_count) {
    const int32_t p  = positions[std::size_t(token)];
    const int32_t nb = std::min(max_blocks, (p + 1) / 4);
    if (nb <= 512) {
        out_count = nb;
        out_sel.resize(static_cast<std::size_t>(nb));
        std::iota(out_sel.begin(), out_sel.end(), 0);
        return;
    }
    std::vector<std::pair<float, int32_t>> scores(static_cast<std::size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t phys = block_table
                                 ? (((*block_table)[std::size_t(b >> 4)] << 4) | (b & 15))
                                 : b;
        float total = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(token) * 4 + h) * 128;
            const std::size_t k_off = static_cast<std::size_t>(phys) * 128;
            float dot               = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot += __bfloat162float(q_idx[q_off + d]) * __bfloat162float(block_keys[k_off + d]);
            }
            if (dot > 0.0f) total += dot;
        }
        scores[std::size_t(b)] = {total, b};
    }
    std::partial_sort(scores.begin(), scores.begin() + 512, scores.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    out_count = 512;
    out_sel.resize(512);
    for (int i = 0; i < 512; ++i) out_sel[std::size_t(i)] = scores[std::size_t(i)].second;
    std::sort(out_sel.begin(), out_sel.end());
}

template <class T>
DeviceBuffer to_device(const std::vector<T>& data) {
    DeviceBuffer buffer(data.size() * sizeof(data[0]));
    buffer.copy_from_host(data.data(), buffer.bytes);
    return buffer;
}

// A group can straddle the dense cutoff even when every member references
// the same first 2,048 tokens. The fifth sequence exercises TP2 partitioning
// while the first four sequences continue to select locally on each rank.
void test_mixed_indexer_prefix() {
    constexpr int pages = 4097, blocks = pages * 16;
    constexpr int short_pages = 385, long_base = 4 * short_pages, max_rows = 5 * 4;
    const auto zero = __float2bfloat16(0.f);
    std::vector<__nv_bfloat16> q(max_rows * 512, zero);
    for (int i = 0; i < max_rows; ++i) q[i * 512] = __float2bfloat16(1.f);
    // Exactly the first 512 blocks win for every row. Poisoning scores with
    // zero makes an omitted tile lose to the lower-scoring suffix.
    std::vector<__nv_bfloat16> keys((long_base + pages) * 16 * 128, zero);
    for (int p = 0; p < long_base + pages; ++p) {
        const int logical = p < long_base ? p % short_pages : p - long_base;
        for (int j = 0; j < 16; ++j) {
            keys[(16 * p + j) * 128] = __float2bfloat16(logical < 32 ? 2.f : 1.f);
        }
    }
    auto dq = to_device(q), dk = to_device(keys);
    DeviceBuffer ws(indexer_score_workspace_bytes(max_rows, blocks));
    DeviceBuffer selected(max_rows * 512 * sizeof(int32_t)), counts(max_rows * sizeof(int32_t));
    DeviceBuffer left(512 * max_rows * sizeof(comm::TopKPair)), right(left.bytes);
    std::vector<int32_t> ids(max_rows * 512), sizes(max_rows), want(512);
    std::iota(want.begin(), want.end(), 0);

    auto run = [&](int width, int last, int short_seq, int layout, bool split) {
        const int batch = split ? 5 : 2;
        const int rows = batch * width;
        const int shared_pages = (last + 1 - width) / 64;
        std::vector<int32_t> tables(batch * pages), positions(rows);
        for (int b = 0; b < batch; ++b) {
            const int longer = std::max(2304, last + 1);
            const int pos = b == 4 ? 262144 : b == short_seq ? last + 1 - width : longer;
            for (int t = 0; t < width; ++t) positions[b * width + t] = pos + t;
            for (int p = 0; p < (b == 4 ? pages : short_pages); ++p) {
                // All private, common prefix, or one divergent page in each 16-page tile.
                const bool share = b < 4 && p < shared_pages &&
                                   (layout == 1 || (layout == 2 && p % 16 != 7));
                tables[b * pages + p] = share ? p : b * short_pages + p;
            }
        }
        auto dp = to_device(positions), dt = to_device(tables);
        const auto* queries = static_cast<const __nv_bfloat16*>(dq.p);
        const auto* history = static_cast<const __nv_bfloat16*>(dk.p);
        const auto* pos = static_cast<const int32_t*>(dp.p);
        const auto* bt = static_cast<const int32_t*>(dt.p);
        auto* sel = static_cast<int32_t*>(selected.p);
        auto* cnt = static_cast<int32_t*>(counts.p);
        ws.fill(0);
        selected.fill(0xff);
        counts.fill(0xff);
        if (!split) {
            indexer_score_topk_batched(queries, history, pos, bt, pages, batch, width, blocks,
                                       ws.p, ws.bytes, sel, cnt, nullptr);
        } else {
            auto* a = static_cast<comm::TopKPair*>(left.p);
            auto* b = static_cast<comm::TopKPair*>(right.p);
            for (int rank = 0; rank < 2; ++rank) {
                indexer_score_partition(queries, history, nullptr, nullptr, pos, bt, batch, width,
                                        rank, blocks, ws.p, ws.bytes, sel, cnt, pages,
                                        rank ? b : a, nullptr);
            }
            indexer_merge_partitions(a, b, rows, sel, nullptr);
        }
        selected.copy_to_host(ids.data(), selected.bytes);
        counts.copy_to_host(sizes.data(), counts.bytes);
        bool ok = true;
        for (int t = 0; t < rows; ++t) {
            ok &= sizes[t] == 512 && std::equal(want.begin(), want.end(), ids.begin() + 512 * t);
        }
        require(ok, "mixed indexer prefix width=" + std::to_string(width) +
                        " last=" + std::to_string(last) + " short_seq=" + std::to_string(short_seq) +
                        " layout=" + std::to_string(layout) + " split=" + std::to_string(split));
    };
    // The two rows require different tiles per CTA. A divergent page
    // in the second tile must also prevent ownership of the first from
    // shifting between peers that disagree about the tile interval.
    for (int shorter : {0, 1}) run(4, 24575, shorter, 2, false);
    for (int width = 1; width <= 4; ++width) {
        for (int last : {2050, 2051}) {
            for (int short_seq : {0, 1}) {
                for (int layout : {0, 1, 2}) {
                    run(width, last, short_seq, layout, false);
                    run(width, last, short_seq, layout, true);
                }
            }
        }
    }
}

void test_batched_indexer(int width, bool check_cutoffs = false) {
    constexpr int batch = 11;
    const int pages = check_cutoffs ? 513 : 384;
    const int blocks = pages * 16;
    const int rows = batch * width;
    std::vector<int32_t> tables(batch * pages);
    std::vector<int32_t> positions(rows);
    std::vector<__nv_bfloat16> q(rows * 512), keys(blocks * 128);
    std::mt19937 rng(187);
    for (auto& x : q) x = __float2bfloat16(static_cast<int>(rng() % 9) - 4);
    for (auto& x : keys) x = __float2bfloat16(static_cast<int>(rng() % 7) - 3);

    for (int b = 0; b < batch; ++b) {
        auto table = make_permuted_block_table(pages, b / 4 + 66);
        // Diverge at a single page in the middle of a tile. The next group
        // contains a short history and padding. The final group is incomplete.
        if (b == 2) std::swap(table[61], table[pages - 1]);
        std::copy(table.begin(), table.end(), tables.begin() + b * pages);
        for (int t = 0; t < width; ++t) {
            const int pos = b == 5 ? 1950 : (b == 7 ? 8189 : 14400 - b * 11 - (b == 10 ? 609 : 0));
            positions[b * width + t] = b == 6 ? -1 : pos + t;
        }
    }

    if (check_cutoffs) {
        // Exercise both sides of each select dispatch, with ties spanning warps.
        constexpr int lengths[batch] = {513, 1024, 1025, 2048, 2049, 4095,
                                        4096, 4097, 5382, 6144, 6145};
        for (int b = 0; b < batch; ++b) {
            for (int t = 0; t < width; ++t) positions[b * width + t] = 4 * lengths[b] - 1 + t;
            if (b % 3 == 0) {
                std::fill_n(q.begin() + b * width * 512, width * 512, __float2bfloat16(0.0f));
            }
        }
    }
    // Rank 0 wins every all-equal tie, including those spanning the split.
    std::fill_n(q.begin(), 512, __float2bfloat16(0.0f));
    auto dq = to_device(q), dk = to_device(keys), dp = to_device(positions), dt = to_device(tables);
    DeviceBuffer ws(indexer_score_workspace_bytes(rows, blocks));
    DeviceBuffer selected(rows * 512 * sizeof(int32_t));
    DeviceBuffer counts(rows * sizeof(int32_t));
    indexer_score_topk_batched(static_cast<const __nv_bfloat16*>(dq.p),
                               static_cast<const __nv_bfloat16*>(dk.p),
                               static_cast<const int32_t*>(dp.p), static_cast<const int32_t*>(dt.p),
                               pages, batch, width, blocks, ws.p, ws.bytes,
                               static_cast<int32_t*>(selected.p), static_cast<int32_t*>(counts.p), nullptr);
    std::vector<int32_t> ids(rows * 512), sizes(rows);
    selected.copy_to_host(ids.data(), selected.bytes);
    counts.copy_to_host(sizes.data(), counts.bytes);
    DeviceBuffer left(512 * rows * sizeof(comm::TopKPair)), right(left.bytes);
    auto score_rank = [&](int rank, size_t bytes) {
        indexer_score_partition(
            static_cast<const __nv_bfloat16*>(dq.p), static_cast<const __nv_bfloat16*>(dk.p),
            nullptr, nullptr, static_cast<const int32_t*>(dp.p), static_cast<const int32_t*>(dt.p),
            batch, width, rank, blocks, ws.p, bytes, static_cast<int32_t*>(selected.p),
            static_cast<int32_t*>(counts.p), pages,
            static_cast<comm::TopKPair*>(rank ? right.p : left.p), nullptr);
    };
    auto must_reject = [&](int rank, size_t bytes) {
        try {
            score_rank(rank, bytes);
        } catch (const std::invalid_argument&) {
            return;
        }
        require(false, "accepted an invalid QSA partition");
    };
    must_reject(2, ws.bytes);
    must_reject(0, ws.bytes - 1);
    score_rank(0, ws.bytes);
    score_rank(1, ws.bytes);
    indexer_merge_partitions(static_cast<const comm::TopKPair*>(left.p),
                             static_cast<const comm::TopKPair*>(right.p), rows,
                             static_cast<int32_t*>(selected.p), nullptr);
    std::vector<int32_t> merged(rows * 512), local_sizes(rows);
    selected.copy_to_host(merged.data(), selected.bytes);
    counts.copy_to_host(local_sizes.data(), counts.bytes);
    for (int b = 0; b < batch; ++b) {
        const auto start = tables.begin() + b * pages;
        const std::vector<int32_t> table(start, start + pages);
        for (int t = b * width; t < (b + 1) * width; ++t) {
            std::vector<int32_t> want;
            int32_t count;
            cpu_indexer_reference(q, keys, positions, &table, blocks, t, want, count);
            require(local_sizes[t] == count &&
                        std::equal(want.begin(), want.end(), merged.begin() + t * 512) &&
                        sizes[t] == count && std::equal(want.begin(), want.end(), ids.begin() + t * 512),
                    "batched indexer mismatch for width " + std::to_string(width) +
                        " at row " + std::to_string(t));
        }
    }
}

void test_indexer_case(const char* name, int32_t tokens, int32_t pos0, int32_t num_pages,
                       bool use_bt, bool all_zero, bool inject_ties, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const int32_t total_blocks = num_pages * 16;
    const int32_t max_blocks   = std::max<int32_t>(1, (pos0 + tokens) / 4);
    require(max_blocks <= total_blocks, "max_blocks <= total_blocks");

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(tokens) * 4 * 128);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(total_blocks) * 128);
    if (all_zero) {
        for (auto& v : h_q) v = __float2bfloat16(0.0f);
        for (auto& v : h_k) v = __float2bfloat16(0.0f);
    } else if (inject_ties) {
        // Exactly 200 strictly higher scores, then 1,300 tied blocks. Keep
        // all four query heads identical so noise cannot break the tie.
        std::fill(h_q.begin(), h_q.end(), __float2bfloat16(1.0f));
        std::fill(h_k.begin(), h_k.end(), __float2bfloat16(0.0f));
        for (int32_t b = 0; b < std::min(total_blocks, 1500); ++b) {
            std::fill_n(h_k.data() + static_cast<std::size_t>(b) * 128, 128,
                        __float2bfloat16(b < 200 ? 2.0f : 1.0f));
        }
    } else {
        for (auto& v : h_q) v = __float2bfloat16(nd(rng));
        for (auto& v : h_k) v = __float2bfloat16(nd(rng));
    }

    std::vector<int32_t> h_pos(static_cast<std::size_t>(tokens));
    for (int32_t t = 0; t < tokens; ++t) h_pos[std::size_t(t)] = pos0 + t;

    std::vector<int32_t> h_bt;
    DeviceBuffer d_bt;
    if (use_bt) {
        h_bt = make_permuted_block_table(num_pages, seed + 17);
        d_bt = DeviceBuffer(h_bt.size() * sizeof(int32_t));
        d_bt.copy_from_host(h_bt.data(), d_bt.bytes);
    }

    DeviceBuffer d_q(h_q.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(h_k.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
    DeviceBuffer d_sel(static_cast<std::size_t>(tokens) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt(static_cast<std::size_t>(tokens) * sizeof(int32_t));
    const std::size_t ws_bytes = indexer_score_workspace_bytes(tokens, max_blocks);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    d_q.copy_from_host(h_q.data(), d_q.bytes);
    d_k.copy_from_host(h_k.data(), d_k.bytes);
    d_pos.copy_from_host(h_pos.data(), d_pos.bytes);

    indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q.p),
                       static_cast<const __nv_bfloat16*>(d_k.p),
                       static_cast<const int32_t*>(d_pos.p), tokens, max_blocks, d_ws.p, d_ws.bytes,
                       static_cast<int32_t*>(d_sel.p), static_cast<int32_t*>(d_cnt.p), nullptr,
                       use_bt ? static_cast<const int32_t*>(d_bt.p) : nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_sel(static_cast<std::size_t>(tokens) * 512);
    std::vector<int32_t> got_cnt(static_cast<std::size_t>(tokens));
    d_sel.copy_to_host(got_sel.data(), d_sel.bytes);
    d_cnt.copy_to_host(got_cnt.data(), d_cnt.bytes);

    // Check first, middle, and last few tokens against CPU exact reference.
    std::vector<int32_t> check_toks = {0, std::min(1, tokens - 1), tokens / 2, tokens - 1};
    std::sort(check_toks.begin(), check_toks.end());
    check_toks.erase(std::unique(check_toks.begin(), check_toks.end()), check_toks.end());

    int mismatches = 0;
    for (int32_t t : check_toks) {
        std::vector<int32_t> ref_sel;
        int32_t ref_cnt = 0;
        cpu_indexer_reference(h_q, h_k, h_pos, use_bt ? &h_bt : nullptr, max_blocks, t, ref_sel,
                              ref_cnt);
        require(got_cnt[std::size_t(t)] == ref_cnt,
                std::string(name) + ": count mismatch at tok " + std::to_string(t));
        // Verify strictly ascending and within [0, nb)
        const int32_t nb = std::min(max_blocks, (h_pos[std::size_t(t)] + 1) / 4);
        for (int32_t i = 0; i < ref_cnt; ++i) {
            const int32_t g = got_sel[static_cast<std::size_t>(t) * 512 + i];
            require(g >= 0 && g < nb, std::string(name) + ": out-of-range block id");
            if (i > 0) {
                const int32_t prev = got_sel[static_cast<std::size_t>(t) * 512 + (i - 1)];
                require(prev < g, std::string(name) + ": selected blocks not strictly ascending");
            }
            if (g != ref_sel[std::size_t(i)]) {
                ++mismatches;
            }
        }
    }
    // Verify exact top-512 match against CPU reference (allowing at most 1-ULP <= 1e-4 FP32
    // Tensor-Core vs sequential-sum boundary tie on random Gaussian floats; 0 mismatches for ties/zeros/dense).
    if (all_zero || inject_ties || max_blocks <= 512) {
        require(mismatches == 0,
                std::string(name) + ": expected 0 mismatches, got " + std::to_string(mismatches));
    } else if (mismatches > 0) {
        int set_diffs      = 0;
        double max_rel_gap = 0.0;
        for (int32_t t : check_toks) {
            std::vector<int32_t> ref_sel;
            int32_t ref_cnt = 0;
            cpu_indexer_reference(h_q, h_k, h_pos, use_bt ? &h_bt : nullptr, max_blocks, t,
                                  ref_sel, ref_cnt);
            std::set<int32_t> rs(ref_sel.begin(), ref_sel.end());
            auto score_of = [&](int32_t b) -> double {
                const int32_t pb = use_bt ? ((h_bt[static_cast<std::size_t>(b >> 4)] << 4) | (b & 15)) : b;
                const std::size_t k_off = static_cast<std::size_t>(pb) * 128;
                double s = 0.0;
                for (int h = 0; h < 4; ++h) {
                    const std::size_t q_off = (static_cast<std::size_t>(t) * 4 + h) * 128;
                    float dot = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dot += __bfloat162float(h_q[q_off + d]) * __bfloat162float(h_k[k_off + d]);
                    }
                    if (dot > 0.0f) s += dot;
                }
                return s;
            };
            double ref_min = 1e30;
            for (int32_t b : ref_sel) ref_min = std::min(ref_min, score_of(b));
            for (int32_t i = 0; i < ref_cnt; ++i) {
                const int32_t g = got_sel[static_cast<std::size_t>(t) * 512 + i];
                if (!rs.count(g)) {
                    ++set_diffs;
                    const double sg  = score_of(g);
                    const double rel = (ref_min > 1e-6) ? std::max(0.0, (ref_min - sg) / ref_min) : 0.0;
                    max_rel_gap      = std::max(max_rel_gap, rel);
                }
            }
        }
        require(set_diffs <= 2 && max_rel_gap <= 1e-4,
                std::string(name) + ": set_diffs=" + std::to_string(set_diffs) +
                    " max_rel_gap=" + std::to_string(max_rel_gap));
    }
    std::cout << "  [PASS] indexer " << name << " (T=" << tokens << ", pos0=" << pos0
              << ", bt=" << use_bt << ", mismatches=" << mismatches << ")\n";
}

// Compare packed and isolated K8V8 from projected QKV to the input of o_proj. Odd offsets
// and shuffled pages keep a sequence's local pair layout independent of its slot.
void test_packed_k8v8(const std::vector<int32_t>& lengths) {
    using BF = __nv_bfloat16;
    constexpr int qkv_ld = dims::kQsaQkvRows / 2, out_ld = dims::kQsaAttnOut / 2;
    constexpr auto format = QsaKvFormat::K8V8;
    QsaPackedSeqTable table{};
    std::vector<int32_t> pos;
    int pages = 0;
    for (int length : lengths) {
        const int offset = static_cast<int>(pos.size());
        const int seq = table.num_seqs++;
        table.seqs[seq] = {offset, length, 0, seq, nullptr};
        for (int t = 0; t < length; ++t) pos.push_back(t);
        pages += (length + 63) / 64;
    }
    auto tables = to_device(make_permuted_block_table(pages, 123));
    const auto* bt = static_cast<const int32_t*>(tables.p);
    for (int i = 0; i < table.num_seqs; ++i) {
        table.seqs[i].block_table = bt;
        bt += (table.seqs[i].length + 63) / 64;
    }
    std::mt19937 rng(1701);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<BF> input(pos.size() * qkv_ld);
    for (auto& x : input) x = __float2bfloat16(sample(rng));
    auto qkv = to_device(input), positions = to_device(pos);
    auto q_norm = to_device(std::vector<float>(dims::kQsaHeadDim, 1.0f));
    auto k_norm = to_device(std::vector<float>(dims::kQsaHeadDim, 0.875f));
    const auto* qw = static_cast<const float*>(q_norm.p);
    const auto* kw = static_cast<const float*>(k_norm.p);
    const auto* tokens = static_cast<const BF*>(qkv.p);
    const auto* ids = static_cast<const int32_t*>(positions.p);
    DeviceBuffer payload(qsa_kv_layer_bytes(format, pages * 64, 1));
    auto cache = qsa_kv_cache_view(format, payload.p, pages * 64, 1);
    DeviceBuffer query(pos.size() * out_ld * sizeof(BF)), result(query.bytes);
    auto* q = static_cast<BF*>(query.p);
    auto* out = static_cast<BF*>(result.p);

    payload.fill(0xff);
    query.fill(0xff);
    result.fill(0xff);
    for (int i = 0; i < table.num_seqs; ++i) {
        const auto& seq = table.seqs[i];
        const int off = seq.offset;
        qsa_qk_norm_rope_kv_append(cache, tokens + off * qkv_ld, qw, kw, ids + off,
                                   seq.length, q + off * out_ld, nullptr, nullptr, seq.block_table);
        qsa_attention(cache, q + off * out_ld, tokens + off * qkv_ld, ids + off, nullptr, nullptr,
                      seq.length, nullptr, 0, out + off * out_ld, nullptr, seq.block_table);
    }
    auto bytes = [](const DeviceBuffer& src) {
        std::vector<std::uint8_t> v(src.bytes);
        src.copy_to_host(v.data(), v.size());
        return v;
    };
    const auto want_q = bytes(query), want_kv = bytes(payload);
    std::vector<BF> expected(pos.size() * out_ld), got(expected.size());
    result.copy_to_host(expected.data(), result.bytes);
    require(std::all_of(expected.begin(), expected.end(), [](BF x) {
                return std::isfinite(__bfloat162float(x));
            }), "K8V8 single produced non-finite output");
    require(std::any_of(expected.begin(), expected.end(), [](BF x) {
                return __bfloat162float(x) != 0.0f;
            }), "K8V8 single produced only zeros");
    payload.fill(0xff);
    query.fill(0);
    result.fill(0xff);
    qsa_qk_norm_rope_kv_append_packed(cache, tokens, qw, kw, ids, table, q, nullptr, nullptr);
    require(bytes(query) == want_q, "packed K8V8 Q differs");
    require(bytes(payload) == want_kv, "packed K8V8 cache or scale differs");
    qsa_attention_packed(cache, q, tokens, ids, nullptr, nullptr, table, nullptr, 0, out, nullptr);
    result.copy_to_host(got.data(), result.bytes);
    require(std::memcmp(expected.data(), got.data(), result.bytes) == 0,
            "packed TP2 K8V8 attention differs from isolated prefill");
    std::cout << "  [PASS] packed TP2 K8V8 (tokens=" << pos.size() << ")\n";
}

void test_sparse_pair_cursor(int kv_heads) {
    using BF = __nv_bfloat16;
    constexpr int pages = 64, capacity = pages * 64;
    constexpr int tokens = 19, start = 3101, blocks = 37;
    const int out_ld = 2048 * kv_heads;
    const int kv_ld  = 256 * kv_heads;
    std::mt19937 rng(1701 + kv_heads);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    auto random_device = [&](int count) {
        std::vector<BF> host(count);
        for (auto& x : host) x = __float2bfloat16(sample(rng));
        return to_device(host);
    };
    auto data = [](const DeviceBuffer& buffer) { return static_cast<const BF*>(buffer.p); };
    auto integers = [](const DeviceBuffer& buffer) { return static_cast<const int32_t*>(buffer.p); };

    auto table = to_device(make_permuted_block_table(pages, rng()));
    std::vector<int32_t> indices(capacity);
    std::iota(indices.begin(), indices.end(), 0);
    auto positions = to_device(indices);
    const auto* bt = integers(table);
    const auto* pos = integers(positions) + start;
    auto k = random_device(capacity * kv_ld);
    auto v = random_device(capacity * kv_ld);
    constexpr auto format = QsaKvFormat::K8V4;
    DeviceBuffer payload(qsa_kv_layer_bytes(format, capacity, kv_heads));
    const auto cache = qsa_kv_cache_view(format, payload.p, capacity, kv_heads);
    qsa_kv_append(cache, data(k), data(v), kv_ld, integers(positions), capacity, nullptr, bt);

    // Alternating disjoint lists keep both cursors live across multiple
    // chunks, including iterations with and without a 32-block refill.
    auto q = random_device(tokens * out_ld);
    auto qkv = random_device(tokens * kv_heads * 4608);
    std::vector<int32_t> lists(tokens * 512);
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < blocks; ++i) lists[t * 512 + i] = 2 * i + (t & 1);
    }
    auto selected = to_device(lists);
    auto counts = to_device(std::vector<int32_t>(tokens, blocks));
    const auto* sel = integers(selected);
    const auto* cnt = integers(counts);
    std::vector<BF> expected(tokens * out_ld), got(expected.size());
    DeviceBuffer result(got.size() * sizeof(BF));
    auto* out = static_cast<BF*>(result.p);
    result.fill(0xff);
    qsa_attention(cache, data(q), data(qkv), pos, sel, cnt, tokens, nullptr, 0, out, nullptr, bt);
    result.copy_to_host(expected.data(), result.bytes);
    bool nonzero = false;
    for (BF x : expected) {
        const float y = __bfloat162float(x);
        require(std::isfinite(y), "K8V4 attention produced non-finite values");
        nonzero |= y != 0.0f;
    }
    require(nonzero, "K8V4 sparse fixture returned only zeroes");

    QsaPackedSeqTable packed{};
    packed.num_seqs = 1;
    packed.seqs[0] = {0, tokens, start, 0, bt};
    result.fill(0xff);
    qsa_attention_packed(cache, data(q), data(qkv), pos, sel, cnt, packed, nullptr, 0, out, nullptr);
    result.copy_to_host(got.data(), result.bytes);
    require(std::memcmp(expected.data(), got.data(), result.bytes) == 0, "K8V4 packed cursor mismatch");
    result.fill(0xff);
    qsa_attention_batched(cache, data(q), data(qkv), pos, sel, cnt, bt, pages, 1, tokens, nullptr, 0,
                          out, nullptr);
    result.copy_to_host(got.data(), result.bytes);
    require(std::memcmp(expected.data(), got.data(), result.bytes) == 0, "K8V4 batched cursor mismatch");
    // A masked first row does not imply the rest of the sequence is masked.
    indices[start] = -1;
    positions.copy_from_host(indices.data(), positions.bytes);
    result.fill(0xff);
    qsa_attention_batched(cache, data(q), data(qkv), pos, sel, cnt, bt, pages, 1, tokens, nullptr, 0,
                          out, nullptr);
    result.copy_to_host(got.data(), result.bytes);
    require(std::all_of(got.begin(), got.begin() + out_ld, [](BF x) {
                return __bfloat162float(x) == 0.0f;
            }), "K8V4 padding was not zeroed");
    require(std::all_of(got.begin() + out_ld, got.begin() + 2 * out_ld, [](BF x) {
                return std::isfinite(__bfloat162float(x));
            }), "K8V4 dropped the live partner of a masked row");
    std::cout << "  [PASS] K8V4 sparse pair cursor (kvh=" << kv_heads << ")\n";
}

// Two requests share 1,024 zero K/V rows. Only the second V of the second request differs.
// The first query's gate puts its BF16 output near a rounding boundary if the later
// token's larger scale is incorrectly used to quantize its probability.
void test_k8v8_masked_value_scale(int kv_heads) {
    using BF = __nv_bfloat16;
    constexpr int prefix = 1024, shared = prefix / kQsaKvPageTokens, stride = shared + 2;
    constexpr int capacity = (shared + 4) * kQsaKvPageTokens;
    constexpr auto format = QsaKvFormat::K8V8;
    constexpr float gate = 117.0f / 128.0f;
    const int qkv_ld = kv_heads * dims::kQsaQkvRows / 2;
    const int out_ld = kv_heads * dims::kQsaAttnOut / 2;
    const int v_ld = kv_heads * dims::kQsaHeadDim;
    const auto pages = make_permuted_block_table(shared + 4, 859);
    std::vector<int32_t> map(pages.begin(), pages.begin() + stride);
    map.insert(map.end(), pages.begin(), pages.begin() + shared);
    map.insert(map.end(), pages.begin() + stride, pages.end());
    auto tables = to_device(map);
    const auto* bt = static_cast<const int32_t*>(tables.p);
    DeviceBuffer payload(qsa_kv_layer_bytes(format, capacity, kv_heads));
    const auto cache = qsa_kv_cache_view(format, payload.p, capacity, kv_heads);
    payload.fill(0);  // Zero codes and zero scales are the K8V8 encoding of the shared prefix.
    auto weights = to_device(std::vector<float>(dims::kQsaHeadDim, 1.0f));
    const auto* w = static_cast<const float*>(weights.p);
    DeviceBuffer ws(qsa_attention_workspace_bytes(2 * 65, kv_heads));
    for (int n : {2, 9, 17, 64, 65}) {
        std::vector<int32_t> pos(2 * n);
        std::vector<BF> host(2 * n * qkv_ld, __float2bfloat16_rn(0.0f));
        QsaPackedSeqTable table{};
        table.num_seqs = 2;
        for (int i = 0; i < 2; ++i) {
            table.seqs[i] = {i * n, n, prefix, i, bt + i * stride};
            std::iota(pos.begin() + i * n, pos.begin() + (i + 1) * n, prefix);
            BF* row = host.data() + i * n * qkv_ld;
            for (int h = 0; h < 8 * kv_heads; ++h) {
                std::fill_n(row + (2 * h + 1) * dims::kQsaHeadDim, dims::kQsaHeadDim,
                            __float2bfloat16_rn(gate));
            }
            std::fill_n(row + qkv_ld - v_ld, v_ld, __float2bfloat16_rn(1.0f));
            std::fill_n(row + 2 * qkv_ld - v_ld, v_ld, __float2bfloat16_rn(1.0f + i / 128.0f));
        }
        auto positions = to_device(pos), input = to_device(host);
        const auto* ids = static_cast<const int32_t*>(positions.p);
        const auto* qkv = static_cast<const BF*>(input.p);
        std::vector<BF> values(2 * n * out_ld);
        DeviceBuffer query(values.size() * sizeof(BF)), result(query.bytes);
        auto* q = static_cast<BF*>(query.p);
        auto* out = static_cast<BF*>(result.p);
        qsa_qk_norm_rope_kv_append_packed(cache, qkv, w, w, ids, table, q, nullptr, nullptr);
        auto check = [&](const std::string& path) {
            result.copy_to_host(values.data(), result.bytes);
            const auto context = path + " kv_heads=" + std::to_string(kv_heads) + " n=" + std::to_string(n);
            const auto* a = values.data();
            const auto* b = a + n * out_ld;
            require(std::all_of(values.begin(), values.end(), [](BF v) {
                        return std::isfinite(__bfloat162float(v));
                    }), context + ": missing or nonfinite output");
            require(std::memcmp(a, b, out_ld * sizeof(BF)) == 0, context + ": future V affected token 0");
            require(std::memcmp(a + out_ld, b + out_ld, out_ld * sizeof(BF)) != 0,
                    context + ": token 1 did not see its own V");
            // Uniform attention over the prefix and one nonzero row. The repeated value
            // rotates to a single coefficient of 16, encoded as 448 times an FP16 scale.
            const float s = __half2float(__float2half(16.0f / 448.0f));
            const auto want = __float2bfloat16_rn(28.0f * s / ((prefix + 1) * (1.0f + std::exp(-gate))));
            require(std::all_of(a, a + out_ld, [want](BF v) {
                        return __bfloat162float(v) == __bfloat162float(want);
                    }), context + ": wrong token 0");
        };
        result.fill(0xff);
        qsa_attention_packed(cache, q, qkv, ids, nullptr, nullptr, table, ws.p, ws.bytes, out, nullptr);
        check("packed K8V8");
        result.fill(0xff);
        for (int i = 0; i < 2; ++i) {
            const int off = i * n;
            qsa_attention(cache, q + off * out_ld, qkv + off * qkv_ld, ids + off, nullptr, nullptr,
                          n, ws.p, ws.bytes, out + off * out_ld, nullptr, table.seqs[i].block_table);
        }
        check("isolated K8V8");
        auto batched = [&] {
            result.fill(0xff);
            qsa_attention_batched(cache, q, qkv, ids, nullptr, nullptr, bt, stride, 2, n, ws.p,
                                  ws.bytes, out, nullptr);
        };
        batched();
        check("batched K8V8");
        if (n < 9) continue;
        const auto reference = values;
        // Poison padding in both halves, a whole pair, and an odd tail.
        for (int t : {0, 3, 4, 5, n - 1, n + 1}) {
            pos[t] = -1;
            CUDA_CHECK(cudaMemset(q + t * out_ld, 0xff, out_ld * sizeof(BF)));
            CUDA_CHECK(cudaMemset(static_cast<BF*>(input.p) + t * qkv_ld, 0xff, qkv_ld * sizeof(BF)));
        }
        positions.copy_from_host(pos.data(), positions.bytes);
        auto check_padding = [&] {
            result.copy_to_host(values.data(), result.bytes);
            for (int t = 0; t < 2 * n; ++t) {
                const BF* row = values.data() + t * out_ld;
                if (pos[t] < 0) {
                    require(std::all_of(row, row + out_ld, [](BF v) {
                                return __bfloat162float(v) == 0.0f;
                            }), "K8V8 padded row read a poisoned gate");
                } else {
                    require(std::memcmp(row, reference.data() + t * out_ld, out_ld * sizeof(BF)) == 0,
                            "K8V8 padding changed a live row");
                }
            }
        };
        batched();
        check_padding();
        if (n > 16) {
            result.fill(0xff);
            qsa_attention_packed(cache, q, qkv, ids, nullptr, nullptr, table, ws.p, ws.bytes, out, nullptr);
            check_padding();
        }
    }
}


// Query 0 selects blocks 1..512. Query 1 either matches or selects 0..511.
// In a sorted union this shifts the nonzero values at 63 and 64 from slots
// 59 and 60 onto opposite sides of both 32-key and 64-key tile boundaries.
void test_k8v8_sparse_order(int kv_heads) {
    using BF = __nv_bfloat16;
    constexpr int prefix = 2112, pages = prefix / kQsaKvPageTokens + 1;
    constexpr int capacity = pages * kQsaKvPageTokens;
    constexpr auto format = QsaKvFormat::K8V8;
    const int out_ld = kv_heads * dims::kQsaAttnOut / 2;
    const int qkv_ld = kv_heads * dims::kQsaQkvRows / 2;
    const int v_ld = kv_heads * dims::kQsaHeadDim;
    auto table = to_device(make_permuted_block_table(pages, 864));
    const auto* bt = static_cast<const int32_t*>(table.p);
    DeviceBuffer payload(qsa_kv_layer_bytes(format, capacity, kv_heads));
    const auto cache = qsa_kv_cache_view(format, payload.p, capacity, kv_heads);
    payload.fill(0);
    std::vector<int32_t> seed(65);
    std::iota(seed.begin(), seed.end(), 0);
    auto ids = to_device(seed);
    auto k = to_device(std::vector<BF>(65 * v_ld, __float2bfloat16_rn(0.0f)));
    std::vector<BF> values(65 * v_ld, __float2bfloat16_rn(0.0f));
    std::fill_n(values.data(), v_ld, __float2bfloat16_rn(1.0f));
    std::fill_n(values.data() + 63 * v_ld, v_ld, __float2bfloat16_rn(1.0f));
    std::fill_n(values.data() + 64 * v_ld, v_ld, __float2bfloat16_rn(-129.0f / 128.0f));
    auto v = to_device(values);
    qsa_kv_append(cache, static_cast<const BF*>(k.p), static_cast<const BF*>(v.p), v_ld,
                  static_cast<const int32_t*>(ids.p), 65, nullptr, bt);
    for (int n : {17, 64}) {
        QsaPackedSeqTable packed{};
        packed.num_seqs = 2;
        std::vector<int32_t> positions(2 * n), selected(2 * n * dims::kIndexerTopBlocks);
        for (int i = 0; i < 2; ++i) {
            packed.seqs[i] = {i * n, n, prefix, i, bt};
            std::iota(positions.begin() + i * n, positions.begin() + (i + 1) * n, prefix);
        }
        for (int t = 0; t < 2 * n; ++t) {
            auto first = selected.begin() + t * dims::kIndexerTopBlocks;
            std::iota(first, first + dims::kIndexerTopBlocks, t == n + 1 ? 0 : 1);
        }
        auto pos = to_device(positions), sel = to_device(selected);
        auto counts = to_device(std::vector<int32_t>(2 * n, dims::kIndexerTopBlocks));
        DeviceBuffer q(2 * n * out_ld * sizeof(BF)), qkv(2 * n * qkv_ld * sizeof(BF)), result(q.bytes);
        q.fill(0);
        qkv.fill(0);
        result.fill(0xff);
        qsa_attention_packed(cache, static_cast<const BF*>(q.p), static_cast<const BF*>(qkv.p),
                             static_cast<const int32_t*>(pos.p), static_cast<const int32_t*>(sel.p),
                             static_cast<const int32_t*>(counts.p), packed, nullptr, 0,
                             static_cast<BF*>(result.p), nullptr);
        std::vector<BF> out(2 * n * out_ld);
        result.copy_to_host(out.data(), result.bytes);
        const BF* a = out.data();
        const BF* b = a + n * out_ld;
        require(std::memcmp(a, b, out_ld * sizeof(BF)) == 0, "future selection changed packed attention");
        for (int j = 0; j < out_ld; ++j) {
            require(__bfloat162float(a[j]) < 0 && __bfloat162float(a[out_ld + j]) < 0 &&
                        __bfloat162float(b[out_ld + j]) > 0, "invalid sparse attention control");
        }
        std::vector<BF> batch(out.size());
        result.fill(0xff);
        qsa_attention_batched(cache, static_cast<const BF*>(q.p), static_cast<const BF*>(qkv.p),
                              static_cast<const int32_t*>(pos.p), static_cast<const int32_t*>(sel.p),
                              static_cast<const int32_t*>(counts.p), bt, 0, 2, n, nullptr, 0,
                              static_cast<BF*>(result.p), nullptr);
        result.copy_to_host(batch.data(), result.bytes);
        require(std::memcmp(batch.data(), batch.data() + n * out_ld, out_ld * sizeof(BF)) == 0,
                "future selection changed batched attention");
        require(std::memcmp(batch.data(), out.data(), result.bytes) == 0, "K8V8 batched sparse mismatch");
    }
}


// Reference QSA K8V8 attention on CPU for a single (token, kv_head).
void cpu_qsa_k8v8_reference(const std::vector<__nv_bfloat16>& h_q,
                            const std::vector<__nv_bfloat16>& h_qkv,
                            const std::vector<uint8_t>& h_k_codes,
                            const std::vector<__half>& h_k_scales,
                            const std::vector<uint8_t>& h_v_codes,
                            const std::vector<__half>& h_v_scales,
                            const std::vector<int32_t>& h_pos,
                            const std::vector<int32_t>& h_sel,
                            const std::vector<int32_t>& h_cnt,
                            const std::vector<int32_t>* h_bt, int32_t kv_heads, int32_t token,
                            int32_t kv_head, std::vector<float>& out_heads) {
    const int32_t heads  = kv_heads * 8;
    const int32_t qkv_ld = (kv_heads == 2) ? 9216 : 4608;
    const int32_t p      = h_pos[std::size_t(token)];
    const int32_t nb     = (p + 1) / 4;
    const bool dense     = nb <= 512;

    std::vector<int32_t> keys;
    if (dense) {
        keys.resize(static_cast<std::size_t>(p + 1));
        std::iota(keys.begin(), keys.end(), 0);
    } else {
        const int32_t c = h_cnt[std::size_t(token)];
        keys.reserve(static_cast<std::size_t>(c * 4 + 4));
        for (int32_t i = 0; i < c; ++i) {
            const int32_t blk = h_sel[static_cast<std::size_t>(token) * 512 + i];
            for (int j = 0; j < 4; ++j) keys.push_back(blk * 4 + j);
        }
        for (int32_t pos = nb * 4; pos <= p; ++pos) keys.push_back(pos);
    }

    auto code_off = [&](int32_t pos_k) -> std::size_t {
        const int32_t lpage = pos_k >> 6;
        const int32_t ppage = h_bt ? (*h_bt)[std::size_t(lpage)] : lpage;
        const int32_t off   = pos_k & 63;
        return static_cast<std::size_t>(256) * 64 *
                   (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(kv_heads) * ppage) +
               static_cast<std::size_t>(256) * off;
    };
    auto scale_off = [&](int32_t pos_k) -> std::size_t {
        const int32_t lpage = pos_k >> 6;
        const int32_t ppage = h_bt ? (*h_bt)[std::size_t(lpage)] : lpage;
        const int32_t off   = pos_k & 63;
        return static_cast<std::size_t>(64) *
                   (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(kv_heads) * ppage) +
               static_cast<std::size_t>(off);
    };

    out_heads.assign(8 * 256, 0.0f);
    for (int h = 0; h < 8; ++h) {
        const int32_t qh = kv_head * 8 + h;
        float q_rot[256];
        for (int d = 0; d < 256; ++d) {
            q_rot[d] = __bfloat162float(
                h_q[(static_cast<std::size_t>(token) * heads + qh) * 256 + d]);
        }
        cpu_hadamard_256(q_rot);

        std::vector<float> scores(keys.size());
        float max_s = -1e30f;
        for (std::size_t ki = 0; ki < keys.size(); ++ki) {
            const int32_t pk     = keys[ki];
            const std::size_t co = code_off(pk);
            const float ks       = __half2float(h_k_scales[scale_off(pk)]);
            float dot            = 0.0f;
            for (int d = 0; d < 256; ++d) {
                __nv_fp8_e4m3 f8;
                f8.__x = h_k_codes[co + d];
                dot += q_rot[d] * float(f8);
            }
            scores[ki] = dot * ks * (1.0f / 16.0f);
            max_s      = std::max(max_s, scores[ki]);
        }
        float sum_p = 0.0f;
        for (float& s : scores) {
            s = std::exp(s - max_s);
            sum_p += s;
        }
        float o_rot[256] = {};
        for (std::size_t ki = 0; ki < keys.size(); ++ki) {
            const float w        = scores[ki] / sum_p;
            const int32_t pk     = keys[ki];
            const std::size_t co = code_off(pk);
            const float vs       = __half2float(h_v_scales[scale_off(pk)]);
            const float wv       = w * vs;
            for (int d = 0; d < 256; ++d) {
                __nv_fp8_e4m3 f8;
                f8.__x = h_v_codes[co + d];
                o_rot[d] += wv * float(f8);
            }
        }
        cpu_hadamard_256(o_rot);
        const std::size_t gate_base =
            static_cast<std::size_t>(token) * qkv_ld + static_cast<std::size_t>(qh) * 512 + 256;
        for (int d = 0; d < 256; ++d) {
            const float g = __bfloat162float(h_qkv[gate_base + d]);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            out_heads[static_cast<std::size_t>(h) * 256 + d] = o_rot[d] * sig;
        }
    }
}

void test_attention_case(const char* name, int32_t kv_heads, int32_t tokens, int32_t pos0,
                         int32_t num_pages, bool use_bt, float overlap, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> exp_dist(2, 10);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    const int32_t heads    = kv_heads * 8;
    const int32_t qkv_ld   = (kv_heads == 2) ? 9216 : 4608;
    const int32_t out_ld   = heads * 256;
    const int32_t cap_toks = num_pages * 64;

    const std::size_t kv_bytes = qsa_kv_layer_bytes(QsaKvFormat::K8V8, cap_toks, kv_heads);
    DeviceBuffer d_kv(kv_bytes);
    QsaKvCache cache = qsa_kv_cache_view(QsaKvFormat::K8V8, d_kv.p, cap_toks, kv_heads);

    const std::size_t n_codes  = static_cast<std::size_t>(cap_toks) * kv_heads * 256;
    const std::size_t n_scales = static_cast<std::size_t>(cap_toks) * kv_heads;
    std::vector<uint8_t> h_kc(n_codes), h_vc(n_codes);
    std::vector<__half> h_ks(n_scales), h_vs(n_scales);
    for (auto& b : h_kc) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));
    for (auto& b : h_vc) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));
    for (auto& s : h_ks) s = __float2half(0.01f + 0.02f * std::fabs(nd(rng)));
    for (auto& s : h_vs) s = __float2half(0.01f + 0.02f * std::fabs(nd(rng)));

    CUDA_CHECK(cudaMemcpy(cache.k, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.v, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.k_scale, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.v_scale, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(tokens) * heads * 256);
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(tokens) * qkv_ld);
    for (auto& v : h_q) v = __float2bfloat16(nd(rng));
    for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_pos(static_cast<std::size_t>(tokens));
    std::vector<int32_t> h_sel(static_cast<std::size_t>(tokens) * 512, 0);
    std::vector<int32_t> h_cnt(static_cast<std::size_t>(tokens), 0);

    // Build realistic sorted top-512 block lists with configurable consecutive-token overlap.
    std::vector<int32_t> cur_blocks;
    for (int32_t t = 0; t < tokens; ++t) {
        const int32_t p  = pos0 + t;
        h_pos[std::size_t(t)] = p;
        const int32_t nb = (p + 1) / 4;
        if (nb <= 512) {
            h_cnt[std::size_t(t)] = nb;
            for (int32_t i = 0; i < nb; ++i) h_sel[static_cast<std::size_t>(t) * 512 + i] = i;
        } else {
            h_cnt[std::size_t(t)] = 512;
            if (cur_blocks.empty()) {
                std::vector<int32_t> pool(static_cast<std::size_t>(nb));
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                cur_blocks.assign(pool.begin(), pool.begin() + 512);
                std::sort(cur_blocks.begin(), cur_blocks.end());
            } else {
                const int32_t replace =
                    std::clamp<int32_t>(static_cast<int32_t>(std::round(512.0f * (1.0f - overlap))),
                                        0, 512);
                std::set<int32_t> s(cur_blocks.begin(), cur_blocks.end());
                std::uniform_int_distribution<int32_t> bdist(0, nb - 1);
                for (int32_t r = 0; r < replace; ++r) {
                    const int32_t drop_idx = rng() % 512;
                    s.erase(cur_blocks[std::size_t(drop_idx)]);
                }
                while (static_cast<int32_t>(s.size()) < 512) {
                    s.insert(bdist(rng));
                }
                cur_blocks.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[static_cast<std::size_t>(t) * 512], cur_blocks.data(),
                        512 * sizeof(int32_t));
        }
    }

    std::vector<int32_t> h_bt;
    DeviceBuffer d_bt;
    if (use_bt) {
        h_bt = make_permuted_block_table(num_pages, seed + 31);
        d_bt = DeviceBuffer(h_bt.size() * sizeof(int32_t));
        d_bt.copy_from_host(h_bt.data(), d_bt.bytes);
    }

    DeviceBuffer d_q(h_q.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
    DeviceBuffer d_sel(h_sel.size() * sizeof(int32_t));
    DeviceBuffer d_cnt(h_cnt.size() * sizeof(int32_t));
    DeviceBuffer d_out(static_cast<std::size_t>(tokens) * out_ld * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes = qsa_attention_workspace_bytes(tokens, kv_heads);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    d_q.copy_from_host(h_q.data(), d_q.bytes);
    d_qkv.copy_from_host(h_qkv.data(), d_qkv.bytes);
    d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
    d_cnt.copy_from_host(h_cnt.data(), d_cnt.bytes);
    d_out.fill(0);

    auto attend = [&](int width) {
        d_pos.copy_from_host(h_pos.data(), d_pos.bytes);
        qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                      static_cast<const __nv_bfloat16*>(d_qkv.p),
                      static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                      static_cast<const int32_t*>(d_cnt.p), width, d_ws.p, d_ws.bytes,
                      static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                      use_bt ? static_cast<const int32_t*>(d_bt.p) : nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_out(static_cast<std::size_t>(width) * out_ld);
        d_out.copy_to_host(got_out.data(), got_out.size() * sizeof(__nv_bfloat16));
        return got_out;
    };
    const auto got_out = attend(tokens);
    if (kv_heads == 1 && tokens > 16) {
        // TP1 keeps the four-warp tile. Duplicate each physical page and the query/gate
        // rows so its two local KV heads can independently check the TP2 mapping.
        using BF = __nv_bfloat16;
        DeviceBuffer full_kv(qsa_kv_layer_bytes(QsaKvFormat::K8V8, cap_toks, 2));
        auto full = qsa_kv_cache_view(QsaKvFormat::K8V8, full_kv.p, cap_toks, 2);
        DeviceBuffer full_q(2 * d_q.bytes), full_qkv(2 * d_qkv.bytes), full_out(2 * d_out.bytes);
        auto duplicate = [](void* dst, const void* src, int rows, std::size_t width, std::size_t pitch) {
            for (int h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaMemcpy2D(static_cast<std::uint8_t*>(dst) + h * width, 2 * pitch,
                                        src, pitch, width, rows, cudaMemcpyDeviceToDevice));
            }
        };
        constexpr std::size_t codes = kQsaKvPageTokens * dims::kQsaHeadDim;
        constexpr std::size_t scales = kQsaKvPageTokens * sizeof(__half);
        duplicate(full.k, cache.k, num_pages, codes, codes);
        duplicate(full.v, cache.v, num_pages, codes, codes);
        duplicate(full.k_scale, cache.k_scale, num_pages, scales, scales);
        duplicate(full.v_scale, cache.v_scale, num_pages, scales, scales);
        duplicate(full_q.p, d_q.p, tokens, out_ld * sizeof(BF), out_ld * sizeof(BF));
        full_qkv.fill(0);
        duplicate(full_qkv.p, d_qkv.p, tokens, 2 * out_ld * sizeof(BF), qkv_ld * sizeof(BF));
        full_out.fill(0xff);
        qsa_attention(full, static_cast<const BF*>(full_q.p), static_cast<const BF*>(full_qkv.p),
                      static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                      static_cast<const int32_t*>(d_cnt.p), tokens, nullptr, 0,
                      static_cast<BF*>(full_out.p), nullptr, static_cast<const int32_t*>(d_bt.p));
        std::vector<BF> reference(2 * got_out.size());
        full_out.copy_to_host(reference.data(), full_out.bytes);
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < 2; ++h) {
                require(std::memcmp(reference.data() + (2 * t + h) * out_ld,
                                    got_out.data() + t * out_ld, out_ld * sizeof(BF)) == 0,
                        std::string(name) + ": TP2 K8V8 differs from TP1 at row " + std::to_string(t));
            }
        }
    }
    if (kv_heads == 1 && tokens > 16 && pos0 + tokens > dims::kQsaMaxKeys) {
        QsaPackedSeqTable packed{};
        packed.num_seqs = 1;
        packed.seqs[0] = {0, tokens, pos0, 0, static_cast<const int32_t*>(d_bt.p)};
        d_out.fill(0xff);
        qsa_attention_packed(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                             static_cast<const __nv_bfloat16*>(d_qkv.p),
                             static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                             static_cast<const int32_t*>(d_cnt.p), packed, d_ws.p, d_ws.bytes,
                             static_cast<__nv_bfloat16*>(d_out.p), nullptr);
        std::vector<__nv_bfloat16> got_packed(got_out.size());
        d_out.copy_to_host(got_packed.data(), d_out.bytes);
        require(std::memcmp(got_packed.data(), got_out.data(), d_out.bytes) == 0,
                std::string(name) + ": packed TP2 K8V8 sparse attention differs from isolated prefill");
    }
    if (kv_heads == 1 && tokens > 1 && tokens <= 16) {
        // The TP=2 draft width must not change any earlier output.
        for (int width = 1; width < tokens; ++width) {
            d_out.fill(0xff);
            const auto prefix = attend(width);
            require(std::memcmp(prefix.data(), got_out.data(), prefix.size() * sizeof(__nv_bfloat16)) == 0,
                    std::string(name) + ": attention changed with width " + std::to_string(width));
        }
        // An invalid row has no active splits. A nonfinite gate in this slot
        // must neither reach the output nor change any of the valid queries.
        const auto first = h_pos[0];
        h_pos[0] = -1;
        const std::size_t row_bytes = qkv_ld * sizeof(__nv_bfloat16);
        d_qkv.fill(0xff);
        d_qkv.copy_from_host(h_qkv.data() + qkv_ld, d_qkv.bytes - row_bytes, row_bytes);
        d_out.fill(0xff);
        const auto padded = attend(tokens);
        h_pos[0] = first;
        d_qkv.copy_from_host(h_qkv.data(), d_qkv.bytes);
        require(std::all_of(padded.begin(), padded.begin() + out_ld, [](__nv_bfloat16 x) {
                    return __bfloat162float(x) == 0.0f;
                }), std::string(name) + ": empty split used the padding gate");
        require(std::memcmp(padded.data() + out_ld, got_out.data() + out_ld,
                            (tokens - 1) * out_ld * sizeof(__nv_bfloat16)) == 0,
                std::string(name) + ": padding changed a live split row");
    }

    if (tokens > 16 && pos0 >= dims::kQsaMaxKeys) {
        // Change only the second query's selected blocks in each pair. The first
        // query must keep its reduction order even when the overlap changes.
        auto other = h_sel;
        for (int t = 1; t < tokens; t += 2) {
            auto first = other.begin() + t * dims::kIndexerTopBlocks;
            std::iota(first, first + dims::kIndexerTopBlocks, 0);
        }
        d_sel.copy_from_host(other.data(), d_sel.bytes);
        d_out.fill(0xff);
        const auto altered = attend(tokens);
        d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
        const std::size_t row_bytes = out_ld * sizeof(__nv_bfloat16);
        bool changed = false;
        for (int t = 0; t < tokens; ++t) {
            const auto* row = altered.data() + t * out_ld;
            require(std::all_of(row, row + out_ld, [](__nv_bfloat16 x) {
                        return std::isfinite(__bfloat162float(x));
                    }), std::string(name) + ": nonfinite sparse output");
            const bool differs = std::memcmp(row, got_out.data() + t * out_ld, row_bytes) != 0;
            if (t & 1) {
                changed |= differs;
            } else {
                require(!differs, std::string(name) + ": future selection affected row " + std::to_string(t));
            }
        }
        require(changed, std::string(name) + ": changing the selection had no effect");

        // End on the first token of a pair without switching the 32/64-key tile.
        const int width = tokens - 1 - (tokens & 1);
        if (width > 16 && (width >= 64) == (tokens >= 64)) {
            d_out.fill(0xff);
            const auto prefix = attend(width);
            require(std::memcmp(prefix.data(), got_out.data(), width * row_bytes) == 0,
                    std::string(name) + ": sparse output changed on truncation");
        }
    }

    std::vector<int32_t> check_toks = {0, std::min(1, tokens - 1), std::min(2, tokens - 1),
                                       std::min(3, tokens - 1), tokens - 1};
    std::sort(check_toks.begin(), check_toks.end());
    check_toks.erase(std::unique(check_toks.begin(), check_toks.end()), check_toks.end());

    double err_sq = 0.0, ref_sq = 0.0;
    double max_abs = 0.0;
    for (int32_t t : check_toks) {
        for (int32_t kvh = 0; kvh < kv_heads; ++kvh) {
            std::vector<float> ref_h;
            cpu_qsa_k8v8_reference(h_q, h_qkv, h_kc, h_ks, h_vc, h_vs, h_pos, h_sel, h_cnt,
                                   use_bt ? &h_bt : nullptr, kv_heads, t, kvh, ref_h);
            for (int h = 0; h < 8; ++h) {
                const int32_t qh = kvh * 8 + h;
                for (int d = 0; d < 256; ++d) {
                    const double r = ref_h[static_cast<std::size_t>(h) * 256 + d];
                    const double g = __bfloat162float(
                        got_out[static_cast<std::size_t>(t) * out_ld + qh * 256 + d]);
                    const double diff = g - r;
                    err_sq += diff * diff;
                    ref_sq += r * r;
                    max_abs = std::max(max_abs, std::fabs(diff));
                }
            }
        }
    }
    const double rel_rmse = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
    require(std::isfinite(rel_rmse) && rel_rmse < 0.025,
            std::string(name) + ": rel_rmse=" + std::to_string(rel_rmse));
    if (tokens >= 2 && pos0 >= 2051) {
        // With full four-key blocks, moving either query to a later block
        // boundary leaves the key list unchanged for either query.
        const int boundary = ((pos0 + tokens + 3) & ~3) - 1;
        require(boundary + 4 < cap_toks, "attention test needs one spare block");
        std::fill(h_pos.begin(), h_pos.end(), boundary);
        const auto together = attend(tokens);
        for (int t = 1; t < tokens; t += 2) h_pos[t] += 4;
        const auto separate = attend(tokens);
        require(std::memcmp(together.data(), separate.data(), d_out.bytes) == 0,
                std::string(name) + ": paired sparse merge changed the output");
    }
    std::cout << std::fixed << std::setprecision(5) << "  [PASS] attention " << name
              << " (kvh=" << kv_heads << ", T=" << tokens << ", pos0=" << pos0 << ", bt=" << use_bt
              << ", ov=" << overlap << ") rel_rmse=" << rel_rmse << " max_abs=" << max_abs << "\n";
}

void run_benchmarks() {
    std::cout << "\n=== QSA Prefill & Indexer Microbenchmark (T=2048, kv_heads=1, K8V8, 1 layer -> x10) ===\n";
    constexpr int32_t T        = 2048;
    constexpr int32_t kv_heads = 1;
    constexpr int32_t heads    = 8;
    constexpr int32_t qkv_ld   = 4608;
    constexpr int32_t out_ld   = 2048;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_ms = [&](int warmup, int iters, auto&& fn) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return double(ms) / double(iters);
    };

    // 1. GDN + PLE checkpoint save cost (TP=2)
    {
        const std::size_t gdn_pool_b = gdn_state_pool_bytes(4, 2);
        const std::size_t gdn_ckpt_b = gdn_checkpoint_pool_bytes(4, 2);
        const std::size_t ple_pool_b = 4u * dims::kPleConvState * dims::kStreamHidden * sizeof(__nv_bfloat16);
        const std::size_t ring_b     = dims::kQsaLayers * 4u * dims::kIndexerRawRing * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
        const std::size_t ple_ckpt_b = ple_checkpoint_pool_bytes(4, dims::kQsaLayers);
        DeviceBuffer d_gp(gdn_pool_b), d_gc(gdn_ckpt_b), d_pp(ple_pool_b), d_rg(ring_b), d_pc(ple_ckpt_b);
        d_gp.fill(0); d_gc.fill(0); d_pp.fill(0); d_rg.fill(0); d_pc.fill(0);
        auto gp = gdn_state_pool_bind(d_gp.p, d_gp.bytes, 4, 2);
        auto gc = gdn_checkpoint_pool_bind(d_gc.p, d_gc.bytes, 4, 2);
        auto pc = ple_checkpoint_pool_bind(d_pc.p, d_pc.bytes, 4, dims::kQsaLayers);
        const double ckpt_ms = time_ms(5, 20, [&] {
            gdn_checkpoint_save_bf16(gp, 0, gc, 1, nullptr);
            ple_checkpoint_save(static_cast<const __nv_bfloat16*>(d_pp.p),
                                static_cast<const __nv_bfloat16*>(d_rg.p), 0, pc, 1, nullptr, 4);
        });
        std::cout << std::fixed << std::setprecision(3)
                  << "GDN+PLE checkpoint save (TP=2): " << ckpt_ms << " ms ("
                  << (ckpt_ms * 1000.0) << " us)\n";
    }

    // 2. Allocate max capacity once (1M tokens = 16384 pages; K8V8 1 layer = ~541 MiB, block_keys = 64 MiB).
    constexpr int32_t kMaxCap   = 1048576;
    constexpr int32_t kMaxPages = kMaxCap / 64;
    constexpr int32_t kMaxBlks  = kMaxCap / 4;

    DeviceBuffer d_kv(qsa_kv_layer_bytes(QsaKvFormat::K8V8, kMaxCap, kv_heads));
    d_kv.fill(0x3c);  // valid non-zero FP8/FP16 bit pattern
    QsaKvCache cache = qsa_kv_cache_view(QsaKvFormat::K8V8, d_kv.p, kMaxCap, kv_heads);

    DeviceBuffer d_q_idx(std::size_t(T) * 4 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer d_bkeys(std::size_t(kMaxBlks) * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer d_q(std::size_t(T) * heads * 256 * sizeof(__nv_bfloat16));
    DeviceBuffer d_qkv(std::size_t(T) * qkv_ld * sizeof(__nv_bfloat16));
    DeviceBuffer d_out(std::size_t(T) * out_ld * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_sel(std::size_t(T) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_score_ws(indexer_score_workspace_bytes(T, kMaxBlks));
    DeviceBuffer d_attn_ws(std::max<std::size_t>(qsa_attention_workspace_bytes(T, kv_heads), 256));

    // Fill q_idx & bkeys with pseudo-random non-degenerate BF16 values on host (first 64K blocks repeated).
    {
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<__nv_bfloat16> hq(std::size_t(T) * 4 * 128);
        for (auto& v : hq) v = __float2bfloat16(nd(rng));
        d_q_idx.copy_from_host(hq.data(), d_q_idx.bytes);

        std::vector<__nv_bfloat16> hk_chunk(std::size_t(65536) * 128);
        for (auto& v : hk_chunk) v = __float2bfloat16(nd(rng));
        auto* dst = static_cast<__nv_bfloat16*>(d_bkeys.p);
        for (int c = 0; c < 4; ++c) {
            CUDA_CHECK(cudaMemcpy(dst + std::size_t(c) * 65536 * 128, hk_chunk.data(),
                                  hk_chunk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        std::vector<__nv_bfloat16> hqa(std::size_t(T) * heads * 256);
        for (auto& v : hqa) v = __float2bfloat16(nd(rng));
        d_q.copy_from_host(hqa.data(), d_q.bytes);
        d_qkv.fill(0x3c);
    }

    auto h_bt = make_permuted_block_table(kMaxPages, 999);
    DeviceBuffer d_bt(h_bt.size() * sizeof(int32_t));
    d_bt.copy_from_host(h_bt.data(), d_bt.bytes);

    const int32_t positions_sweep[] = {32768, 131072, 262144, 524288, 988000};
    for (int32_t pos0 : positions_sweep) {
        std::vector<int32_t> h_pos(T);
        for (int32_t t = 0; t < T; ++t) h_pos[std::size_t(t)] = pos0 + t;
        d_pos.copy_from_host(h_pos.data(), d_pos.bytes);
        const int32_t max_blocks = (pos0 + T) / 4;

        const double idx_id_ms = time_ms(2, 6, [&] {
            indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q_idx.p),
                               static_cast<const __nv_bfloat16*>(d_bkeys.p),
                               static_cast<const int32_t*>(d_pos.p), T, max_blocks, d_score_ws.p,
                               d_score_ws.bytes, static_cast<int32_t*>(d_sel.p),
                               static_cast<int32_t*>(d_cnt.p), nullptr, nullptr);
        });
        const double idx_bt_ms = time_ms(2, 6, [&] {
            indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q_idx.p),
                               static_cast<const __nv_bfloat16*>(d_bkeys.p),
                               static_cast<const int32_t*>(d_pos.p), T, max_blocks, d_score_ws.p,
                               d_score_ws.bytes, static_cast<int32_t*>(d_sel.p),
                               static_cast<int32_t*>(d_cnt.p), nullptr,
                               static_cast<const int32_t*>(d_bt.p));
        });

        // Build realistic 80% consecutive-token overlap selection list at this context length.
        std::mt19937 rng{static_cast<uint32_t>(pos0)};
        const int32_t nb = (pos0 + 1) / 4;
        std::vector<int32_t> h_sel(std::size_t(T) * 512);
        std::vector<int32_t> h_cnt(T, 512);
        std::vector<int32_t> cur(512);
        for (int i = 0; i < 512; ++i) cur[std::size_t(i)] = int32_t((int64_t(i) * nb) / 512);
        for (int32_t t = 0; t < T; ++t) {
            if (t > 0) {
                std::set<int32_t> s(cur.begin(), cur.end());
                for (int r = 0; r < 100; ++r) s.erase(cur[rng() % 512]);
                while (s.size() < 512) s.insert(int32_t(rng() % nb));
                cur.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[std::size_t(t) * 512], cur.data(), 512 * sizeof(int32_t));
        }
        d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
        d_cnt.copy_from_host(h_cnt.data(), d_cnt.bytes);

        const double attn_id_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr, nullptr);
        });
        const double attn_bt_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                          static_cast<const int32_t*>(d_bt.p));
        });

        // Also benchmark ~50% overlap (|U2| ~ 768 blocks, matching measured live Qwen4 text overlap).
        for (int32_t t = 0; t < T; ++t) {
            if (t > 0) {
                std::set<int32_t> s(cur.begin(), cur.end());
                for (int r = 0; r < 256; ++r) s.erase(cur[rng() % 512]);
                while (s.size() < 512) s.insert(int32_t(rng() % nb));
                cur.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[std::size_t(t) * 512], cur.data(), 512 * sizeof(int32_t));
        }
        d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
        const double attn_bt50_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                          static_cast<const int32_t*>(d_bt.p));
        });

        std::cout << std::fixed << std::setprecision(3) << "pos=" << std::setw(7) << pos0
                  << " | idx_10L: id=" << std::setw(7) << (idx_id_ms * 10.0)
                  << "ms bt=" << std::setw(7) << (idx_bt_ms * 10.0)
                  << "ms | attn_10L(ov80%): id=" << std::setw(7) << (attn_id_ms * 10.0)
                  << "ms bt=" << std::setw(7) << (attn_bt_ms * 10.0)
                  << "ms ov50_bt=" << std::setw(7) << (attn_bt50_ms * 10.0)
                  << "ms | QSA_10L_bt=" << std::setw(7) << ((idx_bt_ms + attn_bt_ms) * 10.0)
                  << "ms\n";
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
    }

    std::cout << "[test_qsa_prefill]\n";
    // Indexer correctness tests (dense, sparse, permuted block_table, ties, all-zero, >81920 blocks)
    test_mixed_indexer_prefix();
    for (int width : {1, 3, 4, 8, 14, 16}) test_batched_indexer(width);
    test_batched_indexer(1, /*check_cutoffs=*/true);
    test_indexer_case("dense_512", 64, 512, 32, false, false, false, 1);
    test_indexer_case("sparse_8k_id", 256, 32768, 544, false, false, false, 2);
    test_indexer_case("sparse_8k_bt", 256, 32768, 544, true, false, false, 3);
    test_indexer_case("sparse_8k_zeros", 128, 32768, 544, true, true, false, 4);
    test_indexer_case("sparse_8k_ties", 64, 32768, 544, true, false, true, 5);
    test_indexer_case("sparse_360k_over_bitmap", 32, 360000, 5664, true, false, false, 6);
    test_indexer_case("sparse_360k_fused", 128, 360000, 5664, true, false, false, 8);
    test_indexer_case("sparse_360k_zeros", 16, 360000, 5664, true, true, false, 7);

    // A single CTA per row. Cross the sample-count boundary mid-launch
    // and verify lower-id tie breaks through a permuted page table.
    test_indexer_case("sample_crossover", 12, 262139, 4097, true, false, true, 9);
    test_indexer_case("million_ties", 4, 1048572, 16384, true, false, true, 10);
    test_indexer_case("million_zero", 4, 1048572, 16384, false, true, false, 11);

    // Attention K8V8 correctness tests (dense, sparse, pair & quad paths, odd T, kv_heads=1/2)
    for (int kv_heads : {1, 2}) test_k8v8_masked_value_scale(kv_heads);
    for (int kv_heads : {1, 2}) test_k8v8_sparse_order(kv_heads);
    test_attention_case("split_dense_boundary", 1, 8, 1054, 20, true, 1.0f, 23);
    test_attention_case("dense_kvh1", 1, 17, 512, 32, true, 1.0f, 10);
    test_attention_case("cross_dense_limit", 1, 65, 2050, 40, true, 0.50f, 19);
    test_attention_case("same_blocks_kvh2", 2, 67, 8192, 160, true, 1.0f, 20);
    test_attention_case("sparse_kvh1_ov0", 1, 16, 8192, 160, true, 0.0f, 11);
    test_attention_case("sparse_kvh1_ov80", 1, 65, 32768, 544, true, 0.80f, 12);
    test_attention_case("sparse_kvh2_ov80", 2, 19, 8192, 160, true, 0.80f, 13);
    test_attention_case("decode_t1_kvh1", 1, 1, 32768, 544, true, 0.80f, 14);
    test_attention_case("quad_dense_kvh1", 1, 205, 512, 32, true, 1.0f, 15);
    test_attention_case("quad_sparse_kvh1_ov0", 1, 197, 8192, 160, true, 0.0f, 16);
    test_attention_case("quad_sparse_kvh1_ov50", 1, 199, 32768, 544, true, 0.50f, 17);
    test_attention_case("quad_sparse_kvh2_ov80", 2, 195, 8192, 160, true, 0.80f, 18);
    test_packed_k8v8({17, 59, 63});
    test_packed_k8v8({64, 65, 139, 190});
    test_packed_k8v8({63, 64, 59, 257});
    test_sparse_pair_cursor(1);
    test_sparse_pair_cursor(2);
    std::cout << "PASS\n";

    if (bench) {
        run_benchmarks();
    }
    return 0;
}
