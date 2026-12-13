// GPU bit-exactness unit test suite for all speculative tree verification kernels:
//   1. PLE tree: ple_gather_dequant_tree + ple_mix_tree + ple_fold_tree vs sequential T=1
//   2. GDN tree: gdn_conv_record_tree + gdn_recurrent_record_tree + gdn_fold_tree (TP=2, 3 SMEM ckpts)
//      vs sequential T=1 along every root->node path
//   3. QSA tree: qsa_qk_norm_rope_tree_append + indexer_prepare_tree + indexer_score_topk_tree +
//      qsa_attention_tree + qsa_tree_commit across K8V8 & BF16 and across p0=61 (page boundary),
//      p0=2046 (dense->sparse boundary), and p0=2600 (sparse top-512) vs sequential T=1
//   4. Head top-K tree: head_local_topk_tree with presence & frequency penalties vs sequential ref
//   5. DFlash2 tree selector + step_tree_verify_accept (greedy + sampled + PromptLookup point-mass)
//      + step_gather_dflash_taps + step_scatter_slot_tree_dists

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/step_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
namespace k = qwengine::kernels;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

__nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }

// Builds a bushy 16-node tree that forces peak_checkpoints == 3 (complete binary tree of 15 nodes
// plus one extra depth-4 child on node 7) so every SMEM checkpoint slot 0..2 is exercised.
k::SpecTreeDesc make_bushy_16_tree(int32_t slot, int32_t pos0) {
    k::SpecTreeDesc t;
    k::spec_tree_init_root(t, 100);
    t.active_slot = slot;
    t.pos0        = pos0;
    for (int u = 1; u < 15; ++u) {
        const int p = (u - 1) / 2;
        const int c = t.num_children[p];
        t.tokens[u]         = 100 + u * 7;
        t.parent[u]         = static_cast<int8_t>(p);
        t.depth[u]          = static_cast<int8_t>(t.depth[p] + 1);
        t.dist_slot[u]      = static_cast<int8_t>(u);
        t.children[p][c]    = static_cast<int8_t>(u);
        t.num_children[p]   = static_cast<int8_t>(c + 1);
        t.num_nodes         = u + 1;
    }
    // Add node 15 as child of node 7 (depth 4) to hit M=16 and test deeper branch.
    t.tokens[15]        = 100 + 15 * 7;
    t.parent[15]        = 7;
    t.depth[15]         = 4;
    t.dist_slot[15]     = 15;
    t.children[7][0]    = 15;
    t.num_children[7]   = 1;
    t.num_nodes         = 16;
    const int peak = k::spec_tree_finalize(t);
    require(peak == 3, "expected peak_checkpoints == 3 for bushy-16");
    return t;
}

template <typename T>
void h2d(void* dst, const std::vector<T>& src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
std::vector<T> d2h(const void* src, std::size_t n) {
    std::vector<T> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

// =============================================================================================
// 1. PLE Tree Test (gather_dequant_tree + ple_mix_tree + ple_fold_tree vs sequential T=1)
void test_ple_tree_gpu() {
    constexpr int32_t kM        = 16;
    constexpr int32_t kSlot     = 2;
    constexpr int32_t kMaxSlots = 4;
    constexpr int32_t kHeadRows = 256;
    constexpr int32_t kTotalRows = kHeadRows * 16;

    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    k::SpecTreeDesc tree = make_bushy_16_tree(kSlot, 50);
    // Put an EOS at node 3 to test EOS reset inside tree.
    tree.tokens[3] = 248046;

    // Synthesize small FP8-E4M3 PLE table.
    std::vector<uint8_t> table_h(std::size_t(kTotalRows) * 128);
    for (auto& b : table_h) b = static_cast<uint8_t>((rng() % 112) + 8);  // valid non-NaN FP8 bytes
    DeviceBuffer table_d(table_h.size());
    h2d(table_d.p, table_h);

    k::PleDeviceTable tbl{};
    tbl.data         = static_cast<const uint8_t*>(table_d.p);
    tbl.multipliers[0] = 1000003LL;
    tbl.multipliers[1] = 1000033LL;
    tbl.multipliers[2] = 1000037LL;
    for (int h = 0; h < 16; ++h) {
        tbl.head_sizes[h]   = kHeadRows;
        tbl.head_offsets[h] = static_cast<int64_t>(h) * kHeadRows;
    }
    tbl.eos          = 248046;
    tbl.weight_scale = 0.25f;

    // History pool [kMaxSlots][2].
    std::vector<int32_t> hist_h(kMaxSlots * 2, tbl.eos);
    hist_h[kSlot * 2 + 0] = 42;
    hist_h[kSlot * 2 + 1] = 19;
    DeviceBuffer hist_d(hist_h.size() * sizeof(int32_t));
    h2d(hist_d.p, hist_h);

    DeviceBuffer tree_d(sizeof(k::SpecTreeDesc));
    CUDA_CHECK(cudaMemcpy(tree_d.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));

    DeviceBuffer E_tree_d(std::size_t(kM) * 2048 * sizeof(__nv_bfloat16));
    k::ple_gather_dequant_tree(tbl, static_cast<const k::SpecTreeDesc*>(tree_d.p), kM,
                               static_cast<const int32_t*>(hist_d.p),
                               static_cast<__nv_bfloat16*>(E_tree_d.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto E_tree_h = d2h<__nv_bfloat16>(E_tree_d.p, std::size_t(kM) * 2048);

    // Prepare random X, K, V, PleMixWeights, and initial conv_state.
    std::vector<float> X_init_h(std::size_t(kM) * 8192);
    std::vector<__nv_bfloat16> K_h(std::size_t(kM) * 8192), V_h(std::size_t(kM) * 2048);
    std::vector<float> nk_h(8192), nq_h(8192), nc_h(8192), cw_h(8192 * 4);
    std::vector<__nv_bfloat16> conv_init_h(std::size_t(kMaxSlots) * 9 * 8192);
    for (auto& x : X_init_h) x = dist(rng);
    for (auto& x : K_h) x = f2bf(dist(rng));
    for (auto& x : V_h) x = f2bf(dist(rng));
    for (auto& x : nk_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : nq_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : nc_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : cw_h) x = dist(rng);
    for (auto& x : conv_init_h) x = f2bf(dist(rng));

    DeviceBuffer X_tree_d(X_init_h.size() * sizeof(float));
    DeviceBuffer K_d(K_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer V_d(V_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer nk_d(nk_h.size() * sizeof(float)), nq_d(nq_h.size() * sizeof(float));
    DeviceBuffer nc_d(nc_h.size() * sizeof(float)), cw_d(cw_h.size() * sizeof(float));
    DeviceBuffer conv_pool_d(conv_init_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer c_rec_d(std::size_t(kM) * 8192 * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes = k::ple_mix_workspace_bytes(kM);
    DeviceBuffer ws_d(ws_bytes);

    h2d(X_tree_d.p, X_init_h);
    h2d(K_d.p, K_h);
    h2d(V_d.p, V_h);
    h2d(nk_d.p, nk_h);
    h2d(nq_d.p, nq_h);
    h2d(nc_d.p, nc_h);
    h2d(cw_d.p, cw_h);
    h2d(conv_pool_d.p, conv_init_h);

    k::PleMixWeights pw{static_cast<const float*>(nk_d.p),
                        static_cast<const float*>(nq_d.p),
                        static_cast<const float*>(nc_d.p),
                        static_cast<const float*>(cw_d.p)};

    k::ple_mix_tree(static_cast<float*>(X_tree_d.p),
                    static_cast<const __nv_bfloat16*>(K_d.p),
                    static_cast<const __nv_bfloat16*>(V_d.p), pw,
                    static_cast<__nv_bfloat16*>(conv_pool_d.p),
                    static_cast<__nv_bfloat16*>(c_rec_d.p),
                    static_cast<const k::SpecTreeDesc*>(tree_d.p), kM, ws_d.p, ws_bytes,
                    nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto X_tree_h = d2h<float>(X_tree_d.p, X_init_h.size());

    // Compare every node u against sequential ple_gather_dequant + ple_mix(commit_state=true)
    // along root->u path.
    DeviceBuffer E_seq_d(8 * 2048 * sizeof(__nv_bfloat16));
    DeviceBuffer X_seq_d(8 * 8192 * sizeof(float));
    DeviceBuffer K_seq_d(8 * 8192 * sizeof(__nv_bfloat16));
    DeviceBuffer V_seq_d(8 * 2048 * sizeof(__nv_bfloat16));
    DeviceBuffer conv_seq_d(9 * 8192 * sizeof(__nv_bfloat16));
    DeviceBuffer c_seq_d(8 * 8192 * sizeof(__nv_bfloat16));
    DeviceBuffer tok_seq_d(8 * sizeof(int32_t));

    // Also verify ple_fold_tree on path root->1->3->7->15 (len 5).
    std::vector<__nv_bfloat16> ref_conv_after_15;

    for (int u = 0; u < kM; ++u) {
        const int len = tree.depth[u] + 1;
        std::vector<int32_t> ptoks(len);
        std::vector<float> pX(std::size_t(len) * 8192);
        std::vector<__nv_bfloat16> pK(std::size_t(len) * 8192), pV(std::size_t(len) * 2048);
        for (int d = 0; d < len; ++d) {
            const int node = tree.ancestors[u][d];
            ptoks[d]       = tree.tokens[node];
            std::memcpy(pX.data() + std::size_t(d) * 8192,
                        X_init_h.data() + std::size_t(node) * 8192, 8192 * sizeof(float));
            std::memcpy(pK.data() + std::size_t(d) * 8192, K_h.data() + std::size_t(node) * 8192,
                        8192 * sizeof(__nv_bfloat16));
            std::memcpy(pV.data() + std::size_t(d) * 2048, V_h.data() + std::size_t(node) * 2048,
                        2048 * sizeof(__nv_bfloat16));
        }
        h2d(tok_seq_d.p, ptoks);
        h2d(X_seq_d.p, pX);
        h2d(K_seq_d.p, pK);
        h2d(V_seq_d.p, pV);
        CUDA_CHECK(cudaMemcpy(conv_seq_d.p,
                              conv_init_h.data() + std::size_t(kSlot) * 9 * 8192,
                              9 * 8192 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        k::ple_gather_dequant(tbl, static_cast<const int32_t*>(tok_seq_d.p), len, nullptr,
                              hist_h[kSlot * 2 + 0], hist_h[kSlot * 2 + 1],
                              static_cast<__nv_bfloat16*>(E_seq_d.p), nullptr);
        k::ple_mix(static_cast<float*>(X_seq_d.p),
                   static_cast<const __nv_bfloat16*>(K_seq_d.p),
                   static_cast<const __nv_bfloat16*>(V_seq_d.p), pw,
                   static_cast<__nv_bfloat16*>(conv_seq_d.p),
                   static_cast<__nv_bfloat16*>(c_seq_d.p), len, /*commit_state=*/true,
                   ws_d.p, ws_bytes, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto E_seq_h = d2h<__nv_bfloat16>(E_seq_d.p, std::size_t(len) * 2048);
        auto X_seq_h = d2h<float>(X_seq_d.p, std::size_t(len) * 8192);
        for (int i = 0; i < 2048; ++i) {
            const uint16_t a = __bfloat16_as_ushort(E_tree_h[std::size_t(u) * 2048 + i]);
            const uint16_t b = __bfloat16_as_ushort(E_seq_h[std::size_t(len - 1) * 2048 + i]);
            require(a == b, "ple_gather_dequant_tree bit mismatch at node " + std::to_string(u));
        }
        float max_diff = 0.0f;
        for (int i = 0; i < 8192; ++i) {
            const float diff = std::abs(X_tree_h[std::size_t(u) * 8192 + i] -
                                        X_seq_h[std::size_t(len - 1) * 8192 + i]);
            if (diff > max_diff) max_diff = diff;
        }
        require(max_diff < 1e-5f,
                "ple_mix_tree mismatch at node " + std::to_string(u) + ": " + std::to_string(max_diff));
        if (u == 15) {
            ref_conv_after_15 = d2h<__nv_bfloat16>(conv_seq_d.p, 9 * 8192);
        }
    }

    // Verify ple_fold_tree on winning path root->1->3->7->15.
    k::SpecTreeCommit commit{};
    commit.active_slot = kSlot;
    commit.pos0        = 50;
    commit.count       = 5;
    for (int d = 0; d < 5; ++d) commit.path[d] = tree.ancestors[15][d];
    DeviceBuffer commit_d(sizeof(commit));
    CUDA_CHECK(cudaMemcpy(commit_d.p, &commit, sizeof(commit), cudaMemcpyHostToDevice));
    k::ple_fold_tree(static_cast<__nv_bfloat16*>(conv_pool_d.p),
                     static_cast<const __nv_bfloat16*>(c_rec_d.p),
                     static_cast<const k::SpecTreeCommit*>(commit_d.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_conv = d2h<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(conv_pool_d.p) + std::size_t(kSlot) * 9 * 8192,
        9 * 8192);
    for (std::size_t i = 0; i < got_conv.size(); ++i) {
        require(__bfloat16_as_ushort(got_conv[i]) == __bfloat16_as_ushort(ref_conv_after_15[i]),
                "ple_fold_tree conv_state bit mismatch");
    }
    std::cout << "[PASS] test_ple_tree_gpu (gather_dequant + mix + fold bit-exact across 16 nodes)\n";
}

// =============================================================================================
// 2. GDN Tree Test (conv_record_tree + recurrent_record_tree + fold_tree, TP=2, 3 SMEM ckpts)
void test_gdn_tree_gpu() {
    constexpr int32_t kTp    = 2;
    constexpr int32_t kM     = 16;
    constexpr int32_t kSlot  = 1;
    constexpr int32_t kSlots = 2;
    constexpr int32_t kLayer = 0;
    const int32_t c_ch       = k::gdn_dims::conv_channels(kTp);  // 4096
    const int32_t qkvz_ld    = k::gdn_dims::qkvz_ld(kTp);        // 6144
    const int32_t v_heads    = k::gdn_dims::value_heads(kTp);    // 16
    const int32_t v_dim      = k::gdn_dims::value_dim(kTp);      // 2048

    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> gdist(-0.6f, -0.05f);
    std::uniform_real_distribution<float> bdist(0.1f, 0.9f);

    k::SpecTreeDesc tree = make_bushy_16_tree(kSlot, 100);
    DeviceBuffer tree_d(sizeof(tree));
    CUDA_CHECK(cudaMemcpy(tree_d.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));

    DeviceBuffer pool_buf(k::gdn_state_pool_bytes(kSlots, kTp));
    auto pool = k::gdn_state_pool_bind(pool_buf.p, pool_buf.bytes, kSlots, kTp);
    DeviceBuffer rec_buf(k::gdn_records_bytes(kTp, 1));
    auto rec = k::gdn_records_bind(rec_buf.p, rec_buf.bytes, kTp, 1);

    // Random initial recurrent state & conv state for (kSlot, kLayer).
    const std::size_t rec_elems  = k::gdn_dims::recurrent_layer_elems(kTp);
    const std::size_t conv_elems = k::gdn_dims::conv_layer_elems(kTp);
    std::vector<float> init_rec_h(rec_elems);
    std::vector<__nv_bfloat16> init_conv_h(conv_elems);
    for (auto& x : init_rec_h) x = dist(rng);
    for (auto& x : init_conv_h) x = f2bf(dist(rng));
    h2d(k::gdn_recurrent_state(pool, kSlot, kLayer), init_rec_h);
    h2d(k::gdn_conv_state(pool, kSlot, kLayer), init_conv_h);

    std::vector<__nv_bfloat16> qkvz_h(std::size_t(kM) * qkvz_ld);
    std::vector<float> conv_w_h(std::size_t(c_ch) * 4);
    std::vector<float> g_h(std::size_t(kM) * v_heads), beta_h(std::size_t(kM) * v_heads);
    for (auto& x : qkvz_h) x = f2bf(dist(rng));
    for (auto& x : conv_w_h) x = dist(rng);
    for (auto& x : g_h) x = gdist(rng);
    for (auto& x : beta_h) x = bdist(rng);

    DeviceBuffer qkvz_d(qkvz_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer conv_w_d(conv_w_h.size() * sizeof(float));
    DeviceBuffer g_d(g_h.size() * sizeof(float));
    DeviceBuffer beta_d(beta_h.size() * sizeof(float));
    DeviceBuffer conv_out_tree_d(std::size_t(kM) * c_ch * sizeof(__nv_bfloat16));
    DeviceBuffer core_tree_d(std::size_t(kM) * v_dim * sizeof(__nv_bfloat16));
    h2d(qkvz_d.p, qkvz_h);
    h2d(conv_w_d.p, conv_w_h);
    h2d(g_d.p, g_h);
    h2d(beta_d.p, beta_h);

    auto record = [&](int width) {
        k::gdn_conv_record_tree(static_cast<const __nv_bfloat16*>(qkvz_d.p),
                                static_cast<const float*>(conv_w_d.p), pool, kLayer,
                                static_cast<const k::SpecTreeDesc*>(tree_d.p), rec, width,
                                static_cast<__nv_bfloat16*>(conv_out_tree_d.p), nullptr);
        k::gdn_recurrent_record_tree(static_cast<const __nv_bfloat16*>(conv_out_tree_d.p),
                                     static_cast<const float*>(g_d.p),
                                     static_cast<const float*>(beta_d.p), pool, kLayer,
                                     static_cast<const k::SpecTreeDesc*>(tree_d.p), rec, width,
                                     static_cast<__nv_bfloat16*>(core_tree_d.p), nullptr);
    };
    record(kM);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto conv_tree_h = d2h<__nv_bfloat16>(conv_out_tree_d.p, std::size_t(kM) * c_ch);
    auto core_tree_h = d2h<__nv_bfloat16>(core_tree_d.p, std::size_t(kM) * v_dim);

    // Compare every node u against sequential T=1 gdn_conv_decode + gdn_recurrent_decode along
    // root->u using slot 0 as scratch.
    k::GdnStepControl ctrl_h{0, 0, 1, 0};
    DeviceBuffer ctrl_d(sizeof(ctrl_h));
    CUDA_CHECK(cudaMemcpy(ctrl_d.p, &ctrl_h, sizeof(ctrl_h), cudaMemcpyHostToDevice));
    DeviceBuffer q1_d(std::size_t(qkvz_ld) * sizeof(__nv_bfloat16));
    DeviceBuffer g1_d(std::size_t(v_heads) * sizeof(float));
    DeviceBuffer b1_d(std::size_t(v_heads) * sizeof(float));
    DeviceBuffer conv1_d(std::size_t(c_ch) * sizeof(__nv_bfloat16));
    DeviceBuffer core1_d(std::size_t(v_dim) * sizeof(__nv_bfloat16));

    k::SpecTreeCommit commit{};
    commit.active_slot = kSlot;
    commit.pos0        = 100;
    DeviceBuffer commit_d(sizeof(commit));

    for (int u = 0; u < kM; ++u) {
        h2d(k::gdn_recurrent_state(pool, 0, kLayer), init_rec_h);
        h2d(k::gdn_conv_state(pool, 0, kLayer), init_conv_h);
        const int len = tree.depth[u] + 1;
        for (int d = 0; d < len; ++d) {
            const int node = tree.ancestors[u][d];
            CUDA_CHECK(cudaMemcpy(q1_d.p, qkvz_h.data() + std::size_t(node) * qkvz_ld,
                                  std::size_t(qkvz_ld) * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(g1_d.p, g_h.data() + std::size_t(node) * v_heads,
                                  std::size_t(v_heads) * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(b1_d.p, beta_h.data() + std::size_t(node) * v_heads,
                                  std::size_t(v_heads) * sizeof(float), cudaMemcpyHostToDevice));
            k::gdn_conv_decode(static_cast<const __nv_bfloat16*>(q1_d.p),
                               static_cast<const float*>(conv_w_d.p), pool, kLayer,
                               static_cast<const k::GdnStepControl*>(ctrl_d.p),
                               static_cast<__nv_bfloat16*>(conv1_d.p), nullptr);
            k::gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(conv1_d.p),
                                    static_cast<const float*>(g1_d.p),
                                    static_cast<const float*>(b1_d.p), pool, kLayer,
                                    static_cast<const k::GdnStepControl*>(ctrl_d.p),
                                    static_cast<__nv_bfloat16*>(core1_d.p), nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto conv1_h = d2h<__nv_bfloat16>(conv1_d.p, c_ch);
        auto core1_h = d2h<__nv_bfloat16>(core1_d.p, v_dim);

        for (int i = 0; i < c_ch; ++i) {
            require(__bfloat16_as_ushort(conv_tree_h[std::size_t(u) * c_ch + i]) ==
                        __bfloat16_as_ushort(conv1_h[i]),
                    "gdn_conv_record_tree bit mismatch at node " + std::to_string(u));
        }
        for (int i = 0; i < v_dim; ++i) {
            require(__bfloat16_as_ushort(core_tree_h[std::size_t(u) * v_dim + i]) ==
                        __bfloat16_as_ushort(core1_h[i]),
                    "gdn_recurrent_record_tree bit mismatch at node " + std::to_string(u));
        }

        const auto ref_rec  = d2h<float>(k::gdn_recurrent_state(pool, 0, kLayer), rec_elems);
        const auto ref_conv = d2h<__nv_bfloat16>(k::gdn_conv_state(pool, 0, kLayer), conv_elems);
        commit.count = len;
        for (int d = 0; d < len; ++d) commit.path[d] = tree.ancestors[u][d];
        CUDA_CHECK(cudaMemcpy(commit_d.p, &commit, sizeof(commit), cudaMemcpyHostToDevice));
        for (const int ctas : {0, 12}) {
            h2d(k::gdn_recurrent_state(pool, kSlot, kLayer), init_rec_h);
            h2d(k::gdn_conv_state(pool, kSlot, kLayer), init_conv_h);
            k::gdn_fold_tree(pool, rec, static_cast<const k::SpecTreeCommit*>(commit_d.p), kM,
                             nullptr, ctas, kLayer, kLayer + 1);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto got_rec = d2h<float>(k::gdn_recurrent_state(pool, kSlot, kLayer), rec_elems);
            const auto got_conv =
                d2h<__nv_bfloat16>(k::gdn_conv_state(pool, kSlot, kLayer), conv_elems);
            require(std::memcmp(got_rec.data(), ref_rec.data(), rec_elems * sizeof(float)) == 0,
                    "gdn_fold_tree recurrent state bit mismatch at node " + std::to_string(u));
            const auto conv_bytes = conv_elems * sizeof(__nv_bfloat16);
            require(std::memcmp(got_conv.data(), ref_conv.data(), conv_bytes) == 0,
                    "gdn_fold_tree conv state bit mismatch at node " + std::to_string(u));
        }
    }

    h2d(k::gdn_recurrent_state(pool, kSlot, kLayer), init_rec_h);
    h2d(k::gdn_conv_state(pool, kSlot, kLayer), init_conv_h);
    // A prefix keeps the same ancestor paths even when it needs a different DFS
    // order. Compare all widths to the sequentially checked full tree, including
    // one inactive row and the bytes outside the launched width.
    struct Plane {
        void* data;
        std::size_t row;
        bool pad;
        std::vector<std::uint8_t> reference;
    };
    std::array<Plane, 6> planes{{
        {conv_out_tree_d.p, std::size_t(c_ch) * sizeof(__nv_bfloat16), true, {}},
        {core_tree_d.p, std::size_t(v_dim) * sizeof(__nv_bfloat16), true, {}},
        {rec.conv, std::size_t(c_ch) * sizeof(__nv_bfloat16), false, {}},
        {rec.key, std::size_t(k::gdn_dims::key_dim(kTp)) * sizeof(__nv_bfloat16), false, {}},
        {rec.value, std::size_t(v_dim) * sizeof(__nv_bfloat16), false, {}},
        {rec.gate, std::size_t(v_heads) * 2 * sizeof(float), false, {}},
    }};
    for (auto& plane : planes)
        plane.reference = d2h<std::uint8_t>(plane.data, kM * plane.row);
    for (int width = 1; width <= kM; ++width) {
        for (int live = std::max(1, width - 1); live <= width; ++live) {
            auto prefix      = tree;
            prefix.num_nodes = live;
            for (auto& count : prefix.num_children) count = 0;
            for (int u = 1; u < live; ++u) {
                const int parent = prefix.parent[u];
                prefix.children[parent][prefix.num_children[parent]++] = u;
            }
            k::spec_tree_finalize(prefix);
            // Exercise every checkpoint slot, including slot 2 on short trees.
            if (live < width) {
                auto reverse_slot = [](std::int8_t& slot) {
                    if (slot >= 0) slot = static_cast<std::int8_t>(k::kSpecTreeMaxCheckpoints - 1 - slot);
                };
                for (int step = 0; step < live; ++step) {
                    reverse_slot(prefix.dfs_load_slot[step]);
                    reverse_slot(prefix.dfs_save_slot[step]);
                }
            }
            CUDA_CHECK(cudaMemcpy(tree_d.p, &prefix, sizeof(prefix), cudaMemcpyHostToDevice));
            for (const auto& plane : planes)
                CUDA_CHECK(cudaMemset(plane.data, 0xff, plane.reference.size()));
            record(width);
            for (const auto& plane : planes) {
                const auto got = d2h<std::uint8_t>(plane.data, plane.reference.size());
                const auto used = live * plane.row;
                const auto wrote = plane.pad ? width * plane.row : used;
                require(std::memcmp(got.data(), plane.reference.data(), used) == 0,
                        "GDN tree prefix changed an active row");
                require(std::all_of(got.begin() + used, got.begin() + wrote,
                                    [](std::uint8_t v) { return v == 0; }),
                        "GDN tree failed to zero an inactive row");
                require(std::all_of(got.begin() + wrote, got.end(),
                                    [](std::uint8_t v) { return v == 0xff; }),
                        "GDN tree overwrote a tail row");
            }
        }
    }

    std::cout << "[PASS] test_gdn_tree_gpu (TP=2, 3 SMEM checkpoints, 100% bit-exact across 16 nodes + fold)\n";
}

// =============================================================================================
// 3. QSA Tree Test (K8V8 & BF16 across p0=61 page boundary, p0=2046 dense->sparse, p0=2600 sparse)
void test_qsa_tree_regime(k::QsaKvFormat fmt, int32_t p0, const std::string& label) {
    constexpr int32_t kKvHeads  = 1;   // TP=2
    constexpr int32_t kQHeads   = 8;   // 8 per KV head
    constexpr int32_t kHeadDim  = 256;
    constexpr int32_t kQkvCols  = kQHeads * 512 + kKvHeads * 2 * kHeadDim;  // 4608
    constexpr int32_t kM        = 16;
    constexpr int32_t kSlot     = 0;
    const int32_t cap_tokens    = ((p0 + 64 + 63) / 64) * 64;
    const int32_t num_pages     = cap_tokens / 64;
    const int32_t max_blocks    = cap_tokens / 4;

    std::mt19937 rng(303 + p0 + static_cast<int>(fmt) * 1000);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    // Non-identity shuffled physical block table to verify paged addressing too.
    std::vector<int32_t> bt_h(num_pages);
    for (int i = 0; i < num_pages; ++i) bt_h[i] = num_pages - 1 - i;
    DeviceBuffer bt_d(bt_h.size() * sizeof(int32_t));
    h2d(bt_d.p, bt_h);

    DeviceBuffer kv_buf(k::qsa_kv_layer_bytes(fmt, cap_tokens, kKvHeads));
    auto kv = k::qsa_kv_cache_view(fmt, kv_buf.p, cap_tokens, kKvHeads);
    DeviceBuffer tree_scratch_buf(k::qsa_tree_scratch_bytes(fmt, kKvHeads));
    auto tree_scratch = k::qsa_tree_scratch_bind(fmt, kKvHeads, tree_scratch_buf.p,
                                                 tree_scratch_buf.bytes);

    DeviceBuffer idx_ring_d(16 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer idx_blk_d(std::size_t(max_blocks) * 128 * sizeof(__nv_bfloat16));

    // Shared weights.
    std::vector<float> qn_h(256, 1.0f), kn_h(256, 1.0f), iqn_h(128, 1.0f), ikn_h(128, 1.0f);
    for (auto& x : qn_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : kn_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : iqn_h) x = 1.0f + 0.1f * dist(rng);
    for (auto& x : ikn_h) x = 1.0f + 0.1f * dist(rng);
    DeviceBuffer qn_d(256 * sizeof(float)), kn_d(256 * sizeof(float));
    DeviceBuffer iqn_d(128 * sizeof(float)), ikn_d(128 * sizeof(float));
    h2d(qn_d.p, qn_h);
    h2d(kn_d.p, kn_h);
    h2d(iqn_d.p, iqn_h);
    h2d(ikn_d.p, ikn_h);

    // Prefill `p0` historical tokens into `kv`, `idx_ring_d`, `idx_blk_d` in one batch.
    {
        std::vector<__nv_bfloat16> pre_qkv(std::size_t(p0) * kQkvCols);
        std::vector<__nv_bfloat16> pre_idx(std::size_t(p0) * 640);
        std::vector<int32_t> pre_pos(p0);
        for (auto& x : pre_qkv) x = f2bf(dist(rng));
        for (auto& x : pre_idx) x = f2bf(dist(rng));
        for (int i = 0; i < p0; ++i) pre_pos[i] = i;

        DeviceBuffer pqkv_d(pre_qkv.size() * sizeof(__nv_bfloat16));
        DeviceBuffer pidx_d(pre_idx.size() * sizeof(__nv_bfloat16));
        DeviceBuffer ppos_d(pre_pos.size() * sizeof(int32_t));
        DeviceBuffer pq_d(std::size_t(p0) * kQHeads * kHeadDim * sizeof(__nv_bfloat16));
        DeviceBuffer pk_d(std::size_t(p0) * kKvHeads * kHeadDim * sizeof(__nv_bfloat16));
        DeviceBuffer pqidx_d(std::size_t(p0) * 4 * 128 * sizeof(__nv_bfloat16));
        h2d(pqkv_d.p, pre_qkv);
        h2d(pidx_d.p, pre_idx);
        h2d(ppos_d.p, pre_pos);

        k::qsa_qk_norm_rope_kv_append(kv, static_cast<const __nv_bfloat16*>(pqkv_d.p),
                                      static_cast<const float*>(qn_d.p),
                                      static_cast<const float*>(kn_d.p),
                                      static_cast<const int32_t*>(ppos_d.p), p0,
                                      static_cast<__nv_bfloat16*>(pq_d.p),
                                      static_cast<__nv_bfloat16*>(pk_d.p), nullptr,
                                      static_cast<const int32_t*>(bt_d.p));
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(pidx_d.p),
                           static_cast<const int32_t*>(ppos_d.p), p0,
                           static_cast<const float*>(iqn_d.p),
                           static_cast<const float*>(ikn_d.p),
                           static_cast<__nv_bfloat16*>(idx_ring_d.p),
                           static_cast<__nv_bfloat16*>(idx_blk_d.p),
                           static_cast<__nv_bfloat16*>(pqidx_d.p), nullptr,
                           static_cast<const int32_t*>(bt_d.p));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Snapshot clean pre-tree KV + ring + block_keys so sequential reference starts identically.
    auto kv_snap   = d2h<uint8_t>(kv_buf.p, kv_buf.bytes);
    auto ring_snap = d2h<__nv_bfloat16>(idx_ring_d.p, 16 * 128);
    auto blk_snap  = d2h<__nv_bfloat16>(idx_blk_d.p, std::size_t(max_blocks) * 128);

    // Run 16-node bushy tree QSA.
    k::SpecTreeDesc tree = make_bushy_16_tree(kSlot, p0);
    std::vector<int32_t> tree_pos_h(kM);
    for (int u = 0; u < kM; ++u) tree_pos_h[u] = p0 + tree.depth[u];
    std::vector<__nv_bfloat16> tqkv_h(std::size_t(kM) * kQkvCols);
    std::vector<__nv_bfloat16> tidx_h(std::size_t(kM) * 640);
    for (auto& x : tqkv_h) x = f2bf(dist(rng));
    for (auto& x : tidx_h) x = f2bf(dist(rng));

    DeviceBuffer tree_d(sizeof(tree));
    CUDA_CHECK(cudaMemcpy(tree_d.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));
    DeviceBuffer tpos_d(tree_pos_h.size() * sizeof(int32_t));
    DeviceBuffer tqkv_d(tqkv_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer tidx_d(tidx_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer tq_d(std::size_t(kM) * kQHeads * kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer tk_d(std::size_t(kM) * kKvHeads * kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer tqidx_d(std::size_t(kM) * 4 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer tsel_d(std::size_t(kM) * 512 * sizeof(int32_t));
    DeviceBuffer tcnt_d(std::size_t(kM) * sizeof(int32_t));
    DeviceBuffer tout_d(std::size_t(kM) * kQHeads * kHeadDim * sizeof(__nv_bfloat16));
    const std::size_t score_ws_b = k::indexer_score_workspace_bytes(kM, max_blocks);
    const std::size_t attn_ws_b  = k::qsa_attention_workspace_bytes(kM, kKvHeads);
    DeviceBuffer score_ws_d(score_ws_b);
    DeviceBuffer attn_ws_d(attn_ws_b);
    h2d(tpos_d.p, tree_pos_h);
    h2d(tqkv_d.p, tqkv_h);
    h2d(tidx_d.p, tidx_h);

    k::qsa_qk_norm_rope_tree_append(tree_scratch.kv[0],
                                    static_cast<const __nv_bfloat16*>(tqkv_d.p),
                                    static_cast<const float*>(qn_d.p),
                                    static_cast<const float*>(kn_d.p),
                                    static_cast<const int32_t*>(tpos_d.p), kM,
                                    static_cast<__nv_bfloat16*>(tq_d.p),
                                    static_cast<__nv_bfloat16*>(tk_d.p), nullptr);
    CUDA_CHECK(cudaMemset(tree_scratch.idx_raw[0], 0xff,
                          kM * dims::kIndexerHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(tree_scratch.idx_blk[0], 0xff,
                          2 * kM * dims::kIndexerHeadDim * sizeof(__nv_bfloat16)));
    k::indexer_prepare_tree(static_cast<const __nv_bfloat16*>(tidx_d.p),
                            static_cast<const k::SpecTreeDesc*>(tree_d.p), kM,
                            static_cast<const float*>(iqn_d.p),
                            static_cast<const float*>(ikn_d.p),
                            static_cast<const __nv_bfloat16*>(idx_ring_d.p),
                            tree_scratch.idx_raw[0], tree_scratch.idx_blk[0],
                            static_cast<__nv_bfloat16*>(tqidx_d.p), nullptr);
    k::indexer_score_topk_tree(static_cast<const __nv_bfloat16*>(tqidx_d.p),
                               static_cast<const __nv_bfloat16*>(idx_blk_d.p),
                               tree_scratch.idx_blk[0],
                               static_cast<const int32_t*>(tpos_d.p),
                               static_cast<const k::SpecTreeDesc*>(tree_d.p), kM, max_blocks,
                               score_ws_d.p, score_ws_b,
                               static_cast<int32_t*>(tsel_d.p),
                               static_cast<int32_t*>(tcnt_d.p), nullptr,
                               static_cast<const int32_t*>(bt_d.p));
    const auto attend = [&](int32_t width) {
        CUDA_CHECK(cudaMemset(tout_d.p, 0xff, std::size_t(kM) * kQHeads * kHeadDim * sizeof(__nv_bfloat16)));
        k::qsa_attention_tree(kv, tree_scratch.kv[0], static_cast<const __nv_bfloat16*>(tq_d.p),
                              static_cast<const __nv_bfloat16*>(tqkv_d.p),
                              static_cast<const int32_t*>(tpos_d.p),
                              static_cast<const k::SpecTreeDesc*>(tree_d.p),
                              static_cast<const int32_t*>(tsel_d.p),
                              static_cast<const int32_t*>(tcnt_d.p), width, attn_ws_d.p,
                              attn_ws_b, static_cast<__nv_bfloat16*>(tout_d.p), nullptr,
                              static_cast<const int32_t*>(bt_d.p));
        CUDA_CHECK(cudaDeviceSynchronize());
        return d2h<__nv_bfloat16>(tout_d.p, std::size_t(width) * kQHeads * kHeadDim);
    };
    const auto tout_h = attend(kM);
    for (int32_t width = 1; width < kM; ++width) {
        // Parents always precede their children, so each prefix is a valid tree.
        const auto prefix = attend(width);
        require(std::memcmp(prefix.data(), tout_h.data(), prefix.size() * sizeof(__nv_bfloat16)) == 0,
                label + ": attention changed with tree width " + std::to_string(width));
    }
    auto tsel_h = d2h<int32_t>(tsel_d.p, std::size_t(kM) * 512);
    auto tcnt_h = d2h<int32_t>(tcnt_d.p, kM);
    if (p0 + kM <= dims::kQsaMaxKeys) {
        DeviceBuffer alt_raw(kM * dims::kIndexerHeadDim * sizeof(__nv_bfloat16));
        DeviceBuffer alt_blk(2 * alt_raw.bytes);
        alt_raw.fill(0xff);
        alt_blk.fill(0xff);
        k::indexer_prepare_tree(static_cast<const __nv_bfloat16*>(tidx_d.p),
                                static_cast<const k::SpecTreeDesc*>(tree_d.p), kM,
                                static_cast<const float*>(iqn_d.p),
                                static_cast<const float*>(ikn_d.p),
                                static_cast<const __nv_bfloat16*>(idx_ring_d.p),
                                static_cast<__nv_bfloat16*>(alt_raw.p),
                                static_cast<__nv_bfloat16*>(alt_blk.p), nullptr, nullptr);
        require(d2h<std::uint8_t>(alt_raw.p, alt_raw.bytes) ==
                    d2h<std::uint8_t>(tree_scratch.idx_raw[0], alt_raw.bytes),
                label + ": dense tree raw keys");
        require(d2h<std::uint8_t>(alt_blk.p, alt_blk.bytes) ==
                    d2h<std::uint8_t>(tree_scratch.idx_blk[0], alt_blk.bytes),
                label + ": dense tree block keys");
        DeviceBuffer dense_out(tout_d.bytes);
        dense_out.fill(0xff);
        k::qsa_attention_tree(kv, tree_scratch.kv[0], static_cast<const __nv_bfloat16*>(tq_d.p),
                              static_cast<const __nv_bfloat16*>(tqkv_d.p),
                              static_cast<const int32_t*>(tpos_d.p),
                              static_cast<const k::SpecTreeDesc*>(tree_d.p), nullptr, nullptr, kM,
                              attn_ws_d.p, attn_ws_b, static_cast<__nv_bfloat16*>(dense_out.p),
                              nullptr, static_cast<const int32_t*>(bt_d.p));
        // The prefix checks have reused tout_d. Compare every row with the saved full tree.
        const auto dense_h = d2h<__nv_bfloat16>(dense_out.p, tout_h.size());
        require(std::memcmp(dense_h.data(), tout_h.data(), tout_h.size() * sizeof(__nv_bfloat16)) == 0,
                label + ": dense tree attention");
    }

    // Verify kv_buf, idx_ring_d, idx_blk_d were not mutated before commit.
    auto ring_after = d2h<__nv_bfloat16>(idx_ring_d.p, 16 * 128);
    require(std::memcmp(ring_after.data(), ring_snap.data(), ring_snap.size() * sizeof(__nv_bfloat16)) == 0,
            label + ": tree mutated indexer ring before commit");

    // Compare every node u against sequential linear execution along root->u.
    DeviceBuffer pqkv1_d(8 * kQkvCols * sizeof(__nv_bfloat16));
    DeviceBuffer pidx1_d(8 * 640 * sizeof(__nv_bfloat16));
    DeviceBuffer ppos1_d(8 * sizeof(int32_t));
    DeviceBuffer pq1_d(8 * kQHeads * kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer pk1_d(8 * kKvHeads * kHeadDim * sizeof(__nv_bfloat16));
    DeviceBuffer pqidx1_d(8 * 4 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer psel1_d(8 * 512 * sizeof(int32_t));
    DeviceBuffer pcnt1_d(8 * sizeof(int32_t));
    DeviceBuffer pout1_d(8 * kQHeads * kHeadDim * sizeof(__nv_bfloat16));

    // Also capture next-token reference after committing path root->1->3->7->15.
    std::vector<__nv_bfloat16> next_qkv_h(kQkvCols), next_idx_h(640);
    for (auto& x : next_qkv_h) x = f2bf(dist(rng));
    for (auto& x : next_idx_h) x = f2bf(dist(rng));
    std::vector<__nv_bfloat16> ref_next_out_h;

    for (int u = 0; u < kM; ++u) {
        h2d(kv_buf.p, kv_snap);
        h2d(idx_ring_d.p, ring_snap);
        h2d(idx_blk_d.p, blk_snap);

        const int len = tree.depth[u] + 1;
        std::vector<__nv_bfloat16> lqkv(std::size_t(len) * kQkvCols);
        std::vector<__nv_bfloat16> lidx(std::size_t(len) * 640);
        std::vector<int32_t> lpos(len);
        for (int d = 0; d < len; ++d) {
            const int node = tree.ancestors[u][d];
            lpos[d]        = p0 + d;
            std::memcpy(lqkv.data() + std::size_t(d) * kQkvCols,
                        tqkv_h.data() + std::size_t(node) * kQkvCols,
                        std::size_t(kQkvCols) * sizeof(__nv_bfloat16));
            std::memcpy(lidx.data() + std::size_t(d) * 640, tidx_h.data() + std::size_t(node) * 640,
                        640 * sizeof(__nv_bfloat16));
        }
        h2d(pqkv1_d.p, lqkv);
        h2d(pidx1_d.p, lidx);
        h2d(ppos1_d.p, lpos);

        k::qsa_qk_norm_rope_kv_append(kv, static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                                      static_cast<const float*>(qn_d.p),
                                      static_cast<const float*>(kn_d.p),
                                      static_cast<const int32_t*>(ppos1_d.p), len,
                                      static_cast<__nv_bfloat16*>(pq1_d.p),
                                      static_cast<__nv_bfloat16*>(pk1_d.p), nullptr,
                                      static_cast<const int32_t*>(bt_d.p));
        k::indexer_prepare(static_cast<const __nv_bfloat16*>(pidx1_d.p),
                           static_cast<const int32_t*>(ppos1_d.p), len,
                           static_cast<const float*>(iqn_d.p),
                           static_cast<const float*>(ikn_d.p),
                           static_cast<__nv_bfloat16*>(idx_ring_d.p),
                           static_cast<__nv_bfloat16*>(idx_blk_d.p),
                           static_cast<__nv_bfloat16*>(pqidx1_d.p), nullptr,
                           static_cast<const int32_t*>(bt_d.p));
        k::indexer_score_topk(static_cast<const __nv_bfloat16*>(pqidx1_d.p),
                              static_cast<const __nv_bfloat16*>(idx_blk_d.p),
                              static_cast<const int32_t*>(ppos1_d.p), len, max_blocks,
                              score_ws_d.p, score_ws_b,
                              static_cast<int32_t*>(psel1_d.p),
                              static_cast<int32_t*>(pcnt1_d.p), nullptr,
                              static_cast<const int32_t*>(bt_d.p));
        k::qsa_attention(kv, static_cast<const __nv_bfloat16*>(pq1_d.p),
                         static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                         static_cast<const int32_t*>(ppos1_d.p),
                         static_cast<const int32_t*>(psel1_d.p),
                         static_cast<const int32_t*>(pcnt1_d.p), len, attn_ws_d.p,
                         attn_ws_b, static_cast<__nv_bfloat16*>(pout1_d.p), nullptr,
                         static_cast<const int32_t*>(bt_d.p));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto psel1_h = d2h<int32_t>(psel1_d.p, std::size_t(len) * 512);
        auto pcnt1_h = d2h<int32_t>(pcnt1_d.p, len);
        auto pout1_h = d2h<__nv_bfloat16>(pout1_d.p, std::size_t(len) * kQHeads * kHeadDim);

        require(tcnt_h[u] == pcnt1_h[len - 1], label + ": indexer count mismatch at node " + std::to_string(u));
        for (int s = 0; s < tcnt_h[u]; ++s) {
            require(tsel_h[std::size_t(u) * 512 + s] == psel1_h[std::size_t(len - 1) * 512 + s],
                    label + ": indexer selected block mismatch at node " + std::to_string(u) +
                        " slot " + std::to_string(s));
        }
        constexpr int row = kQHeads * kHeadDim;
        require(std::memcmp(tout_h.data() + u * row, pout1_h.data() + (len - 1) * row,
                            row * sizeof(__nv_bfloat16)) == 0,
                label + ": tree and path attention differ at node " + std::to_string(u));

        if (u == 15) {
            // Run 1 more token at p0 + 5 on top of reference committed state.
            const std::vector<int32_t> npos{p0 + 5};
            h2d(pqkv1_d.p, next_qkv_h);
            h2d(pidx1_d.p, next_idx_h);
            h2d(ppos1_d.p, npos);
            k::qsa_qk_norm_rope_kv_append(kv, static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                                          static_cast<const float*>(qn_d.p),
                                          static_cast<const float*>(kn_d.p),
                                          static_cast<const int32_t*>(ppos1_d.p), 1,
                                          static_cast<__nv_bfloat16*>(pq1_d.p),
                                          static_cast<__nv_bfloat16*>(pk1_d.p), nullptr,
                                          static_cast<const int32_t*>(bt_d.p));
            k::indexer_prepare(static_cast<const __nv_bfloat16*>(pidx1_d.p),
                               static_cast<const int32_t*>(ppos1_d.p), 1,
                               static_cast<const float*>(iqn_d.p),
                               static_cast<const float*>(ikn_d.p),
                               static_cast<__nv_bfloat16*>(idx_ring_d.p),
                               static_cast<__nv_bfloat16*>(idx_blk_d.p),
                               static_cast<__nv_bfloat16*>(pqidx1_d.p), nullptr,
                               static_cast<const int32_t*>(bt_d.p));
            k::indexer_score_topk(static_cast<const __nv_bfloat16*>(pqidx1_d.p),
                                  static_cast<const __nv_bfloat16*>(idx_blk_d.p),
                                  static_cast<const int32_t*>(ppos1_d.p), 1, max_blocks,
                                  score_ws_d.p, score_ws_b,
                                  static_cast<int32_t*>(psel1_d.p),
                                  static_cast<int32_t*>(pcnt1_d.p), nullptr,
                                  static_cast<const int32_t*>(bt_d.p));
            k::qsa_attention(kv, static_cast<const __nv_bfloat16*>(pq1_d.p),
                             static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                             static_cast<const int32_t*>(ppos1_d.p),
                             static_cast<const int32_t*>(psel1_d.p),
                             static_cast<const int32_t*>(pcnt1_d.p), 1, attn_ws_d.p,
                             attn_ws_b, static_cast<__nv_bfloat16*>(pout1_d.p), nullptr,
                             static_cast<const int32_t*>(bt_d.p));
            CUDA_CHECK(cudaDeviceSynchronize());
            ref_next_out_h = d2h<__nv_bfloat16>(pout1_d.p, kQHeads * kHeadDim);
        }
    }

    // Now test qsa_tree_commit on clean pre-tree state and verify next token at p0+5 matches bit-exact.
    h2d(kv_buf.p, kv_snap);
    h2d(idx_ring_d.p, ring_snap);
    h2d(idx_blk_d.p, blk_snap);

    k::SpecTreeCommit commit{};
    commit.active_slot = kSlot;
    commit.pos0        = p0;
    commit.count       = 5;
    for (int d = 0; d < 5; ++d) commit.path[d] = tree.ancestors[15][d];
    DeviceBuffer commit_d(sizeof(commit));
    CUDA_CHECK(cudaMemcpy(commit_d.p, &commit, sizeof(commit), cudaMemcpyHostToDevice));

    k::QsaTreeCommitTable tbl{};
    tbl.num_layers        = 1;
    tbl.dst_k[0]          = kv.k;
    tbl.dst_v[0]          = kv.v;
    tbl.dst_ks[0]         = kv.k_scale;
    tbl.dst_vs[0]         = kv.v_scale;
    tbl.src_k[0]          = tree_scratch.kv[0].k;
    tbl.src_v[0]          = tree_scratch.kv[0].v;
    tbl.src_ks[0]         = tree_scratch.kv[0].k_scale;
    tbl.src_vs[0]         = tree_scratch.kv[0].v_scale;
    tbl.dst_ring_pool[0]  = static_cast<__nv_bfloat16*>(idx_ring_d.p);
    tbl.dst_block_keys[0] = static_cast<__nv_bfloat16*>(idx_blk_d.p);
    tbl.src_idx_raw[0]    = tree_scratch.idx_raw[0];
    tbl.src_idx_blk[0]    = tree_scratch.idx_blk[0];

    k::qsa_tree_commit(tbl, fmt, kKvHeads, static_cast<const k::SpecTreeCommit*>(commit_d.p),
                       static_cast<const int32_t*>(bt_d.p), nullptr);

    const std::vector<int32_t> npos{p0 + 5};
    h2d(pqkv1_d.p, next_qkv_h);
    h2d(pidx1_d.p, next_idx_h);
    h2d(ppos1_d.p, npos);
    k::qsa_qk_norm_rope_kv_append(kv, static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                                  static_cast<const float*>(qn_d.p),
                                  static_cast<const float*>(kn_d.p),
                                  static_cast<const int32_t*>(ppos1_d.p), 1,
                                  static_cast<__nv_bfloat16*>(pq1_d.p),
                                  static_cast<__nv_bfloat16*>(pk1_d.p), nullptr,
                                  static_cast<const int32_t*>(bt_d.p));
    k::indexer_prepare(static_cast<const __nv_bfloat16*>(pidx1_d.p),
                       static_cast<const int32_t*>(ppos1_d.p), 1,
                       static_cast<const float*>(iqn_d.p),
                       static_cast<const float*>(ikn_d.p),
                       static_cast<__nv_bfloat16*>(idx_ring_d.p),
                       static_cast<__nv_bfloat16*>(idx_blk_d.p),
                       static_cast<__nv_bfloat16*>(pqidx1_d.p), nullptr,
                       static_cast<const int32_t*>(bt_d.p));
    k::indexer_score_topk(static_cast<const __nv_bfloat16*>(pqidx1_d.p),
                          static_cast<const __nv_bfloat16*>(idx_blk_d.p),
                          static_cast<const int32_t*>(ppos1_d.p), 1, max_blocks,
                          score_ws_d.p, score_ws_b, static_cast<int32_t*>(psel1_d.p),
                          static_cast<int32_t*>(pcnt1_d.p), nullptr,
                          static_cast<const int32_t*>(bt_d.p));
    k::qsa_attention(kv, static_cast<const __nv_bfloat16*>(pq1_d.p),
                     static_cast<const __nv_bfloat16*>(pqkv1_d.p),
                     static_cast<const int32_t*>(ppos1_d.p),
                     static_cast<const int32_t*>(psel1_d.p),
                     static_cast<const int32_t*>(pcnt1_d.p), 1, attn_ws_d.p, attn_ws_b,
                     static_cast<__nv_bfloat16*>(pout1_d.p), nullptr,
                     static_cast<const int32_t*>(bt_d.p));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_next_out = d2h<__nv_bfloat16>(pout1_d.p, kQHeads * kHeadDim);
    for (int i = 0; i < kQHeads * kHeadDim; ++i) {
        require(__bfloat16_as_ushort(got_next_out[i]) == __bfloat16_as_ushort(ref_next_out_h[i]),
                label + ": post-qsa_tree_commit next token bit mismatch");
    }
    std::cout << "[PASS] test_qsa_tree_gpu (" << label << ", 16 nodes + post-commit bit-exact)\n";
}

// =============================================================================================
// 4. Head Local Top-K Tree with Presence & Frequency Penalties
void test_head_topk_tree_gpu() {
    constexpr int32_t kM      = 16;
    constexpr int32_t kVLocal = 4096;
    constexpr int32_t kVOff   = 100;
    constexpr int32_t kK      = 20;

    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-2.0f, 5.0f);

    k::SpecTreeDesc tree = make_bushy_16_tree(0, 10);
    // Repeat token 121 on path 0->1->3->7->15 so frequency_penalty sees count 2 along that path.
    tree.tokens[1]  = 121;
    tree.tokens[7]  = 121;
    tree.tokens[15] = 121;
    DeviceBuffer tree_d(sizeof(tree));
    CUDA_CHECK(cudaMemcpy(tree_d.p, &tree, sizeof(tree), cudaMemcpyHostToDevice));

    std::vector<float> logits_h(std::size_t(kM) * kVLocal);
    for (auto& x : logits_h) x = dist(rng);
    // Put high logits on ancestor tokens so penalty actually shifts the Top-20 ranking.
    for (int u = 0; u < kM; ++u) {
        logits_h[std::size_t(u) * kVLocal + (121 - kVOff)] = 6.5f;
        logits_h[std::size_t(u) * kVLocal + (100 - kVOff)] = 6.2f;
    }

    std::vector<int32_t> counts_h(kVOff + kVLocal, 0);
    counts_h[121] = 1;
    DeviceBuffer counts_d(counts_h.size() * sizeof(int32_t));
    h2d(counts_d.p, counts_h);

    k::SamplingConfig cfg{};
    cfg.presence_penalty  = 1.5f;
    cfg.frequency_penalty = 0.75f;
    cfg.token_counts      = static_cast<int32_t*>(counts_d.p);
    DeviceBuffer cfg_d(sizeof(cfg));
    CUDA_CHECK(cudaMemcpy(cfg_d.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

    DeviceBuffer logits_d(logits_h.size() * sizeof(float));
    DeviceBuffer out_d(std::size_t(kM) * kK * sizeof(k::LocalTopKEntry));
    h2d(logits_d.p, logits_h);

    k::head_local_topk_tree(static_cast<const float*>(logits_d.p), kM, kVLocal, kVOff, kK,
                            static_cast<const k::SamplingConfig*>(cfg_d.p),
                            static_cast<const k::SpecTreeDesc*>(tree_d.p),
                            static_cast<k::LocalTopKEntry*>(out_d.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = d2h<k::LocalTopKEntry>(out_d.p, std::size_t(kM) * kK);

    // CPU exact reference per node u.
    for (int u = 0; u < kM; ++u) {
        std::vector<std::pair<float, int32_t>> ref;
        ref.reserve(kVLocal);
        for (int v = 0; v < kVLocal; ++v) {
            const int32_t gid = kVOff + v;
            int32_t c         = counts_h[gid];
            for (int d = 1; d <= tree.depth[u]; ++d) {
                if (tree.tokens[tree.ancestors[u][d]] == gid) ++c;
            }
            float val = logits_h[std::size_t(u) * kVLocal + v];
            if (c > 0) val -= cfg.presence_penalty + cfg.frequency_penalty * float(c);
            ref.emplace_back(val, gid);
        }
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        for (int j = 0; j < kK; ++j) {
            const auto& e = got[std::size_t(u) * kK + j];
            require(e.token_id == ref[j].second && std::abs(e.logit - ref[j].first) < 1e-5f,
                    "head_local_topk_tree mismatch at node " + std::to_string(u) + " rank " +
                        std::to_string(j));
        }
    }
    std::cout << "[PASS] test_head_topk_tree_gpu (exact ancestor presence+frequency penalties across 16 nodes)\n";
}

// =============================================================================================
// 5. DFlash2 Tree Selector + step_tree_verify_accept + step_gather_dflash_taps
void test_dflash_select_and_verify_gpu() {
    constexpr int32_t kSlots  = 7;
    constexpr int32_t kTopK   = 16;
    constexpr int32_t kRank   = 256;
    constexpr int32_t kVocab  = 512;

    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> topk_vals_h(kSlots * kTopK);
    std::vector<int32_t> topk_ids_h(kSlots * kTopK);
    std::vector<float> g_proj_h(kSlots * kRank);
    std::vector<__nv_bfloat16> pred_cb_h(std::size_t(kVocab) * kRank);
    std::vector<__nv_bfloat16> succ_cb_h(std::size_t(kVocab) * kRank);
    for (int s = 0; s < kSlots; ++s) {
        for (int i = 0; i < kTopK; ++i) {
            topk_vals_h[s * kTopK + i] = 4.0f - 0.35f * float(i) + 0.1f * dist(rng);
            topk_ids_h[s * kTopK + i]  = 10 + s * 20 + i;
        }
    }
    for (auto& x : g_proj_h) x = dist(rng);
    for (auto& x : pred_cb_h) x = f2bf(dist(rng));
    for (auto& x : succ_cb_h) x = f2bf(dist(rng));

    DeviceBuffer topk_vals_d(topk_vals_h.size() * sizeof(float));
    DeviceBuffer topk_ids_d(topk_ids_h.size() * sizeof(int32_t));
    DeviceBuffer g_proj_d(g_proj_h.size() * sizeof(float));
    DeviceBuffer pred_cb_d(pred_cb_h.size() * sizeof(__nv_bfloat16));
    DeviceBuffer succ_cb_d(succ_cb_h.size() * sizeof(__nv_bfloat16));
    h2d(topk_vals_d.p, topk_vals_h);
    h2d(topk_ids_d.p, topk_ids_h);
    h2d(g_proj_d.p, g_proj_h);
    h2d(pred_cb_d.p, pred_cb_h);
    h2d(succ_cb_d.p, succ_cb_h);

    int32_t anchor_h = 5, frontier_h = 100;
    uint32_t seq_h = 1;
    DeviceBuffer anchor_d(sizeof(int32_t)), frontier_d(sizeof(int32_t)), seq_d(sizeof(uint32_t));
    CUDA_CHECK(cudaMemcpy(anchor_d.p, &anchor_h, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(frontier_d.p, &frontier_h, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(seq_d.p, &seq_h, sizeof(uint32_t), cudaMemcpyHostToDevice));

    DeviceBuffer tree_out_d(sizeof(k::SpecTreeDesc));
    DeviceBuffer ndists_d(k::kSpecTreeMaxNodes * sizeof(k::DraftDistribution));
    DeviceBuffer spine_d(kSlots * sizeof(int32_t));
    DeviceBuffer cfg_d(sizeof(k::SamplingConfig));

    // Test both Greedy and Sampled modes of dflash_select_tree.
    for (int mode = 0; mode < 2; ++mode) {
        k::SamplingConfig cfg{};
        cfg.temperature = (mode == 0) ? 0.0f : 1.0f;
        cfg.top_k       = 20;
        cfg.top_p       = 0.95f;
        cfg.seed        = 12345ULL;
        CUDA_CHECK(cudaMemcpy(cfg_d.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

        k::dflash_select_tree(static_cast<const float*>(topk_vals_d.p),
                              static_cast<const int32_t*>(topk_ids_d.p),
                              static_cast<const float*>(g_proj_d.p),
                              static_cast<const __nv_bfloat16*>(pred_cb_d.p),
                              static_cast<const __nv_bfloat16*>(succ_cb_d.p),
                              static_cast<const int32_t*>(anchor_d.p),
                              static_cast<const int32_t*>(frontier_d.p),
                              static_cast<const uint32_t*>(seq_d.p),
                              static_cast<const k::SamplingConfig*>(cfg_d.p), 1, kSlots, 16,
                              1.0f, 0.75f, 0.95f,
                              static_cast<k::SpecTreeDesc*>(tree_out_d.p),
                              static_cast<k::DraftDistribution*>(ndists_d.p),
                              static_cast<int32_t*>(spine_d.p), nullptr, true);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto tr = d2h<k::SpecTreeDesc>(tree_out_d.p, 1)[0];
        require(tr.num_nodes == 16, "dflash_select_tree num_nodes != 16");
        for (int s = 0; s < tr.num_nodes; ++s) {
            require(tr.dfs_save_slot[s] < k::kSpecTreeMaxCheckpoints &&
                        tr.dfs_load_slot[s] < k::kSpecTreeMaxCheckpoints,
                    "dflash_select_tree checkpoint slot out of range");
        }
        for (int m = 1; m < 16; ++m) {
            require(tr.expected_gain[m] + 1e-5f >= tr.expected_gain[m - 1],
                    "expected_gain not monotone");
        }

        // Now test step_tree_verify_accept in greedy mode walking child-1 at depth 1 (runner-up).
        if (mode == 0 && tr.num_children[0] >= 2) {
            const int ch1 = tr.children[0][1];
            model::TreeStepInDev tin{};
            tin.tree           = tr;
            tin.tree.active_slot = 0;
            tin.tree.pos0        = 100;
            tin.forced_token   = -1;
            tin.enable_dflash  = 1;
            tin.cfg            = cfg;

            // Craft local_topk so root's argmax is child 1 (`tr.tokens[ch1]`), and ch1's argmax
            // is bonus token 9999.
            std::vector<k::LocalTopKEntry> ltopk(16 * 20, k::LocalTopKEntry{-100.0f, -1});
            for (int u = 0; u < 16; ++u) {
                ltopk[u * 20 + 0] = k::LocalTopKEntry{10.0f, 9999};
            }
            ltopk[0 * 20 + 0] = k::LocalTopKEntry{10.0f, tr.tokens[ch1]};

            DeviceBuffer tin_d(sizeof(tin)), tout_d(sizeof(model::TreeStepOutDev));
            DeviceBuffer ltopk_d(ltopk.size() * sizeof(k::LocalTopKEntry));
            CUDA_CHECK(cudaMemcpy(tin_d.p, &tin, sizeof(tin), cudaMemcpyHostToDevice));
            h2d(ltopk_d.p, ltopk);

            model::step_tree_verify_accept(static_cast<const k::LocalTopKEntry*>(ltopk_d.p),
                                           nullptr, 20,
                                           static_cast<const model::TreeStepInDev*>(tin_d.p),
                                           nullptr,
                                           static_cast<model::TreeStepOutDev*>(tout_d.p),
                                           nullptr, nullptr, 248046, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto out = d2h<model::TreeStepOutDev>(tout_d.p, 1)[0];
            require(out.accepted == 1 && out.licensed_count == 2,
                    "step_tree_verify_accept runner-up branch failed");
            require(out.licensed[0] == tr.tokens[ch1] && out.licensed[1] == 9999,
                    "step_tree_verify_accept wrong licensed tokens");
            require(out.commit.path[0] == 0 && out.commit.path[1] == ch1,
                    "step_tree_verify_accept wrong commit path");

            // Also verify step_gather_dflash_taps copies row 0 and row ch1.
            constexpr std::size_t kTapCols = k::kDflashNumTaps * k::kDflashHidden;
            std::vector<__nv_bfloat16> src_taps(16 * kTapCols);
            for (int r = 0; r < 16; ++r) {
                for (std::size_t c = 0; c < kTapCols; ++c) {
                    src_taps[std::size_t(r) * kTapCols + c] = f2bf(float(r * 10 + int(c % 7)));
                }
            }
            DeviceBuffer src_taps_d(src_taps.size() * sizeof(__nv_bfloat16));
            DeviceBuffer dst_taps_d(8 * kTapCols * sizeof(__nv_bfloat16));
            h2d(src_taps_d.p, src_taps);
            model::step_gather_dflash_taps(
                static_cast<const __nv_bfloat16*>(src_taps_d.p),
                &static_cast<const model::TreeStepOutDev*>(tout_d.p)->commit,
                static_cast<__nv_bfloat16*>(dst_taps_d.p), nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got_taps = d2h<__nv_bfloat16>(dst_taps_d.p, 2 * kTapCols);
            for (std::size_t c = 0; c < kTapCols; ++c) {
                require(__bfloat16_as_ushort(got_taps[c]) == __bfloat16_as_ushort(src_taps[c]),
                        "gather_dflash_taps row 0 mismatch");
                require(__bfloat16_as_ushort(got_taps[kTapCols + c]) ==
                            __bfloat16_as_ushort(src_taps[std::size_t(ch1) * kTapCols + c]),
                        "gather_dflash_taps row 1 mismatch");
            }
        }
    }
    std::cout << "[PASS] test_dflash_select_and_verify_gpu (greedy + sampled + runner-up verify + tap gather)\n";
}

void test_small_sibling_mass() {
    // The first proposal falls outside the target. For seed 389 the second
    // acceptance draw (.69133) lies between the thresholds from subtracting
    // the first probability (.69083) and summing the remaining mass (.69225).
    model::TreeStepInDev in{};
    in.forced_token = -1;
    in.cfg.temperature = 1.0f;
    in.cfg.top_k = 2;
    in.cfg.seed = 389;
    in.tree = k::spec_tree_truncate(make_bushy_16_tree(0, 57), 3);
    in.tree.tokens[1] = 20;
    in.tree.tokens[2] = 11;
    in.tree.dist_slot[0] = 0;
    k::DraftDistribution q{};
    q.n = 16;
    for (int j = 0; j < q.n; ++j) {
        q.ids[j] = j == 1 ? 11 : 20 + j;
        q.probs[j] = 2.517501116e-6f;
    }
    q.probs[0] = .9998995066f;
    q.probs[1] = 6.545503857e-5f;

    constexpr int K = 20;
    std::vector<k::LocalTopKEntry> a(3 * K, {-100.0f, -1}), b = a;
    for (int i = 0; i < 3; ++i) {
        a[i * K] = {0.20067070f, 10};  // log(11/9) gives target (.55, .45)
        b[i * K] = {0.0f, 11};
    }
    DeviceBuffer da(a.size() * sizeof(a[0])), db(da.bytes), dq(sizeof(q));
    DeviceBuffer input(sizeof(in)), result(sizeof(model::TreeStepOutDev));
    h2d(da.p, a);
    h2d(db.p, b);
    dq.copy_from_host(&q, sizeof(q));
    input.copy_from_host(&in, sizeof(in));
    model::step_tree_verify_accept(static_cast<const k::LocalTopKEntry*>(da.p),
                                   static_cast<const k::LocalTopKEntry*>(db.p), K,
                                   static_cast<const model::TreeStepInDev*>(input.p),
                                   nullptr, static_cast<model::TreeStepOutDev*>(result.p),
                                   static_cast<const k::DraftDistribution*>(dq.p),
                                   nullptr, 248046, nullptr);
    const auto out = d2h<model::TreeStepOutDev>(result.p, 1)[0];
    require(out.accepted == 1 && out.commit.path[1] == 2 && out.licensed[0] == 11,
            "sibling verification lost the selector's residual mass");
}

void test_tree_repetition_history() {
    // Serve slot 1 with a prompt hit, a previously generated token, and a fresh alternative.
    // Go through prep so the test covers both the lookup and the subsequent count update.
    constexpr int vocab = 512, K = 20;
    std::vector<int32_t> history(2 * dims::kVocab);
    history[dims::kVocab + 11] = k::kPromptSeen;
    history[dims::kVocab + 12] = 1;
    DeviceBuffer counts(history.size() * sizeof(int32_t));
    h2d(counts.p, history);
    auto* pool = static_cast<int32_t*>(counts.p);

    model::TreeStepInDev in{};
    in.forced_token = -1;
    in.tree = k::spec_tree_truncate(make_bushy_16_tree(1, 57), 1);
    DeviceBuffer input(sizeof(in)), config(sizeof(in.cfg));
    auto* args = static_cast<model::TreeStepInDev*>(input.p);
    auto* cfg = static_cast<k::SamplingConfig*>(config.p);
    auto prep = [&](int32_t* storage, int32_t* expected) {
        input.copy_from_host(&in, sizeof(in));
        model::step_tree_prep(args, storage, nullptr, 0, cfg, nullptr, nullptr);
        require(d2h<k::SamplingConfig>(cfg, 1)[0].token_counts == expected,
                "tree prep attached the wrong repetition history");
    };
    prep(pool, nullptr);
    in.cfg.repetition_penalty = 2.0f;
    prep(nullptr, nullptr);
    in.tree.active_slot = -1;
    prep(pool, nullptr);
    in.tree.active_slot = 1;
    prep(pool, pool + dims::kVocab);

    std::vector<float> logits(vocab, -10.0f);
    logits[11] = 6.5f;
    logits[12] = 6.4f;
    logits[13] = 6.2f;
    DeviceBuffer scores(vocab * sizeof(float)), local(K * sizeof(k::LocalTopKEntry)), peer(local.bytes);
    h2d(scores.p, logits);
    h2d(peer.p, std::vector<k::LocalTopKEntry>(K, {-100.0f, -1}));
    auto* top = static_cast<k::LocalTopKEntry*>(local.p);
    k::head_local_topk_tree(static_cast<const float*>(scores.p), 1, vocab, 0, K, cfg,
                            &args->tree, top, nullptr);
    require(d2h<k::LocalTopKEntry>(top, 1)[0].token_id == 13,
            "repetition penalty ignored prompt or generated history");
    DeviceBuffer result(sizeof(model::TreeStepOutDev));
    model::step_tree_verify_accept(top, static_cast<const k::LocalTopKEntry*>(peer.p), K, args,
                                   cfg, static_cast<model::TreeStepOutDev*>(result.p),
                                   nullptr, nullptr, 248046, nullptr);
    const auto out = d2h<model::TreeStepOutDev>(result.p, 1)[0];
    require(out.licensed_count == 1 && out.licensed[0] == 13, "wrong penalized tree draw");
    history[dims::kVocab + 13] = 1;
    require(d2h<int32_t>(counts.p, history.size()) == history, "tree updated the wrong history");
}

void test_underflowed_tail() {
    // Nineteen FP32 copies of 1/19 sum to 0.99999982. The last candidate
    // underflows to zero and must remain unreachable at the highest RNG draw.
    constexpr int K = 20;
    std::vector<k::LocalTopKEntry> a(K, {-100.0f, -1}), b = a;
    for (int i = 0; i < 10; ++i) {
        a[i] = {0.0f, i};
        b[i] = {i == 9 ? -1000.0f : 0.0f, i + 10};
    }
    k::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.seed = 0x12f84e2d04300944ULL;
    const std::uint64_t pos = 57;
    require(k::sampling_uniform(cfg.seed, pos, k::kSamplePurposePrefill, 0) == 1.0f - 0x1p-24f,
            "fixture must exercise the top RNG bin");
    DeviceBuffer da(a.size() * sizeof(a[0])), db(da.bytes), dc(sizeof(cfg)), dp(sizeof(pos));
    DeviceBuffer out(sizeof(int32_t)), prob(sizeof(float));
    h2d(da.p, a);
    h2d(db.p, b);
    dc.copy_from_host(&cfg, sizeof(cfg));
    dp.copy_from_host(&pos, sizeof(pos));
    k::head_sample_from_merged_topk(
        static_cast<const k::LocalTopKEntry*>(da.p), static_cast<const k::LocalTopKEntry*>(db.p),
        1, K, static_cast<const k::SamplingConfig*>(dc.p), cfg.seed,
        static_cast<const std::uint64_t*>(dp.p), static_cast<int32_t*>(out.p),
        static_cast<float*>(prob.p), nullptr);
    const auto picked = d2h<int32_t>(out.p, 1)[0];
    require(picked >= 0 && picked < 19 && d2h<float>(prob.p, 1)[0] > 0.0f,
            "inverse CDF picked a zero-weight tail token");
}

void test_masked_residual() {
    // Target after masking is uniform on {10, 20}. The draft is uniform on
    // {10, 30}. Accept 10, correct the forbidden token 30 to 20 with certainty.
    constexpr int B = model::kMaxBatchSeqs;
    constexpr int K = 20;
    constexpr int T = 3;
    model::BatchStepInDev in{};
    std::vector<k::LocalTopKEntry> a(B * T * K, {-100.f, -1}), b = a;
    std::vector<k::DraftDistribution> q(B * model::kStepMaxTokens);
    for (int i = 0; i < B; ++i) {
        const int forced = (i / 2) % 2;
        const int at = i * T + forced;
        in.active_slots[i]  = i;
        in.forced_tokens[i] = -1;
        in.forced_count[i]  = forced;
        in.draft_kind[i]    = 1;
        in.draft_counts[i]  = forced + 1;
        in.drafts[i * T]    = 9;
        in.drafts[at]       = i % 2 ? 30 : 10;
        in.cfgs[i].temperature = 1.f;
        in.cfgs[i].top_k       = 2;
        auto& d = q[i * model::kStepMaxTokens + forced];
        d.n = 2;
        d.ids[0] = 10;
        d.ids[1] = 30;
        d.probs[0] = d.probs[1] = 0.5f;
        a[at * K] = {2.f, 10};
        b[at * K] = {2.f, 20};
        a[(at + 1) * K] = {2.f, 21};
    }
    DeviceBuffer da(a.size() * sizeof(a[0])), db(da.bytes), dq(q.size() * sizeof(q[0]));
    DeviceBuffer input(sizeof(in)), result(sizeof(model::BatchStepOutDev));
    h2d(da.p, a);
    h2d(db.p, b);
    h2d(dq.p, q);
    const auto* src = static_cast<const model::BatchStepInDev*>(input.p);
    input.copy_from_host(&in, sizeof(in));
    model::step_batched_verify_accept(static_cast<const k::LocalTopKEntry*>(da.p),
                                      static_cast<const k::LocalTopKEntry*>(db.p), B, T, K, src,
                                      src->cfgs, static_cast<model::BatchStepOutDev*>(result.p),
                                      static_cast<const k::DraftDistribution*>(dq.p),
                                      nullptr, 248046, nullptr);
    const auto out = d2h<model::BatchStepOutDev>(result.p, 1)[0];
    for (int i = 0; i < B; ++i) {
        const int forced = in.forced_count[i];
        const int at = i * T + forced;
        const bool reject = in.drafts[at] == 30;
        require(out.licensed[at] == (reject ? 20 : 10), "masked draw biased the correction");
        require(out.accepted[i] == forced + !reject && out.licensed_count[i] == out.accepted[i] + 1,
                "masked proposal was committed or valid proposal discarded");
        if (forced) require(out.licensed[i * T] == 9, "forced prefix changed");
    }
}

void test_resumed_replay() {
    // At this position the initial and resumed streams choose opposite equal-logit tokens.
    constexpr int K = 20, rows = 3, pos = 388;
    std::vector<k::LocalTopKEntry> a(rows * K, {-100.0f, -1}), b = a;
    std::vector<k::SamplingConfig> cfg(rows);
    for (int i = 0; i < rows; ++i) {
        a[i * K] = {2.0f, 10};
        b[i * K] = {2.0f, 11};
        cfg[i].temperature = 1.0f;
        cfg[i].top_k = 2;
        cfg[i].replay_seed = i != 2;
        cfg[i].resumes_decode = i != 0;
    }
    const int initial = 10 + (k::sampling_uniform(0, pos, k::kSamplePurposePrefill, 0) >= 0.5f);
    const int resumed = 10 + (k::sampling_uniform(0, pos, k::kSamplePurposeDecode, 0) >= 0.5f);
    require(initial != resumed, "fixture must distinguish the two streams");
    DeviceBuffer da(a.size() * sizeof(a[0])), db(da.bytes), dc(rows * sizeof(cfg[0]));
    DeviceBuffer dp(rows * sizeof(std::uint64_t)), out(rows * sizeof(std::int32_t));
    h2d(da.p, a);
    h2d(db.p, b);
    h2d(dc.p, cfg);
    h2d(dp.p, std::vector<std::uint64_t>(rows, pos));
    const auto* local = static_cast<const k::LocalTopKEntry*>(da.p);
    const auto* peer = static_cast<const k::LocalTopKEntry*>(db.p);
    const auto* configs = static_cast<const k::SamplingConfig*>(dc.p);
    const auto* positions = static_cast<const std::uint64_t*>(dp.p);
    auto* ids = static_cast<std::int32_t*>(out.p);
    k::head_sample_from_merged_topk_batched(local, peer, rows, K, configs, nullptr, positions,
                                            ids, nullptr, nullptr);
    require(d2h<int>(out.p, rows) == std::vector<int>{initial, resumed, initial},
            "mixed packed prefill changed a seeded or unseeded draw");
    k::head_sample_from_merged_topk(local, peer, 1, K, configs + 1, 0, positions, ids,
                                    nullptr, nullptr);
    require(d2h<int>(out.p, 1)[0] == resumed, "resumed single prefill changed a seeded draw");
}

void test_tree_replay() {
    // Both ranks contribute one equally likely candidate at every position.
    // The target draw must select the same token even if it is absent from
    // the tree, present as a sibling, or sampled at a leaf.
    model::TreeStepInDev in{};
    in.forced_token     = -1;
    in.cfg.temperature  = 0.3f;
    in.cfg.top_k        = 2;
    in.cfg.replay_seed  = true;
    in.tree             = k::spec_tree_truncate(make_bushy_16_tree(0, 57), 3);
    constexpr int K     = 20;
    std::vector<k::LocalTopKEntry> a(3 * K, {-100.0f, -1}), b = a;
    for (int i = 0; i < 3; ++i) {
        a[i * K] = {2.0f, 10 + 2 * i};
        b[i * K] = {2.0f, 11 + 2 * i};
    }
    DeviceBuffer da(a.size() * sizeof(a[0])), db(da.bytes);
    DeviceBuffer input(sizeof(in)), result(sizeof(model::TreeStepOutDev));
    h2d(da.p, a);
    h2d(db.p, b);
    for (int seed = 0; seed < 32; ++seed) {
        in.cfg.seed = seed;
        auto draw = [&](int depth) {
            return k::sampling_uniform(seed, in.tree.pos0 + depth, k::kSamplePurposeDecode, 0) >= 0.5f;
        };
        const int expected = 10 + draw(0);
        const int child = 1 + draw(0);
        for (bool hit : {false, true}) {
            in.tree.tokens[1] = hit ? 10 : 20;
            in.tree.tokens[2] = hit ? 11 : 21;
            input.copy_from_host(&in, sizeof(in));
            model::step_tree_verify_accept(static_cast<const k::LocalTopKEntry*>(da.p),
                                           static_cast<const k::LocalTopKEntry*>(db.p), K,
                                           static_cast<const model::TreeStepInDev*>(input.p),
                                           nullptr, static_cast<model::TreeStepOutDev*>(result.p),
                                           nullptr, nullptr, 248046, nullptr);
            const auto out = d2h<model::TreeStepOutDev>(result.p, 1)[0];
            require(out.licensed[0] == expected && out.accepted == int(hit) &&
                        out.licensed_count == 1 + int(hit) && out.commit.count == out.licensed_count,
                    "seeded tree verification changed the target draw");
            if (hit) {
                require(out.commit.path[1] == child && out.licensed[1] == 10 + 2 * child + draw(1),
                        "seeded tree verification changed the next position or leaf draw");
            }
        }
    }
}

}  // namespace

int main() {
    test_masked_residual();
    test_tree_repetition_history();
    test_resumed_replay();
    test_tree_replay();
    test_ple_tree_gpu();
    test_gdn_tree_gpu();
    test_underflowed_tail();
    test_qsa_tree_regime(k::QsaKvFormat::K8V8, 61, "K8V8_p0=61_page_cross");
    test_qsa_tree_regime(k::QsaKvFormat::K8V8, 384, "K8V8_p0=384_split_boundary");
    test_qsa_tree_regime(k::QsaKvFormat::K8V8, 2046, "K8V8_p0=2046_dense_to_sparse");
    test_qsa_tree_regime(k::QsaKvFormat::K8V8, 2600, "K8V8_p0=2600_sparse");
    test_qsa_tree_regime(k::QsaKvFormat::BF16, 2046, "BF16_p0=2046_dense_to_sparse");
    test_head_topk_tree_gpu();
    test_small_sibling_mass();
    test_dflash_select_and_verify_gpu();
    std::cout << "ALL test_spec_tree_gpu GPU TESTS PASSED\n";
    return 0;
}
