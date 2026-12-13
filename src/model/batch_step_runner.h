#pragma once

// Continuous-batching multi-sequence decode/verify runner with CUDA graphs,
// TP=2 col-parallel Top-K exchange,
// per-slot penalty counts, and batched DFlash2 block-diffusion speculative decoding.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/spec_policy.h"
#include "model/step_kernels.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace qwengine::model {

struct BatchDecodeEntry {
    int32_t active_slot = -1;       // [0, state.max_running())
    int32_t position    = 0;        // current token position (anchor's pos)
    int32_t anchor      = 0;        // last committed token (fed at col 0)
    int32_t forced_token = -1;
    int32_t forced_count = 0;       // 0..7 deterministic fast-forward drafts at cols 0..forced_count-1
    int32_t max_valid_drafts = -1;  // -1 = all available DFlash2 drafts; >= 0 = cap verified drafts
    bool has_override_drafts = false;
    bool override_keep_dflash_dists = false;
    std::array<int32_t, kernels::kDflashDraftSlots> override_drafts{};
    std::array<const uint32_t*, kStepMaxTokens> column_masks{};  // per-col local vocab shard bitmasks
    int32_t spec_width  = 1;        // 1..8, or a full B=1 wide_lookup
    bool enable_dflash  = false;    // draft next block with DFlash2
    kernels::SamplingConfig sampling{};  // per-seq sampling params (token_counts managed per-slot)
    uint32_t seq_step   = 0;        // optional monotonic RNG counter (0 => runtime.next_seq())
    int32_t rope_delta  = 0;        // vision 3D mRoPE delta (0 for text)
    ResolvedLoopParameters loop{0, 0.0F, true};  // depth == 0 => runtime default
    // Optional per-slot PromptLookup proposal (must be identical on Rank 0 & Rank 1).
    int32_t lookup_drafts[kernels::kDflashDraftSlots] = {};
    int32_t lookup_count                              = 0;
    float lookup_prob                                 = 0.0f;
    float lookup_log_prob                             = 0.0f;
    bool lookup_confident                             = false;
    // Full proposal in the rank-0 StepPlan, valid until step() returns. The
    // ordinary seven-token prefix still goes through the compact slot plan.
    std::span<const int32_t> wide_lookup{};
};

struct BatchDecodeOutput {
    int32_t active_slot                           = -1;
    int32_t accepted_tokens[kMaxLinearLookupTokens] = {};
    int32_t accepted_count                        = 0;  // 1..spec_width (drafts + 1 bonus/corr)
    int32_t drafts_accepted                       = 0;  // accepted_count - 1
    int32_t drafts_verified                       = 0;  // actual drafts verified on this step
    bool used_lookup                              = false;
    int32_t next_drafts[kStepMaxTokens]           = {};
    int32_t next_draft_count                      = 0;  // 0 or drafted slots
    double seconds                                = 0.0;

    [[nodiscard]] std::span<const int32_t> tokens() const noexcept {
        return {accepted_tokens, static_cast<std::size_t>(accepted_count)};
    }
};

struct BatchSpecRule {
    int32_t max_b = 32;
    double tau    = 0.0;  // <= 0 disables causal confidence adaptation for this bucket
    int32_t kmin  = 2;    // minimum drafts (T_min = kmin + 1)
    int32_t kmax  = 7;    // maximum drafts (T_max = kmax + 1)
};

class BatchStepRunner {
public:
    explicit BatchStepRunner(ModelRuntime& rt, bool use_graphs = true);
    ~BatchStepRunner();

    static IndexMode index_mode(int32_t tp, int32_t rows, int32_t width,
                                int32_t max_position) noexcept;
    BatchStepRunner(const BatchStepRunner&)              = delete;
    BatchStepRunner& operator=(const BatchStepRunner&)   = delete;

    // Resets per-slot penalty counts, cached DFlash2 drafts/distributions, prompt supplement,
    // and device PLE history when a slot is assigned to a new or restored request.
    void reset_slot(int32_t active_slot, const io::NgramHistory& history,
                    cudaStream_t s = nullptr);

    io::NgramHistory& slot_history(int32_t slot) { return slot_ple_history_.at(slot); }

    // Per-slot & checkpoint-mirrored 512-token DFlash2 prompt supplement (identical on Rank 0 & 1).
    void note_slot_tokens(int32_t active_slot, std::span<const int32_t> tokens);
    void save_slot_supplement(int32_t active_slot, int32_t ckpt_slot);
    void restore_slot_supplement(int32_t ckpt_slot, int32_t active_slot);

    // Complete all deferred work before reading or reusing the state, including
    // any recurrent updates reserved for the next verification.
    void finish_pending_tail();

    // Restores output-token counts before re-sampling a preempted sequence.
    int32_t* restore_penalties(int32_t slot, std::span<const int32_t> prompt,
                               std::span<const int32_t> history, cudaStream_t stream);

    // Notes `first_token` in the slot's penalty table (when penalties are active) and (when DFlash2
    // is loaded) immediately drafts the initial DFlash2 block so decode step 1 verifies at full width.
    void draft_after_prefill(int32_t active_slot, int32_t first_token, int32_t prompt_len,
                             const kernels::SamplingConfig& sampling, cudaStream_t s = nullptr);

    struct PrefillDraftItem {
        int32_t active_slot             = -1;
        int32_t first_token             = 0;
        int32_t prompt_len              = 0;
        bool enable_dflash              = false;
        kernels::SamplingConfig sampling{};
    };

    // Batched post-prefill penalty note + one batched DFlash2 draft across K requests (1..max_running).
    void draft_after_prefill_batch(std::span<const PrefillDraftItem> items,
                                   cudaStream_t s = nullptr);

    // Runs one continuous-batching decode/verify step for `entries` (1 <= B <= max_running).
    // Uses the active batch size at TP=2 and padded batches on a single GPU,
    // selects causal confidence-adaptive verify width T when enabled, runs TP=2 col-parallel
    // Top-K exchange + exact verification + batched GDN/PLE fold + batched DFlash2, and returns
    // one BatchDecodeOutput per entry. When `defer_tail` is true and pipelining is enabled, returns
    // after verify. GDN updates may run with the next verify on the same slots.
    std::vector<BatchDecodeOutput> step(std::span<const BatchDecodeEntry> entries,
                                        bool defer_tail = false);

    // Pre-captures CUDA graphs for exact (B, T) bucket pairs.
    void warmup_graph_pairs(std::span<const std::pair<int32_t, int32_t>> pairs,
                            int32_t loop_depth = 0, int32_t cd_mode = -1);

    // Derive hot graph pairs from the batch policy and confidence rules.
    [[nodiscard]] std::vector<std::pair<int32_t, int32_t>> recommended_warmup_pairs(
        bool warmup_batch, bool warmup_t8) const;

    void reset_graphs();

    [[nodiscard]] int32_t max_running() const noexcept { return max_running_; }
    [[nodiscard]] bool use_graphs() const noexcept { return use_graphs_; }
    [[nodiscard]] bool spec_conf_enabled() const noexcept { return spec_rule_b1_.tau > 0.0; }
    [[nodiscard]] bool batch_spec_conf_enabled() const noexcept {
        return !batch_spec_rules_.empty();
    }
    [[nodiscard]] bool supplement_enabled() const noexcept { return supp_enabled_; }
    [[nodiscard]] bool step_pipeline_enabled() const noexcept { return step_pipeline_enabled_; }
    [[nodiscard]] bool spec_tree_enabled() const noexcept {
        return spec_tree_mode_ != kernels::SpecTreeMode::Off;
    }
    [[nodiscard]] bool supports_wide_lookup() const {
        return rt_.has_dflash() && rt_.options().kv == kernels::QsaKvFormat::K8V8 &&
               rt_.forward().supports_wide_lookup(kMaxLinearLookupTokens) &&
               spec_tree_mode_ == kernels::SpecTreeMode::Auto && !spec_tree_force_linear_ &&
               spec_tree_max_m_ == kStepMaxTokens &&
               (spec_rule_b1_.tau <= 0.0 ||
                (spec_rule_b1_.tau <= 0.20 && spec_rule_b1_.kmax == kernels::kDflashDraftSlots));
    }
    void set_tp2_debug_hash(bool enabled) noexcept { tp2_debug_hash_ = enabled; }
    [[nodiscard]] std::span<const int32_t> peek_slot_drafts(int32_t active_slot);
    [[nodiscard]] int32_t local_vocab_size() const noexcept { return dims::kVocab / rt_.tp_size(); }
    [[nodiscard]] int32_t local_vocab_offset() const noexcept {
        return rt_.tp_rank() * local_vocab_size();
    }
    [[nodiscard]] std::size_t local_mask_words() const noexcept {
        return (static_cast<std::size_t>(local_vocab_size()) + 31u) / 32u;
    }

private:
    // (B_bucket, T_bucket, dflash_mode, loop_depth, cd_mode, index_mode)
    // dflash_mode: 0=off,1=full,2=ctx_only. cd_mode: 0=off,1=first,2=prev.
    using GraphKey     = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, IndexMode>;
    using TreeGraphKey = std::tuple<int32_t, bool, IndexMode>;  // (M_bucket, dflash_en, index_mode)

    struct SplitGraph {
        std::unique_ptr<DecodeGraphExecutable> verify;
        std::unique_ptr<DecodeGraphExecutable> tail;  // nullptr when T == 1 && dflash_mode == 0
    };

    struct SlotSupplement {
        std::array<int32_t, kernels::kDflashMaxSupplement> ids{};
        int32_t count     = 0;
        int32_t write_pos = 0;
    };

    struct SyncedSlotPlan {
        uint8_t use_lookup       = 0;
        uint8_t lookup_confident = 0;
        uint8_t avail_drafts     = 0;
        uint8_t draft_kind       = 0;
        int32_t drafts[kernels::kDflashDraftSlots]{};
    };

    struct PendingTail {
        bool active     = false;
        bool has_dflash = false;
        bool needs_fold = false;
        int32_t B_actual = 0;
        int32_t B_bucket = 0;
        int32_t T_bucket = 0;
        int32_t d_slots  = 0;
        std::array<int32_t, kMaxBatchSeqs> slots{};
        std::array<uint8_t, kMaxBatchSeqs> enable_dflash{};
    };

    int32_t select_batch_bucket(int32_t actual_b) const;
    const BatchSpecRule* spec_rule_for(int32_t B_bucket) const noexcept;
    int32_t draft_slots_for(int32_t B_bucket, int32_t T_bucket) const noexcept;
    int32_t fill_batch_supplement(std::span<const int32_t> active_slots, int32_t* out_ids);
    void clear_slot_supplement(int32_t active_slot);
    SplitGraph& get_or_capture_graph(const GraphKey& key, cudaStream_t s);
    void enqueue_verify_step(int32_t B_bucket, int32_t T_bucket, int32_t dflash_mode,
                             int32_t loop_depth, int32_t cd_mode, IndexMode index, cudaStream_t s);
    void enqueue_tail_step(int32_t B_bucket, int32_t T_bucket, int32_t dflash_mode,
                           int32_t loop_depth, cudaStream_t s);
    void enqueue_tree_step(int32_t M_bucket, bool dflash_en, IndexMode index, cudaStream_t s);
    void execute_bucket(const std::vector<const BatchDecodeEntry*>& group,
                        const std::vector<SyncedSlotPlan>& slot_plans, int32_t T_bucket,
                        const std::vector<std::size_t>& orig_indices,
                        const ResolvedLoopParameters& loop_cfg,
                        std::vector<BatchDecodeOutput>& outputs, bool defer_tail,
                        std::chrono::steady_clock::time_point t_step_begin);
    void step_uniform_group(const std::vector<const BatchDecodeEntry*>& entries,
                            const std::vector<std::size_t>& orig_indices,
                            const ResolvedLoopParameters& loop_cfg,
                            std::vector<BatchDecodeOutput>& outputs, bool defer_tail,
                            std::chrono::steady_clock::time_point t_step_begin);
    void execute_tree_step(const BatchDecodeEntry& e, BatchDecodeOutput& out);

    bool combine_fold(int32_t B, int32_t T, int32_t depth) const;
    void harvest_drafts();

    ModelRuntime& rt_;
    bool use_graphs_            = true;
    bool prune_dflash_slots_    = true;
    bool supp_enabled_          = false;
    bool step_pipeline_enabled_ = true;
    int32_t max_running_        = 1;
    int32_t bg_fold_ctas_b1_    = 24;
    int32_t bg_fold_ctas_batch_ = 0;
    int32_t eos_token_          = dims::kEosToken;
    bool tp2_debug_hash_        = false;
    std::uint64_t dbg_step_seq_ = 0;

    cudaEvent_t verify_done_ = nullptr;
    cudaEvent_t tail_done_   = nullptr;
    PendingTail pending_tail_{};

    DeviceBuffer dev_;
    MappedHostBuffer host_;
    DeviceBuffer logit_masks_dev_;
    std::unique_ptr<PinnedHostBuffer> logit_masks_stage_;
    std::unique_ptr<PinnedHostBuffer> tp2_dists_stage_;
    std::size_t local_mask_words_ = 0;
    BatchStepInDev* in_dev_                            = nullptr;
    BatchStepOutDev* out_dev_                          = nullptr;
    kernels::SamplingConfig* seq_cfgs_dev_             = nullptr;  // [kMaxBatchSeqs]
    kernels::SamplingConfig* row_cfgs_dev_             = nullptr;  // [kMaxBatchTokens]
    int32_t* batch_block_tables_dev_                   = nullptr;  // [kMaxBatchSeqs][max_pages_per_seq]
    kernels::DraftDistribution* batch_draft_dists_dev_ = nullptr;  // [kMaxBatchSeqs][7]
    kernels::DraftDistribution* slot_draft_dists_dev_  = nullptr;  // [max_running][8]
    int32_t* slot_token_counts_dev_                    = nullptr;  // [max_running][kVocab]
    void* draft_init_dev_                              = nullptr;  // scratch for draft_after_prefill
    void* draft_init_batch_dev_                        = nullptr;  // scratch for draft_after_prefill_batch
    TreeStepInDev* tree_in_dev_                        = nullptr;
    TreeStepOutDev* tree_out_dev_                      = nullptr;
    kernels::DraftDistribution* tmp_tree_dists_dev_    = nullptr;  // [kSpecTreeMaxNodes]
    kernels::DraftDistribution* slot_tree_dists_dev_   = nullptr;  // [max_running][kSpecTreeMaxNodes]

    BatchStepInDev* in_host_         = nullptr;
    BatchStepOutDev* out_host_       = nullptr;
    const BatchStepInDev* in_mapped_ = nullptr;
    BatchStepOutDev* out_mapped_     = nullptr;
    TreeStepInDev* tree_in_host_         = nullptr;
    TreeStepOutDev* tree_out_host_       = nullptr;
    const TreeStepInDev* tree_in_mapped_ = nullptr;
    TreeStepOutDev* tree_out_mapped_     = nullptr;

    std::vector<std::array<int32_t, kernels::kDflashDraftSlots>> slot_drafts_;
    std::vector<std::array<float, kernels::kDflashDraftSlots>> slot_draft_conf_;
    std::vector<std::array<float, kernels::kDflashDraftSlots>> slot_draft_expected_;
    std::vector<int32_t> slot_draft_count_;
    std::vector<kernels::SpecTreeDesc> slot_tree_;
    std::vector<bool> slot_has_tree_;
    std::vector<bool> slot_counts_dirty_;
    std::vector<io::NgramHistory> slot_ple_history_;

    // Host per-slot & checkpoint-mirrored 512-token out-of-draft-vocab prompt supplement state.
    std::vector<SlotSupplement> slot_supp_;
    std::vector<std::vector<uint32_t>> slot_supp_stamp_;
    std::vector<uint32_t> slot_supp_epoch_;
    std::vector<SlotSupplement> ckpt_supp_;
    std::vector<uint32_t> union_supp_stamp_;
    uint32_t union_supp_epoch_ = 1;

    BatchSpecRule spec_rule_b1_{1, 0.0, 2, kernels::kDflashDraftSlots};
    std::vector<BatchSpecRule> batch_spec_rules_;

    kernels::SpecTreeMode spec_tree_mode_ = kernels::SpecTreeMode::Off;
    bool spec_tree_force_linear_          = false;
    int32_t spec_tree_min_m_              = 3;
    int32_t spec_tree_max_m_              = 8;     // Tile<=8 bit-exact fast path (up to 16 via env)
    float spec_tree_greedy_temp_          = 0.75f; // calibrated for DFlash2 selector temperature
    float spec_tree_sampled_scale_        = 0.0f;  // 0 => inherit cfg.draft_temp_scale (0.60)
    float spec_tree_sampled_cut_          = 1.0f;  // 1.0 => preserve all top-16 candidates for branching
    float spec_tree_lat_slope_            = 1.0f;  // scales empirical L(M) slope around M=8
    float spec_tree_pl_min_prob_          = 0.50f; // min PromptLookup prob to graft

    std::map<GraphKey, SplitGraph> graphs_;
    std::map<TreeGraphKey, std::unique_ptr<DecodeGraphExecutable>> tree_graphs_;
};

}  // namespace qwengine::model
