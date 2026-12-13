// Host tests for the image metadata shared by both ranks during chunked prefill.
#include "engine/vision_sideband.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace qwengine;
using namespace qwengine::engine;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void reject(F f) {
    try {
        f();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("accepted invalid vision metadata");
}

text::PreparedImage image(int offset) {
    text::PreparedImage im;
    im.image.grid_h = 6;
    im.image.grid_w = 8;
    im.image.patches_bf16.resize(48 * vision_dims::kVisionPatchDim, 0x3f80);
    im.token_offset = offset;
    im.token_count  = 12;
    return im;
}

void run() {
    text::PreparedText prompt;
    prompt.mrope_delta = -2;
    prompt.mrope_t = {7, 8, 9};
    prompt.mrope_h = {10, 11, 12};
    prompt.mrope_w = {13, 14, 15};
    prompt.images = {image(2), image(15)};
    cache::StepPlan::PrefillChunkPlan pf;
    pf.request_id = 71;
    pf.start_pos  = 2;
    pf.tokens.resize(8);
    auto first = VisionChunkSideband::build(prompt, pf, {});
    auto frame = first.serialize();
    check(!first.reused && first.images.size() == 1, "wrong initial image");
    check(first.images[0].patches == prompt.images[0].image.patches_bf16.data(),
          "initial patches must be borrowed");
    check(frame.size() < 256, "patches must travel outside the control frame");
    auto peer = VisionChunkSideband::read(frame, pf, {});
    check(peer.images.size() == 1 && peer.images[0].patches == nullptr, "peer has host patches");
    check(peer.rope_delta == -2 && peer.mrope_t[0] == 9 && peer.mrope_t[1] == 1 &&
              peer.mrope_h.back() == 10 && peer.mrope_w.back() == 13,
          "incorrect absolute or block-aligned image positions");
    check(peer.serialize() == frame, "peer metadata differs");
    for (std::size_t n = 0; n < frame.size(); ++n) {
        reject([&] { (void)VisionChunkSideband::read(std::span(frame).first(n), pf, {}); });
    }
    frame.push_back(1);
    reject([&] { (void)VisionChunkSideband::read(frame, pf, {}); });

    VisionTail tail;
    tail.append(pf, first.images.front());
    tail.consume(pf);
    pf.start_pos = 10;
    auto next = VisionChunkSideband::build(prompt, pf, tail);
    check(next.images.size() == 2 && next.reused, "must reuse across a second image");
    frame = next.serialize();
    peer = VisionChunkSideband::read(frame, pf, tail);
    check(peer.reused && peer.images[1].token_offset == 15, "missing second image");
    reject([&] { (void)VisionChunkSideband::read(frame, pf, {}); });
    auto cold = VisionChunkSideband::build(prompt, pf, {}).serialize();
    reject([&] { (void)VisionChunkSideband::read(cold, pf, tail); });
    auto bad = next;
    for (int i = 0; i < 7; ++i) {
        bad = next;
        auto& second = bad.images[1];
        switch (i) {
            case 0: second.grid_h = 5; break;
            case 1: second.grid_w = -2; break;
            case 2: second.token_offset = 13; break;  // overlaps the first image
            case 3: second.token_offset = 18; break;  // past this chunk
            case 4: second.token_count = 11; break;
            case 5: second.token_offset = INT32_MAX; break;
            case 6: second.grid_h = second.grid_w = 4096; second.token_count = 4194304; break;
        }
        reject([&] { (void)VisionChunkSideband::read(bad.serialize(), pf, tail); });
    }
    auto last = tail;
    last.append(pf, next.fresh().front());
    last.consume(pf);
    pf.start_pos = 18;
    check(VisionChunkSideband::build(prompt, pf, last).reused, "second image not retained");
    pf.request_id++;
    check(!VisionChunkSideband::build(prompt, pf, last).reused, "cross-request reuse");
    pf.request_id--;
    pf.start_pos++;
    check(!VisionChunkSideband::build(prompt, pf, last).reused, "non-contiguous reuse");
    pf.start_pos--;
    std::swap(prompt.images.back().image.grid_h, prompt.images.back().image.grid_w);
    check(!VisionChunkSideband::build(prompt, pf, last).reused, "different grids");
    prompt.images.back().image.patches_bf16.pop_back();
    reject([&] { (void)VisionChunkSideband::build(prompt, pf, last); });
    pf.start_pos = 27;
    auto text = VisionChunkSideband::build(prompt, pf, {});
    check(VisionChunkSideband::read(text.serialize(), pf, {}).images.empty(), "text-only chunk");

    engine::VisionProgress progress;
    VisionChunkSideband large;
    large.images.push_back({8, 8, nullptr, 84, 16});
    large.images.push_back({254, 254, nullptr, 100, 16129});
    pf.request_id = 93;
    pf.start_pos = 64;
    check(progress.needs_slice(pf, large) && progress.next(pf, large).final(),
          "stage a smaller image before starting the next one");
    large.reused = 1;
    const auto initial = progress.next(pf, large);
    check(initial.parts > 1, "split attention on a large image");
    const auto units = initial.parts * vision_dims::kVisionDepth;
    for (int i = 0; i < units - 1; ++i) {
        const auto slice = progress.next(pf, large);
        check(slice.begin == i && slice.end == i + 1 && !slice.final(),
              "visit every query range exactly once");
        progress.advance(pf, large, slice);
    }
    check(progress.next(pf, large).final(), "finish in the real chunk");
    ++pf.request_id;
    check(progress.next(pf, large).begin == 0, "cannot resume a different request");
    --pf.request_id;
    large.images.back().grid_w = 128;
    check(progress.next(pf, large).begin == 0, "cannot resume a different grid");
    large.images.back().grid_w = 254;
    pf.start_pos = 128;
    check(progress.next(pf, large).begin == units - 1,
          "resume the same image after a shorter prefill advanced the prompt");
    pf.start_pos = 64;
    large.images.pop_back();
    check(progress.next(pf, large).final(), "skip a retained embedding");
    large.reused = 0;
    check(progress.next(pf, large).begin == 0 && progress.next(pf, large).final(),
          "small images are not interrupted");
}

void test_staged_tail() {
    text::PreparedText prompt;
    prompt.images = {image(2), image(15), image(30)};
    cache::StepPlan::PrefillChunkPlan pf;
    pf.request_id = 88;
    pf.tokens.resize(40);
    VisionProgress progress;
    VisionTail tail;
    for (std::size_t done = 0; done < 2; ++done) {
        const auto sb = VisionChunkSideband::build(prompt, pf, tail);
        check(sb.reused == done && progress.needs_slice(pf, sb), "missing staged prefix");
        const auto slice = progress.next(pf, sb);
        check(slice.final(), "small staged image must finish in one turn");
        tail.append(pf, sb.fresh().front());
        progress.advance(pf, sb, slice);
        check(!progress.cursor && progress.owner(tail) == pf.request_id,
              "cancellation between images lost the owner of the merged batch");
    }
    const auto wide = VisionChunkSideband::build(prompt, pf, tail);
    check(wide.reused == 2 && !progress.needs_slice(pf, wide), "last image belongs in prefill");
    const auto frame = wide.serialize();
    check(VisionChunkSideband::read(frame, pf, tail).reused == 2, "peer lost staged prefix");
    reject([&] { (void)VisionChunkSideband::read(frame, pf, {}); });
    pf.tokens.resize(14);
    const auto narrow = VisionChunkSideband::build(prompt, pf, tail);
    check(narrow.reused == 1 && narrow.fresh().empty(), "narrowed preview re-encoded a staged image");
    tail.consume(pf);
    pf.start_pos = 14;
    const auto later = VisionChunkSideband::build(prompt, pf, tail);
    check(later.reused == 1 && later.fresh().empty(), "dropped the later staged image");
    ++pf.request_id;
    check(VisionChunkSideband::build(prompt, pf, tail).reused == 0, "shared images across requests");
}

void check_overload(std::size_t bytes) {
    try {
        text::ImageMemory extra;
        extra.acquire(bytes);
    } catch (const RequestError& e) {
        check(e.kind() == RequestErrorKind::Overloaded, "wrong image admission error");
        return;
    }
    throw std::runtime_error("accepted image beyond the process budget");
}

void test_image_memory() {
    using Budget = text::ImageMemory;
    Budget worker, queued, preparing;
    worker.acquire(Budget::kReplay);
    const auto room = Budget::kLimit - Budget::kReplay - Budget::kPreparation;
    queued.acquire(room);
    preparing.acquire(Budget::kPreparation);
#ifdef NDEBUG
    // A bad release must never wrap the remaining capacity.
    preparing.shrink(Budget::kPreparation + 1);
#endif
    check_overload(1);
    Budget moved = std::move(queued);
    queued.shrink(0);
    check_overload(Budget::kPreparation);
    preparing.shrink(1);
    check_overload(Budget::kPreparation);
    preparing.shrink(0);
    queued.acquire(Budget::kPreparation);
    moved = std::move(queued);
    queued.acquire(room);
    check_overload(1);
}

void test_image_replay() {
    text::PreparedText prompt;
    using Budget = text::ImageMemory;
    prompt.image_memory.acquire(Budget::kPreparation);
    std::size_t rgb_bytes = 0;
    for (const char* url : {"data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQr/AAA=",
                            "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoAAP8="}) {
        auto image = text::process_image_url(url);
        rgb_bytes += image.resized_rgb.capacity();
        const int tokens = image.num_tokens();
        const int start = 2 + static_cast<int>(prompt.image_tokens) + static_cast<int>(prompt.images.size());
        prompt.image_tokens += tokens;
        prompt.images.push_back({std::move(image), start, tokens});
    }
    cache::StepPlan::PrefillChunkPlan pf;
    pf.request_id = 12;
    pf.tokens.resize(prompt.image_tokens + 4);
    prompt.mrope_delta = -7;
    const auto original = VisionChunkSideband::build(prompt, pf, {}).serialize();
    const auto first = prompt.images.front().image.patches_bf16;
    const auto last = prompt.images.back().image.patches_bf16;
    check(first != last, "replay control images must differ");

    // A KV preemption can re-prefill from zero, then from inside either image.
    prompt.release_patches();
    prompt.release_patches();
    check(prompt.images.empty() && prompt.has_vision(), "lost vision identity after prefill");
    for (const auto& source : prompt.image_sources()) {
        check(!source.image.patches_bf16.capacity(), "retained BF16 patches through decode");
    }
    Budget remaining;
    remaining.acquire(Budget::kLimit - rgb_bytes);
    check_overload(1);
    VisionTail tail;
    auto sb = VisionChunkSideband::build(prompt, pf, tail);
    check(sb.serialize() == original && sb.replay && !sb.fresh().front().patches &&
              text::replay_image_patches(*sb.replay) == first, "first image changed on replay");
    check(!VisionChunkSideband::read(original, pf, tail).replay, "peer must never replay host RGB");
    tail.append(pf, sb.fresh().front());
    sb = VisionChunkSideband::build(prompt, pf, tail);
    check(sb.reused == 1 && sb.replay && text::replay_image_patches(*sb.replay) == last,
          "partial replay chose the wrong image");
    tail.append(pf, sb.fresh().front());
    check(!VisionChunkSideband::build(prompt, pf, tail).replay, "unnecessary upload on reuse");
    pf.start_pos = prompt.image_sources().back().token_offset + 1;
    sb = VisionChunkSideband::build(prompt, pf, {});
    check(sb.images.size() == 1 && sb.replay && text::replay_image_patches(*sb.replay) == last,
          "prefix reuse inside an image lost the replay source");
    prompt.release_images();
    check(!prompt.has_vision(), "completed request still owns image data");
    Budget recovered;
    recovered.acquire(rgb_bytes);
}

}  // namespace

int main() {
    try {
        run();
        test_staged_tail();
        test_image_memory();
        test_image_replay();
        std::puts("vision sideband passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
