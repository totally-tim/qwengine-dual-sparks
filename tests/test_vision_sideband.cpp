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
    check(!first.reuse_first && first.images.size() == 1, "wrong initial image");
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

    auto tail = first.tail(pf);
    pf.start_pos = 10;
    auto next = VisionChunkSideband::build(prompt, pf, tail);
    check(next.images.size() == 2 && next.reuse_first, "must reuse across a second image");
    frame = next.serialize();
    peer = VisionChunkSideband::read(frame, pf, tail);
    check(peer.reuse_first && peer.images[1].token_offset == 15, "missing second image");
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
    auto last = next.tail(pf);
    pf.start_pos = 18;
    check(VisionChunkSideband::build(prompt, pf, last).reuse_first, "second image not retained");
    pf.request_id++;
    check(!VisionChunkSideband::build(prompt, pf, last).reuse_first, "cross-request reuse");
    pf.request_id--;
    pf.start_pos++;
    check(!VisionChunkSideband::build(prompt, pf, last).reuse_first, "non-contiguous reuse");
    pf.start_pos--;
    std::swap(prompt.images.back().image.grid_h, prompt.images.back().image.grid_w);
    check(!VisionChunkSideband::build(prompt, pf, last).reuse_first, "different grids");
    prompt.images.back().image.patches_bf16.pop_back();
    reject([&] { (void)VisionChunkSideband::build(prompt, pf, last); });
    pf.start_pos = 27;
    auto text = VisionChunkSideband::build(prompt, pf, {});
    check(VisionChunkSideband::read(text.serialize(), pf, {}).images.empty(), "text-only chunk");
}
}  // namespace

int main() {
    try {
        run();
        std::puts("vision sideband passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
