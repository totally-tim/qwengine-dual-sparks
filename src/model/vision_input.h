#pragma once

#include "kernels/vision/vision_dims.h"

#include <cstdint>

namespace qwengine::model {

struct VisionImageInput {
    int32_t grid_h          = 0;
    int32_t grid_w          = 0;
    const uint16_t* patches = nullptr;  // rank 0 host BF16 [grid_h * grid_w * 1536]
    int32_t token_offset    = 0;        // prompt token offset of first <|image_pad|>
    int32_t token_count     = 0;        // (grid_h / 2) * (grid_w / 2)
};

// Units are consecutive, disjoint ranges of local attention queries. All
// queries still attend to the complete image. The default runs the whole ViT.
struct VisionSlice {
    int32_t begin = 0;
    int32_t end   = vision_dims::kVisionDepth;
    int32_t parts = 1;

    [[nodiscard]] bool final() const { return end == vision_dims::kVisionDepth * parts; }
};

}  // namespace qwengine::model
