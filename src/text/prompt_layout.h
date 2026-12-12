// Modified for qwengine from cinference:src/models/qwen3_5/frontend/prompt_layout.h @ 383e5db. See NOTICE.
// qwengine changes: media placeholders, execution boundaries and source-region queries removed.
#pragma once

#include "text/jinja.h"

#include <qwengine/types.h>

#include <cstddef>
#include <vector>

namespace qwengine::text {

struct PromptLayout {
    // The model encoder runs BPE independently on either side of these byte offsets.
    std::vector<std::size_t> segment_starts;
    // The final open assistant prefix opened <think> (template bytes) without closing it.
    bool starts_in_reasoning = false;
};

// ChatML block structure of a rendered prompt. Markers inside literal (user-supplied) spans are
// ignored.
[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& rendered);

} // namespace qwengine::text
