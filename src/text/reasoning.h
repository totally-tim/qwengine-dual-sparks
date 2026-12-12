#pragma once

#include "qwengine/types.h"
#include "text/tokenizer.h"

#include <string_view>

namespace qwengine::text {

inline constexpr std::string_view kThinkClose = "</think>";

inline bool preserve_specials(const OutputOptions& output) noexcept {
    return output.raw || output.preserve_special_tokens;
}

// A hidden special interrupts a partial </think>. It contributes no text to
// either channel and cannot join two otherwise unrelated marker fragments.
inline std::string_view reasoning_bytes(DecodedTokenView token, bool preserve) noexcept {
    if (preserve || !token.special || token.bytes == kThinkClose) return token.bytes;
    return {};
}

}  // namespace qwengine::text
