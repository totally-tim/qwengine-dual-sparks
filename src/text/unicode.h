// Modified for qwengine from cinference:src/text/unicode.h @ 383e5db. See NOTICE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

enum class WordClass { LetterOrMark, Number, Whitespace, Other };

WordClass non_ascii_word_class(std::int32_t cp) noexcept;

inline WordClass word_class(std::int32_t cp) noexcept {
    if (cp >= 128) return non_ascii_word_class(cp);
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return WordClass::LetterOrMark;
    if (cp >= '0' && cp <= '9') return WordClass::Number;
    if (cp == ' ' || (cp >= '\t' && cp <= '\r')) return WordClass::Whitespace;
    return WordClass::Other;
}

inline bool is_whitespace(std::int32_t cp) noexcept {
    return word_class(cp) == WordClass::Whitespace;
}

} // namespace qwengine::text::unicode_internal

// third_party/llama-jinja (vendored verbatim from cinference) names these helpers through the
// cinference namespace.
namespace ninfer::text {
namespace unicode_internal = ::qwengine::text::unicode_internal;
} // namespace ninfer::text
