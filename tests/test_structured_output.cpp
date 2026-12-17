// Comprehensive host unit tests & differential oracle for native thinking-safe JSON Object /
// JSON Schema constrained decoding, deterministic fast-forward, CompactBitmask TP=2 wire encoding,
// HTTP response_format / thinking_budget validation, compact thinking-budget soft-landing, and
// hardened multi-tool XML parsing.
#include "qwengine/types.h"
#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/request_json.h"
#include "serve/request_validation.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using Json = nlohmann::json;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string utf8_from_cp(std::uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

// Builds a self-contained GPT-2 byte-level Tokenizer with all 256 raw byte tokens, common JSON
// merged BPE tokens, and Qwen4 special tokens (<|im_end|>, <|endoftext|>, <think>, </think>).
enum class FixtureMode { Default, MergeClose, DirectWords, MergedJson };

std::shared_ptr<const text::Tokenizer> make_synthetic_tokenizer(FixtureMode mode = FixtureMode::Default) {
    std::array<std::string, 256> b2u;
    std::uint32_t next_cp = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        b2u[b] = utf8_from_cp(direct ? b : next_cp++);
    }
    auto to_tok = [&](std::string_view raw) {
        std::string out;
        for (unsigned char c : raw) out += b2u[c];
        return out;
    };

    Json vocab = Json::object();
    int next_id = 0;
    for (std::uint32_t b = 0; b < 256; ++b) {
        vocab[b2u[b]] = next_id++;
    }

    // Add realistic merged JSON & word tokens (with corresponding BPE merge pairs).
    Json merges = Json::array();
    auto add_merge = [&](std::string_view a, std::string_view b) {
        const std::string sa = to_tok(a);
        const std::string sb = to_tok(b);
        const std::string ab = sa + sb;
        if (!vocab.contains(ab)) {
            vocab[ab] = next_id++;
            merges.push_back(sa + " " + sb);
        }
    };
    add_merge("{", "\"");
    add_merge("\"", ":");
    add_merge("\":", "\"");
    add_merge("\"", ",");
    add_merge("\",", "\"");
    add_merge("\"", "}");
    add_merge("\"", "]");
    if (mode == FixtureMode::MergeClose) {
        add_merge(">", "/");
        add_merge(">", "{");
    }
    if (mode == FixtureMode::MergedJson) {
        add_merge("{", "}");
        add_merge("\":", "[");
        add_merge("\":[", "\"");
        add_merge("\":[", "{\"");
        add_merge("\":", "{\"");
        add_merge("\":\"", "\"");
        add_merge("\":", "-");
        add_merge("[", "\"");
        add_merge("[", "]");
        add_merge("[]", "}");
        add_merge(",", "-");
        add_merge(",", "{");
        add_merge(",", "{\"");
        add_merge("},", "\"");
        add_merge("},", "{\"");
        add_merge("]", ",");
        add_merge("],", "[");
        add_merge("t", "a");
        add_merge("ta", "g");
        add_merge("tag", "s");
        add_merge("m", "e");
        add_merge("me", "t");
        add_merge("met", "a");
        add_merge("i", "t");
        add_merge("it", "e");
        add_merge("ite", "m");
        add_merge("item", "s");
        add_merge("g", "r");
        add_merge("gr", "i");
        add_merge("gri", "d");
        add_merge("n", "o");
        add_merge("no", "t");
        add_merge("not", "e");
        add_merge("c", "o");
        add_merge("co", "d");
        add_merge("cod", "e");
        add_merge("a", "p");
        add_merge("ap", "p");
        add_merge("app", "l");
        add_merge("appl", "e");
    }
    add_merge("}", ",");
    add_merge("]", "}");
    add_merge("}", "}");
    add_merge(":", "\"");
    add_merge(",", "\"");
    add_merge(" ", "\"");
    add_merge(" ", " ");
    add_merge("t", "r");
    add_merge("tr", "u");
    add_merge("tru", "e");
    add_merge("f", "a");
    add_merge("fa", "l");
    add_merge("fal", "s");
    add_merge("fals", "e");
    add_merge("n", "u");
    add_merge("nu", "l");
    add_merge("nul", "l");
    add_merge("n", "a");
    add_merge("na", "m");
    add_merge("nam", "e");
    add_merge("a", "g");
    add_merge("ag", "e");
    add_merge("c", "i");
    add_merge("ci", "t");
    add_merge("cit", "y");
    add_merge("i", "d");
    add_merge("\\", "n");
    add_merge("\\", "\"");
    add_merge("\\", "u");
    add_merge("\"", "\n");
    add_merge("\",", "\n");

    for (int n = 1; n <= 32; n *= 2) {
        const auto run = std::string(n, 'x');
        add_merge(run, run);
    }
    add_merge("\x9f", "\x98");
    add_merge("\x9f\x98", "\x80");
    add_merge("!", "f");

    if (mode == FixtureMode::DirectWords) {
        // Direct matches have no merge pairs in this fixture.
        vocab[to_tok(" café")] = next_id++;
        vocab[to_tok(std::string_view("\0abc", 4))] = next_id++;
        vocab[to_tok(" !!\r\n")] = next_id++;
    }
    const int eos_im_end   = next_id++;
    const int eos_eot      = next_id++;
    const int tok_think_o  = next_id++;
    const int tok_think_c  = next_id++;

    auto make_added = [](int id, const char* content) {
        return Json{{"id", id},
                    {"content", content},
                    {"single_word", false},
                    {"lstrip", false},
                    {"rstrip", false},
                    {"normalized", false},
                    {"special", true}};
    };
    Json added = Json::array({
        make_added(eos_im_end, "<|im_end|>"),
        make_added(eos_eot, "<|endoftext|>"),
        make_added(tok_think_o, "<think>"),
        make_added(tok_think_c, "</think>"),
    });

    Json tok_json = {
        {"version", "1.0"},
        {"added_tokens", added},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges},
                   {"ignore_merges", mode == FixtureMode::DirectWords}}},
    };
    auto make_decoder_entry = [](const char* content) {
        return Json{{"content", content},
                    {"single_word", false},
                    {"lstrip", false},
                    {"rstrip", false},
                    {"normalized", false},
                    {"special", true}};
    };
    Json tok_cfg = {
        {"eos_token", "<|im_end|>"},
        {"added_tokens_decoder",
         {
             {std::to_string(eos_im_end), make_decoder_entry("<|im_end|>")},
             {std::to_string(eos_eot), make_decoder_entry("<|endoftext|>")},
             {std::to_string(tok_think_o), make_decoder_entry("<think>")},
             {std::to_string(tok_think_c), make_decoder_entry("</think>")},
         }},
    };
    Json gen_cfg = {{"eos_token_id", Json::array({eos_im_end, eos_eot})}};
    if (mode == FixtureMode::MergeClose) {
        tok_json["added_tokens"].push_back(make_added(next_id, ">!"));
        tok_cfg["added_tokens_decoder"][std::to_string(next_id)] = make_decoder_entry(">!");
    }

    const std::string s_tok = tok_json.dump();
    const std::string s_cfg = tok_cfg.dump();
    const std::string s_gen = gen_cfg.dump();
    return std::make_shared<text::Tokenizer>(text::TokenizerResources{
        .tokenizer_json         = s_tok,
        .tokenizer_config_json  = s_cfg,
        .generation_config_json = s_gen,
    });
}

void assert_mask_matches_bruteforce(const text::StructuredOutputMatcher& matcher,
                                    const text::VocabIndex& vocab, const std::string& label) {
    if (!matcher.is_active() && !matcher.is_waiting_for_think_close()) return;
    const std::size_t mw = vocab.mask_words();
    std::vector<std::uint32_t> fast(mw, 0u);
    std::vector<std::uint32_t> ref(mw, 0u);
    const std::size_t c_fast = matcher.fill_token_mask(fast.data(), mw);
    const std::size_t c_ref  = matcher.fill_token_mask_bruteforce(ref.data(), mw);
    if (c_fast != c_ref || fast != ref) {
        std::cerr << "MASK MISMATCH at " << label << ": fast=" << c_fast << " ref=" << c_ref
                  << "\n";
        int shown = 0;
        for (std::size_t id = 0; id < vocab.vocab_size() && shown < 10; ++id) {
            const bool bf = (fast[id >> 5] & (1u << (id & 31u))) != 0u;
            const bool br = (ref[id >> 5] & (1u << (id & 31u))) != 0u;
            if (bf != br) {
                const auto dv = vocab.tokenizer().decoded_token(static_cast<int>(id));
                std::cerr << "  tok " << id << " fast=" << bf << " ref=" << br << " bytes='"
                          << dv.bytes << "'\n";
                ++shown;
            }
        }
        std::exit(1);
    }
}

bool accepts_json_text(const std::shared_ptr<const text::VocabIndex>& vocab,
                       const std::shared_ptr<const text::CompiledSchema>& schema,
                       std::string_view json_text, bool check_oracle = false,
                       const std::string& label = "") {
    text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/false);
    const auto ids = vocab->tokenizer().encode(json_text, text::EncodeOptions{.parse_added_tokens = false});
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (check_oracle) {
            assert_mask_matches_bruteforce(m, *vocab, label + " step " + std::to_string(i));
        }
        if (!m.is_token_allowed(ids[i])) return false;
        if (!m.advance_token(ids[i])) return false;
    }
    if (check_oracle) {
        assert_mask_matches_bruteforce(m, *vocab, label + " end");
    }
    const TokenId eos = vocab->eos_token_ids().front();
    return m.is_accepting() && m.is_token_allowed(eos) && m.advance_token(eos) &&
           m.phase() == text::StructuredOutputMatcher::Phase::Finished;
}

void test_constraint_intersections(const std::shared_ptr<const text::VocabIndex>& vocab) {
    auto check = [&](std::string_view schema, std::string_view yes, std::string_view no) {
        auto s = text::CompiledSchema::from_json_schema(schema);
        require(accepts_json_text(vocab, s, yes), "intersection lost " + std::string(yes));
        require(!accepts_json_text(vocab, s, no), "intersection admitted " + std::string(no));
    };
    check(R"({"allOf":[{"type":"number"}],"exclusiveMinimum":0})", "0.5", "0");
    check(R"({"type":"number","allOf":[{"minimum":1}]})", "1", "{}");
    check(R"({"type":"object","allOf":[{"minProperties":1}]})", R"({"x":1})", "{}");
    check(R"({"allOf":[{"properties":{"x":{"minimum":1}}},{"properties":{"x":{"maximum":2}}}]})",
          R"({"x":1})", R"({"x":0})");
    check(R"({"allOf":[{"properties":{"x":{"maximum":2}}},{"properties":{"x":{"minimum":1}}}]})",
          R"({"x":1})", R"({"x":3})");
    check(R"({"allOf":[{"minimum":9007199254740993},{"minimum":9007199254740992}]})",
          "9007199254740993", "9007199254740992");
    check(R"({"type":"array","enum":[[0],[1]],"items":{"type":"number","minimum":1}})", "[1]", "[0]");
    check(R"({"type":"object","enum":[{"x":0},{"x":1}],"properties":{"x":{"minimum":1}}})",
          R"({"x":1})", R"({"x":0})");
    check(R"({"allOf":[{"type":["number","string"]},{"type":"integer"}]})", "2", "1.5");
    check(R"({"$defs":{"n":{"type":"number"}},"$ref":"#/$defs/n","minimum":1})", "1", "0");
    check(R"({"enum":[1,2],"const":1})", "1", "2");
    check(R"({"enum":["ok",0,1],"minimum":1})", R"("ok")", "0");
    check(R"({"$defs":{"n":{"type":"number","minimum":1,"enum":[0,1]}},"items":{"$ref":"#/$defs/n"}})",
          "[1,1]", "[0]");
    check(R"({"allOf":[{"type":"number"},{"type":"integer"}],"minimum":0})", "-0", "1.5");
    check(R"({"type":"number","minimum":0})", "-0.00e+1", "-0.01");

    for (const auto* schema : {
        R"({"enum":[1],"minimum":2})",
        R"({"const":{"x":0},"properties":{"x":{"minimum":1}}})",
        R"({"allOf":[{"minimum":2},{"maximum":1}]})",
        R"({"enum":[1,2],"const":3})",
    }) {
        try {
            (void)text::CompiledSchema::from_json_schema(schema);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error(std::string("unsatisfiable schema accepted: ") + schema);
    }
}

void test_22_schemas(const std::shared_ptr<const text::VocabIndex>& vocab) {
    // 1. json_object
    {
        auto s = text::CompiledSchema::from_json_object();
        text::StructuredOutputMatcher m(vocab, s, false);
        require(m.compute_forced_tokens(7).empty(), "open object must allow multi-byte openers");
        require(accepts_json_text(vocab, s, R"({})", true, "s1_empty"), "s1 empty object");
        require(accepts_json_text(vocab, s, R"({"a":1,"b":[true,null,"hi"]})", true, "s1_nested"),
                "s1 nested json_object");
        require(!accepts_json_text(vocab, s, R"([1,2,3])"), "s1 rejects top-level array");
        require(!accepts_json_text(vocab, s, R"("hello")"), "s1 rejects top-level string");
        require(!accepts_json_text(vocab, s, R"({"a":1,)"), "s1 rejects trailing comma");
    }

    // 2. Strict flat object (required + additionalProperties: false)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"name":"Alice","age":30})", true, "s2_ok"),
                "s2 valid");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice"})"), "s2 missing required age");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice","age":30,"extra":1})"),
                "s2 rejects additional");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice","age":30.5})"),
                "s2 rejects float for integer");
    }

    // 3. Mixed required + optional properties
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "integer"},
                "c": {"type": "boolean"}
            },
            "required": ["b"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"b":7})", true, "s3_req_only"), "s3 req only");
        require(accepts_json_text(vocab, s, R"({"a":"x","b":7,"c":true})", true, "s3_all"),
                "s3 all");
        require(accepts_json_text(vocab, s, R"({"b":7,"c":false})"), "s3 b+c");
        require(!accepts_json_text(vocab, s, R"({"a":"x","c":true})"), "s3 missing req b");
    }

    // 4. Typed additionalProperties + key collision guard
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": {"type": "integer"}
        })");
        require(accepts_json_text(vocab, s, R"({"id":"u1","score":42,"rank":3})", true, "s4_ok"),
                "s4 typed additional");
        require(!accepts_json_text(vocab, s, R"({"id":"u1","score":"bad"})"),
                "s4 rejects string in int additionalProperties");
        require(!accepts_json_text(vocab, s, R"({"id":"u1","id":5})"),
                "s4 rejects duplicate declared key as additional");
        require(!accepts_json_text(vocab, s, R"({"id":"u1","\u0069d":5})"),
                "an escaped declared key cannot be emitted as an additional property");
        require(accepts_json_text(vocab, s, R"({"id":"u1","\u0069ds":5,"idx":1})", true, "s4_extra"),
                "accept distinct keys with overlapping escaped prefixes");

        auto long_keys = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"a_property_longer_than_the_number_buffer": {"type": "string"}},
            "additionalProperties": {"type": "integer"}
        })");
        require(!accepts_json_text(vocab, long_keys, R"({"a_property_longer_than_the_number_buffer":42})"),
                "a long declared key cannot bypass its schema");
        require(accepts_json_text(vocab, long_keys, R"({"a_property_longer_than_the_number_buffer":"x","a_property_longer_than_the_number_buffer2":42})",
                                  true, "s4_long"),
                "a distinct long additional key is still allowed");
    }

    // 5. Deeply nested objects (3 levels)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "profile": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}},
                            "required": ["city", "zip"],
                            "additionalProperties": false
                        }
                    },
                    "required": ["profile"],
                    "additionalProperties": false
                }
            },
            "required": ["user"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"user":{"profile":{"city":"Berlin","zip":10115}}})",
                                  true, "s5_nested"),
                "s5 3-level nested");
    }

    // 6. Arrays with minItems / maxItems
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 3
        })");
        require(!accepts_json_text(vocab, s, R"([1])"), "s6 minItems=2 rejects len 1");
        require(accepts_json_text(vocab, s, R"([1,2])", true, "s6_len2"), "s6 len 2");
        require(accepts_json_text(vocab, s, R"([1,2,3])", true, "s6_len3"), "s6 len 3");
        require(!accepts_json_text(vocab, s, R"([1,2,3,4])"), "s6 maxItems=3 rejects len 4");
    }

    // 7. Tuple arrays (prefixItems + items: false)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}],
            "minItems": 3,
            "items": false
        })");
        require(accepts_json_text(vocab, s, R"(["ok",42,true])", true, "s7_tuple"), "s7 tuple");
        require(!accepts_json_text(vocab, s, R"(["ok",42,true,99])"), "s7 rejects 4th item");
        require(!accepts_json_text(vocab, s, R"([42,"ok",true])"), "s7 rejects wrong order");
    }

    // 8. Strings with minLength / maxLength, UTF-8 multibyte, and JSON escapes
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "string",
            "minLength": 2,
            "maxLength": 4
        })");
        require(!accepts_json_text(vocab, s, R"("a")"), "s8 minLength=2 rejects 1");
        require(accepts_json_text(vocab, s, R"("ab")", true, "s8_len2"), "s8 len 2");
        require(accepts_json_text(vocab, s, R"("a\"b\n")", true, "s8_esc"), "s8 escapes len 4");
        require(accepts_json_text(vocab, s, R"("\u0041\u0042")", true, "s8_uhex"), "s8 unicode hex");
        require(!accepts_json_text(vocab, s, R"("\uD83D\uDE00")"),
                "a surrogate pair is a single code point");
        require(accepts_json_text(vocab, s, R"("abc\ud83D\uDe00")", true, "paired_escape"),
                "escaped supplementary character fits remaining length");
        const auto string = text::CompiledSchema::from_json_schema(R"({"type":"string"})");
        for (const auto* invalid : {R"("\ud800")", R"("\udfff")", R"("\uD83Dx")",
                                    R"("\ud83d\u000a")", R"("\uD83D\uD83D")"}) {
            require(!accepts_json_text(vocab, string, invalid), "reject unpaired surrogate");
        }
        require(accepts_json_text(vocab, string, R"("\ud7ff\uD800\udC00\uDBfF\uDfFf\ue000")",
                                  true, "boundary_escapes"), "valid UTF-16 boundaries");
        // 3 UTF-8 codepoints ("ü€😀" = 9 bytes, 3 codepoints -> within [2,4])
        require(accepts_json_text(vocab, s, "\"\xC3\xBC\xE2\x82\xAC\xF0\x9F\x98\x80\"", true,
                                  "s8_utf8"),
                "s8 utf8 codepoints");
        require(!accepts_json_text(vocab, s, R"("abcde")"), "s8 maxLength=4 rejects 5");
        require(!accepts_json_text(vocab, s, "\"a\nb\""), "s8 rejects raw unescaped newline");
    }

    // 9. String enum & const
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "version": {"const": "v2"},
                "direction": {"enum": ["north_east", "north_west", "south"]}
            },
            "required": ["version", "direction"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"version":"v2","direction":"north_east"})", true,
                                  "s9_ok"),
                "s9 const+enum");
        require(!accepts_json_text(vocab, s, R"({"version":"v1","direction":"south"})"),
                "s9 rejects wrong const");
        require(!accepts_json_text(vocab, s, R"({"version":"v2","direction":"east"})"),
                "s9 rejects invalid enum");
    }

    // 10. Integer with exact range bounds (minimum / maximum / exclusiveMinimum / exclusiveMaximum)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "integer",
            "minimum": -15,
            "exclusiveMaximum": 25
        })");
        require(accepts_json_text(vocab, s, R"(-15)", true, "s10_min"), "s10 -15");
        require(accepts_json_text(vocab, s, R"(0)", true, "s10_zero"), "s10 0");
        require(accepts_json_text(vocab, s, R"(24)", true, "s10_max"), "s10 24");
        require(!accepts_json_text(vocab, s, R"(25)"), "s10 rejects exclusiveMaximum 25");
        require(!accepts_json_text(vocab, s, R"(-16)"), "s10 rejects -16");
        require(!accepts_json_text(vocab, s, R"(01)"), "s10 rejects leading zero");
    }

    {
        auto precise = text::CompiledSchema::from_json_schema(R"({
            "type":"integer", "minimum":9007199254740993, "exclusiveMaximum":9007199254740995
        })");
        require(!accepts_json_text(vocab, precise, "9007199254740992"),
                "do not round a 64-bit minimum down to double");
        require(accepts_json_text(vocab, precise, "9007199254740993", true, "exact_min"),
                "exact 64-bit minimum");
        require(accepts_json_text(vocab, precise, "9007199254740994"), "value below exclusive max");
        require(!accepts_json_text(vocab, precise, "9007199254740995"), "exact exclusive max");

        auto endpoints = text::CompiledSchema::from_json_schema(R"({
            "type":"integer", "minimum":-9223372036854775808, "maximum":9223372036854775807
        })");
        require(accepts_json_text(vocab, endpoints, "-9223372036854775808", true, "int64_min"),
                "int64 minimum");
        require(accepts_json_text(vocab, endpoints, "9223372036854775807", true, "int64_max"),
                "int64 maximum");
        require(!accepts_json_text(vocab, endpoints, "9223372036854775808"), "over int64 max");

        auto fractional = text::CompiledSchema::from_json_schema(R"({
            "type":"integer", "minimum":-9, "exclusiveMinimum":-2.8,
            "maximum":1.1, "exclusiveMaximum":5
        })");
        require(accepts_json_text(vocab, fractional, "-2") && accepts_json_text(vocab, fractional, "1"),
                "round fractional integer bounds inward");
        require(!accepts_json_text(vocab, fractional, "-3") && !accepts_json_text(vocab, fractional, "2"),
                "keep the tighter bounds");
    }

    // 11. Number (float, scientific, non-negative guard)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "temp": {"type": "number"},
                "prob": {"type": "number", "minimum": 0}
            },
            "required": ["temp", "prob"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"temp":-12.5e-2,"prob":0.95})", true, "s11_ok"),
                "s11 valid numbers");
        require(!accepts_json_text(vocab, s, R"({"temp":1.0,"prob":-0.1})"),
                "s11 rejects negative prob");
    }

    {
        const auto prob = text::CompiledSchema::from_json_schema(R"({
            "type":"number", "minimum":0, "maximum":1
        })");
        require(!accepts_json_text(vocab, prob, "5"), "number above maximum");
        require(!accepts_json_text(vocab, prob, "1.000000000000000000000001"),
                "do not round a decimal down onto its maximum");
        require(accepts_json_text(vocab, prob, "5e-1", true, "prob_exp"),
                "a valid exponent can bring a prefix back into range");
        require(accepts_json_text(vocab, prob, "1.0E+00"), "inclusive upper bound");
        require(accepts_json_text(vocab, prob, "0.0"), "inclusive lower bound");
        require(!accepts_json_text(vocab, prob, "5e-0"), "negative zero exponent still means zero");

        const auto narrow = text::CompiledSchema::from_json_schema(R"({
            "type":"number", "exclusiveMinimum":0.1234, "exclusiveMaximum":0.1235
        })");
        require(accepts_json_text(vocab, narrow, "1.2345e-1", true, "narrow_exp"),
                "value strictly between fractional bounds");
        require(!accepts_json_text(vocab, narrow, "0.1234"), "exclusive lower bound");
        require(!accepts_json_text(vocab, narrow, "1235E-4"), "exclusive upper bound");
        text::StructuredOutputMatcher m(vocab, narrow, false);
        auto allows = [&](std::string_view digit) {
            return m.is_token_allowed(vocab->tokenizer().encode(digit).at(0));
        };
        require(!allows("9") && allows("1") && allows("0"), "exclude prefixes no exponent can fix");
        for (auto id : vocab->tokenizer().encode("12345e")) {
            require(m.advance_token(id), "valid mantissa and exponent marker");
        }
        require(!allows("+") && !allows("1") && allows("-"), "negative exponent required");
        assert_mask_matches_bruteforce(m, *vocab, "negative_exponent");

        const auto boundary = text::CompiledSchema::from_json_schema(R"({
            "type":"number", "exclusiveMaximum":0.45751
        })");
        require(accepts_json_text(vocab, boundary, "0.457509999999999999999999"),
                "retain the decimal side of a rounded endpoint");
        require(!accepts_json_text(vocab, boundary, "0.45751"), "reject the endpoint itself");

        const auto neg = text::CompiledSchema::from_json_schema(R"({
            "type":"array", "items":{"type":"number","minimum":-12.5,"exclusiveMaximum":-9}
        })");
        require(accepts_json_text(vocab, neg, "[-12.5,-1e1,-91e-1]", true, "negative_array"),
                "negative bounds apply inside arrays");
        require(!accepts_json_text(vocab, neg, "[-12.51]"), "negative minimum");
        require(!accepts_json_text(vocab, neg, "[-9, -10]"), "delimiter after excluded negative endpoint");

        const auto exact = text::CompiledSchema::from_json_schema(R"({
            "type":"number","minimum":9007199254740993,"maximum":9007199254740993
        })");
        require(accepts_json_text(vocab, exact, "9.007199254740993e15"), "exact power-of-ten rescaling");
        require(!accepts_json_text(vocab, exact, "9007199254740992"), "retain exact integer endpoint");
    }

    // 12. Boolean & Null
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "err": {"type": "null"}},
            "required": ["ok", "err"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"ok":false,"err":null})", true, "s12_ok"),
                "s12 bool+null");
        require(!accepts_json_text(vocab, s, R"({"ok":true,"err":"none"})"),
                "s12 rejects non-null");
    }

    // 13. Multi-type nullable ["string", "null"]
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"note": {"type": ["string", "null"]}},
            "required": ["note"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"note":"hi"})", true, "s13_str"), "s13 str");
        require(accepts_json_text(vocab, s, R"({"note":null})", true, "s13_null"), "s13 null");
        require(!accepts_json_text(vocab, s, R"({"note":123})"), "s13 rejects int");
    }

    // 14. anyOf discriminated object union
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"kind": {"const": "text"}, "body": {"type": "string"}},
                    "required": ["kind", "body"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {"kind": {"const": "num"}, "val": {"type": "integer"}},
                    "required": ["kind", "val"],
                    "additionalProperties": false
                }
            ]
        })");
        require(accepts_json_text(vocab, s, R"({"kind":"text","body":"hello"})", true, "s14_a"),
                "s14 branch A");
        require(accepts_json_text(vocab, s, R"({"kind":"num","val":99})", true, "s14_b"),
                "s14 branch B");
        require(!accepts_json_text(vocab, s, R"({"kind":"text","val":99})"),
                "s14 rejects mixed branches");
    }

    // 15. oneOf
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "oneOf": [{"type": "integer"}, {"type": "boolean"}]
        })");
        require(accepts_json_text(vocab, s, R"(42)", true, "s15_int"), "s15 int");
        require(accepts_json_text(vocab, s, R"(true)", true, "s15_bool"), "s15 bool");
        require(!accepts_json_text(vocab, s, R"("no")"), "s15 rejects str");
    }

    // 16. allOf merging properties & required
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "allOf": [
                {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
                {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": false}
            ]
        })");
        require(accepts_json_text(vocab, s, R"({"id":1,"name":"ok"})", true, "s16_ok"),
                "s16 allOf merge");
        require(!accepts_json_text(vocab, s, R"({"id":1})"), "s16 missing merged req");
    }

    // 17. $defs + $ref shared definition
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {"start": {"$ref": "#/$defs/Point"}, "end": {"$ref": "#/$defs/Point"}},
            "required": ["start", "end"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"start":{"x":0,"y":1},"end":{"x":2.5,"y":-3}})",
                                  true, "s17_ref"),
                "s17 $defs/$ref");
    }

    // 18. Recursive $defs/$ref tree schema (depth 3)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}
                    },
                    "required": ["val", "children"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        })");
        require(accepts_json_text(
                    vocab, s,
                    R"({"val":1,"children":[{"val":2,"children":[{"val":3,"children":[]}]}]})",
                    true, "s18_rec"),
                "s18 recursive tree");
        require(!accepts_json_text(vocab, s, R"({"val":1,"children":[{"val":"bad","children":[]}]})"),
                "s18 rejects bad nested type");
    }

    // 19. minProperties / maxProperties
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "minProperties": 1,
            "maxProperties": 2,
            "additionalProperties": {"type": "string"}
        })");
        require(!accepts_json_text(vocab, s, R"({})"), "s19 minProperties=1 rejects empty");
        require(accepts_json_text(vocab, s, R"({"a":"1"})", true, "s19_1"), "s19 1 prop");
        require(accepts_json_text(vocab, s, R"({"a":"1","b":"2"})", true, "s19_2"), "s19 2 props");
        require(!accepts_json_text(vocab, s, R"({"a":"1","b":"2","c":"3"})"),
                "s19 maxProperties=2 rejects 3");
    }

    // An optional key must leave room for every required key still to come.
    for (bool additional : {false, true}) {
        auto schema = Json::parse(R"({
            "type":"object", "maxProperties":3,
            "properties":{"a":{}, "b":{}, "c":{}, "d":{}}, "required":["b","d"]
        })");
        schema["additionalProperties"] = additional;
        const auto s = text::CompiledSchema::from_json_schema(schema.dump());
        require(accepts_json_text(vocab, s, R"({"a":1,"b":2,"d":4})", true, "early_optional"),
                "optional before the first required key fits");
        require(accepts_json_text(vocab, s, R"({"b":2,"c":3,"d":4})", true, "late_optional"),
                "optional between required keys fits");
        text::StructuredOutputMatcher m(vocab, s, false);
        for (auto id : vocab->tokenizer().encode(R"({"a":1,"b":2,")")) {
            require(m.advance_token(id), "valid object prefix");
        }
        assert_mask_matches_bruteforce(m, *vocab, "last_slot");
        auto allows = [&](std::string_view key) {
            return m.is_token_allowed(vocab->tokenizer().encode(key).at(0));
        };
        require(!allows("c") && allows("d"),
                "last property slot is reserved for the required key");

        schema["maxProperties"] = 2;
        const auto tight = text::CompiledSchema::from_json_schema(schema.dump());
        m = text::StructuredOutputMatcher(vocab, tight, false);
        for (auto id : vocab->tokenizer().encode(R"({")")) {
            require(m.advance_token(id), "tight object prefix");
        }
        require(!allows("a") && allows("b"),
                "skip optional keys when all slots are required");
        require(accepts_json_text(vocab, tight, R"({"b":2,"d":4})", true, "required_only"),
                "required keys fit exactly");
    }

    {
        nlohmann::ordered_json fields = nlohmann::ordered_json::object();
        for (int i = 0; i < 160; ++i) {
            fields["field_" + std::to_string(i)] = {{"const", i}};
        }
        fields["zone_final"] = {{"const", 160}};
        nlohmann::ordered_json schema = {{"type","object"}, {"properties", fields},
                                        {"required", {"zone_final"}}, {"maxProperties", 2},
                                        {"additionalProperties", false}};
        auto wide = text::CompiledSchema::from_json_schema(schema.dump());
        require(accepts_json_text(vocab, wide, R"({"zone_final":160})", true, "late_required"),
                "retain the final property beyond the thread limit");
        require(accepts_json_text(vocab, wide, R"({"field_159":159,"zone_final":160})"),
                "late optional field before the required one");
        require(!accepts_json_text(vocab, wide, R"({"field_159":159})"), "missing required property");
        schema["maxProperties"] = 1;
        wide = text::CompiledSchema::from_json_schema(schema.dump());
        require(accepts_json_text(vocab, wide, R"({"zone_final":160})"), "last slot is reserved");
        require(!accepts_json_text(vocab, wide, R"({"field_159":159,"zone_final":160})"),
                "late optional field cannot consume the last slot");

        schema.erase("required");
        schema["maxProperties"] = 2;
        schema["additionalProperties"] = {{"type","boolean"}};
        wide = text::CompiledSchema::from_json_schema(schema.dump());
        require(accepts_json_text(vocab, wide, R"({"field_159":159,"field_159_x":true})",
                                  true, "wide_key"), "declared and additional keys sharing a prefix");
        require(accepts_json_text(vocab, wide, R"({"field_159_x":true})"), "retain additional keys");
        require(!accepts_json_text(vocab, wide, R"({"field_159":true})"), "declared key has priority");
        require(!accepts_json_text(vocab, wide, R"({"\u0066ield_159":true})"), "escaped collision");
        require(!accepts_json_text(vocab, wide, R"({"field_159_x":159})"), "additional key schema");
        require(!accepts_json_text(vocab, wide, R"({"field_159":159,"field_159_x":true,"x":false})"),
                "additional keys still respect maxProperties");

        const auto gaps = text::CompiledSchema::from_json_schema(R"({
            "type":"object", "properties":{"ab":{"const":1},"xc":{"const":2},
            "ad":{"const":3},"a":{"const":4}}, "required":["a"], "additionalProperties":false
        })");
        require(accepts_json_text(vocab, gaps, R"({"ad":3,"a":4})", true, "gapped_keys"),
                "a complete key may share a prefix with an earlier one");
        require(!accepts_json_text(vocab, gaps, R"({"ac":2,"a":4})"),
                "discarded middle keys cannot re-enter on a matching suffix");
        require(accepts_json_text(vocab, gaps, R"({"ab":1,"xc":2,"a":4})"),
                "middle keys remain available after an earlier property");
    }

    // 20. Mixed-type enum
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "enum": ["auto", 0, 1, true, null]
        })");
        require(accepts_json_text(vocab, s, R"("auto")", true, "s20_str"), "s20 str");
        require(accepts_json_text(vocab, s, R"(0)", true, "s20_0"), "s20 0");
        require(accepts_json_text(vocab, s, R"(true)"), "s20 true");
        require(accepts_json_text(vocab, s, R"(null)"), "s20 null");
        require(!accepts_json_text(vocab, s, R"(2)"), "s20 rejects 2");
    }

    // 21. Empty strict object
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({})", true, "s21_empty"), "s21 empty");
        require(!accepts_json_text(vocab, s, R"({"a":1})"), "s21 rejects prop");
    }

    // 22. Top-level array of structured records
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "ok": {"type": "boolean"}},
                "required": ["id", "ok"],
                "additionalProperties": false
            }
        })");
        require(accepts_json_text(vocab, s, R"([{"id":1,"ok":true},{"id":2,"ok":false}])", true,
                                  "s22_arr_obj"),
                "s22 array of objects");
    }

    std::cout << "  22 complex schemas + differential oracle ok\n";
}

void test_whitespace_masks(const std::shared_ptr<const text::VocabIndex>& vocab) {
    const auto schema = text::CompiledSchema::from_json_schema(R"({
        "type":"object", "properties":{"k":{"items":{"anyOf":[{"enum":[1,12]},{"type":"number"}]}}},
        "required":["k"], "additionalProperties":false
    })");
    // Pure whitespace and mixed tokens (e.g. space + quote) share the same 32-byte gap limit.
    const std::string gap = std::string(29, ' ') + "\r\n\t";
    const auto json = gap + "{" + gap + "\"k\"" + gap + ":" + gap + "[" + gap +
                      "1" + gap + "," + gap + "2" + gap + "]" + gap + "}";
    require(accepts_json_text(vocab, schema, json, true, "whitespace"),
            "all gaps must allow the full whitespace budget");
    for (const auto& prefix : {std::string("{"), std::string(R"({"k":[1)")}) {
        text::StructuredOutputMatcher m(vocab, schema, false);
        for (auto id : vocab->tokenizer().encode(prefix + std::string(32, ' '))) {
            require(m.advance_token(id), "whitespace prefix");
        }
        assert_mask_matches_bruteforce(m, *vocab, "whitespace exhausted");
        require(!m.is_token_allowed(vocab->tokenizer().encode(" ").front()),
                "no whitespace beyond the gap limit");
    }
}

void test_literal_prefix_masks(const std::shared_ptr<const text::VocabIndex>& vocab) {
    auto schema = text::CompiledSchema::from_json_schema(R"({
        "type":"array", "items":{"enum":[123,12,1,1234,100,10000,-1,-10,"age/a","age/b",
            "age","age0","agenda","café","cafè","🎲","🎳","a\nb","a\tb"]}
    })");
    // A number can end at a delimiter or continue into another literal.
    require(accepts_json_text(vocab, schema, "[1,12,123,1234,100,10000,-1,-10]", true, "number_run"),
            "numeric enum alternatives remain reachable");
    require(!accepts_json_text(vocab, schema, "[12345]"), "reject non-member numeric extension");
    require(accepts_json_text(vocab, schema, R"(["age","agenda","age/a","age/b","age0"])",
                              true, "word_run"), "shared and diverging token prefixes");
    require(!accepts_json_text(vocab, schema, R"(["age/c"])"), "reject non-member suffix");
    require(accepts_json_text(vocab, schema, R"(["café","cafè","🎲","🎳","a\nb","a\tb"])",
                              true, "byte_run"), "unsigned UTF-8 bytes and JSON escapes");
    require(!accepts_json_text(vocab, schema, R"(["🎴"])"), "reject adjacent Unicode scalar");
}

void test_masked_verification(const std::shared_ptr<const text::VocabIndex>& vocab) {
    auto schema = text::CompiledSchema::from_json_schema(R"({"type":"integer"})");
    const auto token = [&](std::string_view s) {
        const auto ids = vocab->tokenizer().encode(s, text::EncodeOptions{.parse_added_tokens = false});
        require(ids.size() == 1, "expected a single synthetic token");
        return ids[0];
    };
    const auto rejected = token("a");
    const auto digit    = token("2");
    const auto sign     = token("-");
    const auto close    = vocab->think_close_token_id();
    std::vector<std::uint32_t> mask(vocab->mask_words());
    auto check = [&](bool thinking, float temperature, bool replay, std::vector<TokenId> drafts,
                     std::size_t forced, std::size_t expected, std::vector<std::size_t> masks) {
        text::StructuredOutputMatcher m(vocab, schema, thinking);
        std::vector<std::size_t> columns;
        ResolvedSamplingParameters sampling;
        sampling.temperature = temperature;
        sampling.replay_seed = replay;
        const auto count = m.prepare_verification(
            drafts, forced, sampling, mask, [&](std::size_t col, const auto&) {
                columns.push_back(col);
                require(!(mask[rejected >> 5] & (1u << (rejected & 31))), "rejected draft must stay masked");
                require(mask[digit >> 5] & (1u << (digit & 31)), "allowed correction missing");
            });
        require(count == expected, "wrong masked proposal count");
        require(columns == masks, "wrong target columns");
        require(m.is_waiting_for_think_close() == thinking, "lookahead changed the live matcher");
    };
    // A soft proposer can draw '2' or 'a'. The invalid draw must reach residual
    // sampling, and no token following it can be verified.
    check(false, 1, false, {rejected, digit}, 0, 1, {0});
    check(false, 1, false, {digit, rejected, digit}, 0, 2, {0, 1});
    check(false, 1, false, {sign, rejected}, 1, 2, {1});
    check(true, 1, false, {rejected, close, rejected, digit}, 0, 3, {2});
    check(true, 1, false, {rejected, digit}, 0, 2, {});
    check(false, 1, false, {digit}, 0, 1, {0, 1});
    check(false, 1, false, {}, 0, 0, {0});
    check(false, 0, false, {rejected}, 0, 0, {0});
    check(false, 1, true, {rejected}, 0, 0, {0});
}

void test_verified_fast_forward(const std::shared_ptr<const text::VocabIndex>& vocab) {
    const auto schema = text::CompiledSchema::from_json_schema(R"({
        "type":"object", "properties":{"name":{"type":"string"}},
        "required":["name"], "additionalProperties":false
    })");
    const auto close = vocab->think_close_token_id();
    const auto space = vocab->tokenizer().encode(" ").at(0);
    std::vector<std::uint32_t> mask(vocab->mask_words());
    for (int mode = 0; mode < 3; ++mode) {
        ResolvedSamplingParameters sampling;
        sampling.temperature = mode == 0 ? 0 : 1;
        sampling.replay_seed = mode == 2;
        for (auto prefix : {std::vector<TokenId>{close},
                            vocab->tokenizer().encode(R"({"name":"Ada")"),
                            vocab->tokenizer().encode(R"({"name":"Ada"})")}) {
            text::StructuredOutputMatcher m(vocab, schema, prefix.front() == close);
            const auto forced = m.compute_forced_tokens().size();
            auto plain = m;
            for (auto id : prefix) require(plain.advance_token(id), "valid speculative prefix");
            const auto next = plain.compute_forced_tokens(1);
            require(next.size() == 1, "prefix must enter a forced state");
            std::vector<std::uint32_t> expected(mask.size());
            expected[next[0] >> 5] = 1u << (next[0] & 31);
            plain.fill_token_mask(mask.data(), mask.size());
            require(mask != expected, "fixture must allow a noncanonical continuation");

            const auto end = prefix.size();
            auto check = [&](std::size_t expected_count) {
                bool seen = false;
                const auto count = m.prepare_verification(
                    prefix, forced, sampling, mask, [&](std::size_t col, const auto&) {
                        if (col == end) {
                            seen = true;
                            require(mask == expected, "verified fast-forward must equal plain decode");
                        }
                    });
                require(seen && count == expected_count, "wrong forced column or proposal count");
            };
            check(end);  // Bonus after a fully accepted prefix.
            if (!plain.is_root_done()) {
                require(plain.is_token_allowed(space), "space must be grammar-valid");
                prefix.push_back(space);
                prefix.push_back(next[0]);
                check(end + (mode == 1));  // Only a soft rejection retains the proposal.
            }
        }
    }

    // A rolling 64-byte cap, a split scalar or a changed word boundary
    // can retokenize a suffix even though it spells the same literal.
    for (const auto& value : {std::string(100, 'x'), std::string("😀"), std::string("!foo")}) {
        const auto schema = text::CompiledSchema::from_json_schema(Json{{"const", value}}.dump());
        text::StructuredOutputMatcher plain(vocab, schema, false);
        const auto wide = plain.compute_forced_tokens(7);
        std::vector<TokenId> expected;
        while (expected.size() < 7 && !plain.is_root_done()) {
            const auto next = plain.compute_forced_tokens(1);
            if (next.empty()) break;
            expected.push_back(next[0]);
            require(plain.advance_token(next[0]), "advance one forced literal token");
        }
        require(!expected.empty() && wide == expected, "forced token IDs must agree across widths");
    }
}

void test_thinking_and_fast_forward(const std::shared_ptr<const text::VocabIndex>& vocab) {
    auto schema = text::CompiledSchema::from_json_schema(R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tag": {"const": "v1"}
        },
        "required": ["name", "age", "tag"],
        "additionalProperties": false
    })");

    {
        const auto tokens = make_synthetic_tokenizer(FixtureMode::MergeClose);
        const auto merged = text::VocabIndex::build(tokens, tokens->default_stop_token_ids());
        text::StructuredOutputMatcher m(merged, schema, true);
        const auto encode = [&](std::string_view piece) {
            return merged->tokenizer().encode(piece, text::EncodeOptions{.parse_added_tokens = false});
        };
        for (auto id : encode("</think")) require(m.advance_token(id), "split closing tag");
        const auto good = encode(">{");
        const auto bad  = encode(">/");
        require(good.size() == 1 && bad.size() == 1, "synthetic boundary tokens");
        require(m.is_token_allowed(good[0]) && !m.is_token_allowed(bad[0]),
                "only a valid answer prefix can share the token closing reasoning");
        const auto special = merged->tokenizer().encode(">!", text::EncodeOptions{.parse_added_tokens = true});
        require(special.size() == 1 && merged->tokenizer().decoded_token(special[0]).special &&
                    !m.is_token_allowed(special[0]), "invalid answer suffix in a special token");
        assert_mask_matches_bruteforce(m, *merged, "split closing tag");
        ResolvedSamplingParameters sampling;
        sampling.temperature = 1;
        std::vector<std::size_t> columns;
        std::vector<std::uint32_t> mask(merged->mask_words());
        const auto count = m.prepare_verification(bad, 0, sampling, mask, [&](std::size_t col, const auto& state) {
            columns.push_back(col);
            require(!state.is_token_allowed(bad[0]), "invalid crossing has zero target mass");
        });
        require(columns == std::vector<std::size_t>{0} && count == 1,
                "sampled invalid crossing must reach residual correction");
        columns.clear();
        const auto end = encode(">");
        const auto accepted = m.prepare_verification(end, 0, {}, mask, [&](std::size_t col, const auto& state) {
            columns.push_back(col);
            require(state.is_waiting_for_think_close() == (col == 0), "crossing before answer");
        });
        require(accepted == 1 && columns == std::vector<std::size_t>{0, 1},
                "mask crossing and answer when the vocabulary can span both");
        require(!m.advance_token(bad[0]) && m.is_waiting_for_think_close(),
                "invalid answer suffix leaves split tag pending");
        require(m.advance_token(good[0]) && m.is_active(), "valid answer suffix opens object");
        require(merged->tokenizer().decode(m.compute_forced_tokens(7)) == "\"name\":\"",
                "consume the opening brace in the shared token exactly once");
    }

    // 1. Thinking-safe: WaitingForThinkClose accepts arbitrary thinking text, transitions on </think>.
    {
        text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/true);
        require(m.is_waiting_for_think_close(), "starts in WaitingForThinkClose");
        const auto think_ids = vocab->tokenizer().encode("Let me think: {broken json! \"unclosed");
        for (TokenId id : think_ids) {
            require(m.advance_token(id), "advance think token");
            require(m.is_waiting_for_think_close(), "still waiting for think close");
        }
        const TokenId think_close = vocab->think_close_token_id();
        require(think_close >= 0, "synthetic tokenizer has </think>");
        require(m.advance_token(think_close), "advance </think>");
        require(m.is_active(), "became Active right after </think>");

        // Deterministic fast-forward should now produce '{"name":"' tokens.
        const auto forced = m.compute_forced_tokens(7);
        require(!forced.empty(), "forced tokens non-empty for strict object start");
        std::string forced_text = vocab->tokenizer().decode(forced);
        require(forced_text == "{\"name\":\"",
                "expected forced '{\"name\":\"', got '" + forced_text + "'");
        for (TokenId id : forced) {
            require(m.is_token_allowed(id) && m.advance_token(id), "advance forced prefix");
        }
        // Inside StringBody for name: no forced tokens (free string value).
        require(m.compute_forced_tokens(7).empty(), "no forced tokens inside free string value");

        // Feed value closing quote -> should fast-forward ',"age":'
        const auto val_ids =
            vocab->tokenizer().encode("Ada\"", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : val_ids) require(m.advance_token(id), "advance name value");
        const auto forced2 = m.compute_forced_tokens(7);
        const std::string forced2_text = vocab->tokenizer().decode(forced2);
        require(forced2_text == ",\"age\":",
                "expected forced ',\"age\":', got '" + forced2_text + "'");
        for (TokenId id : forced2) require(m.advance_token(id), "advance forced age key");

        // Feed integer + comma -> should fast-forward '"tag":"v1"}' all the way to RootDone.
        const auto age_ids =
            vocab->tokenizer().encode("36,", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : age_ids) require(m.advance_token(id), "advance age+comma");
        const auto forced3 = m.compute_forced_tokens(7);
        const std::string forced3_text = vocab->tokenizer().decode(forced3);
        require(forced3_text == "\"tag\":\"v1\"}",
                "expected forced '\"tag\":\"v1\"}', got '" + forced3_text + "'");
        for (TokenId id : forced3) require(m.advance_token(id), "advance forced tail");
        require(m.is_root_done(), "reached RootDone after forced closing brace");

        // RootDone forces primary EOS.
        const auto eos_forced = m.compute_forced_tokens(7);
        require(eos_forced.size() == 1 && eos_forced[0] == vocab->eos_token_ids().front(),
                "RootDone forces primary EOS");
        require(m.advance_token(eos_forced[0]), "advance EOS");
        require(m.phase() == text::StructuredOutputMatcher::Phase::Finished, "Finished after EOS");
    }

    // The byte LCP of Unicode alternatives, the 64-byte cap, and a previous
    // byte-level token can each cut through a code point.
    {
        const auto choice = text::CompiledSchema::from_json_schema(R"({"enum":["café","cafè"]})");
        text::StructuredOutputMatcher m(vocab, choice, false);
        const auto forced = m.compute_forced_tokens(7);
        require(vocab->tokenizer().decode(forced) == "\"caf", "force only the complete common prefix");
        for (auto id : forced) require(m.advance_token(id), "advance common prefix");
        assert_mask_matches_bruteforce(m, *vocab, "accent_choice");

        const std::string label = std::string(61, 'x') + "😀";
        const auto literal = text::CompiledSchema::from_json_schema(Json{{"const",label}}.dump());
        m = text::StructuredOutputMatcher(vocab, literal, false);
        const auto ids = vocab->tokenizer().encode(Json(label).dump());
        for (auto id : ids) {
            const auto one = m.compute_forced_tokens(1);
            require(one.empty() || one.front() == id, "force the correct literal token");
            if (one.empty()) assert_mask_matches_bruteforce(m, *vocab, "split_emoji");
            require(m.advance_token(id), "advance split emoji");
        }
        require(m.is_root_done(), "Unicode literal finished");

    }

    // 2. Split </think> across non-special text tokens (fallback path).
    {
        text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/true);
        const auto t1 = vocab->tokenizer().encode("</thi", text::EncodeOptions{.parse_added_tokens = false});
        const auto t2 = vocab->tokenizer().encode("nk>", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : t1) {
            require(m.advance_token(id), "advance partial");
        }
        std::vector<std::size_t> masked;
        std::vector<std::uint32_t> mask(vocab->mask_words());
        const auto verified = m.prepare_verification(t2, 0, {}, mask, [&](std::size_t col, const auto&) {
            masked.push_back(col);
        });
        require(verified == t2.size() && masked == std::vector<std::size_t>{t2.size()},
                "split closing tag masks only the answer");
        for (TokenId id : t2) {
            require(m.advance_token(id), "advance remainder");
        }
        require(m.is_active(), "split </think> transitions to Active");
    }

    // 3. CompactBitmask round-trip across all modes.
    {
        const std::size_t v_total = 4096;
        const std::size_t v_local = 2048;
        const std::size_t words   = v_total / 32;
        std::vector<std::uint32_t> full(words, 0u);
        std::vector<std::uint32_t> decoded(v_local / 32, 0u);

        // Sparse -> AllowList
        full[64] = 0x00010005u;
        auto cm1 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm1.mode == text::CompactBitmask::Mode::AllowList && cm1.data.size() == 3,
                "AllowList encoding");
        cm1.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "AllowList round-trip");

        // Dense -> DenyList
        std::fill(full.begin(), full.end(), 0xFFFFFFFFu);
        full[65] &= ~(1u << 7);
        auto cm2 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm2.mode == text::CompactBitmask::Mode::DenyList && cm2.data.size() == 1,
                "DenyList encoding");
        cm2.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "DenyList round-trip");

        // 50/50 -> RawBitset
        for (std::size_t i = 0; i < words; ++i) full[i] = 0x55555555u;
        auto cm3 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm3.mode == text::CompactBitmask::Mode::RawBitset && cm3.data.size() == v_local / 32,
                "RawBitset encoding");
        cm3.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "RawBitset round-trip");
    }

    std::cout << "  thinking-safe + deterministic fast-forward + CompactBitmask ok\n";
}

void test_forced_token_boundaries() {
    const auto tok = make_synthetic_tokenizer(FixtureMode::MergedJson);
    const auto vocab = text::VocabIndex::build(tok, tok->default_stop_token_ids());
    const auto encode = [&](std::string_view s) {
        return tok->encode(s, text::EncodeOptions{.parse_added_tokens = false});
    };
    const auto single_tok = [&](std::string_view s) {
        const auto ids = encode(s);
        require(ids.size() == 1, std::string("expected single merged token for ") + std::string(s));
        return ids[0];
    };

    auto check_forced = [&](const std::string& label, const std::string& schema_json,
                            std::string_view prefix_text, std::string_view expected_forced,
                            const std::vector<std::string_view>& must_allow_after = {}) {
        const auto schema = text::CompiledSchema::from_json_schema(schema_json);
        text::StructuredOutputMatcher m(vocab, schema, false);
        if (!prefix_text.empty()) {
            for (TokenId id : encode(prefix_text)) {
                require(m.advance_token(id), label + ": advance prefix");
            }
        }
        const auto wide = m.compute_forced_tokens(16);
        std::vector<TokenId> step_by_step;
        auto plain = m;
        while (step_by_step.size() < 16 && !plain.is_root_done()) {
            const auto one = plain.compute_forced_tokens(1);
            if (one.empty()) break;
            step_by_step.push_back(one[0]);
            require(plain.advance_token(one[0]), label + ": advance step-by-step");
        }
        require(wide == step_by_step, label + ": speculative and plain forced tokens must agree");
        const std::string decoded = tok->decode(wide);
        require(decoded == expected_forced,
                label + ": expected forced '" + std::string(expected_forced) + "', got '" +
                    decoded + "'");

        if (!must_allow_after.empty()) {
            std::vector<std::uint32_t> mask(vocab->mask_words());
            plain.fill_token_mask(mask.data(), mask.size());
            assert_mask_matches_bruteforce(plain, *vocab, label + "_after_forced");

            // Speculative verification mask at the boundary column must match plain decode's
            // full grammar mask (not a single forced token) and admit every natural continuation.
            bool saw_boundary = false;
            std::vector<std::uint32_t> ver_mask(vocab->mask_words());
            const auto count = m.prepare_verification(
                wide, wide.size(), {}, ver_mask, [&](std::size_t col, const auto&) {
                    if (col == wide.size()) {
                        saw_boundary = true;
                        require(ver_mask == mask,
                                label + ": prepare_verification mask must agree with plain mask");
                    }
                });
            require(count == wide.size() && saw_boundary,
                    label + ": prepare_verification must emit boundary mask");

            for (std::string_view cand : must_allow_after) {
                const TokenId cid = single_tok(cand);
                require((mask[cid >> 5] & (1u << (cid & 31))) != 0u,
                        label + ": boundary mask must allow '" + std::string(cand) + "'");
            }
        }
    };

    // 1. Array of strings: minItems == 0 must not force `":[` past `tags`, while minItems == 1
    //    unambiguously forces `{"tags":["`.
    check_forced("tags_no_min",
                 R"({"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})",
                 "", "{\"tags", {"\":[\"", "\":", "\":["});
    check_forced("tags_min1",
                 R"({"type":"object","properties":{"tags":{"type":"array","minItems":1,"items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})",
                 "", "{\"tags\":[\"");
    check_forced("tags_empty_only",
                 R"({"type":"object","properties":{"tags":{"type":"array","maxItems":0,"items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})",
                 "", "{\"tags\":[]}");

    // 2. Before a value: nullable, signed vs non-negative integer, free string vs enum, boolean.
    check_forced("before_nullable",
                 R"({"type":"object","properties":{"note":{"type":["string","null"]}},"required":["note"],"additionalProperties":false})",
                 "", "{\"note", {"\":\"", "\":"});
    check_forced("before_signed_int",
                 R"({"type":"object","properties":{"age":{"type":"integer"}},"required":["age"],"additionalProperties":false})",
                 "", "{\"age", {"\":-", "\":"});
    check_forced("before_positive_int",
                 R"({"type":"object","properties":{"age":{"type":"integer","minimum":1}},"required":["age"],"additionalProperties":false})",
                 "", "{\"age\":");
    check_forced("before_free_string",
                 R"({"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false})",
                 "", "{\"name", {"\":\"\"", "\":\""});
    check_forced("before_enum_string",
                 R"({"type":"object","properties":{"note":{"enum":["yes","no"]}},"required":["note"],"additionalProperties":false})",
                 "", "{\"note\":\"");
    check_forced("before_boolean",
                 R"({"type":"object","properties":{"note":{"type":"boolean"}},"required":["note"],"additionalProperties":false})",
                 "", "{\"note\":");

    // 3. After `{` with optional properties.
    check_forced("object_opt_then_req",
                 R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}},"required":["b"],"additionalProperties":false})",
                 "", "", {"{\""});
    check_forced("object_all_opt",
                 R"({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false})",
                 "", "", {"{\"", "{}"});

    // 4. After `,` in objects and arrays.
    check_forced("object_comma_before_opt",
                 R"({"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"string"},"c":{"type":"string"}},"required":["a","c"],"additionalProperties":false})",
                 R"({"a":true)", "", {",\""});
    check_forced("array_comma_signed_int",
                 R"({"type":"array","minItems":2,"items":{"type":"integer"}})",
                 "[1 ", "", {",-", ","});
    check_forced("array_comma_positive_int",
                 R"({"type":"array","minItems":2,"items":{"type":"integer","minimum":1}})",
                 "[1 ", ",");
    check_forced("array_comma_opt_object",
                 R"({"type":"array","minItems":2,"items":{"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":false}})",
                 R"([{"x":1})", "", {",{", ",{\""});

    // 5. Nested arrays and objects, plus closing braces before optional siblings.
    check_forced("nested_opt_object",
                 R"({"type":"object","properties":{"meta":{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false}},"required":["meta"],"additionalProperties":false})",
                 "", "{\"meta", {"\":{\"", "\":"});
    check_forced("nested_req_object",
                 R"({"type":"object","properties":{"meta":{"type":"object","properties":{"x":{"type":"integer","minimum":1}},"required":["x"],"additionalProperties":false}},"required":["meta"],"additionalProperties":false})",
                 "", "{\"meta\":{\"x\":");
    check_forced("nested_array_of_objects",
                 R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}}},"required":["items"],"additionalProperties":false})",
                 "", "{\"items", {"\":[{\"", "\":"});
    check_forced("nested_array_of_arrays_min0",
                 R"({"type":"object","properties":{"grid":{"type":"array","items":{"type":"array","items":{"type":"string"}}}},"required":["grid"],"additionalProperties":false})",
                 "", "{\"grid", {"\":[", "\":"});
    check_forced("nested_array_of_arrays_min1_0",
                 R"({"type":"object","properties":{"grid":{"type":"array","minItems":1,"items":{"type":"array","items":{"type":"string"}}}},"required":["grid"],"additionalProperties":false})",
                 "", "{\"grid\":[", {"[\"", "[]"});
    check_forced("nested_close_before_opt_prop",
                 R"({"type":"object","properties":{"meta":{"type":"object","properties":{"x":{"type":"boolean"}},"required":["x"],"additionalProperties":false},"note":{"type":"string"}},"required":["meta"],"additionalProperties":false})",
                 R"({"meta":{"x":true)", "", {"}}", "},\""});
    check_forced("nested_close_to_root",
                 R"({"type":"object","properties":{"meta":{"type":"object","properties":{"x":{"type":"boolean"}},"required":["x"],"additionalProperties":false}},"required":["meta"],"additionalProperties":false})",
                 R"({"meta":{"x":true)", "}}");

    // 6. Shared enum prefix and maxLength closing quote before optional sibling.
    check_forced("enum_shared_prefix",
                 R"({"enum":["apple","apricot"]})",
                 "", "\"", {"apple"});
    check_forced("max_length_before_opt_prop",
                 R"({"type":"object","properties":{"code":{"type":"string","maxLength":2},"note":{"type":"string"}},"required":["code"],"additionalProperties":false})",
                 R"({"code":"AB)", "", {"\"}", "\",\""});

    // 7. End-to-end check on natural tokenization of the production reproducer: forced tokens
    //    never contradict the natural BPE stream.
    {
        const auto schema = text::CompiledSchema::from_json_schema(
            R"({"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})");
        for (std::string_view sample : {R"({"tags":["green","blue"]})", R"({"tags":[]})"}) {
            const auto natural = encode(sample);
            text::StructuredOutputMatcher m(vocab, schema, false);
            for (TokenId id : natural) {
                const auto f = m.compute_forced_tokens(1);
                require(f.empty() || f[0] == id,
                        "forced token diverged from natural tokenization of " + std::string(sample));
                require(m.advance_token(id), "advance natural token");
            }
            require(m.is_root_done(), "reached RootDone for " + std::string(sample));
        }
    }

    std::cout << "  forced-token boundary preservation ok\n";
}

void test_http_request_validation() {
    const serve::RequestLimits limits{};
    auto parse = [&](const std::string& body_str) {
        return serve::parse_chat_completion_request(serve::RequestJson::parse(body_str), limits);
    };
    auto expect_400 = [&](const std::string& body_str, const std::string& expected_code,
                          const std::string& label) {
        try {
            (void)parse(body_str);
            require(false, label + ": expected 400 ApiException");
        } catch (const serve::ApiException& ex) {
            require(ex.error().status == 400,
                    label + ": expected HTTP 400, got " + std::to_string(ex.error().status));
            if (!expected_code.empty()) {
                require(ex.error().code == expected_code,
                        label + ": expected code '" + expected_code + "', got '" + ex.error().code +
                            "'");
            }
        }
    };

    // Valid response_format variants + thinking_budget
    {
        auto r_text = parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}})");
        require(r_text.generation.response_format.type == ResponseFormatType::Text, "text format");

        auto r_obj = parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"thinking_budget":128})");
        require(r_obj.generation.response_format.type == ResponseFormatType::JsonObject, "json_object");
        require(r_obj.generation.thinking_budget == 128u, "top-level thinking_budget");

        auto r_schema = parse(R"({
            "model":"m",
            "messages":[{"role":"user","content":"hi"}],
            "chat_template_kwargs":{"thinking_budget":64},
            "response_format":{
                "type":"json_schema",
                "json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}
            }
        })");
        require(r_schema.generation.response_format.type == ResponseFormatType::JsonSchema,
                "json_schema type");
        require(r_schema.generation.response_format.name == "person", "json_schema name");
        require(r_schema.generation.thinking_budget == 64u, "chat_template_kwargs thinking_budget");
    }

    // Invalid response_format & schema errors -> 400 Bad Request
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}})",
               "response_format_not_supported", "unknown response_format type");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x"}}})",
               "invalid_json_schema", "missing schema");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"bogus"}}}})",
               "invalid_json_schema", "bogus type");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"#/$defs/Missing"}}}})",
               "invalid_json_schema", "unresolvable $ref");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}}}})",
               "invalid_json_schema", "unguarded mutual $ref cycle");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","minLength":5,"maxLength":2}}}})",
               "invalid_json_schema", "minLength > maxLength");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"integer","minimum":10,"maximum":5}}}})",
               "invalid_json_schema", "minimum > maximum");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"integer","exclusiveMinimum":9223372036854775807}}}})",
               "invalid_json_schema", "exclusive integer minimum above int64 range");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"integer","exclusiveMaximum":-9223372036854775808}}}})",
               "invalid_json_schema", "exclusive integer maximum below int64 range");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"enum":[]}}}})",
               "invalid_json_schema", "empty enum");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"thinking_budget":0})",
               "", "thinking_budget 0");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"thinking_budget":64,"chat_template_kwargs":{"thinking_budget":32}})",
               "", "conflicting thinking_budget");

    std::cout << "  HTTP response_format & thinking_budget validation ok\n";
}

void test_tool_call_parser_hardening() {
    {
        using Contract = text::ToolCallOutputContract;
        using Json = nlohmann::json;
        const auto ref = [](int i) { return Json{{"$ref", "#/$defs/t" + std::to_string(i)}}; };
        Json defs;
        defs["t0"] = Json::parse(R"({"anyOf":[{"type":"integer"},{"type":"string"}]})");
        for (int i = 1; i <= 8; ++i) {
            const Json two = {ref(i - 1), ref(i - 1)};
            defs["t" + std::to_string(i)] = {{"anyOf", two}};
        }
        const Json properties = {{"a", ref(7)}, {"b", ref(8)}, {"c", ref(7)}};
        const Json schema = {{"type", "object"}, {"properties", properties}, {"$defs", defs}};
        const Json fn = {{"name", "store"}, {"parameters", schema}};
        const std::vector<std::string> input = {Json{{"type", "function"}, {"function", fn}}.dump()};
        const auto contract = text::build_tool_call_output_contract(input, true);
        const auto& params = contract->tools.at(0).parameters;
        const auto bits = static_cast<unsigned>(Contract::SchemaType::Integer) |
                          static_cast<unsigned>(Contract::SchemaType::String);
        require(params.size() == 3 && params[0].types.bits == bits && params[2].types.bits == bits,
                "shared union types at the depth limit");
        require(params[1].policy == Contract::NormalizationPolicy::Legacy,
                "a cached union cannot extend the schema depth limit");
    }

    const std::vector<std::string> tools = {
        R"({
            "type": "function",
            "function": {
                "name": "run_code",
                "parameters": {
                    "$defs": {"Mode": {"type": "string", "enum": ["fast", "safe"]}},
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "timeout": {"type": ["integer", "null"]},
                        "retries": {"type": ["integer", "string"]},
                        "flags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object"},
                        "dry_run": {"type": "boolean"},
                        "mode": {"$ref": "#/$defs/Mode"}
                    },
                    "required": ["code"]
                }
            }
        })",
        R"({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"]
                }
            }
        })",
    };
    auto contract = text::build_tool_call_output_contract(tools, true);

    // Numeric-looking identifiers remain strings when the schema points to a
    // local definition, including escaped pointer tokens and array indices.
    {
        const auto call = [&](const Json& schema) {
            auto definition = Json::parse(tools.front());
            definition["function"]["parameters"] = schema;
            std::vector<std::string> input{definition.dump()};
            auto spec = text::build_tool_call_output_contract(input, true);
            auto parsed = text::parse_qwen_tool_call_output(
                "<tool_call>\n<function=run_code>\n<parameter=code>\n123\n</parameter>\n"
                "</function>\n</tool_call>", 128, *spec);
            require(parsed.tool_calls.size() == 1, "local reference call frame");
            return Json::parse(parsed.tool_calls.front().arguments_json).at("code");
        };
        auto schema = Json::parse(R"({
            "$defs": {"Id/Text~": {"type":"string"}, "Fields":{"anyOf":[{"type":"string"}]}},
            "properties":{"code":{"$ref":"#/$defs/Id~1Text~0"}}
        })");
        require(call(schema) == "123", "escaped local property reference");
        schema["properties"]["code"]["$ref"] = "#/$defs/Fields/anyOf/0";
        require(call(schema) == "123", "array-indexed local property reference");
        schema["properties"]["code"]["type"] = {"string", "null"};
        require(call(schema) == "123", "compatible reference siblings retain string typing");
        schema["$defs"]["Args"] = Json{{"type", "object"}, {"properties", schema.at("properties")}};
        schema.erase("properties");
        schema["$ref"] = "#/$defs/Args";
        require(call(schema) == "123", "resolve a root reference against the original schema");
        schema["$defs"]["Cycle"] = Json{{"$ref", "#/$defs/Cycle"}};
        for (const std::string ref : {"#/$defs/Absent", "#/$defs/Id~2", "#/$defs/Fields/anyOf/01",
                                      "#/$defs/Cycle", "other.json#/Args"}) {
            schema["$ref"] = ref;
            require(call(schema) == 123, "unresolved reference retains untyped behavior");
        }
    }

    // String-array arguments have an unambiguous element type. Do not repair
    // mixed expressions, escapes, or an array-shaped literal in a text field.
    {
        const auto call = [&](const std::string& value, const auto& spec) {
            const auto response =
                "<tool_call>\n<function=run_code>\n<parameter=flags>\n" + value +
                "\n</parameter>\n<parameter=code>\n" + value +
                "\n</parameter>\n</function>\n</tool_call>";
            auto parsed = text::parse_qwen_tool_call_output(response, 128, *spec);
            require(parsed.is_tool_call_response && parsed.tool_calls.size() == 1, "list call frame");
            auto args = Json::parse(parsed.tool_calls[0].arguments_json);
            require(args.at("code") == value, "retain list in text");
            return args.at("flags");
        };
        require(call("['alpha', 'beta']", contract) == Json::array({"alpha", "beta"}),
                "typed single-quoted string list");
        require(call(" [ '東 京', 'a,b', '', 'a\"b', '[]' ] ", contract) ==
                    Json::array({"東 京", "a,b", "", "a\"b", "[]"}), "list quoting and spaces");
        require(call(R"(["a'b","x\ny"])", contract) == Json::array({"a'b", "x\ny"}),
                "valid JSON stays JSON");
        auto alias = Json::parse(tools.front());
        auto& schema = alias["function"]["parameters"];
        schema["$defs"]["Text"] = Json{{"type", "string"}};
        schema["$defs"]["Tags"] = Json::parse(R"({"type":"array","items":{"$ref":"#/$defs/Text"}})");
        schema["properties"]["flags"] = Json{{"$ref", "#/$defs/Tags"}};
        const auto via_reference = [&] {
            std::vector<std::string> input{alias.dump()};
            return call("['a']", text::build_tool_call_output_contract(input, true));
        };
        require(via_reference() == Json::array({"a"}), "resolve string array and item types");
        schema["properties"]["flags"]["items"] = Json{{"type", "integer"}};
        require(via_reference() == "['a']", "conflicting array shapes stay literal");
        schema["properties"]["flags"].erase("items");
        schema["$defs"]["Tags"]["items"]["type"] = "integer";
        require(via_reference() == "['a']", "conflicting array item types stay literal");
        schema["$defs"]["Tags"]["items"].erase("type");
        schema["$defs"]["List"] = Json{{"$ref", "#/$defs/Tags"}, {"type", "array"}};
        schema["properties"]["flags"] = Json{{"$ref", "#/$defs/List"}};
        require(via_reference() == Json::array({"a"}), "compatible array alias chain");
        schema["$defs"]["List"]["items"] = Json{{"type", "integer"}};
        require(via_reference() == "['a']", "conflicting intermediate list alias stays literal");
        for (const std::string s : {"['a', 1]", "['a'] + ['b']", "['a',]", "['a' 'b']",
                                    "['a', ['b']]", "['a\\nb']", "['a\nb']", "['don't']", "['a'"}) {
            require(call(s, contract) == s, "unsupported list must stay literal");
        }
        for (const std::string schema : {R"({"type":["array","string"],"items":{"type":"string"}})",
                                         R"({"type":"array","items":{"type":"integer"}})",
                                         R"({"type":"array"})", R"({"type":"string"})"}) {
            auto definition = Json::parse(tools.front());
            definition["function"]["parameters"]["properties"]["flags"] = Json::parse(schema);
            const std::string value = "['1']";
            std::vector<std::string> input{definition.dump()};
            require(call(value, text::build_tool_call_output_contract(input, true)) == value,
                    "preserve unsupported argument type");
            input.push_back(tools.front());
            auto ambiguous = text::build_tool_call_output_contract(input, true);
            require(call(value, ambiguous) == value, "conflicting tool declarations");
            if (definition["function"]["parameters"]["properties"]["flags"]["type"] == "array") {
                require(call("123", ambiguous) == 123, "numeric fallback in conflicting list");
            }
        }
    }

    // A copied dictionary can use Python string quotes. Only a declared object
    // can take this path, and the same bytes in a text parameter stay literal.
    {
        const auto call = [&](const std::string& value, const auto& spec) {
            const auto response =
                "<tool_call>\n<function=run_code>\n<parameter=meta>\n" + value +
                "\n</parameter>\n<parameter=code>\n" + value +
                "\n</parameter>\n</function>\n</tool_call>";
            auto parsed = text::parse_qwen_tool_call_output(response, 128, *spec);
            require(parsed.tool_calls.size() == 1, "dictionary call frame");
            auto args = Json::parse(parsed.tool_calls.front().arguments_json);
            require(args.at("code") == value, "retain dictionary in text");
            if (args.at("meta").is_object()) {
                require(parsed.diagnostics.schema_mismatch_arguments == 0, "recognized object");
            }
            return args.at("meta");
        };
        require(call("{'left': 2, 'right': -4}", contract) == Json{{"left", 2}, {"right", -4}},
                "numeric dictionary");
        require(call("{'id': 9007199254740993, 'gain': -1.5e+2}", contract) ==
                    Json{{"id", 9007199254740993LL}, {"gain", -150.0}}, "preserve numeric values");
        require(call(R"( { 'note': 'a,b: "x"', 'city': '東 京', 'empty': '' } )", contract) ==
                    Json{{"note", "a,b: \"x\""}, {"city", "東 京"}, {"empty", ""}},
                "quoted dictionary");
        require(call(R"({"child":{"label":"it's OK"}})", contract) ==
                    Json::parse(R"({"child":{"label":"it's OK"}})"), "nested JSON stays JSON");
        for (const std::string value : {"{'k':1,'k':2}", "{'k':1,}", "{'k':1+1}", "{'k':01}",
                                        "{'k':1e999}", "{'k':'a\\nb'}", "{'k':'a\nb'}",
                                        "{'k':'don't'}", "{'k':{'nested':'x'}}", "{'k':['x']}",
                                        "{'k':1} + {'v':2}", "{name: 2}", "{'k':'x'"}) {
            require(call(value, contract) == value, "unsupported dictionary stays literal");
        }
        auto definition = Json::parse(tools.front());
        definition["function"]["parameters"]["properties"]["meta"]["type"] = {"object", "string"};
        const std::string value = "{'label': 'literal'}";
        std::vector<std::string> input{definition.dump()};
        require(call(value, text::build_tool_call_output_contract(input, true)) == value,
                "preserve object-like text in a union");
        input.push_back(tools.front());
        require(call(value, text::build_tool_call_output_contract(input, true)) == value,
                "preserve object-like text with conflicting declarations");
    }

    // 1. Parallel multi-tool calls + escaped quotes/newlines + unbalanced <parameter=x> in string + union/null/$ref types
    {
        const std::string output =
            "Calling tools now.\n"
            "<tool_call>\n"
            "<function=run_code>\n"
            "<parameter=code>\n"
            "def f(x):\n"
            "    s = \"<parameter=fake> \\\"quoted\\\"\"\n"
            "    return s\n"
            "</parameter>\n"
            "<parameter=timeout>\nNone\n</parameter>\n"
            "<parameter=retries>\n3\n</parameter>\n"
            "<parameter=flags>\n[\"--strict\", \"-O2\"]\n</parameter>\n"
            "<parameter=meta>\n{\"env\": \"prod\", \"n\": 2}\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=mode>\nsafe\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\nZurich\n</parameter>\n"
            "<parameter=days>\n5\n</parameter>\n"
            "</function>\n"
            "</tool_call>";

        auto parsed = text::parse_qwen_tool_call_output(output, 128, *contract);
        require(parsed.is_tool_call_response, "parallel tool calls recognized");
        require(parsed.tool_calls.size() == 2, "2 parallel tool calls");
        require(parsed.tool_calls[0].name == "run_code", "call 0 name");
        const Json a0 = Json::parse(parsed.tool_calls[0].arguments_json);
        require(a0.at("code").get<std::string>().find("<parameter=fake>") != std::string::npos,
                "unbalanced <parameter=fake> preserved inside code");
        require(a0.at("timeout").is_null(), "None normalized to null for [integer, null]");
        require(a0.at("retries").is_number_integer() && a0.at("retries") == 3, "union integer");
        require(a0.at("flags").is_array() && a0.at("flags").size() == 2, "array arg");
        require(a0.at("meta").is_object() && a0.at("meta").at("n") == 2, "object arg");
        require(a0.at("dry_run").is_boolean() && a0.at("dry_run") == true, "bool arg");
        require(a0.at("mode") == "safe", "$ref string arg");

        require(parsed.tool_calls[1].name == "get_weather", "call 1 name");
        const Json a1 = Json::parse(parsed.tool_calls[1].arguments_json);
        require(a1.at("city") == "Zurich" && a1.at("days") == 5, "call 1 args");
    }

    // A damaged call can contain a complete example in its string argument.
    // Never dispatch that example, or merge two functions into one argument.
    {
        const std::string first =
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>";
        const std::string head = "<tool_call>\n<function=run_code>\n<parameter=code>\n";
        const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
        const auto nested = head + first + tail;
        const auto parsed = text::parse_qwen_tool_call_output(nested, 128, *contract);
        require(parsed.tool_calls.size() == 1 && parsed.tool_calls.front().name == "run_code" &&
                    Json::parse(parsed.tool_calls.front().arguments_json).at("code") == first,
                "balanced tool example stays in its argument");

        const auto reject = [&](const std::string& raw, const char* message) {
            for (bool eos : {false, true}) {
                auto p = text::parse_qwen_tool_call_output(raw, 128, *contract, eos);
                require(p.content == raw && p.tool_calls.empty(), message);
                text::ToolCallOutputDecoder decoder(contract, 128);
                std::string out;
                for (char c : raw) out += decoder.feed(std::string_view(&c, 1));
                auto result = decoder.finish(eos);
                require(out + result.content == raw && result.tool_calls.empty(), message);
            }
        };
        reject(head + "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
               "truncated argument cannot dispatch a nested function");
        reject(head + first, "truncated argument cannot consume a nested function");
        reject(head + "x\n</function>\n</tool_call>" + first, "missing parameter closer");
        reject(head + "x\n<parameter=timeout>\n10" + tail, "missing sibling parameter closer");
        reject(first.substr(0, first.size() - 1) + head + R"(end = "</parameter>")" + tail,
               "partial outer close before an inline tag");
        reject(first.substr(0, first.size() - 1) + head + "ok" + tail, "partial outer close");
        const auto unclosed = first.substr(0, first.find("</tool_call>"));
        reject(unclosed + head + "ok" + tail, "missing outer close");
        reject(head + "ok\n</parameter>\n</function" + first,
               "a truncated function close cannot start a second call");
        reject(unclosed.substr(first.find("<function=")) + head + "ok" + tail,
               "unframed first function before a valid call");
        reject("<tool_cal" + first, "adjacent partial opener");
        reject(head + "s = \"<parameter=x>\"\n<parameter=timeout>\n10" + tail,
               "quoted opener must not hide a missing sibling delimiter");
        reject(first.substr(1) + head + "ok" + tail, "orphan outer close before a valid call");
        reject(first + "<tool_call>\n<function=run_code>\n<parameter=code\n<parameter=timeout>\n"
                       "8\n</parameter>\n</function>", "missing parameter name delimiter");
        reject(first + head + "x\n</function>\n</tool_call><tool_call>\n<function=get_weather>\n"
                       "y\n</parameter>\n</function>", "EOS cannot bridge a damaged frame");
        reject(head + "x\n</function>\n<function=get_weather>\ny" + tail,
               "a missing delimiter cannot join two functions inside one outer block");
        reject(first + head + "ok\n</parameter>\n<parameter=timeout>\nxyz\n</parameter>\n</function>",
               "an inferred close cannot hide a type mismatch");
        reject(first + head + "ok\n</parameter>\n<parameter=timeout>\n\n</parameter>\n</function>",
               "an inferred close cannot omit an empty number");
        reject(head + "x</parameter> trailing" + tail, "ambiguous inline closer");
        // Qwen puts a parameter delimiter on its own line. The same bytes
        // inside a quoted code or JSON literal are part of the argument.
        for (const std::string code : {R"(end = "</parameter>")", R"(s.split('</parameter>')[0])",
                                       R"(tags = ["</parameter>", "</parameter>"])"}) {
            const auto response = head + code + "\n</parameter>\n<parameter=meta>\n"
                R"({"tag":"</parameter>"})" + tail;
            for (const auto eos : {false, true}) {
                const auto p = text::parse_qwen_tool_call_output(response, 128, *contract, eos);
                require(p.tool_calls.size() == 1, "quoted parameter closer in argument");
                const auto args = Json::parse(p.tool_calls.front().arguments_json);
                require(args.at("code") == code && args.at("meta").at("tag") == "</parameter>",
                        "preserve quoted delimiters in code and JSON");
                text::ToolCallOutputDecoder decoder(contract, 128);
                for (char c : response) {
                    require(decoder.feed(std::string_view(&c, 1)).empty(),
                            "exposed part of a quoted argument");
                }
                const auto result = decoder.finish(eos);
                require(result.tool_calls.size() == 1 &&
                            Json::parse(result.tool_calls.front().arguments_json) == args,
                        "streaming and aggregate quoted arguments disagree");
            }
        }
        reject(head + "x\"</parameter>'" + tail, "mismatched quotes");
        reject(head + "x\"</parameter>\"\n<parameter=timeout>\n123" + tail,
               "quoted closer cannot hide a missing sibling delimiter");
        reject(head + "x\"</parameter>\"\n</function>\n</tool_call>" + first,
               "quoted closer cannot consume a subsequent call");
        reject(head + "x\"</parameter>\"</parameter>\n</function>\n</tool_call>",
               "requires a separate line delimiter");
        reject(head + "x\"</parameter>\"\n</parameter>" + tail, "extra parameter closer");
        reject(first + head + "x\ny\n</parameter>\n</function>",
               "ambiguous multiline parameter cannot use an inferred outer close");
    }

    // 2. Multiple <function=...> inside one <tool_call>...</tool_call>
    {
        const std::string output =
            "<tool_call>\n"
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
            "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n"
            "</tool_call>";
        auto parsed = text::parse_qwen_tool_call_output(output, 128, *contract);
        require(parsed.is_tool_call_response && parsed.tool_calls.size() == 2,
                "multi-function inside single tool_call");
        require(Json::parse(parsed.tool_calls[0].arguments_json).at("city") == "Paris", "fn 0");
        require(Json::parse(parsed.tool_calls[1].arguments_json).at("city") == "Tokyo", "fn 1");
    }

    // The standalone JSON reader tolerates a NUL terminator and a leading
    // BOM. Neither can be spliced verbatim into an enclosing arguments object.
    {
        const auto nul = std::string(1, '\0');
        const std::string bom = "\xef\xbb\xbf";
        const std::string response =
            "<tool_call>\n<function=run_code>\n<parameter=code>\nhello" + nul +
            "world\n</parameter>\n<parameter=timeout>\n42" + nul +
            "\n</parameter>\n<parameter=dry_run>\ntrue" + nul +
            "x\n</parameter>\n<parameter=meta>\n{}" + nul +
            "\n</parameter>\n<parameter=extra>\n" + bom +
            "7\n</parameter>\n</function>\n</tool_call>";
        auto parsed = text::parse_qwen_tool_call_output(response, 128, *contract);
        require(parsed.tool_calls.size() == 1, "control character call frame");
        const auto& arguments = parsed.tool_calls.front().arguments_json;
        require(Json::accept(arguments), "complete tool arguments must be JSON");
        require(Json::parse(arguments) == Json{{"code", "hello" + nul + "world"},
                                               {"timeout", "42" + nul},
                                               {"dry_run", "true" + nul + "x"},
                                               {"meta", "{}" + nul}, {"extra", bom + "7"}},
                "preserve non-embeddable argument bytes as strings");
    }

    // 3. Prose <tool_call> mention before a real tool call + 1-byte streaming boundary test.
    {
        const std::string output =
            "Note: use <tool_call> tags to invoke tools.\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>";
        text::ToolCallOutputDecoder dec(contract, 128);
        std::string streamed;
        for (char ch : output) {
            streamed += dec.feed(std::string_view(&ch, 1));
        }
        auto term = dec.finish();
        streamed += term.content;
        require(term.tool_calls.size() == 1, "1-byte streaming parsed tool call after prose mention");
        require(term.tool_calls[0].name == "get_weather", "streamed tool name");
        require(Json::parse(term.tool_calls[0].arguments_json).at("city") == "London",
                "streamed city");
        require(streamed.find("Note: use <tool_call> tags") != std::string::npos,
                "prose preserved before real tool call");
    }

    // The model can repeat an opening marker before the first function.
    {
        const std::string call =
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n"
            "</function>\n</tool_call>";
        auto check = [&](const std::string& raw, const std::string& expected, bool have_call) {
            auto parsed = text::parse_qwen_tool_call_output(raw, 128, *contract);
            require(parsed.is_tool_call_response == have_call && parsed.content == expected,
                    "only redundant openers immediately before a valid call are structural");
            for (std::size_t split = 0; split <= raw.size(); ++split) {
                text::ToolCallOutputDecoder dec(contract, 128);
                const std::string_view bytes = raw;
                std::string out = dec.feed(bytes.substr(0, split));
                out += dec.feed(bytes.substr(split));
                auto term = dec.finish();
                require(out + term.content == expected && term.tool_calls.size() == (have_call ? 1u : 0u),
                        "streaming and full parsing agree at every boundary");
                if (have_call) {
                    const auto& tool = term.tool_calls.front();
                    require(tool.name == "get_weather" && Json::parse(tool.arguments_json).at("city") == "Lima",
                            "duplicate opener preserves the selected function and parameters");
                }
            }
        };
        check("Looking it up.<tool_call>" + call, "Looking it up.", true);
        check("<tool_call><tool_call>" + call, "", true);
        check("Use \"<tool_call>\".\n<tool_call>" + call, "Use \"<tool_call>\".", true);
        check("Write <tool_call>\n" + call, "Write <tool_call>", true);
        check("For x<t \t" + call, "For x<t", true);
        check("Prefix </ \n" + call, "Prefix </", true);
        for (const std::string prefix : {"<", "<t", "</"}) {
            for (const char separator : std::string(" \t\r\n")) {
                text::ToolCallOutputDecoder dec(contract, 128);
                require(dec.feed("Code " + prefix) == "Code", "hold ambiguous markup");
                require(dec.feed(std::string(1, separator)) == " " + prefix,
                        "publish a short literal prefix as soon as whitespace disambiguates it");
                require(dec.feed(call).empty(), "keep structural markup private");
                auto term = dec.finish();
                require(term.content.empty() && term.tool_calls.size() == 1,
                        "do not duplicate early prose at a tool boundary");
            }
        }
        check("<t" + call, "<t" + call, false);
        check("<tool_call \n" + call, "<tool_call \n" + call, false);
        check("</function \t" + call, "</function \t" + call, false);
        check("</tool_call> \n" + call, "</tool_call> \n" + call, false);
        check("Example <tool_call> body.\n" + call, "Example <tool_call> body.", true);
        check("Bad <tool_call><function=oops>\n" + call, "Bad <tool_call><function=oops>", true);
        check("No call <tool_call><tool_call>", "No call <tool_call><tool_call>", false);
        const auto trailing = "<tool_call>" + call + " more text";
        check(trailing, trailing, false);
    }

    std::cout << "  hardened multi-tool XML parser + 1-byte streaming ok\n";
}

void test_interrupted_reasoning_close(const text::Frontend& fe) {
    ResponseFormat fmt{.type = ResponseFormatType::JsonSchema,
                       .name = "record",
                       .schema_json = R"({"type":"object","properties":{"name":{"const":"Ada"}},"required":["name"],"additionalProperties":false})"};
    const auto& tok = fe.tokenizer();
    const auto hidden = tok.encode("<think>");
    const auto close = tok.encode("</think>");
    require(hidden.size() == 1 && close.size() == 1 && tok.is_special_token(hidden.front()) &&
                tok.is_special_token(close.front()), "missing reasoning delimiters");
    text::PreparedText prompt;
    prompt.starts_in_reasoning = true;
    const auto encode = [&](std::string_view s) {
        return tok.encode(s, text::EncodeOptions{.parse_added_tokens = false});
    };
    for (bool preserve : {false, true}) {
        for (bool interrupted : {false, true}) {
            for (std::size_t width : {1, 3, 7}) {
                OutputOptions output{.preserve_special_tokens = preserve};
                ThinkingControlOptions budget{.budget = 64};
                auto session = fe.make_output_session(prompt, {}, output, budget);
                auto matcher = fe.make_structured_matcher(fmt, true, output);
                const serve::OpenAIChatResponseIdentity identity{"test", "model", 1};
                serve::OpenAIChatStream stream(identity, false);
                stream.start();
                serve::GenerationOutcome result;
                std::string streamed;
                auto consume = [&](std::span<const TokenId> ids) {
                    while (!ids.empty()) {
                        const auto batch = ids.first(std::min(ids.size(), width));
                        auto decision = session.preview_model(batch, 128, FinishReason::OutputLimit);
                        require(decision.accepted_tokens == batch.size(), "incomplete reasoning batch");
                        result.completion_tokens += decision.accepted_tokens;
                        for (const auto& d : session.commit_preview()) {
                            if (d.channel == OutputChannel::Reasoning) {
                                result.reasoning += d.text;
                                stream.reasoning_delta(d.text);
                            } else {
                                result.text += d.text;
                                const auto event = stream.content_delta(d.text);
                                require(event.starts_with("data: "), "missing SSE prefix");
                                const auto piece = Json::parse(event.substr(6));
                                streamed += piece.at("choices").at(0).at("delta").at("content").get<std::string>();
                            }
                        }
                        for (const auto id : batch) require(matcher.advance_token(id), "unexpected masked token");
                        ids = ids.subspan(batch.size());
                    }
                };
                auto ids = encode("</thi");
                if (interrupted) ids.push_back(hidden.front());
                const auto tail = encode("nk>");
                ids.insert(ids.end(), tail.begin(), tail.end());
                consume(ids);
                require(matcher.is_waiting_for_think_close() == interrupted, "incorrect marker boundary");
                if (interrupted) {
                    consume(encode("!"));
                    consume(close);
                }
                require(matcher.is_active(), "missing end of reasoning");
                consume(encode(R"({"name":"Ada"})"));
                result.reasoning_tokens = session.reasoning_tokens();
                result.finish_reason = FinishReason::StopToken;
                require(stream.finish(result).back() == "data: [DONE]\n\n", "missing stream terminator");
                const auto message = Json::parse(serve::make_chat_completion_response(identity, result));
                const auto& answer = message.at("choices").at(0).at("message").at("content");
                require(matcher.is_root_done() && answer == R"({"name":"Ada"})" && answer == streamed,
                        "interrupted marker leaked reasoning into the structured answer");
                const auto expected = ids.size() + (interrupted ? encode("!").size() + 1 : 0);
                require(session.reasoning_tokens() == expected &&
                            session.thinking_stats().model_thinking_tokens == expected,
                        "budget, output and schema disagree about the reasoning boundary");
            }
        }
    }
}

void test_compact_thinking_soft_landing_on_frontend(const text::Frontend& fe) {
    PromptInput in;
    in.messages.push_back({ChatRole::User, "Solve 2+2."});
    auto prompt = fe.prepare(in);
    require(prompt.starts_in_reasoning, "default prompt starts in reasoning");

    const auto compact_ctrl = fe.thinking_close_compact_tokens();
    require(!compact_ctrl.empty() && compact_ctrl.size() <= 4,
            "compact thinking close <= 4 tokens");

    ThinkingControlOptions think_opts;
    think_opts.budget = 5;
    text::OutputSession sess =
        fe.make_output_session(prompt, fe.default_stop_policy(), OutputOptions{}, think_opts);
    // Tight budget: max_tokens=10 with thinking_budget=5 must succeed with compact close (needs 5+3+1=9 <= 10).
    sess.validate_generation_capacity(10);

    const auto think_ids = fe.tokenize_text("one two three four five six");
    require(think_ids.size() >= 5, "enough thinking tokens");
    std::string reasoning, content;
    std::uint32_t rem = 10;
    for (int i = 0; i < 5; ++i) {
        const TokenId tid = think_ids[static_cast<std::size_t>(i)];
        auto dec =
            sess.preview_model(std::span<const TokenId>(&tid, 1), rem, FinishReason::OutputLimit);
        for (const auto& d : sess.commit_preview()) {
            (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
        }
        --rem;
        if (i < 4) {
            require(dec.continuation == text::ContinuationAction::Decode, "continue thinking");
        } else {
            require(dec.continuation == text::ContinuationAction::ApplyTargetControl,
                    "trigger soft-landing at budget=5");
        }
    }
    const auto ctrl = sess.pending_control_tokens();
    require(ctrl.size() == compact_ctrl.size(), "pending control span matches compact");
    auto cdec = sess.preview_control(ctrl, rem);
    for (const auto& d : sess.commit_preview()) {
        (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
    }
    rem -= cdec.accepted_tokens;
    require(sess.thinking_stats().applied && sess.thinking_stats().injected_tokens == ctrl.size(),
            "thinking stats recorded soft-landing");

    const auto ans_ids = fe.tokenize_text(R"({"ok":true})");
    for (TokenId tid : ans_ids) {
        if (rem == 0) break;
        auto dec =
            sess.preview_model(std::span<const TokenId>(&tid, 1), rem, FinishReason::OutputLimit);
        for (const auto& d : sess.commit_preview()) {
            (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
        }
        --rem;
        if (dec.finished()) break;
    }
    require(!reasoning.empty(), "captured reasoning");
    require(content.find('{') != std::string::npos, "emitted JSON content after soft-landing");
    std::cout << "  compact thinking-budget soft-landing ok\n";
}

void test_random_walk_fuzz(const std::shared_ptr<const text::VocabIndex>& vocab) {
    // Stress-test random valid token sampling from fill_token_mask across 8 diverse schemas
    // (verifying every finished output parses via nlohmann::json and never deadlocks or crashes).
    const std::vector<std::string> schemas = {
        R"({"type":"object","properties":{"a":{"type":"string","minLength":1,"maxLength":8},"b":{"type":"integer","minimum":-20,"maximum":20},"c":{"type":"boolean"}},"required":["a","b","c"],"additionalProperties":false})",
        R"({"type":"object","properties":{"arr":{"type":"array","items":{"enum":["x","y","z"]},"minItems":1,"maxItems":3},"n":{"type":["number","null"]}},"required":["arr","n"],"additionalProperties":false})",
        R"({"anyOf":[{"type":"object","properties":{"t":{"const":"a"},"v":{"type":"integer","minimum":0,"maximum":9}},"required":["t","v"],"additionalProperties":false},{"type":"object","properties":{"t":{"const":"b"},"s":{"type":"string","maxLength":5}},"required":["t","s"],"additionalProperties":false}]})",
        R"({"$defs":{"N":{"type":"object","properties":{"v":{"type":"integer","minimum":0,"maximum":5},"kids":{"type":"array","items":{"$ref":"#/$defs/N"},"maxItems":2}},"required":["v","kids"],"additionalProperties":false}},"$ref":"#/$defs/N"})",
    };

    std::mt19937 rng(0xC0FFEE42u);
    std::vector<std::uint32_t> mask(vocab->mask_words(), 0u);
    std::vector<TokenId> allowed;
    const TokenId primary_eos = vocab->eos_token_ids().front();
    int finished_ok = 0;

    for (std::size_t si = 0; si < schemas.size(); ++si) {
        auto compiled = text::CompiledSchema::from_json_schema(schemas[si]);
        for (int trial = 0; trial < 15; ++trial) {
            text::StructuredOutputMatcher m(vocab, compiled, false);
            std::vector<TokenId> gen;
            for (int step = 0; step < 128 && m.is_active(); ++step) {
                const auto forced = m.compute_forced_tokens(4);
                if (!forced.empty() && (trial % 2 == 0)) {
                    for (TokenId ft : forced) {
                        require(m.is_token_allowed(ft), "fuzz forced token must be allowed");
                        require(m.advance_token(ft), "fuzz advance forced");
                        if (m.phase() == text::StructuredOutputMatcher::Phase::Finished) break;
                        gen.push_back(ft);
                    }
                    continue;
                }
                const std::size_t cnt = m.fill_token_mask(mask.data(), mask.size());
                require(cnt > 0, "fuzz non-empty mask");
                allowed.clear();
                for (std::size_t id = 0; id < vocab->vocab_size(); ++id) {
                    if ((mask[id >> 5] & (1u << (id & 31u))) != 0u) {
                        allowed.push_back(static_cast<TokenId>(id));
                    }
                }
                require(allowed.size() == cnt, "fuzz mask popcount matches");
                // Prefer EOS when accepting after step 20 so random walks always terminate cleanly.
                TokenId pick = allowed[rng() % allowed.size()];
                if (step > 20 && m.is_accepting() && m.is_token_allowed(primary_eos)) {
                    pick = primary_eos;
                } else if (step > 30) {
                    // Prefer structural closing tokens to finish deep recursion quickly.
                    for (TokenId cand : allowed) {
                        const auto dv = vocab->tokenizer().decoded_token(cand);
                        if (!dv.bytes.empty() && (dv.bytes[0] == '"' || dv.bytes[0] == '}' ||
                                                  dv.bytes[0] == ']' || dv.bytes[0] == ',')) {
                            pick = cand;
                            break;
                        }
                    }
                }
                require(m.advance_token(pick), "fuzz advance picked allowed token");
                if (m.phase() != text::StructuredOutputMatcher::Phase::Finished) {
                    gen.push_back(pick);
                }
            }
            if (m.phase() == text::StructuredOutputMatcher::Phase::Finished) {
                const std::string text = vocab->tokenizer().decode(gen);
                try {
                    const Json parsed = Json::parse(text);
                    require(!parsed.is_discarded(), "fuzz output must parse as valid JSON");
                } catch (const Json::out_of_range&) {
                    // Valid RFC 8259 syntax whose random exponent (e.g. 9e999) exceeds IEEE-754 double.
                }
                ++finished_ok;
            }
        }
    }
    require(finished_ok >= 40, "fuzz finished walks count: " + std::to_string(finished_ok));
    std::cout << "  random-walk constrained fuzzing ok (" << finished_ok << "/60 valid JSON)\n";
}

void test_real_qwen4_vocab_oracle_and_perf() {
    const char* configured = std::getenv("QWENGINE_TEST_TOKENIZER");
    std::filesystem::path tok_dir;
    if (configured != nullptr && std::string_view(configured) == "skip") {
        std::cout << "  real 248K Qwen4 vocab oracle skipped (requested)\n";
        return;
    } else if (configured != nullptr && configured[0] != '\0') {
        tok_dir = configured;
    } else if (const char* model_dir = std::getenv("QWENGINE_MODEL_DIR");
               model_dir != nullptr && model_dir[0] != '\0' &&
               std::filesystem::exists(std::filesystem::path(model_dir) / "tokenizer-compat" /
                                       "tokenizer.json")) {
        tok_dir = std::filesystem::path(model_dir) / "tokenizer-compat";
    } else {
        std::cout << "  real 248K Qwen4 vocab oracle skipped (set QWENGINE_TEST_TOKENIZER or QWENGINE_MODEL_DIR)\n";
        return;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    auto fe            = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});
    const auto t_load1 = std::chrono::steady_clock::now();

    // Measure standalone VocabIndex::build latency.
    const auto t_idx0 = std::chrono::steady_clock::now();
    auto vocab        = text::VocabIndex::build(fe.shared_tokenizer(),
                                                fe.default_stop_policy().token_ids);
    const auto t_idx1 = std::chrono::steady_clock::now();
    const double idx_ms =
        std::chrono::duration<double, std::milli>(t_idx1 - t_idx0).count();
    const double load_ms =
        std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "  real Qwen4 vocab_size=" << vocab->vocab_size()
              << " mask_words=" << vocab->mask_words() << " VocabIndex::build=" << idx_ms
              << " ms (Frontend::load=" << load_ms << " ms)"
              << " buckets(ws=" << vocab->ws_only().size()
              << " num_s=" << vocab->number_start_tokens().size()
              << " num_c=" << vocab->number_cont_tokens().size()
              << " cls_sfx=" << vocab->str_close_suffix().size() << ")\n";
    require(vocab->vocab_size() > 240000, "real Qwen4 vocab loaded");
    require(vocab->think_close_token_id() == 248069, "Qwen4 </think> token id == 248069");
    require(fe.thinking_close_compact_tokens().size() <= 4,
            "Qwen4 compact thinking close <= 4 tokens");
    test_verified_fast_forward(vocab);
    {
        const auto tags_no_min = text::CompiledSchema::from_json_schema(
            R"({"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})");
        const auto tags_min1 = text::CompiledSchema::from_json_schema(
            R"({"type":"object","properties":{"tags":{"type":"array","minItems":1,"items":{"type":"string"}}},"required":["tags"],"additionalProperties":false})");
        const auto natural = vocab->tokenizer().encode(
            R"({"tags":["green","blue"]})", text::EncodeOptions{.parse_added_tokens = false});
        text::StructuredOutputMatcher m0(vocab, tags_no_min, false);
        const auto f0 = m0.compute_forced_tokens(7);
        require(vocab->tokenizer().decode(f0) == "{\"tags",
                "Qwen4 tags without minItems must stop before \":[\"");
        require(f0.size() == 2 && f0[0] == natural[0] && f0[1] == natural[1],
                "Qwen4 tags without minItems forced prefix must match natural encoding");
        for (TokenId id : natural) require(m0.advance_token(id), "Qwen4 tags natural advance");
        require(m0.is_root_done(), "Qwen4 tags finished");

        text::StructuredOutputMatcher m1(vocab, tags_min1, false);
        const auto f1 = m1.compute_forced_tokens(7);
        require(vocab->tokenizer().decode(f1) == "{\"tags\":[\"",
                "Qwen4 tags with minItems=1 must keep forcing \":[\"");
        require(f1.size() == 3 && f1[0] == natural[0] && f1[1] == natural[1] && f1[2] == natural[2],
                "Qwen4 tags with minItems=1 forced prefix must match natural encoding");
    }
    test_interrupted_reasoning_close(fe);
    test_compact_thinking_soft_landing_on_frontend(fe);
#if !defined(__SANITIZE_ADDRESS__)
    require(idx_ms < 500.0, "VocabIndex::build must be fast");
#endif

    // Complex real-world schema exercising every FSM state on Qwen4's full 248,077-token vocab.
    auto schema = text::CompiledSchema::from_json_schema(R"({
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "minLength": 2, "maxLength": 6},
                    "qty": {"type": "integer", "minimum": -5, "maximum": 100},
                    "price": {"type": "number", "minimum": 0},
                    "status": {"enum": ["pending", "shipped", "cancelled"]}
                },
                "required": ["code", "qty", "price", "status"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}, "minItems": 1, "maxItems": 3},
            "note": {"type": ["string", "null"]},
            "verified": {"type": "boolean"}
        },
        "required": ["order_id", "items", "note", "verified"],
        "additionalProperties": false
    })");

    const std::string sample_json =
        R"({"order_id":"ORD-\"99\"\u0041","items":[{"code":"AB1","qty":12,"price":4.5,"status":"shipped"}],"note":"ok","verified":true})";
    const auto ids =
        vocab->tokenizer().encode(sample_json, text::EncodeOptions{.parse_added_tokens = false});
    require(!ids.empty(), "encoded sample_json");

    text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/false);
    std::vector<std::uint32_t> mask(vocab->mask_words(), 0u);
    std::vector<double> step_us;
    step_us.reserve(ids.size() + 1);

    for (std::size_t step = 0; step <= ids.size(); ++step) {
        // 1. Differential bit-for-bit oracle against brute-force over all 248,077 tokens.
        assert_mask_matches_bruteforce(m, *vocab, "qwen4_step_" + std::to_string(step));

        // 2. Measure hot-path CPU fill_token_mask latency (best of 5 warm runs).
        double best_us = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)m.fill_token_mask(mask.data(), mask.size());
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us < best_us) best_us = us;
        }
        step_us.push_back(best_us);

        if (step < ids.size()) {
            require(m.advance_token(ids[step]), "qwen4 advance step " + std::to_string(step));
        }
    }
    require(m.is_root_done(), "qwen4 matcher reached RootDone");

    std::sort(step_us.begin(), step_us.end());
    double sum_us = 0.0;
    for (double u : step_us) sum_us += u;
    const double mean_us = sum_us / static_cast<double>(step_us.size());
    const double p50_us  = step_us[step_us.size() / 2];
    const double p95_us  = step_us[(step_us.size() * 95) / 100];
    const double max_us  = step_us.back();
    std::cout << "  real Qwen4 248K bit-for-bit oracle PASS (" << step_us.size()
              << " steps): mask latency mean=" << mean_us << " us p50=" << p50_us
              << " us p95=" << p95_us << " us max=" << max_us << " us\n"
              << std::flush;

    // Also test differential oracle on an open-string Escape / UnicodeHex / split UTF-8 state on real 248K vocab.
    {
        auto s_str = text::CompiledSchema::from_json_schema(R"({"type":"string"})");
        text::StructuredOutputMatcher ms(vocab, s_str, false);
        for (std::string_view piece : {"\"", "hello\\", "u00", "41", "\\u", "D", "8", "3D",
                                       "\\", "u", "d", "E", "00"}) {
            const auto pids = vocab->tokenizer().encode(
                piece, text::EncodeOptions{.parse_added_tokens = false});
            for (TokenId id : pids) {
                assert_mask_matches_bruteforce(ms, *vocab, std::string("qwen4_str_") + std::string(piece));
                require(ms.advance_token(id), "qwen4 str advance");
            }
        }
        // Pick a real partial-UTF-8 lead token and complete it with a matching continuation token.
        if (!vocab->str_partial_utf8_lead().empty()) {
            const TokenId lead_id = vocab->str_partial_utf8_lead().front();
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_before_utf8_lead");
            require(ms.advance_token(lead_id), "qwen4 advance partial utf8 lead");
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_after_utf8_lead");
            bool completed = false;
            for (TokenId cid : vocab->str_partial_utf8_cont()) {
                if (ms.is_token_allowed(cid)) {
                    require(ms.advance_token(cid), "qwen4 advance partial utf8 cont");
                    completed = true;
                    break;
                }
            }
            require(completed, "qwen4 completed partial utf8 sequence");
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_after_utf8_cont");
        }
        const auto close_ids =
            vocab->tokenizer().encode("\"", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : close_ids) require(ms.advance_token(id), "qwen4 str close");
        assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_end");
    }
    std::cout << "  real Qwen4 escape/hex/utf8 differential oracle PASS\n" << std::flush;
}

}  // namespace

int main() {
    std::cout << "[test_structured_output]\n";
    auto tok   = make_synthetic_tokenizer();
    {
        // Raw byte values need not equal their token ids. A special space must
        // not shadow the ordinary byte-level space when parsing is disabled.
        const text::Tokenizer sparse({
            R"({"normalizer":null,"added_tokens":[{"id":900,"content":" ","special":true,
                "single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
                "model":{"type":"BPE","vocab":{"a":71,"b":0,"ab":259,"Ġ":12,"Ġa":311},
                         "merges":["a b","Ġ a"]}})",
            R"({"added_tokens_decoder":{}})", R"({"eos_token_id":900})"});
        require(sparse.encode(" ab") == std::vector<int>{900, 259}, "added space was missed");
        const text::EncodeOptions ordinary{.parse_added_tokens = false};
        require(sparse.encode(" ab", ordinary) == std::vector<int>{12, 259}, "sparse byte ids");
        require(sparse.encode(" a", ordinary) == std::vector<int>{311}, "byte pair across space");
    }
    {
        // "fa" invalidates the earlier position's "!f" pair. Equal-rank "xx"
        // pairs merge left to right, then combine into larger runs.
        constexpr std::string_view input = "!falsexxxxxxxxxxx";
        constexpr std::string_view pieces[] = {"!", "false", "xxxxxxxx", "xx", "x"};
        const std::size_t breaks[] = {1, 6, 14, 16, 17, 7};
        const auto result = tok->encode_with_boundaries(input, breaks);
        require(result.input_ids.size() == std::size(pieces), "stale or missing BPE pair");
        for (std::size_t i = 0; i < std::size(pieces); ++i) {
            require(tok->decode_token_bytes(result.input_ids[i]) == pieces[i], "BPE rank or tie order");
            require(result.boundaries[i].exact_frontier == i + 1, "wrong merged token end");
            require(result.boundaries[i].stable_frontier == (i + 1 == std::size(pieces) ? i + 1 : 0),
                    "wrong BPE word frontier");
        }
        require(!result.boundaries.back().exact_frontier, "marker inside a merged token");
        const auto prefix = tok->encode(input, {.max_tokens = 3});
        require(prefix.size() == 3 && std::equal(prefix.begin(), prefix.end(), result.input_ids.begin()),
                "limit inside BPE word");
    }
    {
        const text::Tokenizer direct = *make_synthetic_tokenizer(FixtureMode::DirectWords);
        const std::string nul("\0abc", 4);
        const std::string input = " cafe\u0301" + nul + " !!\r\n7";
        const std::size_t breaks[] = {7, 11, 16, 17};
        const auto result = direct.encode_with_boundaries(input, breaks);
        require(result.input_ids.size() == 4 && result.input_ids.back() == '7',
                "direct vocabulary must match normalized raw bytes");
        require(direct.decode(result.input_ids) == " café" + nul + " !!\r\n7",
                "direct matches did not round-trip");
        for (std::size_t i = 0; i < std::size(breaks); ++i)
            require(result.boundaries[i].exact_frontier == i + 1, "wrong word frontier");
        require(tok->encode(input).size() > result.input_ids.size(), "unexpected direct matches");
        const auto unmatched = "xxx !?xxx\nxxx";
        require(direct.encode(unmatched) == tok->encode(unmatched),
                "ordinary merges changed after a missed direct match");
    }
    auto vocab = text::VocabIndex::build(tok, tok->default_stop_token_ids());
    test_22_schemas(vocab);
    test_constraint_intersections(vocab);
    test_whitespace_masks(vocab);
    test_literal_prefix_masks(vocab);
    test_masked_verification(vocab);
    test_verified_fast_forward(vocab);
    test_thinking_and_fast_forward(vocab);
    test_forced_token_boundaries();
    test_http_request_validation();
    test_tool_call_parser_hardening();
    test_random_walk_fuzz(vocab);
    test_real_qwen4_vocab_oracle_and_perf();
    std::cout << "PASS\n";
    return 0;
}
