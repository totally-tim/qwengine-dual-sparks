// Modified for qwengine from cinference:src/models/qwen3_5/frontend/tool_call_parser.cpp @ 383e5db. See NOTICE.
#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace qwengine::text {
namespace {

using Json                = nlohmann::json;
using Contract            = ToolCallOutputContract;
using FallbackReason      = ToolCallParseFallbackReason;
using NormalizationPolicy = Contract::NormalizationPolicy;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;

constexpr std::string_view kToolOpen      = "<tool_call>";
constexpr std::string_view kToolClose     = "</tool_call>";
constexpr std::string_view kFunctionOpen  = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen     = "<parameter=";
constexpr std::string_view kParamClose    = "</parameter>";

constexpr std::array kFrameMarkers{kToolOpen, kToolClose, kFunctionClose};

struct RawParameter {
    std::string_view name;
    std::string_view value;
};

struct RawToolCall {
    std::string_view name;
    std::vector<RawParameter> parameters;
};

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

enum class ParameterNormalization : std::uint8_t {
    Emitted,
    Omitted,
    SchemaMismatch,
};

struct NormalizedParameter {
    ParameterNormalization disposition = ParameterNormalization::Emitted;
    std::string json_value;
};

constexpr bool is_format_whitespace(char byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

constexpr bool is_ascii_digit(char byte) { return byte >= '0' && byte <= '9'; }

constexpr bool is_ascii_alphanumeric(char byte) {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || is_ascii_digit(byte);
}

std::string_view trim_format_whitespace(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_whitespace(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_whitespace(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

std::string rtrim_format_whitespace(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_whitespace(text[end - 1])) { --end; }
    return std::string(text.substr(0, end));
}

void skip_format_whitespace(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && is_format_whitespace(text[pos])) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    if (name.empty() || name.size() > max_name_length) { return false; }
    return std::all_of(name.begin(), name.end(), [](char byte) {
        return is_ascii_alphanumeric(byte) || byte == '_' || byte == '-';
    });
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

constexpr bool admits_type(TypeSet types, SchemaType type) {
    return (types.bits & type_bit(type)) != 0;
}

bool schema_type(std::string_view name, SchemaType& type) {
    if (name == "null") {
        type = SchemaType::Null;
    } else if (name == "boolean") {
        type = SchemaType::Boolean;
    } else if (name == "integer") {
        type = SchemaType::Integer;
    } else if (name == "number") {
        type = SchemaType::Number;
    } else if (name == "string") {
        type = SchemaType::String;
    } else if (name == "object") {
        type = SchemaType::Object;
    } else if (name == "array") {
        type = SchemaType::Array;
    } else {
        return false;
    }
    return true;
}

bool compile_direct_types(const Json& type_definition, TypeSet& types) {
    types = {};
    if (type_definition.is_string()) {
        SchemaType type;
        if (!schema_type(type_definition.get_ref<const std::string&>(), type)) { return false; }
        types.bits = type_bit(type);
        return true;
    }
    if (!type_definition.is_array() || type_definition.empty()) { return false; }
    for (const Json& member : type_definition) {
        if (!member.is_string()) { return false; }
        SchemaType type;
        if (!schema_type(member.get_ref<const std::string&>(), type)) { return false; }
        types.bits |= type_bit(type);
    }
    return types.bits != 0;
}

constexpr int kMaxSchemaDepth = 16;
using UnionTypes = std::unordered_map<const Json*, std::array<TypeSet, kMaxSchemaDepth + 1>>;

// Keep reference and union traversal on the same bounded path. A reference
// can name the argument object, a property, or the item type of a list.
const Json* resolve_tool_schema(const Json& value, const Json& root, int& depth,
                                bool* same_shape = nullptr) {
    if (!value.is_object() || depth > kMaxSchemaDepth) return nullptr;
    const auto ref = value.find("$ref");
    if (ref == value.end() || !ref->is_string()) return &value;
    const auto& pointer = ref->get_ref<const std::string&>();
    if (!pointer.starts_with("#/")) return nullptr;
    const Json* target;
    try {
        target = &root.at(Json::json_pointer(pointer.substr(1)));
    } catch (const Json::exception&) {
        return nullptr;
    }

    ++depth;
    const auto* resolved = resolve_tool_schema(*target, root, depth, same_shape);
    // Only repair a non-JSON list when every alias agrees on its shape.
    if (resolved && same_shape) {
        for (const char* key : {"type", "items"}) {
            const auto hint = value.find(key);
            if (hint != value.end() && (!resolved->contains(key) || *hint != resolved->at(key))) {
                *same_shape = false;
            }
        }
    }
    return resolved;
}

bool compile_schema_types(const Json& schema, TypeSet& types, const Json& root, int depth,
                          UnionTypes& unions) {
    const auto direct = schema.find("type");
    if (direct != schema.end()) { return compile_direct_types(*direct, types); }

    // Infer types from enum / const when "type" is omitted.
    auto add_json_val_type = [](const Json& v, TypeSet& ts) {
        if (v.is_null()) ts.bits |= type_bit(SchemaType::Null);
        else if (v.is_boolean()) ts.bits |= type_bit(SchemaType::Boolean);
        else if (v.is_number_integer()) ts.bits |= type_bit(SchemaType::Integer);
        else if (v.is_number()) ts.bits |= type_bit(SchemaType::Number);
        else if (v.is_string()) ts.bits |= type_bit(SchemaType::String);
        else if (v.is_object()) ts.bits |= type_bit(SchemaType::Object);
        else if (v.is_array()) ts.bits |= type_bit(SchemaType::Array);
    };
    if (const auto c = schema.find("const"); c != schema.end()) {
        types = {};
        add_json_val_type(*c, types);
        return types.bits != 0;
    }
    if (const auto e = schema.find("enum"); e != schema.end() && e->is_array() && !e->empty()) {
        types = {};
        for (const Json& v : *e) { add_json_val_type(v, types); }
        return types.bits != 0;
    }

    const auto any_of     = schema.find("anyOf");
    const auto one_of     = schema.find("oneOf");
    const bool has_any_of = any_of != schema.end();
    const bool has_one_of = one_of != schema.end();
    if (has_any_of == has_one_of) { return false; }

    const Json& alternatives = has_any_of ? *any_of : *one_of;
    if (!alternatives.is_array() || alternatives.empty()) { return false; }

    // Multiple alternatives can lead to the same definition. A shallower
    // path has more room to expand it, so reuse only at equal depth.
    auto& cached = unions[&schema][depth];
    if (cached.bits) {
        types = cached;
        return true;
    }

    TypeSet combined;
    for (const Json& alternative : alternatives) {
        TypeSet branch;
        int branch_depth = depth + 1;
        const auto* resolved = resolve_tool_schema(alternative, root, branch_depth);
        if (!resolved || !compile_schema_types(*resolved, branch, root, branch_depth, unions)) {
            return false;
        }
        combined.bits |= branch.bits;
    }
    if (combined.bits == 0) { return false; }
    cached = combined;
    types  = combined;
    return true;
}

Contract::Tool compile_tool_contract(const Json& definition) {
    Contract::Tool contract;
    if (!definition.is_object()) { return contract; }
    const auto function = definition.find("function");
    if (function == definition.end() || !function->is_object()) { return contract; }
    const auto name = function->find("name");
    if (name == function->end() || !name->is_string()) { return contract; }
    contract.name = name->get<std::string>();

    const auto schema = function->find("parameters");
    if (schema == function->end() || !schema->is_object()) { return contract; }
    int depth = 0;
    const auto* object = schema->contains("properties") ? &*schema
                                                       : resolve_tool_schema(*schema, *schema, depth);
    if (!object) return contract;
    const auto properties = object->find("properties");
    if (properties == object->end() || !properties->is_object()) return contract;

    UnionTypes unions;
    contract.parameters.reserve(properties->size());
    for (const auto& [parameter_name, value] : properties->items()) {
        Contract::Parameter parameter;
        parameter.name = parameter_name;
        int property_depth = depth;
        bool same_shape = true;
        const auto* property = resolve_tool_schema(value, *schema, property_depth, &same_shape);
        if (property && compile_schema_types(*property, parameter.types, *schema,
                                             property_depth, unions)) {
            const auto items = property->find("items");
            const auto* item = items == property->end()
                                   ? nullptr
                                   : resolve_tool_schema(*items, *schema, property_depth, &same_shape);
            const bool string_array = item && same_shape &&
                property->contains("type") && property->at("type") == "array" &&
                item->contains("type") && item->at("type") == "string";
            parameter.policy = string_array ? NormalizationPolicy::StringArray
                                            : NormalizationPolicy::DeclaredTypes;
        }
        contract.parameters.push_back(std::move(parameter));
    }
    return contract;
}

bool merge_contract(Contract::Tool& lhs, const Contract::Tool& rhs) {
    if (lhs.parameters.size() != rhs.parameters.size()) { return false; }
    for (std::size_t i = 0; i < lhs.parameters.size(); ++i) {
        Contract::Parameter& left        = lhs.parameters[i];
        const Contract::Parameter& right = rhs.parameters[i];
        if (left.name != right.name || left.types.bits != right.types.bits) return false;
        if (left.policy != right.policy) {
            if (left.policy == NormalizationPolicy::Legacy ||
                right.policy == NormalizationPolicy::Legacy) return false;
            // Conflicting item types still agree on the array and on all other fields.
            left.policy = NormalizationPolicy::DeclaredTypes;
        }
    }
    return true;
}

void append_tool_contract(Contract& contracts, const Json& definition) {
    Contract::Tool compiled = compile_tool_contract(definition);
    if (compiled.name.empty()) { return; }
    const auto existing =
        std::find_if(contracts.tools.begin(), contracts.tools.end(),
                     [&](const auto& tool) { return tool.name == compiled.name; });
    if (existing == contracts.tools.end()) {
        contracts.tools.push_back(std::move(compiled));
        return;
    }
    if (existing->unambiguous && !merge_contract(*existing, compiled)) {
        existing->parameters.clear();
        existing->unambiguous = false;
    }
}

const Contract::Tool* find_tool_contract(const Contract& contract, std::string_view tool_name) {
    const auto tool =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    return tool == contract.tools.end() ? nullptr : &*tool;
}

const Contract::Parameter* find_parameter_contract(const Contract::Tool& tool,
                                                   std::string_view parameter_name) {
    const auto parameter =
        std::find_if(tool.parameters.begin(), tool.parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool.parameters.end() ? nullptr : &*parameter;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) { return false; }
    for (std::size_t i = 0; i < text.size(); ++i) {
        char byte = text[i];
        if (byte >= 'A' && byte <= 'Z') { byte = static_cast<char>(byte + ('a' - 'A')); }
        if (byte != lowercase[i]) { return false; }
    }
    return true;
}

bool json_number_is_integer(std::string_view number) {
    std::size_t pos = number.starts_with('-') ? 1 : 0;
    if (pos >= number.size()) { return false; }

    const std::size_t integer_begin = pos;
    while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
    const std::size_t integer_end = pos;

    std::size_t fraction_begin = pos;
    std::size_t fraction_end   = pos;
    if (pos < number.size() && number[pos] == '.') {
        fraction_begin = ++pos;
        while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
        fraction_end = pos;
    }

    bool exponent_negative     = false;
    std::size_t exponent_value = 0;
    if (pos < number.size() && (number[pos] == 'e' || number[pos] == 'E')) {
        ++pos;
        if (pos < number.size() && (number[pos] == '+' || number[pos] == '-')) {
            exponent_negative = number[pos] == '-';
            ++pos;
        }
        const std::size_t cap = number.size();
        while (pos < number.size() && is_ascii_digit(number[pos])) {
            const std::size_t digit = static_cast<std::size_t>(number[pos] - '0');
            if (exponent_value != cap) {
                if (exponent_value > cap / 10 || (exponent_value == cap / 10 && digit > cap % 10)) {
                    exponent_value = cap;
                } else {
                    exponent_value = exponent_value * 10 + digit;
                }
            }
            ++pos;
        }
    }
    if (integer_begin == integer_end || pos != number.size()) { return false; }

    bool coefficient_is_zero   = true;
    std::size_t trailing_zeros = 0;
    const auto observe_digit   = [&](char digit) {
        if (digit == '0') {
            ++trailing_zeros;
        } else {
            coefficient_is_zero = false;
            trailing_zeros      = 0;
        }
    };
    for (std::size_t i = integer_begin; i < integer_end; ++i) { observe_digit(number[i]); }
    for (std::size_t i = fraction_begin; i < fraction_end; ++i) { observe_digit(number[i]); }
    if (coefficient_is_zero) { return true; }

    const std::size_t fraction_digits = fraction_end - fraction_begin;
    if (!exponent_negative) {
        if (exponent_value >= fraction_digits) { return true; }
        return fraction_digits - exponent_value <= trailing_zeros;
    }
    if (exponent_value > trailing_zeros) { return false; }
    return fraction_digits <= trailing_zeros - exponent_value;
}

bool embeddable_json(std::string_view value) {
    // The standalone reader treats NUL as EOF and skips a leading UTF-8 BOM.
    // These bytes would invalidate the surrounding argument object.
    return !value.empty() && !value.starts_with("\xef\xbb\xbf") &&
           value.find('\0') == std::string_view::npos && Json::accept(value.begin(), value.end());
}

bool classify_json_value(std::string_view value, JsonValueKind& kind) {
    if (!embeddable_json(value)) { return false; }
    switch (value.front()) {
    case 'n':
        kind = JsonValueKind::Null;
        return true;
    case 't':
    case 'f':
        kind = JsonValueKind::Boolean;
        return true;
    case '"':
        kind = JsonValueKind::String;
        return true;
    case '{':
        kind = JsonValueKind::Object;
        return true;
    case '[':
        kind = JsonValueKind::Array;
        return true;
    default:
        if (value.front() == '-' || is_ascii_digit(value.front())) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    }
}

bool admits_value(TypeSet types, JsonValueKind kind) {
    switch (kind) {
    case JsonValueKind::Null:
        return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean:
        return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number:
        return admits_type(types, SchemaType::Number);
    case JsonValueKind::String:
        return admits_type(types, SchemaType::String);
    case JsonValueKind::Object:
        return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array:
        return admits_type(types, SchemaType::Array);
    }
    return false;
}

std::string encode_json_string(std::string_view value) {
    return Json(std::string(value)).dump(-1, ' ', false, Json::error_handler_t::replace);
}

// Qwen sometimes emits flat Python literals. Only accept unescaped single-quoted
// strings, with JSON numbers also allowed as dictionary values.
bool consume_plain_string(std::string_view& value, std::string_view& item) {
    if (!value.starts_with('\'')) return false;
    const auto end = value.find('\'', 1);
    if (end == std::string_view::npos) return false;
    item = value.substr(1, end - 1);
    for (const unsigned char c : item) {
        if (c == '\\' || c < 0x20) return false;
    }
    value = trim_format_whitespace(value.substr(end + 1));
    return true;
}

std::string plain_collection(std::string_view value, const Contract::Parameter& parameter) {
    const bool object = parameter.types.bits == type_bit(SchemaType::Object);
    if (!object && parameter.policy != NormalizationPolicy::StringArray) return {};
    const char open = object ? '{' : '[';
    const char close = object ? '}' : ']';
    if (!value.starts_with(open) || !value.ends_with(close)) return {};
    value = trim_format_whitespace(value.substr(1, value.size() - 2));
    std::unordered_set<std::string_view> names;
    std::string result(1, open);
    for (;;) {
        std::string_view item;
        if (object) {
            if (!consume_plain_string(value, item) || !value.starts_with(':') ||
                !names.insert(item).second) return {};
            result += encode_json_string(item);
            result.push_back(':');
            value = trim_format_whitespace(value.substr(1));
        }
        if (object && !value.starts_with('\'')) {
            const auto number = value.substr(0, value.find_first_not_of("-+.0123456789eE"));
            if (!Json::accept(number.begin(), number.end())) return {};
            result.append(number);
            value = trim_format_whitespace(value.substr(number.size()));
        } else {
            if (!consume_plain_string(value, item)) return {};
            result += encode_json_string(item);
        }
        if (value.empty()) {
            result.push_back(close);
            return result;
        }
        if (!value.starts_with(',')) return {};
        result.push_back(',');
        value = trim_format_whitespace(value.substr(1));
    }
}

NormalizedParameter normalize_declared_parameter(std::string_view encoded_value,
                                                   const Contract::Parameter& parameter) {
    const auto types = parameter.types;
    const std::string_view framed = remove_parameter_framing_newlines(encoded_value);
    const bool admits_string      = admits_type(types, SchemaType::String);
    const bool admits_non_string  = (types.bits & ~type_bit(SchemaType::String)) != 0;

    // Pure string parameter: preserve raw text verbatim (escaped as JSON string).
    if (admits_string && !admits_non_string) {
        return {.json_value = encode_json_string(framed)};
    }

    const std::string_view value = trim_format_whitespace(framed);
    if (value.empty()) {
        if (admits_string) { return {.json_value = "\"\""}; }
        return {.disposition = ParameterNormalization::Omitted};
    }

    JsonValueKind kind;
    if (classify_json_value(value, kind)) {
        if (admits_value(types, kind)) {
            // For union types like ["string", "null"] or ["string", "integer"], honor non-string
            // JSON literals when valid; for quoted JSON string literals on a union type, keep the
            // raw framed text unless it is already a clean JSON string.
            if (kind != JsonValueKind::String) {
                return {.disposition = ParameterNormalization::Emitted,
                        .json_value  = std::string(value)};
            }
            if (admits_string) {
                return {.disposition = ParameterNormalization::Emitted,
                        .json_value  = encode_json_string(framed)};
            }
        }
        if (admits_string) {
            return {.disposition = ParameterNormalization::Emitted,
                    .json_value  = encode_json_string(framed)};
        }
        return {.disposition = ParameterNormalization::SchemaMismatch,
                .json_value  = std::string(value)};
    }

    if (auto json = plain_collection(value, parameter); !json.empty()) {
        return {.json_value = std::move(json)};
    }
    if (admits_type(types, SchemaType::Boolean)) {
        if (ascii_case_equal(value, "true")) { return {.json_value = "true"}; }
        if (ascii_case_equal(value, "false")) { return {.json_value = "false"}; }
    }
    if (admits_type(types, SchemaType::Null) && ascii_case_equal(value, "none")) {
        return {.json_value = "null"};
    }
    if (admits_string) {
        return {.disposition = ParameterNormalization::Emitted,
                .json_value  = encode_json_string(framed)};
    }
    return {.disposition = ParameterNormalization::SchemaMismatch,
            .json_value  = encode_json_string(framed)};
}

NormalizedParameter normalize_parameter(std::string_view encoded_value,
                                        const Contract::Parameter* parameter) {
    if (parameter != nullptr && parameter->policy != NormalizationPolicy::Legacy) {
        return normalize_declared_parameter(encoded_value, *parameter);
    }

    const std::string_view value = trim_format_whitespace(encoded_value);
    if (embeddable_json(value)) { return {.json_value = std::string(value)}; }
    return {.json_value = encode_json_string(value)};
}

// A complete tool example can be data. Crossing a real function boundary
// while searching for a lost parameter delimiter would splice calls together.
bool balanced_tool_frames(std::string_view value) {
    std::size_t depth = 0;
    for (auto pos = value.find('<'); pos != std::string_view::npos; pos = value.find('<', pos + 1)) {
        if (starts_with_at(value, pos, kToolOpen)) {
            auto next = pos + kToolOpen.size();
            skip_format_whitespace(value, next);
            if (starts_with_at(value, next, kFunctionOpen)) ++depth;
        } else if (starts_with_at(value, pos, kFunctionClose)) {
            auto next = pos + kFunctionClose.size();
            skip_format_whitespace(value, next);
            if (depth == 0 && starts_with_at(value, next, kFunctionOpen)) return false;
            if (starts_with_at(value, next, kToolClose)) {
                if (depth == 0) return false;
                --depth;
            }
        }
    }
    return depth == 0;
}

class QwenToolRegionParser {
public:
    QwenToolRegionParser(std::string_view text, std::size_t max_name_length,
                         const Contract& contract, bool allow_final_eos)
        : text_(text), max_name_length_(max_name_length), contract_(contract),
          allow_final_eos_(allow_final_eos) {}

    FallbackReason parse(std::vector<RawToolCall>& calls) const {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (pos == text_.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            if (!starts_with_at(text_, pos, kToolOpen)) {
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }

            const FallbackReason failure = parse_tool_call(pos, calls);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

private:
    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    FallbackReason parse_tool_call(std::size_t& pos, std::vector<RawToolCall>& calls) const {
        if (!consume(pos, kToolOpen)) { return FallbackReason::MalformedStructure; }
        skip_format_whitespace(text_, pos);

        // Support one or more <function=...> blocks inside a single <tool_call>...</tool_call>
        // container (parallel multi-tool calls).
        std::size_t parsed_in_block = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            // Qwen can end a parallel reply after the final complete function.
            // Require at least one preceding, fully framed block.
            if (consume(pos, kToolClose) ||
                (allow_final_eos_ && pos == text_.size() && calls.size() > parsed_in_block)) {
                return parsed_in_block > 0 ? FallbackReason::None
                                           : FallbackReason::MalformedStructure;
            }
            RawToolCall call;
            const FallbackReason failure = parse_function(pos, call);
            if (failure != FallbackReason::None) { return failure; }
            calls.push_back(std::move(call));
            ++parsed_in_block;
        }
    }

    FallbackReason parse_function(std::size_t& pos, RawToolCall& call) const {
        if (!consume(pos, kFunctionOpen)) { return FallbackReason::MalformedStructure; }
        const std::size_t name_begin = pos;
        const std::size_t name_end   = text_.find('>', name_begin);
        if (name_end == std::string_view::npos || name_end == name_begin) {
            return FallbackReason::InvalidToolName;
        }
        call.name = text_.substr(name_begin, name_end - name_begin);
        if (!valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        if (contract_.enforce_declared_names &&
            find_tool_contract(contract_, call.name) == nullptr) {
            return FallbackReason::UndeclaredTool;
        }
        pos = name_end + 1;

        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, kFunctionClose)) { return FallbackReason::None; }
            const FallbackReason failure = parse_parameter(pos, call);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

    FallbackReason parse_parameter(std::size_t& pos, RawToolCall& call) const {
        if (!consume(pos, kParamOpen)) { return FallbackReason::MalformedStructure; }
        const std::size_t name_begin = pos;
        const std::size_t name_end   = text_.find('>', name_begin);
        if (name_end == std::string_view::npos || name_end == name_begin) {
            return FallbackReason::MalformedStructure;
        }
        const std::string_view name = text_.substr(name_begin, name_end - name_begin);
        if (name.find_first_of("<\r\n") != std::string_view::npos) {
            return FallbackReason::MalformedStructure;
        }
        if (std::any_of(call.parameters.begin(), call.parameters.end(),
                        [&](const RawParameter& existing) { return existing.name == name; })) {
            return FallbackReason::DuplicateParameter;
        }

        const std::size_t value_begin = name_end + 1;
        std::size_t value_end         = 0;
        if (!find_parameter_close(value_begin, value_end)) {
            return FallbackReason::MalformedStructure;
        }
        const auto value = text_.substr(value_begin, value_end - value_begin);
        if (allow_final_eos_) {
            // Recover only simple payloads. Extra markup or interior line
            // breaks could be another call or a missing sibling delimiter.
            const auto body = remove_parameter_framing_newlines(value);
            if (body.find_first_of("<\r\n") != std::string_view::npos) {
                return FallbackReason::MalformedStructure;
            }
        } else if (!balanced_tool_frames(value)) {
            return FallbackReason::MalformedStructure;
        }
        call.parameters.push_back(RawParameter{.name = name, .value = value});
        pos = value_end + kParamClose.size();
        return FallbackReason::None;
    }

    bool find_parameter_open_before(std::size_t scan, std::size_t limit,
                                    std::size_t& open_end) const {
        std::size_t candidate = text_.find(kParamOpen, scan);
        while (candidate != std::string_view::npos && candidate < limit) {
            const std::size_t name_begin = candidate + kParamOpen.size();
            const std::size_t name_end   = text_.find('>', name_begin);
            if (name_end != std::string_view::npos && name_end < limit && name_end != name_begin) {
                open_end = name_end + 1;
                return true;
            }
            candidate = text_.find(kParamOpen, candidate + 1);
        }
        return false;
    }

    bool find_parameter_close(std::size_t value_begin, std::size_t& value_end) const {
        std::size_t depth = 1;
        std::size_t scan  = value_begin;
        for (;;) {
            const std::size_t close = text_.find(kParamClose, scan);
            if (close == std::string_view::npos) { break; }

            std::size_t nested_open_end = 0;
            if (find_parameter_open_before(scan, close, nested_open_end)) {
                ++depth;
                scan = nested_open_end;
                continue;
            }

            --depth;
            if (depth == 0) {
                value_end = close;
                // Code and JSON can contain a quoted "</parameter>". In a
                // newline-framed argument, accept it only if the next markup
                // leads directly to a separate closing line.
                const auto quoted = [&](std::size_t tag) {
                    const auto after = tag + kParamClose.size();
                    if (tag == value_begin || after == text_.size()) return false;
                    const char c = text_[tag - 1];
                    return (c == '"' || c == '\'') && text_[after] == c;
                };
                if (quoted(close) && (starts_with_at(text_, value_begin, "\n") ||
                                      starts_with_at(text_, value_begin, "\r\n"))) {
                    do {
                        value_end = text_.find('<', value_end + kParamClose.size());
                        if (!starts_with_at(text_, value_end, kParamClose)) return false;
                    } while (quoted(value_end));
                    return text_[value_end - 1] == '\n';
                }
                return true;
            }
            scan = close + kParamClose.size();
        }
        if (allow_final_eos_) return false;
        std::size_t fallback_scan = value_begin;
        for (;;) {
            const std::size_t close = text_.find(kParamClose, fallback_scan);
            if (close == std::string_view::npos) { return false; }
            std::size_t after = close + kParamClose.size();
            skip_format_whitespace(text_, after);
            if (starts_with_at(text_, after, kParamOpen) ||
                starts_with_at(text_, after, kFunctionClose)) {
                // A quoted opener in code may have no matching close. A real
                // sibling argument must never be swallowed by this fallback.
                for (auto open = text_.find(kParamOpen, value_begin); open < close;
                     open = text_.find(kParamOpen, open + kParamOpen.size())) {
                    if (open == value_begin ||
                        (text_[open - 1] != '"' && text_[open - 1] != '\'')) return false;
                }
                value_end = close;
                return true;
            }
            fallback_scan = close + kParamClose.size();
        }
    }

    std::string_view text_;
    std::size_t max_name_length_;
    const Contract& contract_;
    bool allow_final_eos_;
};

GeneratedToolCall normalize_raw_tool_call(const RawToolCall& raw, const Contract& contract,
                                          ToolCallParseDiagnostics& diagnostics) {
    const Contract::Tool* tool = find_tool_contract(contract, raw.name);
    if (tool != nullptr && !tool->unambiguous) { tool = nullptr; }

    std::string arguments = "{";
    bool first            = true;
    for (const RawParameter& raw_parameter : raw.parameters) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, raw_parameter.name);
        NormalizedParameter normalized = normalize_parameter(raw_parameter.value, parameter);
        if (tool != nullptr && parameter == nullptr) {
            normalized.disposition = ParameterNormalization::SchemaMismatch;
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++diagnostics.empty_arguments_omitted;
            continue;
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch) {
            ++diagnostics.schema_mismatch_arguments;
        }

        if (!first) { arguments.push_back(','); }
        first = false;
        arguments += encode_json_string(raw_parameter.name);
        arguments.push_back(':');
        arguments += normalized.json_value;
    }
    arguments.push_back('}');

    return GeneratedToolCall{.name = std::string(raw.name), .arguments_json = std::move(arguments)};
}

ParsedToolCallOutput fallback(const std::string& text, ToolCallParseDiagnostics diagnostics = {}) {
    ParsedToolCallOutput out;
    out.content     = text;
    out.diagnostics = diagnostics;
    return out;
}

} // namespace

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled) {
    if (!enabled) { return {}; }
    auto contract                    = std::make_shared<ToolCallOutputContract>();
    contract->enforce_declared_names = true;
    contract->tools.reserve(tool_jsons.size());
    for (const std::string& tool_json : tool_jsons) {
        const Json definition = Json::parse(tool_json, nullptr, false);
        if (!definition.is_discarded()) { append_tool_contract(*contract, definition); }
    }
    return contract;
}

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolCallOutputContract& contract,
                                                 bool model_eos) {
    std::size_t search_pos = text.find(kToolOpen);
    if (search_pos == std::string::npos) { return fallback(text); }
    // Keep a damaged parallel reply literal. A space separates prose such as
    // "x<t " or "</ " from the call, but cannot repair a truncated frame.
    const auto prefix_text = std::string_view(text).substr(0, search_pos);
    const auto lead = trim_format_whitespace(prefix_text);
    if (const auto lt = lead.rfind('<'); lt != std::string_view::npos) {
        const auto tag = lead.substr(lt);
        const bool fragment = tag.size() == 2 && !prefix_text.ends_with(tag);
        if (tag.size() > 1 && !fragment &&
            std::any_of(kFrameMarkers.begin(), kFrameMarkers.end(),
                        [&](auto marker) { return marker.starts_with(tag); })) {
            return fallback(text, {.marker_seen = true,
                                   .fallback_reason = FallbackReason::MalformedStructure});
        }
    }

    FallbackReason first_failure = FallbackReason::None;
    while (search_pos != std::string::npos) {
        std::vector<RawToolCall> raw_calls;
        const std::string_view tool_region = std::string_view(text).substr(search_pos);
        const bool allow_final_eos = model_eos && first_failure == FallbackReason::None &&
            lead.empty() && trim_format_whitespace(tool_region).ends_with(kFunctionClose);
        const QwenToolRegionParser parser(tool_region, max_tool_name_length, contract, allow_final_eos);
        const FallbackReason failure = parser.parse(raw_calls);
        if (failure == FallbackReason::None) {
            ParsedToolCallOutput out;
            // Drop consecutive duplicate openers only once the entire suffix
            // parses. A quoted or separately mentioned tag is still prose.
            auto prefix = std::string_view(text).substr(0, search_pos);
            while (prefix.ends_with(kToolOpen)) prefix.remove_suffix(kToolOpen.size());
            out.content = rtrim_format_whitespace(prefix);
            out.diagnostics.marker_seen = true;
            out.tool_calls.reserve(raw_calls.size());
            for (const RawToolCall& raw : raw_calls) {
                out.tool_calls.push_back(normalize_raw_tool_call(raw, contract, out.diagnostics));
            }
            if (allow_final_eos && (out.diagnostics.schema_mismatch_arguments != 0 ||
                                    out.diagnostics.empty_arguments_omitted != 0)) {
                return fallback(text, {.marker_seen = true,
                                       .fallback_reason = FallbackReason::MalformedStructure});
            }
            out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
            out.is_tool_call_response             = true;
            return out;
        }
        if (first_failure == FallbackReason::None) { first_failure = failure; }
        // Retry a prose mention or a duplicate opener, never an action inside
        // a damaged call. That suffix might be the example in its argument.
        const auto begin = search_pos + kToolOpen.size();
        const auto next = text.find(kToolOpen, begin);
        if (next == std::string::npos) break;
        const auto prefix = trim_format_whitespace(std::string_view(text).substr(begin, next - begin));
        if (prefix.find(kParamOpen) != std::string_view::npos ||
            prefix.find(kParamClose) != std::string_view::npos ||
            prefix.find(kFunctionClose) != std::string_view::npos ||
            prefix.find(kToolClose) != std::string_view::npos ||
            (prefix.starts_with(kFunctionOpen) && failure != FallbackReason::UndeclaredTool)) break;
        search_pos = next;
    }

    ToolCallParseDiagnostics diag;
    diag.marker_seen     = true;
    diag.fallback_reason = first_failure;
    return fallback(text, diag);
}

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length)
    : contract_(std::move(contract)), max_tool_name_length_(max_tool_name_length) {}

std::string ToolCallOutputDecoder::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    if (saw_tool_marker_) {
        tool_region_.append(text);
        return {};
    }

    std::string visible;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char byte = text[index];
        if (!marker_prefix_.empty()) {
            // Keep partial markup and orphan closers with the pending whitespace
            // until the next byte distinguishes prose from a damaged frame.
            std::string_view match;
            for (const auto tag : kFrameMarkers) {
                if (marker_prefix_.size() < tag.size() && tag.starts_with(marker_prefix_) &&
                    tag[marker_prefix_.size()] == byte) {
                    match = tag;
                    break;
                }
            }
            if (!match.empty()) {
                marker_prefix_ = match.substr(0, marker_prefix_.size() + 1);
                if (marker_prefix_ == kToolOpen) {
                    tool_region_ = std::move(pending_text_);
                    pending_text_.clear();
                    tool_region_.append(kToolOpen);
                    tool_region_.append(text.substr(index + 1));
                    marker_prefix_   = {};
                    saw_tool_marker_ = true;
                    break;
                }
                if (marker_prefix_ == match) {
                    pending_text_.append(marker_prefix_);
                    marker_prefix_ = {};
                }
                continue;
            }
            pending_text_.append(marker_prefix_);
            // Whitespace resolves "<", "<t" and "</" as prose. A longer
            // truncated frame still has to veto an adjacent tool call.
            if (marker_prefix_.size() <= 2 && is_format_whitespace(byte)) {
                visible.append(pending_text_);
                pending_text_.clear();
            }
            marker_prefix_ = {};
        }

        if (byte == kToolOpen.front()) {
            marker_prefix_ = kToolOpen.substr(0, 1);
        } else if (is_format_whitespace(byte)) {
            pending_text_.push_back(byte);
        } else {
            visible.append(pending_text_);
            pending_text_.clear();
            visible.push_back(byte);
        }
    }
    published_content_ |= !visible.empty();
    return visible;
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish(bool model_eos) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }

    auto parsed = parse_qwen_tool_call_output(tool_region_, max_tool_name_length_, *contract_,
                                              model_eos && !published_content_);
    if (saw_tool_marker_ && parsed.is_tool_call_response) {
        pending_text_.clear();
        tool_region_.clear();
        marker_prefix_ = {};
        return Terminal{.content     = std::move(parsed.content),
                        .tool_calls  = std::move(parsed.tool_calls),
                        .diagnostics = parsed.diagnostics};
    }

    std::string tail = std::move(pending_text_);
    tail.append(marker_prefix_);
    marker_prefix_ = {};
    tail += tool_region_;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = parsed.diagnostics};
}

} // namespace qwengine::text
