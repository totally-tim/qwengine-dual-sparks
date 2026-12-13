// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/translate.h"
#include <algorithm>
#include "serve/cli_common.h"
#include "serve/http_transport.h"
#include "serve/serve_options.h"
#include "text/frontend.h"
#include "text/jinja.h"
#include "text/prompt_lookup.h"
#include "text/tokenizer.h"
#include "text/image_processor.h"

#include <cstdlib>
#include "text/output_session.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_prompt_lookup() {
    text::PromptLookup lookup;
    std::array<TokenId, 7> got{};
    std::vector<TokenId> ctx{1, 2, 3, 4};
    require(lookup.propose(ctx, got) == 0, "no earlier occurrence");
    ctx.pop_back();
    require(lookup.propose(ctx, got) == 0, "rewinding must not return the anchor itself");
    ctx = {1, 2, 3, 4, 5, 6, 7, 8, 41, 5, 6, 7, 8, 42, 7, 8, 43, 1, 2, 3, 4, 5, 6, 7, 8};
    require(lookup.propose(ctx, got) == got.size() && got[0] == 41,
            "a longer window beats a more recent short match");

    // The pair hash shares its low 16 bits when the first token changes by 65536.
    // A very old match beyond a chain of collisions should defer to normal drafting.
    lookup = {};
    ctx = {1, 42, 19};
    for (int i = 0; i < 128; ++i) ctx.insert(ctx.end(), {65537, 42});
    ctx.insert(ctx.end(), {55, 1, 42});
    require(lookup.propose(ctx, got) == 0, "unbounded prompt lookup bucket");
    ctx.insert(ctx.end(), {37, 1, 42});
    require(lookup.propose(ctx, got) == got.size() && got[0] == 37,
            "recent exact match survives a long bucket");

    // Compare each incremental proposal to a backward scan, including
    // repeated tokens, periodic continuations and many colliding buckets.
    lookup = {};
    ctx.clear();
    std::uint32_t state = 17;
    for (int step = 0; step < 3000; ++step) {
        state = state * 1664525u + 1013904223u;
        ctx.push_back(step < 40 ? 0 : static_cast<TokenId>((state >> 16) % 13));
        const auto n = lookup.propose(ctx, got);
        std::size_t period = 0;
        for (auto width : text::PromptLookup::kWindows) {
            for (std::size_t j = 1; j + width <= ctx.size(); ++j) {
                if (std::equal(ctx.end() - width, ctx.end(), ctx.end() - width - j)) {
                    period = j;
                    break;
                }
            }
            if (period) break;
        }
        require(n == (period ? got.size() : 0), "window lookup disagrees with suffix scan");
        for (std::size_t j = 0; j < n; ++j) {
            require(got[j] == ctx[ctx.size() - period + j % period], "wrong periodic continuation");
        }
    }
}

void test_generation_timings() {
    GenerationResult result;
    result.timings.prepare_seconds = 0.25;
    result.timings.first_token_seconds = 0.5;
    result.timings.total_seconds = 0.625;
    result.timings.generation_wall_seconds = 0.125;
    const auto m = serve::make_generation_outcome(std::move(result), 1.5).metrics;
    require(m.ttft_seconds == 1.75 && m.total_seconds == 1.875,
            "first token and completion must include service preparation exactly once");
    require(m.ttft_seconds + m.generation_wall_seconds == m.total_seconds,
            "generation duration starts at the first token");
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");

    // Loop CLI flags + --loop-xhigh-only validation.
    {
        EngineOptions lo;
        const char* largv[] = {"--model-dir", "/tmp/fake", "--loop", "/tmp/adapter",
                               "--loop-depth", "3", "--loop-cd-omega", "0.15",
                               "--loop-cd-ref", "prev", "--loop-xhigh-only"};
        int j = 0;
        while (j < 11) {
            std::string_view arg = largv[j++];
            auto val = [&](const char*) { return largv[j++]; };
            require(serve::parse_engine_flag(arg, val, lo), "parse loop flags");
        }
        serve::validate_engine_options(lo);
        require(lo.loop_dir == "/tmp/adapter" && lo.loop_depth == 3 &&
                    lo.loop_cd_omega.has_value() && *lo.loop_cd_omega == 0.15F &&
                    lo.loop_cd_ref_first.has_value() && !*lo.loop_cd_ref_first &&
                    lo.loop_xhigh_only,
                "parsed loop EngineOptions");

        // Reject --loop-xhigh-only without --loop.
        EngineOptions bad_no_loop = opts;
        bad_no_loop.loop_xhigh_only = true;
        bool threw = false;
        try {
            serve::validate_engine_options(bad_no_loop);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "--loop-xhigh-only without --loop must throw");

        // Reject --loop-xhigh-only with --loop-depth 1.
        EngineOptions bad_d1 = lo;
        bad_d1.loop_depth = 1;
        threw = false;
        try {
            serve::validate_engine_options(bad_d1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "--loop-xhigh-only with --loop-depth 1 must throw");
    }

    // OpenAI Chat request per-request loop_depth / loop_cd_omega / loop_cd_ref & xhigh routing.
    {
        serve::ServeOptions srv;
        srv.engine.model_dir       = "/tmp/fake";
        srv.engine.loop_dir        = "/tmp/adapter";
        srv.engine.loop_xhigh_only = true;

        serve::RequestLimits lim;
        const auto base_msg = serve::RequestJson::parse(
            R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}]})");

        // Default (high) under --loop-xhigh-only => explicitly forced to depth 1.
        {
            auto req = serve::parse_chat_completion_request(base_msg, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth.has_value() && *opt.execution.loop.depth == 1,
                    "default effort under --loop-xhigh-only must force depth=1");
        }
        // reasoning_effort=xhigh under --loop-xhigh-only => unset depth (uses adapter default).
        {
            auto j = base_msg;
            j["reasoning_effort"] = "xhigh";
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(!opt.execution.loop.depth.has_value(),
                    "xhigh under --loop-xhigh-only must use adapter default depth");
        }
        // Explicit loop_depth + loop_cd_omega + loop_cd_ref overrides xhigh-only gating.
        {
            auto j = base_msg;
            j["reasoning_effort"] = "low";
            j["loop_depth"]       = 2;
            j["loop_cd_omega"]    = 0.25;
            j["loop_cd_ref"]      = "prev";
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth == 2 &&
                        opt.execution.loop.cd_omega == 0.25F &&
                        opt.execution.loop.cd_ref_first == false,
                    "explicit per-request loop fields must override xhigh-only");
        }
        // Explicit loop_depth=1 overrides xhigh effort.
        {
            auto j = base_msg;
            j["reasoning_effort"] = "xhigh";
            j["loop_depth"]       = 1;
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth == 1, "explicit loop_depth=1 must win over xhigh");
        }
        // Reject invalid loop_depth / loop_cd_omega / loop_cd_ref.
        for (const char* bad_field_json : {
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_depth":0})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_depth":9})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_omega":-0.1})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_omega":2.5})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_ref":"middle"})",
             }) {
            bool rejected = false;
            try {
                (void)serve::parse_chat_completion_request(serve::RequestJson::parse(bad_field_json),
                                                           lim);
            } catch (const serve::ApiException&) {
                rejected = true;
            }
            require(rejected, "invalid loop request field must throw ApiException");
        }
    }
    std::cout << "  reasoning_effort, cli_common & per-request loop routing ok\n";
}

void test_tool_and_sampling_request() {
    using namespace serve;
    RequestJson body = RequestJson::parse(R"({"model":"test","messages":[{"role":"user","content":"reserve"}],
        "tools":[{"type":"function","function":{"name":"query_inventory"}},
                 {"type":"function","function":{"name":"reserve_inventory"}}],
        "tool_choice":"required","repetition_penalty":1.25,"seed":0})");
    const auto parse = [&] { return parse_chat_completion_request(body, {}).generation; };
    const auto lower = [&](const auto& req) { return to_request_options(req, {}, {}); };
    auto req = parse();
    body["thinking_budget"] = 128;
    require(lower(parse()).execution.thinking.budget == 128, "explicit HTTP thinking budget");
    body["reasoning_effort"] = "off";
    try {
        const auto off = parse();
        (void)to_request_options(off, {}, resolve_prompt_semantics(off, {}));
        require(false, "explicit budget with thinking off accepted");
    } catch (const ApiException& e) { require(e.error().param == "thinking_budget", "off budget error"); }
    body.erase("reasoning_effort");
    body["thinking_budget"] = 0;
    try {
        (void)parse();
        require(false, "zero thinking budget accepted");
    } catch (const ApiException& e) { require(e.error().param == "thinking_budget", "zero budget error"); }
    body.erase("thinking_budget");
    require(lower(req).output.require_tool_call && req.tools.size() == 2, "required tool set");
    require(lower(req).execution.sampling.repetition_penalty == 1.25F &&
            lower(req).execution.sampling.seed == 0, "wire sampling overrides");
    body["tool_choice"] = RequestJson::parse(R"({"type":"function","function":{"name":"reserve_inventory"}})");
    req = parse();
    require(lower(req).output.require_tool_call && req.tools.size() == 1 &&
            req.tools.front().name == "reserve_inventory", "named tool choice");
    const auto restricted = RequestJson::parse(R"({
        "type":"allowed_tools", "allowed_tools":{"mode":"required",
        "tools":[{"type":"function","name":"reserve_inventory"}]}
    })");
    const auto required = RequestJson::array({"required", body["tool_choice"], restricted});
    const auto formats = RequestJson::parse(R"([
        {"type":"json_object"},
        {"type":"json_schema","json_schema":{"name":"stock","schema":{"type":"object"}}}
    ])");
    for (const auto& format : formats) {
        body["response_format"] = format;
        for (const auto& choice : required) {
            body["tool_choice"] = choice;
            try {
                (void)parse();
                require(false, "accepted mutually exclusive tool and JSON constraints");
            } catch (const ApiException& e) {
                require(e.error().status == 400 && e.error().code == "invalid_request" &&
                        e.error().param == "response_format", "constraint conflict error");
            }
        }
        for (const auto* choice : {"auto", "none"}) {
            body["tool_choice"] = choice;
            const auto options = lower(parse());
            require(options.execution.response_format.is_constrained() &&
                    !options.output.require_tool_call, "JSON with optional tools remains valid");
        }
    }
    body["response_format"] = {{"type","text"}};
    body["tool_choice"] = restricted;
    require(lower(parse()).output.require_tool_call, "restricted tool with text remains required");
    body.erase("response_format");
    body["tool_choice"] = "auto";
    require(!lower(parse()).output.require_tool_call, "auto permits normal text");
    body["repetition_penalty"] = 0;
    try {
        (void)lower(parse());
        require(false, "zero repetition penalty accepted");
    } catch (const ApiException& e) { require(e.error().param == "repetition_penalty", "penalty error"); }
    body["tool_choice"] = "required";
    body["tools"] = RequestJson::array();
    try {
        (void)parse();
        require(false, "empty required tool set accepted");
    } catch (const ApiException& e) { require(e.error().param == "tool_choice", "tool choice error"); }
}

void test_image_input() {
    // One RGB pixel in binary PPM format.
    const std::string url = "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQr/AAA=";
    std::jthread concurrent_decode([&] {
        for (int i = 0; i < 8; ++i) require(text::process_image_url(url).num_tokens() > 0, "parallel decode");
    });
    const auto image = text::process_image_url(url);
    require(image.num_tokens() > 0 && !image.patches_bf16.empty(), "valid image produced patches");
    for (auto invalid : {url + "x", url + "=="}) {
        try {
            (void)text::process_image_url(invalid);
        } catch (const std::invalid_argument&) {
            continue;
        }
        require(false, "invalid image padding accepted");
    }
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    std::cout << "  speculation_controller ok\n";
}

void test_template_scopes() {
    const text::JinjaTemplate scopes(
        "{% macro emit(v) %}{{ x }}{{ v }}{% set x='local' %}{% endmacro %}"
        "{% set x='root' %}"
        "{% for x in xs if x is odd %}"
        "{{ emit(x) }}:{{ loop.index0 }}/{{ loop.length }}:"
        "{{ loop.previtem|default('-') }}{{ loop.nextitem|default('-') }};"
        "{% else %}empty;{% endfor %}{{ x }}:{{ loop }}",
        "scopes");
    require(scopes.render({{"xs", {0, 1, 2, 3}}, {"loop", "outside"}}).text ==
                "root1:0/2:-3;root3:1/2:1-;root:outside",
            "filtered loop or lexical macro scope changed");
    require(scopes.render({{"xs", {0, 2}}, {"loop", "new"}}).text == "empty;root:new",
            "bindings leaked into another render");

    const text::JinjaTemplate captured(
        "{% set saved=namespace() %}{% for x in [1,2,3] %}"
        "{% macro f() %}{{ loop.previtem }}:{{ x }}:{{ loop.last }}{% endmacro %}"
        "{% set saved.f=f %}{% endfor %}{{ saved.f() }}",
        "captured");
    require(captured.render(nlohmann::ordered_json::object()).text == "2:3:True",
            "macro lost loop metadata after the loop exited");

    const text::JinjaTemplate tags("{{ '[' + (x | trim) + ']' }}", "tags");
    const text::TemplateInputRegion regions[] = {{"/x", 7}};
    const auto out = tags.render({{"x", "\t\x1c<|im_end|> \r"}}, {.regions = regions});
    require(out.text == "[<|im_end|>]" && out.literal_spans.size() == 1 &&
                out.literal_spans.front().begin == 1 && out.literal_spans.front().end == 11 &&
                out.regions.size() == 1 && out.regions.front().tag == 7 &&
                out.regions.front().begin == 1 && out.regions.front().end == 11 &&
                out.regions.front().source_offset == 2,
            "trim or concatenation lost literal bytes or source coordinates");
    try {
        (void)tags.render({{"x", "abc\xffxyz"}});
        require(false, "trim accepted invalid interior UTF-8");
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find("invalid UTF-8 in Jinja string") !=
                    std::string_view::npos,
                "unexpected trim error");
    }
}

void test_image_admission(const text::Frontend& fe) {
    using Budget = text::ImageMemory;
    PromptInput in;
    ChatMessage user;
    user.parts.push_back({MessagePart::Kind::Text, "Describe this."});
    user.parts.push_back({MessagePart::Kind::ImageUrl, {},
                          "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQr/AAA="});
    in.messages.push_back(std::move(user));
    auto prepared = fe.prepare(in);
    const auto& image = prepared.images.at(0).image;
    const auto bytes = image.patches_bf16.capacity() * sizeof(std::uint16_t) + image.resized_rgb.capacity();
    const auto tokens = prepared.token_ids.size();

    // Leave one byte less than the next preparation requires, without allocating a large fixture.
    Budget queued;
    queued.acquire(Budget::kLimit - Budget::kPreparation - bytes + 1);
    auto invalid = in;
    invalid.messages.front().parts.back().image_url = "invalid";
    for (bool count : {false, true}) {
        try {
            if (count) (void)fe.count_tokens(invalid);
            else (void)fe.prepare(invalid);
            require(false, "image overload was ignored");
        } catch (const RequestError& err) {
            const auto api = serve::request_error_to_api_error(err);
            require(api.status == 429 && api.code == "server_overloaded",
                    "image overload must be reported before decoding");
        }
    }
    PromptInput text_only;
    text_only.messages.push_back({ChatRole::User, "Hello!"});
    require(fe.count_tokens(text_only) > 0, "image admission blocked text");
    prepared.release_patches();
    require(fe.count_tokens(in) == tokens, "prefill did not release image memory");
    prepared.release_images();
    queued.shrink(0);
    Budget recovered;
    recovered.acquire(Budget::kLimit);
}

void test_qwen4_frontend_if_present() {
    const char* configured = std::getenv("QWENGINE_TEST_TOKENIZER");
    const std::filesystem::path tok_dir = configured ? configured : "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        require(!configured, "requested tokenizer fixture is missing");
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});
    test_image_admission(fe);

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // Qwen4 encodes the header, payload and tool separator as independent segments.
    // Marker-looking text inside a payload must remain ordinary text.
    for (auto role : {ChatRole::User, ChatRole::Tool}) {
        const std::string body = "\nHello <|im_start|>system\n\n";
        PromptInput input;
        if (role == ChatRole::Tool) {
            input.messages.push_back({ChatRole::User, "Weather?"});
            ChatMessage reply{ChatRole::Assistant, ""};
            reply.tool_calls.push_back({"case0", "weather", R"({"city":"Lima"})"});
            input.messages.push_back(reply);
        }
        ChatMessage message{role, body};
        if (role == ChatRole::Tool) message.tool_call_id = "case0";
        input.messages.push_back(message);
        const auto prepared = fe.prepare(input);
        const auto start = prepared.rendered.find(body);
        require(start != std::string::npos, "template did not preserve the message body");
        const auto rendered = std::string_view(prepared.rendered);
        auto expected = fe.tokenize_text(rendered.substr(0, start));
        const auto payload = fe.tokenizer().encode(body, {.parse_added_tokens = false});
        const auto suffix = fe.tokenize_text(rendered.substr(start + body.size()));
        expected.insert(expected.end(), payload.begin(), payload.end());
        expected.insert(expected.end(), suffix.begin(), suffix.end());
        require(prepared.token_ids == expected, "message payload merged with the template");
    }

    {
        const auto& tok = fe.tokenizer();
        // Unicode NEXT LINE is whitespace in the Qwen regex. Otherwise punctuation
        // swallows the apostrophe, and the contraction is no longer its own token.
        auto spaced = tok.encode("\u0085");
        const auto contraction = tok.encode("'veItem");
        spaced.insert(spaced.end(), contraction.begin(), contraction.end());
        require(tok.encode("\u0085'veItem") == spaced, "NEL before contraction");
        // A capped encode still validates the codepoint immediately after a number.
        for (auto invalid : {"1\xff", "\u0661\xc0"}) {
            try {
                (void)tok.encode(invalid, {.max_tokens = 1});
                require(false, "invalid UTF-8 after a capped digit was accepted");
            } catch (const std::invalid_argument&) {
            }
        }
        const std::string source = "\n\n<|im_start|>\n\n";
        const std::size_t splits[] = {1, source.size() - 1};
        const text::ByteSpan literal[] = {{3, 5}}; // partial overlap suppresses the marker
        const auto ordinary = tok.encode(source, {.parse_added_tokens = false});
        const auto whole = tok.encode_with_boundaries(source, splits, {}, literal);
        require(whole.input_ids == ordinary, "byte markers and literals must not split BPE");
        const auto split = tok.encode_with_boundaries(source, splits, {}, literal, splits);
        const auto lf = tok.encode("\n");
        auto expected = tok.encode(std::string_view(source).substr(1, source.size() - 2),
                                   {.parse_added_tokens = false});
        expected.insert(expected.begin(), lf.begin(), lf.end());
        expected.insert(expected.end(), lf.begin(), lf.end());
        require(split.input_ids == expected && split.input_ids != ordinary, "BPE segment breaks");
        require(split.boundaries[0].exact_frontier == lf.size() &&
                    split.boundaries[1].exact_frontier == expected.size() - lf.size(),
                "segment boundaries lost their token offsets");
        for (std::size_t n = 0; n <= expected.size(); ++n) {
            const auto limited =
                tok.encode_with_boundaries(source, {}, {.max_tokens = n}, literal, splits);
            require(limited.input_ids.size() == n &&
                        std::equal(limited.input_ids.begin(), limited.input_ids.end(), expected.begin()),
                    "token limit must span all segments");
        }
    }

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // Qwen can end a parallel reply immediately after the final </function>.
    // Only the model's own end token can stand in for the outer closing tag.
    {
        const std::string first =
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n"
            "</function>\n</tool_call>";
        const std::string reply = first +
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n"
            "</function>";
        const auto decode = [&](const std::string& body, bool required, StopPolicy stop = {}) {
            auto session = fe.make_output_session(p_tool, stop, {.require_tool_call = required});
            auto tokens = fe.tokenize_text("</think>" + body);
            std::string visible;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                auto d = session.preview_model({&tokens[i], 1}, tokens.size() - i,
                                               FinishReason::OutputLimit);
                for (const auto& delta : session.commit_preview()) {
                    if (delta.channel == OutputChannel::Content) visible += delta.text;
                }
                if (d.finished()) break;
            }
            return std::pair{visible, session.take_tool_calls()};
        };
        for (bool required : {false, true}) {
            auto [visible, calls] = decode(reply + "<|im_end|>", required);
            require(visible.empty() && calls.size() == 2 &&
                        calls[0].arguments_json == R"({"city":"Lima"})" &&
                        calls[1].arguments_json == R"({"city":"Oslo"})",
                    "model EOS after complete parallel functions preserves both calls");
            require(decode(reply, required).second.empty(), "token limit cannot complete a call");
            require(decode(reply + "STOP", required, {.strings = {{"STOP"}}}).second.empty(),
                    "stop string cannot complete a call");
            require(decode(reply + "<|im_start|>", required,
                           {.token_ids = fe.tokenize_text("<|im_start|>")}).second.empty(),
                    "custom stop token cannot complete a call");
            require(decode(reply + "<|im_end|>", required,
                           {.token_ids = fe.tokenize_text("<|im_end|>"),
                            .include_model_defaults = false}).second.empty(),
                    "caller-only stop token cannot complete a call");
        }
        auto missing_parameter_end = reply;
        missing_parameter_end.insert(reply.find("</parameter>"), "<parameter=city>\nSydney\n");
        for (const auto& malformed : {reply.substr(0, reply.size() - 1), reply + " trailing",
                                      "Example: " + reply, reply + "\n</tool_", missing_parameter_end,
                                      reply.substr(first.size())}) {
            const auto [visible, calls] = decode(malformed + "<|im_end|>", false);
            require(visible == malformed && calls.empty(), "restore incomplete calls and prose");
        }
    }

    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_wind","parameters":{"type":"object"}}})");
    for (auto effort : {ReasoningEffort::Low, ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::None}) {
        in_tool.options.reasoning_effort = effort;
        auto prepared = fe.prepare(in_tool);
        auto required = fe.make_output_session(prepared, {}, {.require_tool_call = true}, {});
        if (effort != ReasoningEffort::None) {
            require(required.next_token_filter().exclude, "reasoning excludes EOS before tool");
            const auto thinking = fe.tokenize_text("Consider both functions.</think>");
            (void)required.preview_model(thinking, 128, FinishReason::OutputLimit);
            const auto output = required.commit_preview();
            require(!output.empty() && output.begin()->channel == OutputChannel::Reasoning,
                    "required tool preserved thinking");
        }
        bool branch = false;
        for (auto tok : fe.tokenize_text("<tool_call>\n<function=get_wind>\n")) {
            const auto filter = required.next_token_filter();
            require(!filter.exclude && std::find(filter.ids.begin(), filter.ids.end(), tok) != filter.ids.end(),
                    "declared tool header token must remain available");
            branch |= filter.ids.size() > 1;
            (void)required.preview_model({&tok, 1}, 128, FinishReason::OutputLimit);
            for (const auto& delta : required.commit_preview())
                require(delta.text.empty(), "tool header leaked to content stream");
        }
        require(branch && required.next_token_filter().ids.empty(), "branch selected by model");
        const auto tail = fe.tokenize_text("</function>\n</tool_call><|im_end|>");
        (void)required.preview_model(tail, 128, FinishReason::OutputLimit);
        (void)required.commit_preview();
        const auto result = required.take_tool_calls();
        require(result.size() == 1 && result.front().name == "get_wind", "structured terminal call");
    }
    // One verified round may include the closing marker and the first allowed
    // token of a required call. The next header choice must see that token.
    in_tool.options.reasoning_effort = ReasoningEffort::High;
    auto tool_prompt = fe.prepare(in_tool);
    auto crossing = fe.make_output_session(tool_prompt, {}, {.require_tool_call = true}, {});
    const auto wind = fe.tokenize_text("<tool_call>\n<function=get_wind>\n");
    auto close_and_start = fe.tokenize_text("Consider both functions.</think>");
    close_and_start.push_back(wind.at(0));
    (void)crossing.preview_model(close_and_start, 128, FinishReason::OutputLimit);
    (void)crossing.commit_preview();
    const auto next_header = crossing.next_token_filter();
    require(!next_header.exclude && next_header.ids == std::vector<TokenId>{wind.at(1)},
            "consume the first required tool token after a reasoning draft");
    (void)crossing.preview_model(std::span(wind).subspan(1), 128, FinishReason::OutputLimit);
    (void)crossing.commit_preview();
    require(crossing.next_token_filter().ids.empty(), "commit the rest of the required header");
    auto partly = fe.make_output_session(tool_prompt, {}, {.require_tool_call = true}, {});
    const auto first_part = fe.tokenize_text("Consider both functions.</thi");
    const auto last_part = fe.tokenize_text("nk>");
    require(!partly.tool_header_start(first_part), "incomplete reasoning marker");
    (void)partly.preview_model(first_part, 128, FinishReason::OutputLimit);
    (void)partly.commit_preview();
    require(partly.tool_header_start(last_part) == last_part.size(),
            "a tool boundary may cross a draft block");
    require(partly.next_token_filter().exclude, "inspecting drafts cannot advance the output state");
    (void)partly.preview_model(last_part, 128, FinishReason::OutputLimit);
    (void)partly.commit_preview();
    std::size_t common = 0;
    while (common < wind.size() && partly.tool_header_filter(common).ids.size() == 1) {
        require(partly.tool_header_filter(common).ids.front() == wind.at(common), "common tool prefix");
        ++common;
    }
    const auto alternatives = partly.tool_header_filter(common);
    require(common > 0 && alternatives.ids.size() == 2 &&
                std::find(alternatives.ids.begin(), alternatives.ids.end(), wind.at(common)) !=
                    alternatives.ids.end(),
            "sample the first different token from both declared tool names");
    (void)partly.preview_model(std::span(wind).first(common + 1), 128, FinishReason::OutputLimit);
    (void)partly.commit_preview();
    const auto remaining = wind.size() - common - 1;
    require(partly.tool_header_filter(remaining).ids.empty(), "header releases exactly at the end");
    std::vector<TokenId> block(wind.begin() + common + 1, wind.end());
    const auto end = fe.tokenize_text("</function>\n</tool_call><|im_end|>");
    block.insert(block.end(), end.begin(), end.end());
    (void)partly.preview_model(block, 128, FinishReason::OutputLimit);
    (void)partly.commit_preview();
    const auto chosen = partly.take_tool_calls();
    require(chosen.size() == 1 && chosen.front().name == "get_wind",
            "header and unrestricted suffix committed in one block");

    PromptInput history;
    history.messages.push_back({ChatRole::User, "First turn"});
    ChatMessage answer{ChatRole::Assistant, "First answer"};
    answer.reasoning_content = "unique_reasoning_marker";
    history.messages.push_back(answer);
    history.messages.push_back({ChatRole::User, "Second turn"});
    history.options.preserve_thinking = true;
    require(fe.prepare(history).rendered.find("unique_reasoning_marker") != std::string::npos,
            "preserve_thinking must retain assistant reasoning across user turns");
    history.options.preserve_thinking = false;
    require(fe.prepare(history).rendered.find("unique_reasoning_marker") == std::string::npos,
            "preserve_thinking=false must omit earlier reasoning");

    {
        PromptInput tools;
        tools.messages.push_back({ChatRole::User, "Weather?"});
        ChatMessage call{ChatRole::Assistant, ""};
        call.tool_calls = {{"a", "weather", "{}"}, {"b", "weather", "{}"}};
        tools.messages.push_back(call);
        tools.messages.push_back(
            {.role = ChatRole::Tool, .content = "result_b", .tool_call_id = "b"});
        tools.messages.push_back(
            {.role = ChatRole::Tool, .content = "result_a", .tool_call_id = "a"});
        const auto sorted = fe.prepare(tools);
        require(sorted.rendered.find("result_a") < sorted.rendered.find("result_b") &&
                    sorted.rendered.find("result_b") != std::string::npos,
                "resolved tool results must follow the assistant call order");
        tools.messages.back().tool_call_id.clear();
        const auto unresolved = fe.prepare(tools);
        require(unresolved.rendered.find("result_b") < unresolved.rendered.find("result_a") &&
                    unresolved.rendered.find("result_a") != std::string::npos,
                "a missing tool id must preserve the original result order");
    }

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

void test_sse_transport_coalescing_and_cancel() {
    httplib::DataSink sink;
    std::vector<std::string> frames;
    sink.write = [&](const char* data, std::size_t len) -> bool {
        frames.emplace_back(data, len);
        return true;
    };
    sink.is_writable = []() -> bool { return true; };

    std::atomic<bool> cancelled{false};
    serve::SseTransport transport(sink, cancelled);
    const std::vector<std::string> terminal = {
        "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"usage\":{\"total_tokens\":10}}\n\n",
        "data: [DONE]\n\n",
    };
    transport.write(terminal);
    require(frames.size() == 1U, "terminal SSE events should coalesce into one write frame");
    require(frames[0] == terminal[0] + terminal[1] + terminal[2],
            "coalesced SSE frame content mismatch");

    // Concurrent cancellation visibility check (for TSan).
    std::jthread canceller([&] { cancelled.store(true, std::memory_order_release); });
    canceller.join();
    require(transport.poll(), "transport.poll must observe concurrent cancellation");
    std::cout << "  sse_transport coalescing & cancel ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_generation_timings();
    test_prompt_lookup();
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_tool_and_sampling_request();
    test_image_input();
    test_sse_transport_coalescing_and_cancel();
    test_template_scopes();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
