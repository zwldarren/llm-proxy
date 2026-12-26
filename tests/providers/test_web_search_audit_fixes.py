"""Regression tests for web search dialect, passthrough, interceptor, and usage fixes."""

from types import SimpleNamespace

import pytest

from llm_proxy.core.adapter import get_adapter
from llm_proxy.core.processing.base import RequestContext, ServiceDependencies
from llm_proxy.core.processing.stages.base import PipelineState
from llm_proxy.core.processing.stages.web_search import WebSearchStage
from llm_proxy.models import ConversionTier, InternalRequest, TextBlock
from llm_proxy.models.tools import (
    AnthropicWebSearchTool,
    FunctionTool,
    HostedTool,
    OpenAIWebSearchTool,
    UserLocation,
)
from llm_proxy.models.tools.openai_builtin import normalized_user_location
from llm_proxy.protocols.anthropic.handler import _strip_claude_cli_billing_header
from llm_proxy.protocols.registry import get_protocol_serializer
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.openai.components.response_parser import OpenAIResponseParser
from llm_proxy.serialization.providers import get_provider_serializer
from llm_proxy.serialization.usage import parse_usage
from llm_proxy.web_search.interceptor import WebSearchInterceptor
from llm_proxy.web_search.provider import WebSearchProvider, WebSearchResponse


class _StubSearchProvider(WebSearchProvider):
    async def search(self, query: str, **kwargs) -> WebSearchResponse:
        return WebSearchResponse(results=[], search_id="stub")

    async def close(self) -> None:
        pass


def _openai_chat_request(raw: dict) -> InternalRequest:
    req = get_protocol_serializer("openai").parse_request(raw)
    req._raw_protocol_data = raw
    req.metadata.protocol_name = "openai"
    return req


def _responses_request(raw: dict) -> InternalRequest:
    req = get_protocol_serializer("openresponses").parse_request(raw)
    req._raw_protocol_data = raw
    req.metadata.protocol_name = "openresponses"
    return req


class TestWireReuseBypassForWebSearch:
    """P1-1: OpenAI Chat clients must not bypass web search dialects via WIRE_REUSE."""

    @pytest.mark.parametrize(
        ("provider_type", "expected_check"),
        [
            ("qwen", lambda b: b.get("enable_search") is True and "tools" not in b),
            (
                "zai",
                lambda b: (
                    b.get("tools")
                    == [
                        {
                            "type": "web_search",
                            "web_search": {
                                "enable": True,
                                "search_engine": "search_pro_jina",
                                "search_result": True,
                            },
                        }
                    ]
                ),
            ),
            ("nanogpt", lambda b: b.get("web_search") == {"enabled": True} and "tools" not in b),
            ("openrouter", lambda b: b.get("tools") == [{"type": "openrouter:web_search"}]),
            ("deepseek", lambda b: "tools" not in b and "web_search" not in b),
        ],
    )
    def test_chat_web_search_tool_rebuilds_via_adapter(self, provider_type, expected_check):
        adapter = get_adapter(provider_type, api_key="test-key")
        raw = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "search news"}],
            "tools": [{"type": "web_search"}],
        }
        req = _openai_chat_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert req.conversion_tier == ConversionTier.FULL_CONVERSION
        assert expected_check(outbound.json_body)

    def test_qwen_web_search_options_rebuilds_to_enable_search(self):
        adapter = get_adapter("qwen", api_key="test-key")
        raw = {
            "model": "qwen-plus",
            "messages": [{"role": "user", "content": "hi"}],
            "web_search_options": {},
        }
        req = _openai_chat_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert outbound.json_body["enable_search"] is True
        assert "web_search_options" not in outbound.json_body

    @pytest.mark.parametrize("provider_type", ["deepseek", "minimax", "moonshot", "xai"])
    def test_unsupported_chat_providers_drop_web_search_options(self, provider_type):
        adapter = get_adapter(provider_type, api_key="test-key")
        raw = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "web_search_options": {"search_context_size": "low"},
        }
        req = _openai_chat_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert "web_search_options" not in outbound.json_body


class TestAnthropicToolProjection:
    """P1-2 & openai-compatible fallback."""

    def _anthropic_ws_request(self) -> InternalRequest:
        req = get_protocol_serializer("anthropic").parse_request(
            {
                "model": "test-model",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        req.tools = [
            AnthropicWebSearchTool(
                max_uses=3,
                allowed_domains=["example.com"],
                user_location=UserLocation(city="Tokyo", country="JP"),
            )
        ]
        return req

    def test_openrouter_accepts_anthropic_web_search_tool(self):
        body = get_provider_serializer("openrouter").build_provider_request(
            self._anthropic_ws_request(),
            BuildContext(provider_type="openrouter", target_endpoint="chat_completions"),
        )
        assert body["tools"] == [
            {
                "type": "openrouter:web_search",
                "parameters": {
                    "allowed_domains": ["example.com"],
                    "user_location": {"type": "approximate", "city": "Tokyo", "country": "JP"},
                    "max_uses": 3,
                },
            }
        ]

    def test_nanogpt_accepts_anthropic_web_search_tool(self):
        body = get_provider_serializer("nanogpt").build_provider_request(
            self._anthropic_ws_request(),
            BuildContext(provider_type="nanogpt", target_endpoint="chat_completions"),
        )
        assert body["web_search"] == {
            "enabled": True,
            "user_location": {"type": "approximate", "city": "Tokyo", "country": "JP"},
        }
        assert "tools" not in body

    def test_openai_compatible_bridges_anthropic_web_search_to_function(self):
        adapter = get_adapter("openai-compatible", api_key="test-key")
        outbound = adapter._build_outbound_body(self._anthropic_ws_request(), request_type="chat")
        assert outbound.json_body is not None
        assert outbound.json_body["tools"][0]["type"] == "function"
        assert outbound.json_body["tools"][0]["function"]["name"] == "web_search"


class TestNestedUserLocation:
    """Chat Completions web_search_options.user_location.approximate flattening."""

    def test_normalized_user_location_reads_approximate_dict(self):
        tool = OpenAIWebSearchTool(
            user_location={
                "type": "approximate",
                "approximate": {"city": "London", "country": "GB"},
            }
        )
        assert normalized_user_location(tool) == {
            "type": "approximate",
            "city": "London",
            "country": "GB",
        }


class TestXaiAndMoonshotResponses:
    """P1-4 & P1-5."""

    def test_xai_native_responses_normalizes_web_search(self):
        adapter = get_adapter("xai", api_key="test-key")
        raw = {
            "model": "grok-3",
            "input": "hello",
            "tools": [
                {
                    "type": "web_search",
                    "search_context_size": "high",
                    "external_web_access": False,
                    "filters": {
                        "allowed_domains": ["a.com"],
                        "blocked_domains": ["b.com"],
                    },
                }
            ],
        }
        req = _responses_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert outbound.json_body["tools"] == [
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["a.com"]},
            }
        ]

    def test_xai_maps_blocked_domains_to_excluded_domains_when_no_allowed(self):
        adapter = get_adapter("xai", api_key="test-key")
        raw = {
            "model": "grok-3",
            "input": "hello",
            "tools": [
                {
                    "type": "web_search",
                    "filters": {"blocked_domains": ["spam.com"]},
                }
            ],
        }
        req = _responses_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert outbound.json_body["tools"] == [
            {
                "type": "web_search",
                "filters": {"excluded_domains": ["spam.com"]},
            }
        ]

    def test_moonshot_supports_native_responses_and_strips_unsupported_fields(self):
        adapter = get_adapter("moonshot", api_key="test-key")
        assert "openresponses" in adapter.native_protocols
        raw = {
            "model": "kimi-k2",
            "input": "hello",
            "tools": [
                {
                    "type": "web_search",
                    "search_context_size": "medium",
                    "external_web_access": True,
                    "user_location": {"type": "approximate", "city": "Beijing"},
                    "filters": {
                        "allowed_domains": ["docs.moonshot.cn"],
                        "blocked_domains": ["bad.com"],
                    },
                }
            ],
        }
        req = _responses_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert req.conversion_tier == ConversionTier.NATIVE_PASSTHROUGH
        assert outbound.json_body["tools"] == [
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["docs.moonshot.cn"]},
            }
        ]


class TestQwenAndNanoGPTAndZai:
    def test_qwen_anthropic_injects_billing_header_for_web_search(self):
        adapter = get_adapter("qwen", api_key="test-key")
        body = adapter.native_body_hook(
            {
                "model": "qwen3-max",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            }
        )
        assert body["system"][0]["text"] == "x-anthropic-billing-header: cc_entrypoint=cli;"

    def test_strip_billing_header_preserves_qwen(self):
        req = get_protocol_serializer("anthropic").parse_request(
            {
                "model": "qwen3-max",
                "max_tokens": 64,
                "system": "x-anthropic-billing-header: cc_entrypoint=cli;\nBe helpful.",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        fake_req = SimpleNamespace(headers={"user-agent": "claude-cli/1.0"})
        _strip_claude_cli_billing_header(req, "qwen", fake_req)
        assert "x-anthropic-billing-header:" in req.conversation.system_messages[0].text_content

    def test_nanogpt_supports_native_openresponses(self):
        adapter = get_adapter("nanogpt", api_key="test-key")
        assert "openresponses" in adapter.native_protocols
        raw = {
            "model": "gpt-4o",
            "input": "hello",
            "tools": [{"type": "web_search", "filters": {"allowed_domains": ["a.com"]}}],
        }
        req = _responses_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert req.conversion_tier == ConversionTier.NATIVE_PASSTHROUGH
        assert outbound.json_body is not None
        assert outbound.json_body["tools"][0]["filters"] == {"allowed_domains": ["a.com"]}

    def test_zai_preserves_client_web_search_params_and_maps_response_citations(self):
        adapter = get_adapter("zai", api_key="test-key")
        raw = {
            "model": "glm-4.5",
            "messages": [{"role": "user", "content": "news"}],
            "tools": [
                {
                    "type": "web_search",
                    "web_search": {
                        "enable": False,
                        "search_engine": "search_pro",
                        "search_result": True,
                        "count": 5,
                    },
                }
            ],
        }
        req = _openai_chat_request(raw)
        outbound = adapter._build_outbound_body(req, request_type="chat")
        assert outbound.json_body is not None
        assert outbound.json_body["tools"] == [
            {
                "type": "web_search",
                "web_search": {
                    "enable": False,
                    "search_engine": "search_pro",
                    "search_result": True,
                    "count": 5,
                },
            }
        ]
        assert adapter._build_chat_context(req).response_passthrough is False

        parsed = OpenAIResponseParser().parse(
            {
                "id": "resp_1",
                "model": "glm-4.5",
                "choices": [
                    {"message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}
                ],
                "web_search": [{"title": "Example", "link": "https://example.com"}],
            }
        )
        assert parsed.provider_info["annotations"] == [
            {
                "type": "url_citation",
                "url_citation": {"url": "https://example.com", "title": "Example"},
            }
        ]
        assert isinstance(parsed.output[0], TextBlock)
        assert parsed.output[0].citations == parsed.provider_info["annotations"]


class TestInterceptorAndUsageFixes:
    @pytest.mark.asyncio
    async def test_web_search_stage_clears_options_and_extracts_location(self):
        interceptor = WebSearchInterceptor(_StubSearchProvider())
        raw = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "web_search_options": {
                "user_location": {
                    "type": "approximate",
                    "approximate": {"city": "Paris", "country": "FR"},
                }
            },
        }
        req = _openai_chat_request(raw)
        state = PipelineState(
            raw_data=raw,
            req=None,
            strategy="failover",
            trace_id="t1",
            event_context=None,
            unified_request=req,
            selection=SimpleNamespace(provider_config=SimpleNamespace(native_web_search=False)),
        )
        ctx = RequestContext(
            orchestrator=SimpleNamespace(),
            services=ServiceDependencies(
                adapter_factory=lambda *a, **kw: None,
                web_search_interceptor=interceptor,
            ),
        )
        await WebSearchStage().process(state, ctx)

        assert req.params.openai is not None
        assert req.params.openai.web_search_options is None
        assert ctx.web_search_tool_config is not None
        assert ctx.web_search_tool_config.user_location == {
            "type": "approximate",
            "city": "Paris",
            "country": "FR",
        }

    @pytest.mark.asyncio
    async def test_web_search_stage_does_not_duplicate_function_web_search(self):
        interceptor = WebSearchInterceptor(_StubSearchProvider())
        raw = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "web_search", "parameters": {"type": "object"}},
                }
            ],
            "web_search_options": {},
        }
        req = _openai_chat_request(raw)
        state = PipelineState(
            raw_data=raw,
            req=None,
            strategy="failover",
            trace_id="t1",
            event_context=None,
            unified_request=req,
            selection=SimpleNamespace(provider_config=SimpleNamespace(native_web_search=False)),
        )
        ctx = RequestContext(
            orchestrator=SimpleNamespace(),
            services=ServiceDependencies(
                adapter_factory=lambda *a, **kw: None,
                web_search_interceptor=interceptor,
            ),
        )
        await WebSearchStage().process(state, ctx)

        assert req.tools is not None
        assert len(req.tools) == 1
        assert isinstance(req.tools[0], FunctionTool)

    def test_interceptor_recognizes_hosted_web_search_tool(self):
        interceptor = WebSearchInterceptor(_StubSearchProvider())
        assert interceptor.has_web_search_tool([HostedTool(type="web_search_2025_08_26")]) is True

    def test_usage_parsers_cover_deepseek_qwen_and_openrouter(self):
        ds = parse_usage(
            "chat",
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "server_tool_use": {"tool_search": 2, "tool_fetch": 1},
                }
            },
        )
        assert ds is not None and ds.web_search_requests == 3

        or_chat = parse_usage(
            "chat",
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "server_tool_use_details": {"web_search_requests": 4},
                }
            },
        )
        assert or_chat is not None and or_chat.web_search_requests == 4

        qwen_chat = parse_usage(
            "chat",
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "x_tools": {"search": {"count": 2}},
                }
            },
        )
        assert qwen_chat is not None and qwen_chat.web_search_requests == 2

        qwen_resp = parse_usage(
            "responses",
            {
                "usage": {"input_tokens": 10, "output_tokens": 5},
                "tool_usage": {"web_search": {"num_requests": 3}},
            },
        )
        assert qwen_resp is not None and qwen_resp.web_search_requests == 3


class TestAuditFollowupFixes:
    """Regression tests for proxy-search extraction, GLM streaming, citations, and parity."""

    def test_chat_completion_request_accepts_boolean_web_search_options(self):
        from llm_proxy.protocols.openai.schemas import ChatCompletionRequest

        parsed = ChatCompletionRequest(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            web_search_options=True,
        )
        assert parsed.web_search_options is True

    @pytest.mark.asyncio
    async def test_web_search_stage_extracts_config_from_responses_tool_when_context_missing(self):
        from llm_proxy.protocols.openresponses.schemas import WebSearchToolParam

        interceptor = WebSearchInterceptor(_StubSearchProvider())
        param = WebSearchToolParam(
            type="web_search",
            filters={"allowed_domains": ["example.com"], "excluded_domains": ["spam.com"]},
            user_location={
                "type": "approximate",
                "approximate": {"city": "Berlin", "country": "DE"},
            },
        )
        direct_config = interceptor.extract_web_search_tool_config([param])
        assert direct_config is not None
        assert direct_config.allowed_domains == ["example.com"]
        assert direct_config.blocked_domains == ["spam.com"]
        assert direct_config.user_location == {
            "type": "approximate",
            "city": "Berlin",
            "country": "DE",
        }

        hosted_config = interceptor.extract_web_search_tool_config(
            [
                HostedTool(
                    type="web_search_2025_08_26",
                    params={
                        "filters": {"allowed_domains": ["docs.python.org"]},
                        "user_location": {"type": "approximate", "city": "Tokyo"},
                    },
                )
            ]
        )
        assert hosted_config is not None
        assert hosted_config.allowed_domains == ["docs.python.org"]
        assert hosted_config.user_location == {"type": "approximate", "city": "Tokyo"}

        raw = {
            "model": "gpt-4o",
            "input": "search python",
            "tools": [
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["python.org"]},
                    "user_location": {"type": "approximate", "city": "London"},
                }
            ],
        }
        req = _responses_request(raw)
        state = PipelineState(
            raw_data=raw,
            req=None,
            strategy="failover",
            trace_id="t2",
            event_context=None,
            unified_request=req,
            selection=SimpleNamespace(provider_config=SimpleNamespace(native_web_search=False)),
        )
        ctx = RequestContext(
            orchestrator=SimpleNamespace(),
            services=ServiceDependencies(
                adapter_factory=lambda *a, **kw: None,
                web_search_interceptor=interceptor,
            ),
        )
        assert ctx.web_search_tool_config is None
        await WebSearchStage().process(state, ctx)
        assert ctx.web_search_tool_config is not None
        assert ctx.web_search_tool_config.allowed_domains == ["python.org"]
        assert ctx.web_search_tool_config.user_location == {"type": "approximate", "city": "London"}

    def test_glm_streaming_veto_and_chunk_citations_across_all_three_endpoints(self):
        import orjson

        from llm_proxy.protocols.anthropic.streaming import AnthropicStreamingTransformer
        from llm_proxy.protocols.openai.streaming import OpenAIStreamingTransformer
        from llm_proxy.protocols.openresponses.handler import (
            clear_format_context,
            set_format_context,
        )
        from llm_proxy.protocols.openresponses.streaming import OpenResponsesStreamingTransformer

        adapter = get_adapter("zai", api_key="test-key")
        req = _openai_chat_request(
            {
                "model": "glm-4.5",
                "messages": [{"role": "user", "content": "news"}],
                "tools": [{"type": "web_search"}],
            }
        )
        assert adapter.native_streaming_veto(req) is True

        raw_chunk = {
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "glm-4.5",
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
            "web_search": [{"title": "Example", "link": "https://example.com"}],
        }
        transformed = adapter._stream_transform_chunk(dict(raw_chunk), {"model": "glm-4.5"})
        assert transformed is not None
        expected_ann = [
            {
                "type": "url_citation",
                "url_citation": {"url": "https://example.com", "title": "Example"},
            }
        ]
        assert transformed["choices"][0]["delta"]["annotations"] == expected_ann

        # 1) OpenAI Chat Completions stream preserves delta.annotations
        openai_sse = OpenAIStreamingTransformer(model="glm-4.5").transform(transformed)
        assert openai_sse is not None
        assert "https://example.com" in openai_sse

        # 2) Anthropic Messages stream keeps an unverifiable URL visible as text
        anth = AnthropicStreamingTransformer(model="glm-4.5")
        anth_sse = anth.transform(transformed)
        assert anth_sse is not None
        assert "citations_delta" not in anth_sse
        assert "https://example.com" in anth_sse

        # 3) OpenResponses stream emits response.output_text.annotation.added
        clear_format_context()
        set_format_context({})
        try:
            resp_t = OpenResponsesStreamingTransformer(model="glm-4.5", request_id="resp_zai")
            resp_sse = resp_t.transform(transformed)
            assert resp_sse is not None
            events = [
                orjson.loads(line[6:])
                for line in resp_sse.splitlines()
                if line.startswith("data: ") and line[6:] != "[DONE]"
            ]
            ann_events = [e for e in events if e["type"] == "response.output_text.annotation.added"]
            assert len(ann_events) == 1
            assert ann_events[0]["annotation"]["url"] == "https://example.com"
        finally:
            clear_format_context()

    def test_openresponses_streaming_forwards_anthropic_url_citations_and_skips_char_location(self):
        import orjson

        from llm_proxy.protocols.openresponses.handler import (
            clear_format_context,
            set_format_context,
        )
        from llm_proxy.protocols.openresponses.streaming import OpenResponsesStreamingTransformer

        clear_format_context()
        set_format_context({})
        try:
            transformer = OpenResponsesStreamingTransformer(model="claude-3-7", request_id="resp_1")
            chunk1 = {
                "id": "msg_1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "claude-3-7",
                "choices": [{"index": 0, "delta": {"content": "Answer"}, "finish_reason": None}],
            }
            chunk2 = {
                "id": "msg_1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "claude-3-7",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "citations": [
                                {
                                    "type": "web_search_result_location",
                                    "url": "https://anthropic.example/doc",
                                    "title": "Anthropic Doc",
                                },
                                {
                                    "type": "char_location",
                                    "cited_text": "Answer",
                                    "document_index": 0,
                                },
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            transformer.transform(chunk1)
            sse = transformer.transform(chunk2)
            assert sse is not None
            events = [
                orjson.loads(line[6:])
                for line in sse.splitlines()
                if line.startswith("data: ") and line[6:] != "[DONE]"
            ]
            ann_events = [e for e in events if e["type"] == "response.output_text.annotation.added"]
            assert len(ann_events) == 1
            assert ann_events[0]["annotation"]["url"] == "https://anthropic.example/doc"
            assert ann_events[0]["annotation"]["title"] == "Anthropic Doc"
        finally:
            clear_format_context()

    def test_openrouter_web_search_parsed_as_hosted_tool_in_responses(self):
        from llm_proxy.protocols.openresponses.tool_converter import convert_responses_tools

        tools, _, preserved = convert_responses_tools(
            [{"type": "openrouter:web_search", "parameters": {"max_uses": 2}}]
        )
        assert not preserved
        assert len(tools) == 1
        assert isinstance(tools[0], HostedTool)
        assert tools[0].type == "openrouter:web_search"
        assert tools[0].params == {"parameters": {"max_uses": 2}}

    def test_anthropic_extract_user_location_supports_flat_and_nested(self):
        from llm_proxy.serialization.anthropic.serializer import AnthropicProviderSerializer

        nested = AnthropicProviderSerializer._extract_user_location(
            {
                "user_location": {
                    "type": "approximate",
                    "approximate": {"city": "Paris", "country": "FR"},
                }
            }
        )
        assert nested == UserLocation(type="approximate", city="Paris", country="FR")

        flat = AnthropicProviderSerializer._extract_user_location(
            {"user_location": {"city": "Tokyo", "country": "JP"}}
        )
        assert flat == UserLocation(type="approximate", city="Tokyo", country="JP")
