"""Audit regressions for embedding conversion across providers."""

import base64
import struct

import pytest

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.models.embedding import InternalEmbeddingRequest
from llm_proxy.providers.chutes import ChutesAdapter
from llm_proxy.providers.chutes.serializer import _decode_base64_embedding
from llm_proxy.providers.cohere import CohereAdapter
from llm_proxy.providers.gemini import GeminiAdapter
from llm_proxy.providers.ollama.adapter import OllamaAdapter


def _b64_floats(*values: float) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")


class _JsonResponse:
    def __init__(self, payload: dict):
        self.headers: dict[str, str] = {}
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class TestTokenIdInputs:
    @pytest.mark.asyncio
    async def test_gemini_refuses_a_token_sequence_without_calling_upstream(self):
        adapter = GeminiAdapter(api_key="k")
        with pytest.raises(ValidationError, match="token-id"):
            await adapter.embeddings(
                InternalEmbeddingRequest(model="text-embedding-004", input=[121, 9956])
            )

    @pytest.mark.asyncio
    async def test_ollama_refuses_token_id_arrays(self):
        adapter = OllamaAdapter()
        with pytest.raises(ValidationError, match="token-id"):
            await adapter.embeddings(
                InternalEmbeddingRequest(model="nomic-embed-text", input=[121, 9956])
            )

    @pytest.mark.asyncio
    async def test_cohere_refuses_token_id_arrays(self):
        adapter = CohereAdapter(api_key="k")
        with pytest.raises(ValidationError, match="token-id"):
            await adapter.embeddings(
                InternalEmbeddingRequest(model="embed-v4.0", input=[[1, 2], [3, 4]])
            )


class TestEncodingFormatRoundTrip:
    @pytest.mark.asyncio
    async def test_gemini_base64_request_returns_base64_string(self):
        adapter = GeminiAdapter(api_key="k")

        async def fake_batch(model, headers, inputs, dimensions=None):
            return {"embeddings": [{"values": [0.5, 1.5]}, {"values": [0.5, 1.5]}]}

        adapter._embed_batch = fake_batch  # type: ignore[method-assign]
        result = await adapter.embeddings(
            InternalEmbeddingRequest(
                model="text-embedding-004",
                input=["a", "b"],
                encoding_format="base64",
            )
        )
        assert result.data[0].embedding == _b64_floats(0.5, 1.5)

    @pytest.mark.asyncio
    async def test_ollama_base64_request_returns_base64_string(self):
        adapter = OllamaAdapter()

        async def fake_response(url, headers, body):
            return _JsonResponse({"embeddings": [[0.5, 1.5]], "prompt_eval_count": 2})

        adapter._post_json_response_with_retry = fake_response  # type: ignore[method-assign]
        result = await adapter.embeddings(
            InternalEmbeddingRequest(
                model="nomic-embed-text", input="hello", encoding_format="base64"
            )
        )
        assert result.data[0].embedding == _b64_floats(0.5, 1.5)

    @pytest.mark.asyncio
    async def test_chutes_decodes_for_float_and_preserves_for_base64(self):
        adapter = ChutesAdapter(api_key="k")
        raw = _b64_floats(0.5, 1.5)

        async def fake_response(url, headers, body):
            return _JsonResponse(
                {
                    "model": "m",
                    "data": [{"object": "embedding", "embedding": raw, "index": 0}],
                }
            )

        adapter._post_json_response_with_retry = fake_response  # type: ignore[method-assign]
        as_float = await adapter.embeddings(
            InternalEmbeddingRequest(
                model="Qwen/Qwen3-Embedding-8B", input="x", encoding_format="float"
            )
        )
        assert as_float.data[0].embedding == [0.5, 1.5]

        as_base64 = await adapter.embeddings(
            InternalEmbeddingRequest(
                model="Qwen/Qwen3-Embedding-8B", input="x", encoding_format="base64"
            )
        )
        assert as_base64.data[0].embedding == raw

    def test_chutes_base64_decoder_is_little_endian_and_rejects_unaligned(self):
        raw = _b64_floats(0.5, 1.5)
        assert _decode_base64_embedding(raw) == [0.5, 1.5]
        unaligned = base64.b64encode(b"\x01\x02\x03").decode()
        with pytest.raises(ProviderError, match="multiple of 4"):
            _decode_base64_embedding(unaligned)

    def test_openrouter_embedding_builder_preserves_input_encoding(self):
        from llm_proxy.serialization.providers.chat_completions import OpenAIProviderSerializer

        serializer = OpenAIProviderSerializer()
        request = InternalEmbeddingRequest(
            model="text-embedding-3-small", input="x", encoding_format="base64"
        )
        body = serializer.build_provider_embedding_request(request)
        assert body["encoding_format"] == "base64"
