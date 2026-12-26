from typing import Any

from llm_proxy.core.exceptions import ValidationError
from llm_proxy.models.embedding import (
    EmbeddingData,
    InternalEmbeddingRequest,
    InternalEmbeddingResponse,
    is_token_id_input,
)
from llm_proxy.models.types import Usage


class GeminiEmbeddingsMixin:
    def parse_provider_embedding_response(
        self, response: dict[str, Any], model: str = ""
    ) -> InternalEmbeddingResponse:
        if "embedding" in response:
            embedding = response["embedding"]
            values = embedding.get("values", []) if isinstance(embedding, dict) else []
            data_list = [EmbeddingData(embedding=values, index=0)]
        elif "embeddings" in response:
            data_list = [
                EmbeddingData(embedding=e.get("values", []), index=i)
                for i, e in enumerate(response["embeddings"])
            ]
        else:
            data_list = []

        usage = None
        meta = response.get("usageMetadata")
        if isinstance(meta, dict):
            usage = Usage(input_tokens=meta.get("promptTokenCount", 0) or 0)

        return InternalEmbeddingResponse(model=model, data=data_list, usage=usage)

    def build_provider_embedding_request(self, request: InternalEmbeddingRequest) -> dict[str, Any]:
        # ``EmbedContentRequest.model`` is required ("models/{model}") even though
        # the model is also in the URL; clients send either spelling, so the
        # prefix is normalized rather than doubled.
        if is_token_id_input(request.input):
            raise ValidationError(
                message=(
                    "Gemini embeddings accept text inputs only; token-id arrays cannot "
                    "be mapped onto Gemini's text content parts."
                ),
                code="invalid_request_error",
                status_code=400,
            )
        model = request.model.removeprefix("models/")
        body: dict[str, Any] = {
            "model": f"models/{model}",
            "content": {"parts": [{"text": request.input}]},
        }
        if request.dimensions is not None:
            body["embedContentConfig"] = {"outputDimensionality": request.dimensions}
        return body
