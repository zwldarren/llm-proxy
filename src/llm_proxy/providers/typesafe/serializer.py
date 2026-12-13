from typing import Any

from llm_proxy.models import InternalRequest, InternalResponse
from llm_proxy.models.systemone import InternalSystemOneRequest
from llm_proxy.serialization.context import BuildContext
from llm_proxy.serialization.providers.base import ProviderSerializer
from llm_proxy.serialization.providers.registry import register_provider_serializer
from llm_proxy.streaming.transformer import StreamingTransformer

#: OpenRouter namespaces bare Jev ids as ``typesafe/`` and returns them namespaced;
#: TypeSafe direct would reject such an id, so the prefix is stripped here
#: (``jev-latest`` passes through unchanged).
_TYPESAFE_NAMESPACE = "typesafe/"

_UNSUPPORTED = (
    "TypeSafe serves System One evaluation only; it has no chat provider "
    "serializer. Use the shared System One builder/parser instead."
)


@register_provider_serializer("typesafe")
class TypeSafeProviderSerializer(ProviderSerializer):
    """Serializer for TypeSafe's System One API.

    The shared System One builder/parser defaults apply unchanged; the chat methods
    are required by the ABC but never reached, because the adapter rejects chat
    before any body is built.
    """

    _DEFAULT_PROVIDER_NAME = "typesafe"

    def build_provider_systemone_request(self, request: InternalSystemOneRequest) -> dict[str, Any]:
        """The shared body, with an OpenRouter-namespaced model id unnamespaced
        (TypeSafe itself only understands bare Jev ids).
        """
        body = super().build_provider_systemone_request(request)
        model = body.get("model")
        if isinstance(model, str) and model.startswith(_TYPESAFE_NAMESPACE):
            body["model"] = model[len(_TYPESAFE_NAMESPACE) :]
        return body

    def _build_provider_request(
        self,
        request: InternalRequest,
        context: BuildContext,
    ) -> dict[str, Any]:
        raise NotImplementedError(_UNSUPPORTED)

    def parse_provider_response(
        self, response: dict[str, Any], model: str | None = None, **kwargs: Any
    ) -> InternalResponse:
        raise NotImplementedError(_UNSUPPORTED)

    def get_chunk_converter(
        self, model: str = "", request_id: str = "", issuer: str = ""
    ) -> StreamingTransformer:
        raise NotImplementedError(_UNSUPPORTED)


__all__ = ["TypeSafeProviderSerializer"]
