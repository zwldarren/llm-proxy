"""TypeSafe (Jev) provider implementation.

TypeSafe serves only the System One evaluation API at
``https://api.typesafe.ai/v1/systemone``, so the forced chat methods raise and
``/v1/systemone`` traffic goes through :class:`SystemOneCapabilityMixin`.
"""

from collections.abc import AsyncIterator
from typing import Any

from llm_proxy.core.adapter import register_adapter
from llm_proxy.core.exceptions import ValidationError
from llm_proxy.core.request_type import RequestType
from llm_proxy.models import InternalRequest, InternalResponse
from llm_proxy.models.systemone import InternalSystemOneRequest
from llm_proxy.observability.logger import get_logger
from llm_proxy.providers.base import BaseHttpProvider
from llm_proxy.providers.capabilities import (
    DecisionsOverSystemOneMixin,
    SystemOneCapabilityMixin,
)

logger = get_logger(__name__)

_UNSUPPORTED_MESSAGE = (
    "TypeSafe serves System One evaluation only (the /v1/systemone endpoint); "
    "it does not provide chat completions."
)


def _needs_image_danger_zone(request: InternalSystemOneRequest) -> bool:
    """Whether a request carries one of TypeSafe's gated image features.

    ``assets`` is the image channel and ``box`` the question type that locates
    something in one; TypeSafe gates both behind the ``TypeSafe-Danger-Zone-Images``
    opt-in header.
    """
    if request.extra.get("assets"):
        return True
    return any(
        isinstance(question, dict) and question.get("type") == "box"
        for question in request.questions.values()
    )


@register_adapter("typesafe")
class TypeSafeAdapter(DecisionsOverSystemOneMixin, SystemOneCapabilityMixin, BaseHttpProvider):
    """Adapter for TypeSafe's System One API (the Jev model).

    TypeSafe documents ``model``/``state``/``questions`` plus ``assets``, its image
    channel: a placeholder map the upstream substitutes into ``state`` and
    instruction text. The OpenRouter-only fields (``provider``/``session_id``/
    ``trace``/``user``) stay under the default ``ignore`` policy and are stripped.
    ``/v1/decisions`` bridges onto the same endpoint
    (``DecisionsOverSystemOneMixin``).
    """

    _DEFAULT_PROVIDER_NAME = "typesafe"

    #: Branding for the admin provider catalog (GET /api/config/provider-types).
    DISPLAY_NAME_EN = "TypeSafe"
    DISPLAY_NAME_ZH = "TypeSafe"

    DEFAULT_BASE_URL = "https://api.typesafe.ai/v1"

    #: TypeSafe keys images by placeholder, so the bridge renders each image as one
    #: ``assets`` entry and leaves the placeholder in the text.
    SYSTEMONE_IMAGE_CHANNEL = "assets"

    #: ``assets`` is documented on this request type; the OpenRouter-only fields are
    #: not and stay under the default policy.
    EXEMPT_EXTRA_KEYS = {
        RequestType.SYSTEMONE: frozenset({"assets"}),
    }

    #: Opt-in header TypeSafe requires on a request carrying an image or box question.
    DANGER_ZONE_HEADER = "TypeSafe-Danger-Zone-Images"

    def _systemone_headers(self, request: InternalSystemOneRequest) -> dict[str, str]:
        """Adds the image opt-in only for requests that carry an image feature, so a
        text-only evaluation keeps the default (ungated) route.
        """
        headers = super()._systemone_headers(request)
        if _needs_image_danger_zone(request):
            headers[self.DANGER_ZONE_HEADER] = "true"
        return headers

    async def chat_completion(self, request: InternalRequest, **_kwargs: Any) -> InternalResponse:
        raise ValidationError(
            message=_UNSUPPORTED_MESSAGE,
            code="invalid_request_error",
            status_code=400,
        )

    async def stream_chat_completion(
        self,
        request: InternalRequest,
        cancel_token: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        raise ValidationError(
            message=_UNSUPPORTED_MESSAGE,
            code="invalid_request_error",
            status_code=400,
        )


__all__ = ["TypeSafeAdapter"]
