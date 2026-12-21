"""Pydantic request schemas for the System One wire shared by TypeSafe, OpenRouter and Ollama.

Declares the union of their optional fields (OpenRouter's ``provider``/
``session_id``/``trace``/``user``, Ollama's ``images``/``keep_alive``,
TypeSafe's ``assets``), so the endpoint validates them while they still ride
``InternalSystemOneRequest.extra`` to providers that document them.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Instruction payloads may be a string, or a structured object/array holding
#: the question plus the data it references.
Instructions = str | dict[str, Any] | list[Any]

#: The fields one TypeSafe image asset may carry; anything else is a client bug
#: the upstream would reject after the proxy forwarded it.
TYPESAFE_ASSET_FIELDS: frozenset[str] = frozenset({"type", "format", "data_base64"})
#: The formats an asset may declare (TypeSafe and OpenRouter both accept these).
TYPESAFE_ASSET_FORMATS: frozenset[str] = frozenset({"png", "jpg", "jpeg"})


#: Upstream limits, enforced here as a 422 naming the offending question. The cap is
#: the union (Ollama allows 26 score levels where TypeSafe and OpenRouter stop at 10)
#: because the schema runs before provider selection.
_MAX_CHOICE_OPTIONS = 255
_MIN_SCORE_LEVELS = 2
_MAX_SCORE_LEVELS = 26


class SystemOneQuestionSchema(BaseModel):
    """A typed question: ``noul`` yes/no, ``choice`` from a map, ``score`` on levels.

    ``box`` locates what the instructions describe in an image; it exists only on
    Jev 1.14, served by TypeSafe behind its danger-zone header. Unknown keys are
    allowed.
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["noul", "choice", "score", "box"]
    instructions: Instructions
    criteria: dict[str, Any] | list[Any] | None = None

    @model_validator(mode="after")
    def _validate_criteria(self) -> SystemOneQuestionSchema:
        if self.type == "box" and self.criteria is not None:
            raise ValueError("box takes no criteria; describe the target in its instructions")
        if self.type == "noul" and self.criteria is not None:
            if not isinstance(self.criteria, dict):
                raise ValueError("noul criteria must be an object with 'true'/'false' descriptions")
            # TypeSafe accepts either rubric key alone while OpenRouter insists on
            # both; the schema runs before provider selection, so it checks only
            # the shape it can check without picking a provider.
            for key in ("true", "false"):
                if key in self.criteria and self.criteria[key] is None:
                    raise ValueError(f"noul criteria '{key}' must not be null")
        elif self.type == "choice":
            if not isinstance(self.criteria, dict):
                raise ValueError(
                    "choice requires criteria as a map of option to rubric description"
                )
            if len(self.criteria) > _MAX_CHOICE_OPTIONS:
                raise ValueError(f"choice criteria supports at most {_MAX_CHOICE_OPTIONS} options")
        elif self.type == "score":
            if not isinstance(self.criteria, list):
                raise ValueError("score requires criteria as an ordered array of levels")
            if not _MIN_SCORE_LEVELS <= len(self.criteria) <= _MAX_SCORE_LEVELS:
                raise ValueError(
                    f"score criteria requires {_MIN_SCORE_LEVELS} to {_MAX_SCORE_LEVELS} levels"
                )
        return self


class SystemOneRequestSchema(BaseModel):
    """Top-level System One request body."""

    model_config = ConfigDict(extra="forbid")

    state: str | dict[str, Any] | list[Any] = Field(
        ...,
        description=(
            "The content to evaluate: a plain string, or a JSON object/array of "
            "related context (chat logs, records, application state)."
        ),
    )
    model: str = Field(..., description="The System One model, e.g. 'jev-latest'.")
    questions: dict[str, SystemOneQuestionSchema] = Field(
        ...,
        description="Map of question id to a typed question; answers come back under the same ids.",
    )

    # Ollama-only fields, forwarded only where documented (see the adapter's
    # EXEMPT_EXTRA_KEYS).
    images: list[str] | None = Field(
        None,
        description=(
            "Base64-encoded images shared by all questions, in request order "
            "(Ollama only; needs a vision-capable System One model such as Clef). "
            "URLs and data URLs are not accepted."
        ),
    )
    keep_alive: str | int | float | None = Field(
        None,
        description=(
            "How long to keep the model loaded after the request, as a duration "
            "string such as '5m' or seconds (Ollama only)."
        ),
    )

    # TypeSafe-only field, forwarded only where documented (see the adapter's
    # EXEMPT_EXTRA_KEYS).
    assets: dict[str, Any] | None = Field(
        None,
        description=(
            "Images keyed by a placeholder string, which the upstream substitutes "
            "wherever it appears in 'state' or a question's instructions "
            "(TypeSafe only; needs a vision-capable model)."
        ),
    )

    @field_validator("assets")
    @classmethod
    def _validate_assets(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Refuse an asset the TypeSafe channel cannot carry.

        A TypeSafe SDK request can send ``assets`` directly, so its shape is checked
        at the edge: every value is one image and nothing else.
        """
        if value is None:
            return None
        for placeholder, asset in value.items():
            if not isinstance(placeholder, str) or not placeholder:
                raise ValueError("asset keys must be non-empty placeholder strings")
            if not isinstance(asset, dict):
                raise ValueError(f"asset '{placeholder}' must be an object")
            unknown = set(asset) - TYPESAFE_ASSET_FIELDS
            if unknown:
                raise ValueError(f"asset '{placeholder}' has unknown fields: {sorted(unknown)}")
            if "type" in asset and asset["type"] != "image":
                raise ValueError(f"asset '{placeholder}' must have type 'image'")
            if asset.get("format") not in TYPESAFE_ASSET_FORMATS:
                raise ValueError(f"asset '{placeholder}' format must be 'png', 'jpg' or 'jpeg'")
            payload = asset.get("data_base64")
            if not isinstance(payload, str) or not payload:
                raise ValueError(f"asset '{placeholder}' needs a non-empty 'data_base64' string")
        return value

    @field_validator("images")
    @classmethod
    def _validate_images(cls, value: list[str] | None) -> list[str] | None:
        # Ollama takes raw base64 only; a URL would be an opaque upstream 400.
        # Base64 cannot contain ':', so the check cannot reject a valid payload.
        for entry in value or []:
            if entry.startswith(("http://", "https://", "data:")):
                raise ValueError(
                    "images entries must be base64 data; URLs and data URLs are not supported"
                )
        return value

    @field_validator("keep_alive", mode="before")
    @classmethod
    def _validate_keep_alive(cls, value: str | int | float | None) -> str | int | float | None:
        # ``bool`` is an ``int`` subclass and pydantic coerces it in lax mode, so
        # ``keep_alive: true`` would read as one second and unload the model.
        if isinstance(value, bool):
            raise ValueError("keep_alive must be a duration string or a number of seconds")
        return value

    # OpenRouter-only fields, forwarded only where documented (see the adapter's
    # EXEMPT_EXTRA_KEYS).
    provider: dict[str, Any] | None = Field(
        None, description="Provider routing preferences (OpenRouter only)."
    )
    session_id: str | None = Field(
        None,
        max_length=256,
        description=(
            "Observability grouping id, forwarded only to upstreams that document "
            "it (OpenRouter only)."
        ),
    )
    trace: dict[str, Any] | None = Field(
        None, description="Observability/tracing metadata (OpenRouter only)."
    )
    user: str | None = Field(
        None, max_length=256, description="End-user identifier (OpenRouter only)."
    )


__all__ = ["SystemOneQuestionSchema", "SystemOneRequestSchema"]
