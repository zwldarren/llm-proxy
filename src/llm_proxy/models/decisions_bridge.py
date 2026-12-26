"""Bridge between the Decisions and System One evaluation shapes.

Decisions (``/v1/decisions``) and System One (``/v1/systemone``) answer the same
primitives under different names and envelopes. A provider that speaks one can
serve the other endpoint by converting here; every lossy step is marked
``# lossy``. Both directions preserve ``model``, the shared pipeline fields and
the override markers so a bridged request stays field-policy-correct.
"""

import json
from collections import Counter
from typing import Any, Literal

from llm_proxy.core.exceptions import ProviderError, ValidationError
from llm_proxy.core.utils import image_media_type_from_base64
from llm_proxy.models.decisions import (
    InternalDecisionRequest,
    InternalDecisionResponse,
)
from llm_proxy.models.systemone import (
    InternalSystemOneRequest,
    InternalSystemOneResponse,
    SystemOneImageChannel,
)

#: System One keys questions in a map, so a Decisions question without a
#: ``name`` needs a synthetic key. The prefix is stripped on the way back; the
#: Decisions schema rejects it so a client name cannot collide with a synthetic
#: key (one question silently lost).
UNNAMED_KEY_PREFIX = "__unnamed_question_"


def _unnamed_key(index: int) -> str:
    return f"{UNNAMED_KEY_PREFIX}{index}"


def _json_text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _question_name(question: dict[str, Any] | None) -> str | None:
    name = (question or {}).get("name")
    return name if isinstance(name, str) else None


def choice_key(value: Any) -> str:
    """Key a Decisions choice value for a System One ``criteria`` map.

    Decisions types its values (``true`` and ``"true"`` are distinct) while a
    criteria map is keyed by strings, so booleans become lowercase words and are
    restored by matching the request's own options.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else str(value)


def _base64_from_data_url(value: Any) -> str | None:
    split = _split_data_url(value)
    return split[1] if split else None


#: Prefix of the placeholder strings TypeSafe substitutes for an image asset.
#: A fixed prefix keeps the body deterministic and clear of ordinary text.
ASSET_PLACEHOLDER_PREFIX = "llm-proxy-image-"

#: TypeSafe's asset format enum. Its image channel accepts PNG and JPEG only.
_ASSET_FORMATS: frozendict[str, str] = frozendict(
    {"image/png": "png", "image/jpeg": "jpeg", "image/jpg": "jpg"}
)

#: One rendered piece of Decisions content: ``("text", text)`` or
#: ``("image", url)``, in request order.
_Segment = tuple[str, str]

#: Where a rendered image lands: the shared evidence (``state``, or Gemini's
#: ``input``) or one question's instructions.
_Place = Literal["input", "instructions"]


def _image_url_part(data_url: str) -> dict[str, Any]:
    """The Chat-Completions image part OpenRouter and OpenCode read in ``state``."""
    return {"type": "image_url", "image_url": {"url": data_url}}


class _ImageSink:
    """Collect the images of one bridged request for a System One image channel.

    The channel decides where an image goes, not whether it survives: inline
    channels keep its position, ``images`` collects it for Ollama, ``None`` drops
    it knowingly. A ``content_parts`` question image joins the shared evidence.
    ``share_question_images`` does the same for ``state_parts`` (OpenCode reads
    chat-style media parts only in the top-level ``state`` array).
    """

    def __init__(
        self, channel: SystemOneImageChannel | None, *, share_question_images: bool = False
    ) -> None:
        self.channel = channel
        self.share_question_images = share_question_images
        self.images: list[str] = []
        self.assets: dict[str, Any] = {}
        #: Content blocks a question carried, for a channel whose questions take
        #: text only: they join the shared evidence every question is asked about.
        self.collected: list[Any] = []

    def takes_inline(self, place: _Place) -> bool:
        """Whether this channel places an image where it appears, at ``place``."""
        if self.channel == "content_parts":
            # Gemini takes question instructions as text only; only the shared
            # input keeps an image in position.
            return place == "input"
        if self.share_question_images and self.channel == "state_parts":
            return place == "input"
        return self.channel in ("state_parts", "assets")

    def inline_text(self, value: str) -> Any:
        """The element one text segment becomes when the content is placed inline.

        Every channel but ``content_parts`` keeps text as a plain string.
        """
        if value and self.channel == "content_parts":
            return {"type": "text", "text": value}
        return value

    def inline(self, data_url: str) -> Any:
        """Take one image, returning the element to place inline for it.

        Returns ``None`` for channels that do not carry images inline (the shared
        array has collected the payload; a channel-less upstream drops it).
        """
        if self.channel == "state_parts":
            return _image_url_part(data_url)
        if self.channel == "assets":
            placeholder, asset = _asset_for(data_url, len(self.assets) + 1)
            self.assets[placeholder] = asset
            return placeholder
        if self.channel == "content_parts":
            return _content_block_for(data_url)
        if self.channel == "images":
            payload = _base64_from_data_url(data_url)
            if payload is not None:
                self.images.append(payload)
        return None

    def collect(self, data_url: str) -> None:
        """Take one image a question carries, on a channel that takes none there."""
        if self.channel == "images":
            payload = _base64_from_data_url(data_url)
            if payload is not None:
                self.images.append(payload)
        elif self.channel == "content_parts":
            self.collected.append(_content_block_for(data_url))
        elif self.channel == "state_parts" and self.share_question_images:
            self.collected.append(_image_url_part(data_url))


def _content_block_for(data_url: str) -> dict[str, Any]:
    """Build one Gemini content block from an inline image data URL.

    Gemini takes media as ``data`` plus a ``mime_type``. A non-data-URL value has
    no media type to declare, and guessing one is worse than rejecting it.
    """
    split = _split_data_url(data_url)
    if split is None:
        raise ValidationError(
            message=(
                "Gemini content blocks take inline base64 data URLs; "
                f"got '{data_url[:32]}'. Inline the image or use a provider with "
                "a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    media_type, payload = split
    return {"type": "image", "data": payload, "mime_type": media_type}


def _asset_for(data_url: str, index: int) -> tuple[str, dict[str, Any]]:
    split = _split_data_url(data_url)
    if split is None:
        raise ValidationError(
            message=(
                "TypeSafe image assets take inline base64 data URLs; "
                f"got '{data_url[:32]}'. Inline the image or use a provider with "
                "a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    media_type, payload = split
    asset_format = _ASSET_FORMATS.get(media_type)
    if asset_format is None:
        raise ValidationError(
            message=(
                f"TypeSafe image assets accept PNG and JPEG only; got '{media_type}'. "
                "Re-encode the image or use a provider with a wider image channel."
            ),
            code="invalid_request_error",
            status_code=400,
        )
    return f"{ASSET_PLACEHOLDER_PREFIX}{index}", {
        "type": "image",
        "format": asset_format,
        "data_base64": payload,
    }


def _split_data_url(value: Any) -> tuple[str, str] | None:
    """Split an inline base64 data URL into its media type and payload."""
    if not isinstance(value, str) or not value.startswith("data:"):
        return None
    header, separator, payload = value.partition(",")
    if not separator or ";base64" not in header or not payload:
        return None
    media_type = header.removeprefix("data:").split(";", 1)[0]
    return media_type or "image/png", payload


def _content_segments(parts: Any) -> list[_Segment]:
    """Render one content-part array (a message's, or an output's) into segments."""
    if not isinstance(parts, list):
        return []
    segments: list[_Segment] = []
    for part in parts:
        if isinstance(part, str):
            segments.append(("text", part))
            continue
        if not isinstance(part, dict):
            segments.append(("text", _json_text(part)))
            continue
        kind = part.get("type")
        match kind:
            case "input_text" | "output_text" if isinstance(part.get("text"), str):
                segments.append(("text", part["text"]))
            case "refusal" if isinstance(part.get("refusal"), str):
                segments.append(("text", part["refusal"]))
            case "input_json":
                segments.append(("text", _json_text(part.get("data"))))
            case "input_image" if isinstance(part.get("image_url"), str):
                segments.append(("image", part["image_url"]))
            case _:
                segments.append(("text", _json_text(part)))
    return segments


def _decision_input_segments(payload: Any) -> list[_Segment]:
    """Flatten Decisions ``input`` into ordered text and image segments.

    A conversation is rendered in request order, with tool calls and their
    outputs as their own JSON (``# lossy``: System One has no field for them).
    """
    if isinstance(payload, str):
        return [("text", payload)]
    if not isinstance(payload, list):
        # The schema admits a string or a conversation only; anything else is
        # rendered as its JSON rather than dropped.
        return [("text", _json_text(payload))]

    segments: list[_Segment] = []
    for item in payload:
        if not isinstance(item, dict):
            segments.append(("text", _json_text(item)))
            continue
        content = item.get("content")
        if isinstance(content, str | list):
            segments.extend(
                [("text", content)] if isinstance(content, str) else _content_segments(content)
            )
        elif isinstance(item.get("output"), str | list):
            output = item["output"]
            segments.extend(
                [("text", output)] if isinstance(output, str) else _content_segments(output)
            )
        else:
            segments.append(("text", _json_text(item)))
    return segments


def _render_segments(segments: list[_Segment], sink: _ImageSink, place: _Place) -> Any:
    """Render segments for the upstream's channel and the place they land in.

    Text-only content stays a string; images on an inline channel become an array
    with the text between them. Other channels still offer each image to the sink.
    """
    texts = [value for kind, value in segments if kind == "text"]
    if not any(kind == "image" for kind, _ in segments):
        return "\n\n".join(texts)
    if not sink.takes_inline(place):
        for kind, value in segments:
            if kind == "image":
                sink.collect(value)
        return "\n\n".join(texts)
    rendered: list[Any] = []
    for kind, value in segments:
        if kind == "text":
            if value:
                rendered.append(sink.inline_text(value))
        else:
            rendered.append(sink.inline(value))
    return rendered


def _render_instructions(instructions: Any, sink: _ImageSink) -> Any:
    """Render a question's instructions for the upstream's channel.

    A string passes through; a part array is rendered like message content.
    """
    if isinstance(instructions, str):
        return instructions
    if not isinstance(instructions, list):
        # The schema admits a string or a part array; anything else is passed
        # through rather than dropped.
        return instructions
    return _render_segments(_content_segments(instructions), sink, place="instructions")


def _with_collected_media(state: Any, blocks: list[Any], channel: SystemOneImageChannel) -> Any:
    """Append the media blocks a question carried to the shared evidence."""
    if channel == "state_parts":
        # OpenCode-style chat parts: plain strings and image_url objects in the
        # top-level state array.
        if isinstance(state, str):
            head = [state] if state else []
            return [*head, *blocks]
        if isinstance(state, list):
            return [*state, *blocks]
        return [state, *blocks]
    if isinstance(state, str):
        head = [{"type": "text", "text": state}] if state else []
        return [*head, *blocks]
    if isinstance(state, list):
        return [*state, *blocks]
    return [{"type": "text", "text": _json_text(state)}, *blocks]


def _score_instructions(instructions: Any, levels: list[dict[str, Any]]) -> Any:
    """Fold Decisions level descriptions into the System One instructions.

    System One echoes the level strings back as the answer legend, so descriptions
    can only live in the question text. ``# lossy``: placement only.
    """
    if not any(
        isinstance(level.get("description"), str) and level["description"] for level in levels
    ):
        return instructions
    lines = []
    for index, level in enumerate(levels):
        label = level.get("label")
        description = level.get("description")
        if isinstance(description, str) and description:
            lines.append(f"{index}. {label} — {description}")
        else:
            lines.append(f"{index}. {label}")
    rubric = "Levels, lowest to highest:\n" + "\n".join(lines)
    if isinstance(instructions, list):
        # Instructions that carry their own image stay an array; the rubric is
        # one more text block at the end.
        return [*instructions, rubric]
    return f"{instructions}\n\n{rubric}"


def _decision_question_to_systemone(question: dict[str, Any], sink: _ImageSink) -> dict[str, Any]:
    kind = question.get("type")
    instructions = _render_instructions(question.get("instructions"), sink)
    if kind == "predicate":
        # lossy: Decisions predicates carry no rubric, so the ``noul`` criteria
        # map is omitted rather than invented.
        return {"type": "noul", "instructions": instructions}
    if kind == "choice":
        criteria: dict[str, Any] = {}
        for option in question.get("choices") or []:
            if not isinstance(option, dict):
                continue
            criteria[choice_key(option.get("value"))] = option.get("description")
        return {"type": "choice", "instructions": instructions, "criteria": criteria}
    if kind == "score":
        levels = [level for level in question.get("levels") or [] if isinstance(level, dict)]
        return {
            "type": "score",
            "instructions": _score_instructions(instructions, levels),
            "criteria": [level.get("label") for level in levels],
        }
    # A question type System One cannot express is passed through unchanged, so
    # an upstream that understands it still receives the question.
    return dict(question)


def decisions_to_systemone_request(
    request: InternalDecisionRequest,
    image_channel: SystemOneImageChannel | None = None,
    *,
    share_question_images: bool = False,
) -> InternalSystemOneRequest:
    """Convert a Decisions request into the System One request that answers it.

    ``image_channel`` is the target upstream's declaration; a channel-less upstream
    receives the text alone. ``share_question_images`` collects a question's own
    images into the shared evidence for a channel whose instructions take text only.
    """
    # System One keys questions in a map, so bridge-only collisions are refused
    # here rather than in the shared Decisions schema (native OpenAI accepts them).
    names: list[str] = []
    for question in request.questions:
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        if name is not None:
            if name.startswith(UNNAMED_KEY_PREFIX):
                raise ValidationError(
                    message=(
                        f"question names starting with '{UNNAMED_KEY_PREFIX}' are reserved "
                        "when bridging to System One"
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
            names.append(name)
        if question.get("type") == "choice":
            keys = [
                choice_key(option.get("value"))
                for option in question.get("choices") or []
                if isinstance(option, dict)
            ]
            if len(keys) != len(set(keys)):
                raise ValidationError(
                    message=(
                        "choice option values must be distinct when bridging to System One "
                        "(a boolean and its string form collapse into one criteria key)"
                    ),
                    code="invalid_request_error",
                    status_code=400,
                )
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValidationError(
            message=(
                "question names must be unique when bridging to System One; repeated: "
                f"{', '.join(duplicates)}"
            ),
            code="invalid_request_error",
            status_code=400,
        )

    sink = _ImageSink(image_channel, share_question_images=share_question_images)
    state = _render_segments(_decision_input_segments(request.input), sink, place="input")
    questions: dict[str, Any] = {}
    for index, question in enumerate(request.questions):
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        key = name if name is not None else _unnamed_key(index)
        questions[key] = _decision_question_to_systemone(question, sink)
    if sink.collected:
        # An image a question carried on a channel whose questions take none:
        # it joins the shared evidence. # lossy: its position and question scoping.
        state = _with_collected_media(state, sink.collected, image_channel or "content_parts")
    extra: dict[str, Any] = {}
    if sink.images:
        extra["images"] = sink.images
    if sink.assets:
        extra["assets"] = sink.assets
    return InternalSystemOneRequest(
        model=request.model,
        state=state,
        questions=questions,
        extra=extra,
        metadata=request.metadata,
        params=request.params,
        _override_injected_keys=set(request._override_injected_keys),
        user_facing_model=request.user_facing_model,
    )


def _question_for_answer(
    questions: list[Any], key: str, index: int
) -> tuple[dict[str, Any] | None, str | None]:
    """Find the Decisions question an answer belongs to.

    Prefers the answer key (the question's ``name`` or its synthetic key); the
    positional fallback serves an upstream that kept order but renamed keys.
    """
    for position, question in enumerate(questions):
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        effective_name = name if name is not None else _unnamed_key(position)
        if effective_name == key:
            return question, name
    if 0 <= index < len(questions) and isinstance(questions[index], dict):
        return questions[index], key
    return None, key


def _typed_choice_value(question: dict[str, Any] | None, value: Any) -> Any:
    """Restore a System One choice key to the typed value the client sent."""
    for option in (question or {}).get("choices") or []:
        if isinstance(option, dict) and choice_key(option.get("value")) == value:
            return option.get("value")
    return value


def _choice_probabilities(question: dict[str, Any] | None, raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, dict):
        return []
    return [
        {"value": _typed_choice_value(question, key), "probability": probability}
        for key, probability in raw.items()
    ]


def _score_probabilities(
    question: dict[str, Any] | None, raw: Any, legend: Any
) -> list[dict[str, Any]]:
    """Convert System One's index-keyed score distribution into Decisions' array.

    Labels come from the question the client sent; the upstream's legend is the
    fallback for a level the question did not declare.
    """
    if not isinstance(raw, dict):
        return []
    levels = [level for level in (question or {}).get("levels") or [] if isinstance(level, dict)]
    legend = legend if isinstance(legend, dict) else {}
    probabilities: list[dict[str, Any]] = []
    for key, probability in raw.items():
        try:
            value = int(key)
        except TypeError, ValueError:
            continue
        label: str | None = None
        if 0 <= value < len(levels):
            declared = levels[value].get("label")
            if isinstance(declared, str):
                label = declared
        if label is None:
            reported = legend.get(str(key))
            label = reported if isinstance(reported, str) else str(key)
        probabilities.append({"value": value, "label": label, "probability": probability})
    return probabilities


def _systemone_answer_to_decision(
    raw: Any, question: dict[str, Any] | None, name: str | None
) -> dict[str, Any]:
    """Convert one System One answer into its Decisions form.

    ``name`` is always written, ``None`` for an unnamed question: the official
    response contract requires it on every completed answer.
    """
    if not isinstance(raw, dict):
        # A bare scalar from an upstream that omitted the answer envelope:
        # a predicate probability (number) or a choice value (string).
        numeric = isinstance(raw, (int, float)) and not isinstance(raw, bool)
        answer = (
            {"type": "predicate", "probability": raw}
            if numeric
            else {"type": "choice", "choice": raw}
        )
    elif raw.get("type") == "noul":
        answer = {"type": "predicate", "probability": raw.get("noul")}
    elif raw.get("type") == "choice":
        if raw.get("confidence") is None:
            raise ProviderError(
                message=(
                    f"System One answer '{name}' omitted required field 'confidence' for a "
                    "choice question; the Decisions response requires it."
                ),
                error_type="api_error",
                status_code=502,
                provider_name="systemone-bridge",
            )
        answer = {
            "type": "choice",
            "choice": _typed_choice_value(question, raw.get("choice")),
            "probabilities": _choice_probabilities(question, raw.get("probabilities")),
            "confidence": raw["confidence"],
        }
    elif raw.get("type") == "score":
        if raw.get("confidence") is None:
            raise ProviderError(
                message=(
                    f"System One answer '{name}' omitted required field 'confidence' for a "
                    "score question; the Decisions response requires it."
                ),
                error_type="api_error",
                status_code=502,
                provider_name="systemone-bridge",
            )
        answer = {
            "type": "score",
            "score": raw.get("score"),
            "probabilities": _score_probabilities(
                question, raw.get("probabilities"), raw.get("legend")
            ),
            "confidence": raw["confidence"],
        }
    else:
        # Unknown or already-Decisions shape: pass it through rather than dropping
        # a question's answer.
        answer = dict(raw)
    answer["name"] = name
    return answer


def systemone_to_decisions_response(
    response: InternalSystemOneResponse, request: InternalDecisionRequest
) -> InternalDecisionResponse:
    """Convert the System One answers to a Decisions response.

    The wire promises one answer per question, in question order, so answers are
    looked up by key and unclaimed upstream answers are appended, never dropped.
    ``systemone_usage`` is dropped: it is not the Decisions usage shape.
    """
    answers: list[dict[str, Any]] = []
    claimed_keys: set[str] = set()
    for position, question in enumerate(request.questions):
        if not isinstance(question, dict):
            continue
        name = _question_name(question)
        key = name if name is not None else _unnamed_key(position)
        raw = response.answers.get(key)
        if raw is None:
            continue
        claimed_keys.add(key)
        answers.append(_systemone_answer_to_decision(raw, question, _question_name(question)))
    for index, (key, raw) in enumerate(response.answers.items()):
        if key in claimed_keys:
            continue
        question, name = _question_for_answer(request.questions, key, index)
        answers.append(_systemone_answer_to_decision(raw, question, name))
    return InternalDecisionResponse(
        model=response.model,
        answers=answers,
        usage=response.usage,
        id=response.id,
        provider=response.provider,
        request_id=response.request_id,
        provider_info={
            key: value for key, value in response.provider_info.items() if key != "systemone_usage"
        },
    )


def _rubric_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if value is None:
        return None
    return _json_text(value)


def _noul_instructions(instructions: Any, criteria: Any) -> Any:
    """Fold a ``noul`` rubric into the instructions Decisions can carry.

    ``# lossy``: the ``predicate`` envelope has no rubric field, so structured
    criterion guidance is serialized into the text instructions.
    """
    if not isinstance(criteria, dict):
        return instructions
    parts = []
    for key in ("true", "false"):
        description = _rubric_text(criteria.get(key))
        if description:
            parts.append(f"Answer {key} when: {description}")
    if not parts:
        return instructions
    rubric = "\n".join(parts)
    if isinstance(instructions, list):
        return [*instructions, {"type": "input_text", "text": rubric}]
    return f"{instructions}\n\n{rubric}"


def _level_from_systemone(entry: Any) -> dict[str, Any]:
    if isinstance(entry, str):
        return {"label": entry}
    if isinstance(entry, dict):
        label = entry.get("label")
        if isinstance(label, str):
            level: dict[str, Any] = {"label": label}
            description = _rubric_text(entry.get("description"))
            if description is not None:
                level["description"] = description
            return level
    # A structured level with no label: keep the whole thing readable as one.
    return {"label": _json_text(entry)}


def _decision_image_part_from_url(url: Any) -> dict[str, Any] | None:
    """A Decisions ``input_image`` part when ``url`` is a value the wire accepts."""
    if not isinstance(url, str):
        return None
    if url.startswith(("http://", "https://")) or (url.startswith("data:") and ";base64," in url):
        return {"type": "input_image", "image_url": url}
    return None


def _systemone_content_segment(part: Any) -> _Segment | None:
    """One Chat/Gemini-style media part rendered as a Decisions segment."""
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if kind == "text" and isinstance(part.get("text"), str):
        return ("text", part["text"])
    if kind == "image_url":
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if _decision_image_part_from_url(url) is not None:
            return ("image", url)
        return None
    if kind == "image":
        data = part.get("data")
        media_type = part.get("mime_type")
        if isinstance(data, str) and data and isinstance(media_type, str) and media_type:
            url = f"data:{media_type};base64,{data}"
            if _decision_image_part_from_url(url) is not None:
                return ("image", url)
        uri = part.get("uri")
        if _decision_image_part_from_url(uri) is not None:
            return ("image", uri)
    return None


def _systemone_content_segments(value: Any) -> list[_Segment] | None:
    """Recognise a single content block or a content-block array on System One.

    OpenRouter and OpenCode read Chat-style ``image_url`` parts in ``state``;
    Gemini reads typed ``text``/``image`` blocks. Arbitrary structured state keeps
    the JSON-text fallback unless at least one item is such a content block.
    """
    if isinstance(value, dict):
        segment = _systemone_content_segment(value)
        return [segment] if segment is not None else None
    if not isinstance(value, list):
        return None
    recognised = any(
        isinstance(item, dict) and _systemone_content_segment(item) is not None for item in value
    )
    if not recognised:
        return None
    segments: list[_Segment] = []
    for item in value:
        segment = _systemone_content_segment(item)
        if segment is not None:
            segments.append(segment)
        elif isinstance(item, str):
            segments.append(("text", item))
        else:
            segments.append(("text", _json_text(item)))
    return segments


def _decision_content_parts(segments: list[_Segment]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for kind, value in segments:
        if kind == "text":
            if value:
                parts.append({"type": "input_text", "text": value})
            continue
        image = _decision_image_part_from_url(value)
        if image is not None:
            parts.append(image)
    return parts


def _decision_instructions(instructions: Any) -> Any:
    """Render System One instructions for the Decisions question envelope."""
    if instructions is None:
        return ""
    if isinstance(instructions, str):
        return instructions
    segments = _systemone_content_segments(instructions)
    if segments is None:
        # Decisions takes a string or content parts; a structured payload holding
        # the question plus data cannot be flattened without losing its shape.
        return _json_text(instructions)
    if not any(kind == "image" for kind, _ in segments):
        return "\n\n".join(value for _, value in segments) or instructions
    return _decision_content_parts(segments)


def _systemone_question_to_decision(
    question: dict[str, Any], name: str, model: str
) -> dict[str, Any]:
    instructions = _decision_instructions(question.get("instructions"))
    kind = question.get("type")
    criteria = question.get("criteria")
    if kind == "noul":
        return {
            "type": "predicate",
            "name": name,
            "instructions": _noul_instructions(instructions, criteria),
        }
    if kind == "choice":
        choices: list[dict[str, Any]] = []
        if isinstance(criteria, dict):
            for value, description in criteria.items():
                option: dict[str, Any] = {"value": value}
                rendered = _rubric_text(description)
                if rendered is not None:
                    option["description"] = rendered
                choices.append(option)
        return {
            "type": "choice",
            "name": name,
            "instructions": instructions,
            "choices": choices,
        }
    if kind == "score":
        levels = (
            [_level_from_systemone(entry) for entry in criteria]
            if isinstance(criteria, list)
            else []
        )
        return {
            "type": "score",
            "name": name,
            "instructions": instructions,
            "levels": levels,
        }
    raise ValidationError(
        message=(
            f"Question '{name}' uses the System One '{kind}' type, which the Decisions "
            f"endpoint has no counterpart for, so model '{model}' cannot answer it "
            "through /v1/decisions. Send it to /v1/systemone on a provider that serves "
            "that question type."
        ),
        code="invalid_request_error",
        status_code=400,
    )


def systemone_to_decisions_request(request: InternalSystemOneRequest) -> InternalDecisionRequest:
    """Convert a System One request into the Decisions request that answers it.

    A top-level content-part array keeps its images as ``input_image`` parts
    (OpenRouter/OpenCode ``image_url`` parts, Gemini typed image blocks), and
    Ollama's raw-base64 ``images`` become inline data URLs. A structured ``state``
    without recognised content parts stays JSON text.
    """
    state_segments = _systemone_content_segments(request.state)
    if state_segments is None:
        state_text = request.state if isinstance(request.state, str) else _json_text(request.state)
        segments: list[_Segment] = [("text", state_text)]
    else:
        segments = state_segments

    images = request.extra.get("images")
    if isinstance(images, list):
        for entry in images:
            if isinstance(entry, str):
                media_type = image_media_type_from_base64(entry)
                segments.append(("image", f"data:{media_type};base64,{entry}"))

    if any(kind == "image" for kind, _ in segments):
        content = _decision_content_parts(segments)
        payload: Any = [{"role": "user", "content": content}] if content else ""
    elif state_segments is not None:
        payload = "\n\n".join(value for kind, value in segments if kind == "text")
    else:
        payload = segments[0][1]
    questions = [
        _systemone_question_to_decision(question, key, request.model)
        for key, question in request.questions.items()
        if isinstance(question, dict)
    ]
    return InternalDecisionRequest(
        model=request.model,
        input=payload,
        questions=questions,
        metadata=request.metadata,
        params=request.params,
        _override_injected_keys=set(request._override_injected_keys),
        user_facing_model=request.user_facing_model,
    )


def _decision_answer_to_systemone(
    answer: dict[str, Any], question: dict[str, Any] | None
) -> dict[str, Any]:
    kind = answer.get("type")
    if kind == "predicate":
        return {"type": "noul", "noul": answer.get("probability")}
    if kind == "choice":
        probabilities = {
            choice_key(entry.get("value")): entry.get("probability")
            for entry in answer.get("probabilities") or []
            if isinstance(entry, dict)
        }
        result: dict[str, Any] = {
            "type": "choice",
            "choice": choice_key(answer.get("choice")),
            "probabilities": probabilities,
        }
        if answer.get("confidence") is not None:
            result["confidence"] = answer["confidence"]
        return result
    if kind == "score":
        probabilities: dict[str, Any] = {}
        legend: dict[str, Any] = {}
        for entry in answer.get("probabilities") or []:
            if not isinstance(entry, dict):
                continue
            index = entry.get("value")
            probabilities[str(index)] = entry.get("probability")
            legend[str(index)] = entry.get("label")
        result = {
            "type": "score",
            "score": answer.get("score"),
            "probabilities": probabilities,
            "legend": legend,
        }
        if answer.get("confidence") is not None:
            result["confidence"] = answer["confidence"]
        return result
    # Refusal or an answer type System One does not model: passed through so the
    # client sees what the upstream gave. ``name`` moves to the map key.
    return {key: value for key, value in answer.items() if key != "name"}


def decisions_to_systemone_response(
    response: InternalDecisionResponse, request: InternalSystemOneRequest
) -> InternalSystemOneResponse:
    """Convert the Decisions answers to a System One response.

    Answers are keyed by the client's question ids, in the client's order;
    ``decisions_usage`` is dropped because the wire reports a flat pair.
    """
    keys = list(request.questions)
    answers: dict[str, Any] = {}
    for index, answer in enumerate(response.answers):
        if not isinstance(answer, dict):
            continue
        key = keys[index] if index < len(keys) else f"answer_{index}"
        question = request.questions.get(key)
        answers[key] = _decision_answer_to_systemone(
            answer, question if isinstance(question, dict) else None
        )
    return InternalSystemOneResponse(
        model=response.model,
        answers=answers,
        usage=response.usage,
        id=response.id,
        provider=response.provider,
        request_id=response.request_id,
        provider_info={
            key: value for key, value in response.provider_info.items() if key != "decisions_usage"
        },
    )


__all__ = [
    "ASSET_PLACEHOLDER_PREFIX",
    "UNNAMED_KEY_PREFIX",
    "choice_key",
    "decisions_to_systemone_request",
    "decisions_to_systemone_response",
    "systemone_to_decisions_request",
    "systemone_to_decisions_response",
]
