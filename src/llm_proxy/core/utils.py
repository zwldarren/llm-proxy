import asyncio
import re
import uuid
from collections.abc import Callable
from typing import Any

from llm_proxy.observability.logger import get_logger

logger = get_logger(__name__)


async def quiet_aclose(agen: Any) -> None:
    """Close an async iterator, never raising.

    Teardown can close one generator twice at once: an explicit ``finally``
    (often inside an ``asyncio.shield`` task) and asyncio's async-gen GC
    finalizer, which schedules its own ``aclose()``. The loser raises
    ``RuntimeError: aclose(): asynchronous generator is already running``,
    surfacing as "Task exception was never retrieved" in an orphaned
    shield/finalizer task. The race is benign: whichever close wins finishes
    the cleanup.
    """
    aclose = getattr(agen, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except asyncio.CancelledError:
        pass
    except RuntimeError as exc:
        if "already running" not in str(exc):
            logger.debug(f"Ignoring RuntimeError while closing async generator: {exc}")
    except Exception as exc:
        logger.debug(f"Ignoring error while closing async generator: {exc}")


def install_asyncgen_close_race_filter() -> Callable[[], None]:
    """Demote the benign async-gen close race to DEBUG on the running loop.

    :func:`quiet_aclose` guards explicit closes, but the GC finalizer still
    schedules a raw ``aclose()`` that can lose the same race and log the
    ``RuntimeError`` as an ERROR-level "Task exception was never retrieved".
    Every other loop exception passes through.

    Returns a restore function that reinstalls the previous handler.
    """
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def _handler(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, RuntimeError) and "asynchronous generator is already running" in str(
            exc
        ):
            logger.debug(f"Ignoring benign async generator close race: {exc}")
            return
        if previous is not None:
            previous(loop, context)
        else:
            loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)

    def _restore() -> None:
        loop.set_exception_handler(previous)

    return _restore


def generate_response_id() -> str:
    """Generate a response id in ``resp_<24-char hex>`` form."""
    return f"resp_{uuid.uuid4().hex[:24]}"


def safe_int(value: Any, default: int = 0) -> int:
    """Coerce a value to int, returning *default* when it cannot be read."""
    if value is None:
        return default
    try:
        return int(value)
    except ValueError, TypeError:
        return default


def optional_int(value: Any) -> int | None:
    """Coerce an optional upstream numeric field, tolerating strings and nulls."""
    try:
        return int(value)
    except TypeError, ValueError:
        return None


def coerce_float(value: Any) -> float | None:
    """Best-effort float coercion for optional payload fields.

    Returns ``None`` for a missing or unreadable value, so callers can tell
    "unset" apart from a real zero.
    """
    try:
        return float(value) if value is not None else None
    except ValueError, TypeError:
        return None


def read_field(source: Any, name: str) -> Any:
    """Read one field from a validated model or a raw JSON dict of the same shape.

    Pricing overlays reach their readers in both shapes: validated config models
    on the load path, stored JSON on the billing path. A missing field reads as
    ``None``, which is how callers tell "unset" from a real zero.
    """
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce a value to float, returning *default* when it cannot be read."""
    coerced = coerce_float(value)
    return default if coerced is None else coerced


# ``data:<media_type>[;param=value]*;base64,<data>``
_DATA_URI_PATTERN = re.compile(
    r"data:([^;,]+)(?:;[^;,]*)*;base64,(.+)",
    re.IGNORECASE | re.DOTALL,
)


def parse_data_uri(url: str) -> tuple[str | None, str] | None:
    """Split a data URI into ``(media_type, base64_data)``, None if unparseable.

    ``media_type`` is None when the URI carries none.
    """
    if url[:5].lower() != "data:":
        return None

    match = _DATA_URI_PATTERN.prefixmatch(url)
    if not match:
        return None

    media_type = match.group(1).strip() or None
    data = "".join(match.group(2).split())
    if not data:
        return None
    return media_type, data


#: Filename/URL-path suffixes that carry an image, mapped to their media type.
_IMAGE_NAME_SUFFIXES: frozendict[str, str] = frozendict(
    {
        ".avif": "image/avif",
        ".bmp": "image/bmp",
        ".gif": "image/gif",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".jpeg": "image/jpeg",
        ".jpg": "image/jpeg",
        ".png": "image/png",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".webp": "image/webp",
    }
)

#: Longer values are payloads, not names: sniffing them wastes CPU and never matches.
_MAX_NAME_SNIFF_LENGTH = 512


def image_media_type_from_name(value: Any) -> str | None:
    """Guess an image media type from a filename or URL (``a.PNG?x=1`` → ``image/png``).

    Providers that carry an image through a generic ``file`` part declare no media
    type, so the name is the only signal that the part is a picture at all.
    """
    if not isinstance(value, str) or not value or len(value) > _MAX_NAME_SNIFF_LENGTH:
        return None
    path = value.split("?", 1)[0].split("#", 1)[0]
    dot = path.rfind(".")
    if dot == -1:
        return None
    return _IMAGE_NAME_SUFFIXES.get(path[dot:].lower())


_HTTP_URL_PREFIXES = ("http://", "https://")


def normalize_media_type(media_type: str) -> str:
    """Lowercase a media type and drop parameters (``image/png`` from ``Image/PNG; q=1``)."""
    return media_type.split(";", 1)[0].strip().lower()


def as_http_url(value: Any) -> str | None:
    """Return *value* when it is an HTTP(S) URL string, else None.

    Recognises a URL parked in a field otherwise reserved for base64 payloads,
    and filters block sources down to fetchable URLs.
    """
    if isinstance(value, str) and value.startswith(_HTTP_URL_PREFIXES):
        return value
    return None


def create_image_source_from_url(url: str, _detail: str | None = None) -> Any:
    """Build an ``ImageSource`` from a data URI or a plain HTTP URL."""
    from llm_proxy.models.types import ImageSource

    if url[:5].lower() == "data:":
        parsed = parse_data_uri(url)
        if parsed:
            media_type, data = parsed
            return ImageSource(type="base64", data=data, media_type=media_type)
        return None
    else:
        return ImageSource(type="url", data=url, media_type=None)
