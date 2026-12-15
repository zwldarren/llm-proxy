"""Role normalization utilities.

Pure functions rather than a PipelineStage: they are applied on demand, when a
provider rejects a role during retry, not during the initial linear pass.

The transform diverges the parsed conversation from the stashed raw protocol
body, so it sets ``native_request_disabled`` and keeps every raw-reuse path from
resurrecting the rejected roles on the wire.
"""

from typing import TYPE_CHECKING

from llm_proxy.core.errors.classification import role_error_direction
from llm_proxy.models import InternalRequest
from llm_proxy.models.conversation import RoleName, SystemMessage
from llm_proxy.observability.logger import get_logger

if TYPE_CHECKING:
    from llm_proxy.core.adapter import BaseAdapter
    from llm_proxy.core.provider_selector import ProviderSelector

logger = get_logger(__name__)


def normalize_developer_roles(request: InternalRequest) -> bool:
    """Transform developer roles to system. Returns True if any were transformed."""
    transformed = False

    for i, msg in enumerate(request.conversation.system_messages):
        if msg.role == "developer":
            request.conversation.system_messages[i] = SystemMessage(
                role="system",
                content=msg.content,
                name=msg.name,
            )
            transformed = True

    developer_msgs = [msg for msg in request.conversation.messages if msg.role == "developer"]
    if developer_msgs:
        for msg in developer_msgs:
            request.conversation.system_messages.append(
                SystemMessage.from_text(
                    role="system",
                    text=msg.text_content,
                    name=msg.name,
                )
            )
            request.conversation.messages.remove(msg)
        transformed = True

    if transformed:
        request.role_override = "system"
        # Raw reuse would re-send the rejected developer roles and fail
        # identically, so the rest of this request stays on the rebuilt path.
        request.native_request_disabled = True

    return transformed


def normalize_system_roles(request: InternalRequest) -> bool:
    """Transform system roles to developer. Returns True if any were transformed.

    Used when an upstream rejects ``role: "system"`` (ChatGPT/Codex backends,
    newer reasoning models). ``role_override`` makes the rebuilt wire keep
    ``developer`` on paths that would otherwise degrade it back to system.
    """
    transformed = False

    for i, msg in enumerate(request.conversation.system_messages):
        if msg.role == "system":
            request.conversation.system_messages[i] = SystemMessage(
                role="developer",
                content=msg.content,
                name=msg.name,
            )
            transformed = True

    for msg in request.conversation.messages:
        if msg.role == "system":
            msg.role = "developer"
            transformed = True

    if transformed:
        request.role_override = "developer"
        # Native/wire-reuse tiers would forward the rejected system role raw.
        request.native_request_disabled = True

    return transformed


def apply_role_normalization(request: InternalRequest, target_role: RoleName) -> bool:
    """Normalize system-level roles to ``target_role``."""
    if target_role == "developer":
        return normalize_system_roles(request)
    return normalize_developer_roles(request)


def normalize_roles_for_error(request: InternalRequest, error: Exception) -> RoleName:
    """Apply the role transform matching the rejected role; return the target role."""
    target_role: RoleName = "developer" if role_error_direction(error) == "system" else "system"
    apply_role_normalization(request, target_role)
    return target_role


def apply_role_transform_retry(
    request: InternalRequest,
    error: Exception,
    adapter: BaseAdapter,
    orchestrator: ProviderSelector,
) -> RoleName:
    """Normalize the rejected role, learn the preference, and mark the retry."""
    target_role = normalize_roles_for_error(request, error)
    logger.warning(
        f"Role error from {adapter.provider_name}, "
        f"normalizing roles to {target_role!r} and retrying"
    )
    adapter.record_role_preference(target_role, model=request.model)
    orchestrator.mark_role_transformed(target_role)
    return target_role
