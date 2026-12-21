from enum import StrEnum


class LogType(StrEnum):
    AUDIT = "audit"
    ENDPOINT = "endpoint"
    MCP = "mcp"
    WEB_SEARCH = "web_search"
    #: An internal model call made while a client request waits: today the
    #: routing judge (ADR-0018). Kept out of the endpoint dashboards' request
    #: counts.
    JUDGE = "judge"
    #: A batch job's usage-only spend, written once per batch when its results
    #: are materialized (ADR-0058).
    BATCH = "batch"


class EventType(StrEnum):
    """Audit event types, classified after OWASP and NIST guidelines."""

    AUTHENTICATION = "authentication"  # Login, logout, token refresh
    AUTHORIZATION = "authorization"  # Permission checks
    DATA_ACCESS = "data_access"  # Read operations on sensitive data
    DATA_MODIFICATION = "data_modification"  # Write/update operations
    ADMIN_OPERATION = "admin_operation"  # Admin actions
    SYSTEM_EVENT = "system_event"  # System start/stop, config changes


class ActionCategory(StrEnum):
    """CRUD-style classification of the action performed."""

    CREATE = "create"
    READ = "read"
    UPDATE = "update"
    DELETE = "delete"
    EXECUTE = "execute"


class ResourceType(StrEnum):
    """Classification of the resource an audit event operated on."""

    MODEL = "model"
    API_KEY = "api_key"
    CONFIG = "config"
    LOG = "log"
    PROVIDER = "provider"
    MCP_SERVER = "mcp_server"
    USER = "user"


class Outcome(StrEnum):
    """Outcome of an audit event, classified after NIST SP 800-92."""

    SUCCESS = "success"
    FAILURE = "failure"
    ERROR = "error"
    CANCELLED = "cancelled"


class McpOperationType(StrEnum):
    TOOL_CALL = "tool_call"
    TOOL_LIST = "tool_list"
    RESOURCE_READ = "resource_read"
    RESOURCE_LIST = "resource_list"
    PROMPT_GET = "prompt_get"
    PROMPT_LIST = "prompt_list"
    SERVER_START = "server_start"
    SERVER_STOP = "server_stop"


class McpResourceType(StrEnum):
    TOOL = "tool"
    RESOURCE = "resource"
    PROMPT = "prompt"
    SERVER = "server"


class WebSearchStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    RATE_LIMITED = "rate_limited"
    MAX_USES_EXCEEDED = "max_uses_exceeded"
