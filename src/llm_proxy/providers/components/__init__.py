"""Composable components for provider adapters.

HttpTransport owns the HTTP client lifecycle, streaming POST and status checks;
RetryPolicy owns exponential backoff for operations and generators;
ErrorTranslator maps transport/HTTP errors to ProviderError.
"""

from llm_proxy.providers.components.error_translator import ErrorTranslator
from llm_proxy.providers.components.http_transport import HttpTransport
from llm_proxy.providers.components.retry_policy import RetryPolicy

__all__ = [
    "ErrorTranslator",
    "HttpTransport",
    "RetryPolicy",
]
