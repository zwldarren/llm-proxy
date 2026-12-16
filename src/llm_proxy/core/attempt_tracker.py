from dataclasses import dataclass


@dataclass
class ProviderAttempt:
    provider_name: str
    provider_model_name: str | None
    priority: int
    attempt_number: int
    success: bool = False
    error: Exception | None = None
    status_code: int | None = None
    response_time_ms: int | None = None
    key_id: int | None = None
    key_label: str | None = None


__all__ = [
    "ProviderAttempt",
]
