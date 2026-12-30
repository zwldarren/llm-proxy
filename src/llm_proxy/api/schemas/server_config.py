"""Admin API schemas for server-level configuration catalogs."""

from types import UnionType
from typing import Any, Literal, Union, cast, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from llm_proxy.config.types.web_search import (
    WebSearchFieldType,
    WebSearchProviderDefinition,
)


def _ui_metadata(field: FieldInfo) -> dict[str, Any]:
    extra = field.json_schema_extra
    if isinstance(extra, dict) and isinstance(extra.get("web_search"), dict):
        return cast(dict[str, Any], extra["web_search"])
    return {}


def _value_annotation(field: FieldInfo) -> Any:
    annotation = field.annotation
    if get_origin(annotation) in (Union, UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _number_bounds(field: FieldInfo) -> tuple[float | None, float | None]:
    minimum = maximum = None
    for constraint in field.metadata:
        value = getattr(constraint, "ge", None)
        if isinstance(value, int | float) and not isinstance(value, bool):
            minimum = value
        value = getattr(constraint, "le", None)
        if isinstance(value, int | float) and not isinstance(value, bool):
            maximum = value
    return minimum, maximum


class WebSearchProviderField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    label: str
    type: WebSearchFieldType = "text"
    required: bool = False
    choices: list[str] | None = None
    default: Any | None = None
    min: float | None = None
    max: float | None = None
    description: str | None = None
    placeholder: str | None = None

    @classmethod
    def from_model(cls, name: str, field: FieldInfo) -> WebSearchProviderField | None:
        metadata = _ui_metadata(field)
        if metadata.get("hidden"):
            return None
        annotation = _value_annotation(field)
        choices = None
        if get_origin(annotation) is Literal:
            raw_choices = get_args(annotation)
            if not all(isinstance(choice, str) for choice in raw_choices):
                raise TypeError(f"Web search choice field {name} must contain strings")
            field_type: WebSearchFieldType = "select"
            choices = list(raw_choices)
        elif annotation is bool:
            field_type = "boolean"
        elif annotation in (int, float):
            field_type = "number"
        elif annotation is str:
            field_type = "password" if metadata.get("secret") else "text"
        else:
            raise TypeError(f"Web search field {name} needs an explicit supported UI type")
        default = field.get_default(call_default_factory=True)
        if default is PydanticUndefined:
            default = None
        minimum, maximum = _number_bounds(field)
        return cls(
            name=name,
            label=field.title or name.replace("_", " ").capitalize(),
            type=field_type,
            required=field.is_required(),
            choices=choices,
            default=default,
            min=minimum,
            max=maximum,
            description=field.description,
            placeholder=metadata.get("placeholder"),
        )


class WebSearchProviderDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    label: str
    description: str | None = None
    fields: list[WebSearchProviderField] = Field(default_factory=list)

    @classmethod
    def from_definition(cls, definition: WebSearchProviderDefinition) -> WebSearchProviderDetails:
        fields = []
        for name, field in definition.config_model.model_fields.items():
            descriptor = WebSearchProviderField.from_model(name, field)
            if descriptor is not None:
                fields.append(descriptor)
        return cls(
            name=definition.name,
            label=definition.label,
            description=definition.description,
            fields=fields,
        )


class WebSearchProvidersResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: list[WebSearchProviderDetails] = Field(default_factory=list)


class BenchmarkSyncStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    url: str
    refresh_interval_s: int
    last_synced_at: float | None = None
    last_error: str | None = None
    catalog_size: int = 0
    matched_count: int = 0
    total_auto_eligible: int = 0


class ModelRoutingProfileRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    effective_quality_tier: Literal["ECONOMY", "BALANCED", "PREMIUM"]
    quality_tier_source: Literal["manual", "benchmark", "price"]
    effective_overall_prior: float | None = None
    synced_overall_prior: float | None = None
    synced_task_capabilities: dict[str, float] = Field(default_factory=dict)
    effective_task_capabilities: dict[str, float] = Field(default_factory=dict)
    synced_agentic_prior: float | None = None
    has_manual_overrides: bool = False
    benchmark_slug_override: str | None = None
    matched_slug: str | None = None


class ModelExperienceBucketRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: str
    bucket: str
    samples: int
    quality_samples: int
    reward_mean: float
    reliability: float
    updated_at: float


class ModelExperienceSummaryRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    samples: int
    quality_samples: int
    reward_mean: float
    reliability: float
    latency: float
    cache_affinity: float
    feedback: float
    buckets: list[ModelExperienceBucketRead] = Field(default_factory=list)


class SmartRoutingStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmarks: BenchmarkSyncStatus
    profiles: dict[str, ModelRoutingProfileRead] = Field(default_factory=dict)
    experience: list[ModelExperienceSummaryRead] = Field(default_factory=list)


class ExperienceResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None


class ExperienceResetResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cleared: int
    model: str | None = None
