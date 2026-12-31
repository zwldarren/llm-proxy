/**
 * Token rates one overlay (context tier, time window, service tier) may replace.
 * Unset dimensions inherit the model/provider base price.
 */
export interface TokenRateOverrides {
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  reasoning_cost_per_1m?: number | null;
  audio_input_cost_per_1m?: number | null;
  audio_output_cost_per_1m?: number | null;
  image_input_cost_per_1m?: number | null;
}

/** One context-based pricing tier: applies from `threshold` input tokens up. */
export interface PricingTier extends TokenRateOverrides {
  /** Input token count at which this tier starts applying. */
  threshold: number;
}

/**
 * One time-of-day price window (peak/off-peak).
 *
 * Applies to a request that STARTED inside it, read on `timezone`'s clock;
 * `end` at or before `start` wraps past midnight, and `days` names the weekday
 * the window starts on (0=Monday). Empty `days` means every day.
 */
export interface PricingTimeWindow extends TokenRateOverrides {
  /** Window start, `HH:MM` in `timezone` (inclusive). */
  start: string;
  /** Window end, `HH:MM` in `timezone` (exclusive); wraps past midnight. */
  end: string;
  /** ISO weekdays the window starts on (0=Monday .. 6=Sunday). */
  days?: number[];
  /** IANA timezone the window's clock is read in. */
  timezone?: string;
}

/** Rate overrides for one service tier (flex, priority, ...). */
export type ServiceTierRates = TokenRateOverrides;

/** Per-service-tier rates keyed by mode name. */
export type ServiceTierPricing = Record<string, ServiceTierRates>;

export interface ModelProviderMapping {
  provider_name: string;
  /**
   * Priority for provider selection (higher = preferred).
   * @default 0
   */
  priority?: number;
  /**
   * Relative share of traffic this mapping receives inside its priority group
   * (1 = normal, 2 = twice as likely as a 1, 0 = last-resort only).
   * @default 1
   */
  weight?: number;
  /**
   * The model name to use with this provider (e.g., 'gpt-4o', 'claude-3-opus').
   */
  provider_model_name: string;
  /**
   * Cost per 1M input tokens in USD (overrides model-level pricing).
   */
  input_cost_per_1m?: number | null;
  /**
   * Cost per 1M output tokens in USD (overrides profile and model-level pricing).
   */
  output_cost_per_1m?: number | null;
  /**
   * Cost per 1M cached read tokens in USD.
   */
  cached_read_cost_per_1m?: number | null;
  /**
   * Cost per 1M cached write tokens in USD.
   */
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  /**
   * Cost per 1M audio input tokens in USD.
   */
  audio_input_cost_per_1m?: number | null;
  /**
   * Cost per 1M audio output tokens in USD.
   */
  audio_output_cost_per_1m?: number | null;
  /**
   * Cost per 1M image input tokens in USD.
   */
  image_input_cost_per_1m?: number | null;
  /**
   * Cost per 1M reasoning (thinking) tokens in USD.
   */
  reasoning_cost_per_1m?: number | null;
  /**
   * Cost per generated image in USD.
   */
  cost_per_image?: number | null;
  /**
   * Cost per minute of audio (STT) in USD.
   */
  audio_cost_per_minute?: number | null;
  /**
   * Cost per 1M characters (TTS) in USD.
   */
  tts_cost_per_1m_chars?: number | null;
  /**
   * Cost per 1k web search requests in USD.
   */
  web_search_cost_per_1k?: number | null;
  /**
   * Context-based pricing tiers (override model-level tiers).
   */
  pricing_tiers?: PricingTier[] | null;
  /**
   * Time-of-day price windows (override model-level windows).
   */
  pricing_time_windows?: PricingTimeWindow[] | null;
  /**
   * Per-service-tier rate overrides (override model-level ones).
   */
  service_tier_pricing?: ServiceTierPricing | null;
  /**
   * Parameter overrides to enforce for requests via this provider.
   */
  parameter_overrides?: Record<string, unknown>;
}

interface ModelBase {
  name: string; // Model name used by clients to request this model
  providers: ModelProviderMapping[]; // List of providers with their model names
  timeout?: number | null;
  max_retries?: number | null;
  model_metadata?: Record<string, unknown>;
  parameter_overrides?: Record<string, unknown> | null;
  /**
   * Default pricing per 1M tokens in USD (used when provider-level pricing not set).
   */
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  audio_input_cost_per_1m?: number | null;
  audio_output_cost_per_1m?: number | null;
  /**
   * Default cost per 1M image input tokens in USD.
   */
  image_input_cost_per_1m?: number | null;
  /**
   * Default cost per 1M reasoning (thinking) tokens in USD.
   */
  reasoning_cost_per_1m?: number | null;
  /**
   * Default cost per generated image in USD.
   */
  cost_per_image?: number | null;
  /**
   * Default cost per minute of audio (STT) in USD.
   */
  audio_cost_per_minute?: number | null;
  /**
   * Default cost per 1M characters (TTS) in USD.
   */
  tts_cost_per_1m_chars?: number | null;
  /**
   * Default cost per 1k web search requests in USD.
   */
  web_search_cost_per_1k?: number | null;
  /**
   * Context-based pricing tiers: each entry applies from its threshold up,
   * inheriting base rates for any unset dimension.
   */
  pricing_tiers?: PricingTier[] | null;
  /**
   * Time-of-day price windows (peak/off-peak): a request that started inside
   * one bills at that window's rates, otherwise at the base rates.
   */
  pricing_time_windows?: PricingTimeWindow[] | null;
  /**
   * Per-service-tier rate overrides keyed by mode name (flex, priority, ...).
   */
  service_tier_pricing?: ServiceTierPricing | null;
  icon_url?: string | null;
  /** Smart routing: eligible for automatic candidate pool selection */
  auto_eligible?: boolean;
  /** Smart routing: served quality tier (ECONOMY | BALANCED | PREMIUM) */
  quality_tier?: "ECONOMY" | "BALANCED" | "PREMIUM" | "" | null;
  /** Smart routing: explicit assignment to virtual models (fast, auto, best) */
  routing_assignments?: string[] | null;
  routing_effort_by_tier?: Record<string, string> | null;
  supports_tools?: boolean | null;
  routing_capabilities?: Record<string, number> | null;
  /** OpenRouter model slug whose synced benchmark scores apply; blank auto-matches */
  routing_benchmark_slug?: string | null;
  /** Whether this model supports image input */
  supports_images?: boolean;
  /** Whether this model accepts audio input */
  supports_audio_input?: boolean;
  /** Whether this model accepts video input */
  supports_video_input?: boolean;
  /** Whether this is an image generation model */
  supports_image_generation?: boolean;
  /** Whether this is a text-to-speech model */
  supports_tts?: boolean;
  /** Whether this is a speech-to-text (transcription) model */
  supports_stt?: boolean;
  /** Whether this is an embedding model */
  supports_embedding?: boolean;
  /** Whether this is a reranker model (e.g. /v1/rerank) */
  supports_rerank?: boolean;
  /** Whether this model is served through the Realtime WebSocket relay */
  supports_realtime?: boolean;
  /** Whether this model serves System One evaluations (e.g. /v1/systemone) */
  supports_systemone?: boolean;
  /** models.dev: attachment — supports file attachments (display-only) */
  attachment?: boolean;
  /** models.dev: reasoning — produces reasoning/thinking output (display-only) */
  reasoning?: boolean;
  /** models.dev: tool_call — supports tool/function calling (display-only) */
  tool_call?: boolean;
  /** models.dev: structured_output — supports JSON-schema output (display-only) */
  structured_output?: boolean;
  /** models.dev: temperature — supports temperature sampling (display-only) */
  temperature?: boolean;
  /** models.dev: experimental — experimental model (display-only) */
  experimental?: boolean;
  /** models.dev: open_weights — openly available weights (display-only) */
  open_weights?: boolean;
  /** models.dev: status — lifecycle status, 'beta' or 'deprecated' */
  status?: ModelStatus | null;
  /** models.dev: family — model family identifier */
  family?: string | null;
  /** models.dev: knowledge — knowledge cutoff date (YYYY-MM-DD) */
  knowledge?: string | null;
  /** models.dev: release_date (YYYY-MM-DD) */
  release_date?: string | null;
  /** models.dev: limit.output — maximum output tokens in a single response */
  max_output_tokens?: number | null;
  /** Human-readable description shown in the model catalog */
  description?: string | null;
  /** URL to the model's homepage or Hugging Face page */
  homepage_url?: string | null;
  /** Maximum context length in tokens */
  context_length?: number | null;
}

export interface ModelCreate extends ModelBase {}

export interface ModelUpdate {
  name?: string | null;
  providers?: ModelProviderMapping[] | null;
  routing_effort_by_tier?: Record<string, string> | null;
  supports_tools?: boolean | null;
  routing_capabilities?: Record<string, number> | null;
  routing_benchmark_slug?: string | null;
  timeout?: number | null;
  max_retries?: number | null;
  model_metadata?: Record<string, unknown> | null;
  parameter_overrides?: Record<string, unknown> | null;
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  audio_input_cost_per_1m?: number | null;
  audio_output_cost_per_1m?: number | null;
  image_input_cost_per_1m?: number | null;
  reasoning_cost_per_1m?: number | null;
  cost_per_image?: number | null;
  audio_cost_per_minute?: number | null;
  tts_cost_per_1m_chars?: number | null;
  web_search_cost_per_1k?: number | null;
  pricing_tiers?: PricingTier[] | null;
  pricing_time_windows?: PricingTimeWindow[] | null;
  service_tier_pricing?: ServiceTierPricing | null;
  icon_url?: string | null;
  auto_eligible?: boolean | null;
  supports_images?: boolean | null;
  supports_audio_input?: boolean | null;
  supports_video_input?: boolean | null;
  supports_image_generation?: boolean | null;
  supports_tts?: boolean | null;
  supports_stt?: boolean | null;
  supports_embedding?: boolean | null;
  supports_rerank?: boolean | null;
  supports_realtime?: boolean | null;
  supports_systemone?: boolean | null;
  attachment?: boolean | null;
  reasoning?: boolean | null;
  tool_call?: boolean | null;
  structured_output?: boolean | null;
  temperature?: boolean | null;
  experimental?: boolean | null;
  open_weights?: boolean | null;
  status?: ModelStatus | null;
  family?: string | null;
  knowledge?: string | null;
  release_date?: string | null;
  max_output_tokens?: number | null;
  quality_tier?: "ECONOMY" | "BALANCED" | "PREMIUM" | "" | null;
  routing_assignments?: string[] | null;
  description?: string | null;
  homepage_url?: string | null;
  context_length?: number | null;
}

export interface ModelRead extends ModelBase {
  id: number;
  /** Display capabilities derived backend-side from supports_* flags and models.dev attributes. */
  capabilities?: ModelCapability[];
}

/** models.dev lifecycle status. */
export type ModelStatus = "beta" | "deprecated";

/**
 * Model capability tags derived by the catalog endpoint.
 * Proxy-bound flags first, then informational models.dev attributes.
 */
export type ModelCapability =
  | "vision"
  | "audio_input"
  | "video_input"
  | "image_generation"
  | "tts"
  | "stt"
  | "embedding"
  | "rerank"
  | "realtime"
  | "systemone"
  | "reasoning"
  | "tool_call"
  | "structured_output"
  | "attachment"
  | "temperature"
  | "open_weights"
  | "experimental";

export interface ModelBatchFailure {
  name: string;
  reason: string;
}

export type ModelBatchImportConflictStrategy = "skip" | "attach_provider";

export interface ModelBatchImportItem {
  name: string;
  provider_model_name: string;
  priority?: number | null;
  weight?: number | null;
  description?: string | null;
  context_length?: number | null;
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  supports_images?: boolean | null;
  supports_audio_input?: boolean | null;
  supports_video_input?: boolean | null;
  supports_image_generation?: boolean | null;
  supports_embedding?: boolean | null;
  supports_tts?: boolean | null;
  supports_stt?: boolean | null;
  reasoning?: boolean | null;
  tool_call?: boolean | null;
  structured_output?: boolean | null;
}

export interface ModelBatchImportRequest {
  provider_name: string;
  conflict_strategy?: ModelBatchImportConflictStrategy;
  default_priority?: number;
  default_weight?: number;
  models: ModelBatchImportItem[];
}

export interface ModelBatchImportResponse {
  created_count: number;
  attached_count: number;
  skipped_count: number;
  failed_count: number;
  created: string[];
  attached: string[];
  skipped: string[];
  failed: ModelBatchFailure[];
}

export type ModelBatchProviderAction = "add" | "remove" | "update_priority";

export interface ModelBatchProviderOperation {
  action: ModelBatchProviderAction;
  provider_name: string;
  provider_model_name_template?: string | null;
  priority?: number | null;
  weight?: number | null;
}

export interface ModelBatchUpdateRequest {
  names: string[];
  provider_operation?: ModelBatchProviderOperation | null;
  timeout?: number | null;
  max_retries?: number | null;
  auto_eligible?: boolean | null;
  quality_tier?: string | null;
  routing_assignments?: string[] | null;
  routing_effort_by_tier?: Record<string, string> | null;
  supports_tools?: boolean | null;
  routing_capabilities?: Record<string, number> | null;
  status?: ModelStatus | null;
  family?: string | null;
  supports_images?: boolean | null;
  supports_audio_input?: boolean | null;
  supports_video_input?: boolean | null;
  supports_image_generation?: boolean | null;
  supports_tts?: boolean | null;
  supports_stt?: boolean | null;
  supports_embedding?: boolean | null;
  supports_rerank?: boolean | null;
  supports_realtime?: boolean | null;
  supports_systemone?: boolean | null;
  attachment?: boolean | null;
  reasoning?: boolean | null;
  tool_call?: boolean | null;
  structured_output?: boolean | null;
  temperature?: boolean | null;
  experimental?: boolean | null;
  open_weights?: boolean | null;
}

export interface ModelBatchUpdateResponse {
  updated_count: number;
  skipped_count: number;
  failed_count: number;
  updated: string[];
  skipped: string[];
  failed: ModelBatchFailure[];
}

export interface ModelBatchDeleteRequest {
  names: string[];
}

export interface ModelBatchDeleteResponse {
  deleted_count: number;
  not_found_count: number;
  deleted: string[];
  not_found: string[];
}

/** Display-oriented model entry for the public model catalog (model plaza). */
export interface ModelCatalogEntry {
  name: string;
  icon_url?: string | null;
  description?: string | null;
  homepage_url?: string | null;
  context_length?: number | null;
  max_output_tokens?: number | null;
  capabilities: ModelCapability[];
  status?: ModelStatus | null;
  family?: string | null;
  knowledge?: string | null;
  release_date?: string | null;
  quality_tier?: "ECONOMY" | "BALANCED" | "PREMIUM" | "" | null;
  provider_names: string[];
}

// ---- Pricing sync (models.dev) ----

interface PricingOption {
  /** Pricing source (models.dev provider key) */
  source: string;
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  reasoning_cost_per_1m?: number | null;
  audio_input_cost_per_1m?: number | null;
  audio_output_cost_per_1m?: number | null;
  tiers?: PricingTier[] | null;
  service_tier_pricing?: ServiceTierPricing | null;
}

export interface SyncPricingResult {
  /** ModelProviderRecord ID (used to apply updates) */
  mapping_id: number;
  model_name: string;
  provider_model_name: string;
  provider: string;
  old_input_cost?: number | null;
  old_output_cost?: number | null;
  new_input_cost?: number | null;
  new_output_cost?: number | null;
  old_cached_read_cost?: number | null;
  new_cached_read_cost?: number | null;
  old_cached_write_cost?: number | null;
  new_cached_write_cost?: number | null;
  old_reasoning_cost?: number | null;
  new_reasoning_cost?: number | null;
  old_audio_input_cost?: number | null;
  new_audio_input_cost?: number | null;
  old_audio_output_cost?: number | null;
  new_audio_output_cost?: number | null;
  old_pricing_tiers?: PricingTier[] | null;
  new_pricing_tiers?: PricingTier[] | null;
  old_service_tier_pricing?: ServiceTierPricing | null;
  new_service_tier_pricing?: ServiceTierPricing | null;
  updated: boolean;
  message: string;
  available_sources: PricingOption[];
  selected_source?: string | null;
}

export interface SyncPricingResponse {
  success: boolean;
  dry_run: boolean;
  total_models: number;
  total_provider_mappings: number;
  updated_count: number;
  skipped_count: number;
  unchanged_count: number;
  results: SyncPricingResult[];
  error?: string | null;
}

export interface PricingUpdateItem {
  mapping_id: number;
  input_cost_per_1m?: number | null;
  output_cost_per_1m?: number | null;
  cached_read_cost_per_1m?: number | null;
  cached_write_cost_per_1m?: number | null;
  /** Cost per 1M cached write tokens for long-lifetime (12h) writes. */
  cached_write_long_cost_per_1m?: number | null;
  audio_input_cost_per_1m?: number | null;
  audio_output_cost_per_1m?: number | null;
  image_input_cost_per_1m?: number | null;
  reasoning_cost_per_1m?: number | null;
  cost_per_image?: number | null;
  audio_cost_per_minute?: number | null;
  tts_cost_per_1m_chars?: number | null;
  web_search_cost_per_1k?: number | null;
  pricing_tiers?: PricingTier[] | null;
  pricing_time_windows?: PricingTimeWindow[] | null;
  service_tier_pricing?: ServiceTierPricing | null;
}

export interface ApplyPricingRequest {
  updates: PricingUpdateItem[];
}

interface ApplyPricingResult {
  mapping_id: number;
  applied: boolean;
  message: string;
}

export interface ApplyPricingResponse {
  success: boolean;
  applied_count: number;
  failed_count: number;
  results: ApplyPricingResult[];
}

// ---- Metadata/capability sync (models.dev) ----

export interface ModelMetadataOption {
  /** models.dev provider key ('' for stored values) */
  source: string;
  supports_images?: boolean | null;
  supports_audio_input?: boolean | null;
  supports_video_input?: boolean | null;
  attachment?: boolean | null;
  reasoning?: boolean | null;
  tool_call?: boolean | null;
  structured_output?: boolean | null;
  temperature?: boolean | null;
  open_weights?: boolean | null;
  status?: string | null;
  family?: string | null;
  knowledge?: string | null;
  release_date?: string | null;
  context_length?: number | null;
  max_output_tokens?: number | null;
}

export interface SyncMetadataResult {
  model_name: string;
  old: ModelMetadataOption;
  available_sources: ModelMetadataOption[];
  selected_source?: string | null;
  message: string;
}

export interface SyncMetadataResponse {
  success: boolean;
  total_models: number;
  changed_count: number;
  unchanged_count: number;
  nodata_count: number;
  results: SyncMetadataResult[];
  error?: string | null;
}

/** Partial-update contract: only explicitly provided fields are written. */
export interface MetadataUpdateItem {
  model_name: string;
  supports_images?: boolean | null;
  supports_audio_input?: boolean | null;
  supports_video_input?: boolean | null;
  attachment?: boolean | null;
  reasoning?: boolean | null;
  tool_call?: boolean | null;
  structured_output?: boolean | null;
  temperature?: boolean | null;
  open_weights?: boolean | null;
  status?: string | null;
  family?: string | null;
  knowledge?: string | null;
  release_date?: string | null;
  context_length?: number | null;
  max_output_tokens?: number | null;
}

export interface ApplyMetadataRequest {
  updates: MetadataUpdateItem[];
}

interface ApplyMetadataResult {
  model_name: string;
  applied: boolean;
  message: string;
}

export interface ApplyMetadataResponse {
  success: boolean;
  applied_count: number;
  failed_count: number;
  results: ApplyMetadataResult[];
}

export interface AppAttribution {
  /** Application URL, sent as OpenRouter's ``HTTP-Referer`` header. */
  url?: string | null;
  /** Application display name, sent as ``X-OpenRouter-Title``. */
  title?: string | null;
  /** OpenRouter marketplace categories (sent comma-separated). */
  categories?: string[] | null;
  /** Whether a newly created OpenRouter app is listed publicly. */
  visibility?: "public" | "hidden" | null;
}

interface ProviderBase {
  name: string;
  type: string;
  base_url?: string | null;
  api_version?: string | null;
  timeout?: number;
  max_retries?: number;
  rate_limit?: number | null;
  custom_headers?: Record<string, string> | null;
  provider_models?: string[] | null;
  enabled?: boolean;
  priority?: number;
  provider_metadata?: Record<string, unknown> | null;
  parameter_overrides?: Record<string, unknown> | null;
  endpoint_base_urls?: Record<string, string> | null;
  native_web_search?: boolean;
  app_attribution?: AppAttribution | null;
  icon_url?: string | null;
}

export interface ProviderApiKeyWrite {
  id?: number | null;
  label?: string | null;
  api_key?: string | null;
  weight?: number;
  enabled?: boolean;
}

export interface ProviderKeyCooldown {
  cooling: boolean;
  remaining_seconds: number;
  until?: string | null;
  status_code?: number | null;
  reason?: string | null;
}

export interface ProviderApiKeyRead {
  id?: number | null;
  label?: string | null;
  masked_api_key?: string;
  weight?: number;
  enabled?: boolean;
  cooldown?: ProviderKeyCooldown | null;
}

export interface ProviderKeyReveal {
  name: string;
  api_key: string;
  key_id?: number | null;
  label?: string | null;
}

export interface ProviderKeyResetResponse {
  name: string;
  key_id?: number | null;
  reset: boolean;
  message: string;
}

export interface ProviderCreate extends ProviderBase {
  api_key?: string;
  api_keys?: ProviderApiKeyWrite[] | null;
}

export interface ProviderUpdate {
  type?: string | null;
  api_key?: string | null;
  api_keys?: ProviderApiKeyWrite[] | null;
  base_url?: string | null;
  api_version?: string | null;
  timeout?: number | null;
  max_retries?: number | null;
  rate_limit?: number | null;
  custom_headers?: Record<string, string> | null;
  provider_models?: string[] | null;
  enabled?: boolean | null;
  priority?: number | null;
  provider_metadata?: Record<string, unknown> | null;
  parameter_overrides?: Record<string, unknown> | null;
  endpoint_base_urls?: Record<string, string> | null;
  native_web_search?: boolean | null;
  app_attribution?: AppAttribution | null;
  icon_url?: string | null;
}

export interface ProviderOAuthStatus {
  connected: boolean;
  has_plan_usage_scope: boolean;
  account_email?: string | null;
  account_name?: string | null;
  account_sub?: string | null;
  client_id?: string | null;
  expires_at?: string | null;
  has_refresh_token: boolean;
  updated_at?: string | null;
}

export interface ProviderOAuthStartRequest {
  redirect_uri?: string | null;
  client_id?: string | null;
  client_secret?: string | null;
}

export interface ProviderOAuthStartResponse {
  authorization_url: string;
  state: string;
  redirect_uri: string;
  expires_in: number;
}

export interface ProviderOAuthCompleteRequest {
  // The console completes from the pasted redirect. The endpoint also accepts a
  // bare `code` + `state` pair; nothing in the UI sends those, so the type does
  // not carry them until something needs to.
  callback_url?: string | null;
}

export interface ProviderQuotaWindow {
  id: string;
  label: string;
  used_percent?: number | null;
  remaining_percent?: number | null;
  resets_at?: string | null;
  window_seconds?: number | null;
  status?: string | null;
  reset_interval?: string | null;
}

export interface ProviderBalanceItem {
  id: string;
  label: string;
  amount?: number | null;
  currency: string;
  limit?: number | null;
  used?: number | null;
  granted?: number | null;
  topped_up?: number | null;
  reset_interval?: string | null;
}

export type ProviderQuotaKind = "subscription" | "balance" | "mixed" | "none";
export type ProviderQuotaStatus =
  "ok" | "partial" | "web_only" | "unavailable" | "not_configured" | "error";

export interface ProviderQuotaEstimateUsage {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  equivalent_api_cost_usd: number | null;
  unpriced_requests: number;
}

export type QuotaEstimateBasis = "model_calibrated" | "blended_mix" | "insufficient_data";

export interface ProviderQuotaModelEquivalent {
  model: string | null;
  usage_cost_usd: number | null;
  usage_requests: number;
  usage_total_tokens: number;
  quota_percent_per_usd: number | null;
  estimated_limit_usd: number | null;
  estimated_remaining_usd: number | null;
  calibrated: boolean;
  confidence: "low" | "medium" | "high";
}

export interface ProviderQuotaEstimateWindow {
  id: string;
  label: string;
  window_start: string | null;
  resets_at: string | null;
  usage: ProviderQuotaEstimateUsage;
  burn_rate_usd_per_day: number | null;
  percent_burn_per_day: number | null;
  estimated_limit_usd: number | null;
  estimated_remaining_usd: number | null;
  estimated_exhausted_at: string | null;
  exhausts_before_reset: boolean | null;
  confidence: "low" | "medium" | "high";
  basis: QuotaEstimateBasis;
  calibration_pairs: number;
  models: ProviderQuotaModelEquivalent[];
}

export interface ProviderQuotaEstimateBalance {
  id: string;
  label: string;
  amount: number | null;
  currency: string;
  resets_at: string | null;
  burn_rate_usd_per_day: number | null;
  estimated_exhausted_at: string | null;
  exhausts_before_reset: boolean | null;
}

export interface ProviderQuotaEstimate {
  generated_at: string;
  usage_24h: ProviderQuotaEstimateUsage;
  usage_7d: ProviderQuotaEstimateUsage;
  usage_30d: ProviderQuotaEstimateUsage;
  burn_rate_24h_usd_per_day: number | null;
  burn_rate_7d_usd_per_day: number | null;
  burn_rate_usd_per_day: number | null;
  projected_30d_usd: number | null;
  windows: ProviderQuotaEstimateWindow[];
  balances: ProviderQuotaEstimateBalance[];
}

export interface ProviderQuotaRead {
  provider_name: string;
  provider_type: string;
  supported: boolean;
  kind: ProviderQuotaKind;
  status: ProviderQuotaStatus;
  code?: string | null;
  message?: string | null;
  plan_name?: string | null;
  available?: boolean | null;
  windows: ProviderQuotaWindow[];
  balances: ProviderBalanceItem[];
  management_url?: string | null;
  companion_linked: boolean;
  fetched_at: string;
  cached: boolean;
  stale: boolean;
  estimate?: ProviderQuotaEstimate | null;
}

export interface ProviderQuotaCompanionStatus {
  connected: boolean;
  account_email?: string | null;
  expires_at?: string | null;
  has_refresh_token: boolean;
}

export interface ProviderQuotaCompanionStartResponse {
  authorization_url: string;
  state: string;
  redirect_uri: string;
  expires_in: number;
}

export interface ProviderRead extends ProviderBase {
  id: number;
  masked_api_key?: string;
  api_keys?: ProviderApiKeyRead[];
  oauth_status?: ProviderOAuthStatus | null;
}

/**
 * Branding metadata for an available provider type, served by the backend
 * provider catalog (GET /api/config/providers/provider-types) so the admin UI
 * never needs a per-provider static list.
 */
export interface ProviderTypeInfo {
  type: string;
  name_en: string;
  name_zh: string;
  icon_id?: string | null;
  icon_variant?: "mono" | "color";
  supports_quota?: boolean;
}

interface TextContentPart {
  type: "text";
  text: string;
}

interface ImageURLContentPart {
  type: "image_url";
  image_url: {
    url: string;
    detail?: "low" | "high" | "auto";
  };
}

interface ToolCallFunction {
  name: string;
  arguments: string; // JSON string
}

export interface ToolCall {
  id: string;
  type: "function";
  function: ToolCallFunction;
}

interface ToolUseContentPart {
  type: "tool_use";
  id: string;
  name: string;
  input: Record<string, unknown>;
}

interface FileContentPart {
  type: "file";
  file: {
    file_data: string;
    filename: string;
    file_id?: string;
  };
}

export type ContentPart =
  TextContentPart | ImageURLContentPart | ToolUseContentPart | FileContentPart;

export interface WebSearchSource {
  url: string;
  title: string;
}

export interface WebSearchCall {
  id: string;
  query: string;
  status: "in_progress" | "completed" | "failed";
  /** Distinguishes web_search ("search") from web_fetch ("fetch"). */
  kind?: "search" | "fetch";
  /** Result URLs/titles, kept for the trace and for replaying to the model. */
  sources?: WebSearchSource[];
  /**
   * Protocol-native result payload exactly as received, replayed on later
   * turns so the model keeps the search context (Anthropic:
   * `web_search_tool_result.content`; OpenResponses: `web_search_call.action`).
   */
  result?: unknown;
}

/**
 * Ordered slice of an assistant turn, preserving arrival order across
 * reasoning, commentary/answer text, web searches, and tool calls.
 * Tool/search entries reference `tool_calls`/`web_search_calls` by id/index
 * so in-place streaming updates stay reactive without duplication.
 */
export type ChatMessagePart =
  | { type: "reasoning"; text: string }
  | { type: "text"; text: string }
  | { type: "web_search"; callId: string }
  | { type: "tool_call"; index: number; callId?: string };

export interface ChatMessageErrorInfo {
  message: string;
  httpStatus?: number;
  requestId?: string;
}

/** Client-observed timing plus optional fields enriched from the request log. */
export interface ChatRunTelemetry {
  model: string;
  endpoint: string;
  startedAt: number;
  status: "streaming" | "ok" | "error" | "stopped";
  /** false when this reply came from a non-streaming JSON request. */
  stream?: boolean;
  requestId?: string;
  httpStatus?: number;
  ttftMs?: number;
  latencyMs?: number;
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
  provider?: string;
  fallbackCount?: number;
  costUsd?: number;
}

export interface ChatMessage {
  id?: string; // Client-side stable ID for Vue keys (not sent to API)
  role: "system" | "user" | "assistant" | "tool";
  content: string | ContentPart[];
  reasoning_content?: string; // For reasoning/thinking content from models like DeepSeek or Claude
  tool_calls?: ToolCall[]; // OpenAI-style tool calls
  web_search_calls?: WebSearchCall[]; // Responses API web_search_call items
  /** Chronological parts for rendering multi-hop reasoning, searches, tools, and text. */
  parts?: ChatMessagePart[];
  tool_call_id?: string;
  name?: string;
  audioUrl?: string; // For text-to-speech audio files
  explicitAudio?: boolean; // True if generated directly from /v1/audio/speech
  /** Set when the generation failed or ended without any output. */
  failed?: boolean;
  /** Structured error kept out of `content` so context replay stays clean. */
  errorInfo?: ChatMessageErrorInfo;
  /** True when the user aborted the stream; rendered as a badge, not message text. */
  stopped?: boolean;
  /** Set on a `tool` message produced by cancelling a pending tool call. */
  cancelled?: boolean;
  run?: ChatRunTelemetry;
}

export interface Token {
  access_token?: string | null;
  token_type: string;
  session_api_key?: string;
  username?: string | null;
  role?: string | null;
  /** When true, the user must set a new password before any other API access. */
  must_change_password?: boolean;
  /** When true, the password/passkey first factor succeeded and a 2FA step is required. */
  mfa_required?: boolean;
  /** Short-lived token to carry the first-factor result into the MFA step. */
  challenge_token?: string | null;
}

export interface LoginRequest {
  username: string;
  password: string;
}

export interface Invitation {
  id: string;
  email: string;
  role: "admin" | "viewer";
  status: "pending" | "accepted" | "revoked" | "expired";
  allowed_models?: string[] | null;
  budget_usd?: number | null;
  budget_period?: string | null;
  budget_reset_day?: number | null;
  created_at: string;
  expires_at: string;
  accepted_at?: string | null;
  revoked_at?: string | null;
  last_sent_at?: string | null;
}

export interface InvitationCreated {
  invitation: Invitation;
  token: string;
  invite_url: string;
  email_sent: boolean;
}

export interface PublicInvitation {
  email: string;
  role: "admin" | "viewer";
  expires_at: string;
}

export interface Passkey {
  id: number;
  name: string;
  transports?: string[] | null;
  created_at: string;
  last_used_at?: string | null;
}

export interface PasskeyChallenge {
  options: Record<string, unknown>;
  challenge_token: string;
}

export interface TwoFactorStatus {
  enabled: boolean;
  recovery_codes_remaining: number;
  required_for_admins: boolean;
}

export interface OAuthProvider {
  id: string;
  name: string;
}

export interface OAuthIdentity {
  id: number;
  provider: string;
  email: string;
  created_at: string;
  last_login_at?: string | null;
}

interface ErrorDetails {
  provider_name?: string;
  error_type?: string;
  code?: string;
  param?: string;
  status_code?: number;
  url?: string;
  method?: string;
  original_error?: Record<string, unknown>;
  response_body?: string;
  stream_error_type?: string;
  stream_error_message?: string;
}

export interface LogRoutingMetadata {
  complexity?: number | null;
  confidence?: number | null;
  reasoning?: Record<string, unknown> | null;
  cost_estimate?: number | null;
  savings?: number | null;
  tier?: string | null;
  requested_model?: string | null;
  resolved_model?: string | null;
  /** Conversation handle: turns sharing it form one conversation (ADR-0018). */
  conversation_key?: string | null;
  /** The judge consultation, when there was one. Recorded whether or not diagnostics are on. */
  judge?: RoutingJudgeMetadata | null;
  /** Cascade escalation steps taken after initial selection (e.g. truncated_response->model). */
  cascade?: string[] | null;
  candidate_scorecards?: Array<Record<string, unknown>> | null;
  weights_used?: Record<string, number> | null;
  guardrail_notes?: string[] | null;
  signal_votes?: Record<string, unknown> | null;
}

/** One routing-judge consultation, as flattened onto the request's routing metadata. */
export interface RoutingJudgeMetadata {
  /** Why the judge was asked (gate reason) or why it was not. */
  gate?: string | null;
  /** True when the verdict was recorded but did not change the decision. */
  shadow?: boolean | null;
  model?: string | null;
  answered?: boolean | null;
  /** The tier the judge named, absent when it abstained or failed. */
  tier?: string | null;
  /** Normalised distribution over the tier options, including `ambiguous`. */
  probabilities?: Record<string, number> | null;
  /** Mass the judge put on its chosen option — peakiness, not P(correct). */
  confidence?: number | null;
  abstain_probability?: number | null;
  escalation_probability?: number | null;
  /** The provider's own confidence field, kept for telemetry only. */
  upstream_confidence?: number | null;
  latency_ms?: number | null;
  provider?: string | null;
  /** The concrete upstream model the judge's provider reported serving the call. */
  provider_model_name?: string | null;
  /** Wall-clock bounds of the call (epoch seconds); the judge's own row is timestamped from these. */
  started_at?: number | null;
  finished_at?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  /** Judge spend in USD, and whether the provider reported it or it was estimated. */
  cost?: number | null;
  cost_source?: "provider" | "estimated" | null;
  error?: string | null;
}

export interface RetryAttempt {
  provider: string;
  attempt: number;
  total: number;
  error_type: string;
  status_code?: number | null;
  error_message?: string | null;
  retried: boolean;
}

export interface FallbackAttempt {
  provider: string;
  provider_type?: string | null;
  status_code?: number | null;
  error_type?: string | null;
  error_message?: string | null;
}

interface LogMetadata {
  cost_usd?: number | null;
  total_tokens?: number | null;
  error_details?: ErrorDetails;
  routing?: LogRoutingMetadata;
  retry_attempts?: RetryAttempt[];
  fallback_attempts?: FallbackAttempt[];
  [key: string]: unknown;
}

export interface LogRead {
  id: number;
  timestamp: number;
  request_id: string;
  /**
   * Trace id handed to the tracing backends (the join key between this row and
   * an exported trace). `null` on rows written before the column existed.
   */
  trace_id?: string | null;
  endpoint: string;
  log_type?: string | null;
  method: string;
  status_code?: number | null;
  response_time_ms?: number | null;
  user_identity?: string | null;
  model?: string | null;
  provider?: string | null;
  api_key_name?: string | null;
  request_headers: Record<string, unknown>;
  request_body: unknown;
  response_headers: Record<string, unknown>;
  response_body: unknown;
  error_message?: string | null;
  error_stack_trace?: string | null;
  log_metadata: LogMetadata;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  cost_usd?: number | null;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
  cached_prompt_tokens?: number | null;
  /**
   * Provider switches this request needed before it was served.
   * `null` = written before the column existed (unknown), `0` = no fallback,
   * `>0` = the count. Unlike the metadata copy, this survives metadata
   * scrubbing and is what SQL can filter on.
   */
  fallback_count?: number | null;
  ttft_ms?: number | null;
  // Audit fields - Who
  client_ip?: string | null;
  user_agent?: string | null;
  session_id?: string | null;
  auth_method?: string | null;
  // Audit fields - Where
  server_hostname?: string | null;
  service_name?: string | null;
  service_version?: string | null;
  // Audit fields - What
  event_type?: string | null;
  action_category?: string | null;
  resource_type?: string | null;
  resource_id?: string | null;
  outcome?: string | null;
  // Audit fields - Integrity
  sequence_number?: number | null;
  content_hash?: string | null;
  previous_hash?: string | null;
}

export interface LogListItem {
  id: number;
  timestamp: number;
  request_id: string;
  trace_id?: string | null;
  endpoint: string;
  log_type?: string | null;
  method: string;
  status_code?: number | null;
  response_time_ms?: number | null;
  user_identity?: string | null;
  model?: string | null;
  provider?: string | null;
  api_key_name?: string | null;
  error_message?: string | null;
  log_metadata?: LogMetadata;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  cost_usd?: number | null;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
  cached_prompt_tokens?: number | null;
  fallback_count?: number | null;
  auth_method?: string | null;
  client_ip?: string | null;
  event_type?: string | null;
  action_category?: string | null;
  /** Backend-classified audit resource; the list renders the same action as the detail. */
  resource_type?: string | null;
  outcome?: string | null;
  ttft_ms?: number | null;
}

export interface LogListResponse {
  items: LogListItem[];
  total: number | null;
  page?: number;
  page_size?: number;
  next_cursor?: string | null;
  has_more?: boolean | null;
}

export interface LogFilter {
  page?: number;
  page_size?: number;
  start_date?: string;
  end_date?: string;
  status_code?: number;
  status_code_from?: number;
  status_code_to?: number;
  model?: string;
  provider?: string;
  user?: string;
  api_key?: string;
  search?: string;
  endpoint?: string;
  log_type?: string;
  /** Exact trace id, to collect every row of one trace. */
  trace_id?: string;
  /** true = at least one provider failed first, false = explicitly none. */
  had_fallback?: boolean;
  /** Set false to skip the COUNT(*) query (e.g., adjacent-page prefetches). */
  include_count?: boolean;
  cursor?: string | null;
  before_cursor?: string | null;
  limit?: number;
}

export interface LogStatsFilter extends Pick<LogFilter, "start_date" | "end_date" | "log_type"> {
  include_count?: boolean;
  exists_only?: boolean;
}

export interface LogStatsResponse {
  latest_timestamp: number | null;
  total: number | null;
  has_logs?: boolean;
}

// Audit log integrity verification result (GET /api/logs/audit/verify-integrity)
export interface AuditIntegrityError {
  sequence?: number | null;
  error: string;
  expected?: string | null;
  actual?: string | null;
}

export interface AuditIntegrityResult {
  valid: boolean;
  verified_count: number;
  errors: AuditIntegrityError[];
}

// Provider Models Types
export interface ProviderModelArchitecture {
  input_modalities: string[];
  output_modalities: string[];
}

/** Upstream-reported price per unit, verbatim: USD per token for the text
 * dimensions (multiply by 1e6 for a per-1M display), per image/audio unit for
 * the rest. */
export interface ProviderModelPricing {
  prompt?: number | null;
  completion?: number | null;
  request?: number | null;
}

export interface ProviderModelInfo {
  id: string;
  name: string;
  description?: string | null;
  owned_by?: string | null;
  context_length?: number | null;
  architecture?: ProviderModelArchitecture | null;
  supported_parameters?: string[];
  pricing?: ProviderModelPricing | null;
}

export interface ProviderModelsResponse {
  provider_name: string;
  provider_type: string;
  models: ProviderModelInfo[];
}

// Image Types
interface BaseImageRequest {
  prompt: string;
  model?: string;
  n?: number;
  size?: string;
  quality?: string;
  background?: string;
  moderation?: string;
  output_compression?: number;
  output_format?: string;
  partial_images?: number;
  user?: string;
}

export interface ImageGenerationRequest extends BaseImageRequest {
  /** GPT Image 2.6 planning effort before rendering. */
  complexity?: "low" | "medium" | "high";
  /** Animated GIF frame count (2-16). */
  frame_count?: number;
  /** Animated GIF per-frame duration in milliseconds (20-2000). */
  frame_duration_ms?: number;
  response_format?: "url" | "b64_json";
}

export interface ImageData {
  url?: string;
  b64_json?: string;
  revised_prompt?: string;
}

export interface ImageGenerationResponse {
  created: number;
  data: ImageData[];
}

export interface UploadedImage {
  id: string;
  base64: string;
  file: File;
}

export interface ImageEditRequest extends BaseImageRequest {
  images: { file_id?: string; image_url?: string }[];
  mask?: { file_id?: string; image_url?: string } | null;
}

// Usage Stats Types
export interface UsageSummary {
  total_cost: number;
  total_requests: number;
  cancelled_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  avg_response_time_ms: number;
  /** null when every request in the range was cancelled (no rate to compute). */
  success_rate: number | null;
  avg_ttft_ms: number;
  avg_tokens_per_second: number;
  // Cache token statistics
  total_cache_creation_tokens: number;
  total_cache_read_tokens: number;
  total_cached_prompt_tokens: number;
  cache_savings_usd: number;
  /** Endpoint requests in this window with had_fallback (fallback_count > 0). */
  fallback_requests?: number;
  /** Requests per endpoint row summed from usage_records; differs from total_requests when unrecorded errors exist. */
  recorded_requests?: number;
}

export interface UsageByProvider {
  provider: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
}

export interface UsageByModel {
  model: string;
  provider: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
}

interface DailyModelUsage {
  model: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
}

interface DailyUsage {
  date: string; // YYYY-MM-DD
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
  by_model: DailyModelUsage[];
}

export interface UsageStatsResponse {
  summary: UsageSummary;
  by_provider: UsageByProvider[];
  by_model: UsageByModel[];
  daily_usage: DailyUsage[];
}

export interface UsageStatsFilter {
  start_date?: string;
  end_date?: string;
  log_type?: string;
  model?: string;
  /** Local UTC offset in minutes (e.g. -480 for UTC-8) so bucket boundaries follow local wall time. */
  tz_offset_minutes?: number;
}

export interface HourlyUsageBucket {
  /** Local wall-clock bucket label when tz_offset_minutes is passed ("YYYY-MM-DD HH:00"). */
  bucket: string;
  /** Exact UTC start of this bucket as ISO-8601, used for local-time axis labels. */
  bucket_start?: string;
  requests: number;
  cost: number;
  input_tokens: number;
  output_tokens: number;
  cache_creation_tokens: number;
  cache_read_tokens: number;
  cached_prompt_tokens: number;
  by_model?: DailyModelUsage[];
}

export interface HourlyUsageResponse {
  buckets: HourlyUsageBucket[];
}

export interface TracingProvider {
  id?: string;
  provider: string;
  name: string;
  enabled: boolean;
  /** Stored settings with secrets masked; a `****` value is restored on save. */
  settings: Record<string, unknown>;
}

interface TracingProviderStatus {
  name: string;
  provider: string;
}

interface TracingStatus {
  enabled: boolean;
  providers: TracingProviderStatus[];
  is_configured: boolean;
}

export interface TracingConfig {
  enabled: boolean;
  providers: TracingProvider[];
}

export interface TracingResponse {
  config: TracingConfig;
  status: TracingStatus;
  message?: string;
}

export interface TracingProviderField {
  name: string;
  type: "text" | "password" | "select" | "number" | "boolean" | "headers";
  required: boolean;
  choices?: string[];
  default?: unknown;
  /** Inclusive bounds for a `number` field, mirroring the backend validator. */
  min?: number;
  max?: number;
  description?: string | null;
}

export interface TracingProviderDetails {
  name: string;
  required_fields: string[];
  optional_fields: string[];
  description?: string | null;
  fields?: TracingProviderField[];
}

export interface TracingProviders {
  providers: TracingProviderDetails[];
}

// MCP Server Types
interface McpServerBase {
  name: string;
  type: "stdio" | "streamableHttp";
  command?: string | null;
  args?: string[];
  base_url?: string | null;
  env?: Record<string, string>;
  enabled?: boolean;
}

export interface McpServerCreate extends McpServerBase {}

export interface McpServerUpdate extends Partial<Omit<McpServerBase, "name">> {}

export interface McpServerRead extends McpServerBase {
  id: number;
  proxy_url?: string | null;
  server_metadata?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  status?: "running" | "stopped" | "error";
}

export interface McpServerStatus {
  name: string;
  status: "running" | "stopped" | "error";
  proxy_url?: string | null;
  uptime_seconds?: number | null;
  error_message?: string | null;
}

interface McpCapability {
  name: string;
  description: string | null;
}

export interface McpServerCapabilities {
  tools: McpCapability[];
  prompts: McpCapability[];
  resources: McpCapability[];
}

// Web Search Types
export type WebSearchProviderFieldType = "text" | "password" | "select" | "number" | "boolean";

export interface WebSearchProviderField {
  name: string;
  label: string;
  type: WebSearchProviderFieldType;
  required: boolean;
  choices?: string[] | null;
  default?: unknown;
  min?: number | null;
  max?: number | null;
  description?: string | null;
  placeholder?: string | null;
}

export interface WebSearchProviderDetails {
  name: string;
  label: string;
  description?: string | null;
  fields: WebSearchProviderField[];
}

export interface WebSearchProviders {
  providers: WebSearchProviderDetails[];
}

/** Provider blocks keep their stored wire shape; provider IDs are backend-owned. */
export interface WebSearchConfig {
  enabled: boolean;
  provider: string;
  [provider: string]: unknown;
}

/** The wire accepts the shape it returns, so the update variant is the same model. */
export type WebSearchConfigUpdate = WebSearchConfig;

// Smart Routing Types
export interface LoggingConfig {
  log_input_output: boolean;
  log_retention_days: number;
  /** Cap on stored request/response body size in bytes; 0 disables the cap. */
  max_logged_body_bytes: number;
  verbose_routing_logs: boolean;
  mask_sensitive_data: boolean;
  /** Rate (0-1) at which full request/response bodies are logged. */
  sampling_rate: number;
  /** Audit-log sampling rate; null inherits sampling_rate. */
  audit_sampling_rate: number | null;
  /** Audit-log retention days; null inherits log_retention_days. */
  audit_retention_days: number | null;
  /** Days the proxy keeps its own copies of batch files and job rows; 0 = forever. */
  batch_retention_days: number;
  /** Comma-separated extra key names to mask in logs. */
  sensitive_keys: string;
  /** Store raw SSE text for streaming responses instead of the reassembled JSON. */
  log_raw_stream: boolean;
}

export type RoutingJudgeMode = "auto" | "fast" | "best";

/**
 * System One routing judge (ADR-0018). Off by default, and shadowed when first
 * switched on: a shadow verdict is recorded in the request log but does not
 * change the decision.
 */
export interface RoutingJudgeConfig {
  enabled: boolean;
  /** Name of a configured model that is marked as a System One model. */
  model: string;
  /** Virtual models whose first turns may be judged. */
  modes: RoutingJudgeMode[];
  /** Consult on multi-turn human follow-ups too (not tool-loop steps). */
  judge_followups: boolean;
  /** Maximum judge consultations per conversation; 0 disables the cap. */
  max_consults_per_session: number;
  /** Minimum routing steps between judge calls on the same topic. */
  min_steps_between_consults: number;
  /** Allow bounded re-consultation on pivotal tool-loop steps. */
  pivotal_step_consult: boolean;
  /** Hard ceiling for one judge call, in seconds. */
  deadline_s: number;
  /** Gate: judge when ensemble confidence is below this. Null = not used. */
  confidence_below: number | null;
  /** Gate: judge when ensemble complexity lands inside the half-open band
   *  [low, high), same convention as the public tier mapping. Null = not used. */
  complexity_between: [number, number] | null;
  /** Gate: judge when the ensemble did not place the turn at the trivial low
   *  anchor (complexity 0.0). Off by default (ADR-0029). */
  not_low_anchor: boolean;
  /** Gate: the deliberately open gate — judge every eligible turn. Explicit
   *  override only; unset predicates leave the judge shadow-only (ADR-0029). */
  always: boolean;
  shadow: boolean;
  /** Share of eligible turns the gate did not fire, still judged for measurement. */
  shadow_sample_rate: number;
  context_turns: number;
  context_chars: number;
  /** Characters allowed for the current ask itself (ADR-0029). */
  ask_chars: number;
  /** Apply a consulted verdict only when its own tier probability mass reaches
   *  this bar (ADR-0029). Null = obey every non-abstaining verdict. */
  apply_min_confidence: number | null;
  /** ... or when its escalation probability reaches this bar (ADR-0029); either
   *  bar met applies the verdict. Null = not used. */
  apply_min_escalation: number | null;
}

export interface RoutingEmbeddingSignalConfig {
  enabled: boolean;
  model: string;
  deadline_s: number;
  weight: number;
  min_confidence: number;
  cache_size: number;
  probe_path?: string | null;
}

export interface RoutingLocalSemanticConfig {
  enabled: boolean;
  asset_path?: string | null;
  weight: number;
  min_confidence: number;
  max_chars: number;
}

export interface RoutingCascadeConfig {
  enabled: boolean;
  streaming: boolean;
  max_escalations: number;
  max_initial_tier: "SIMPLE" | "MEDIUM";
  on_empty: boolean;
  on_invalid_tool_args: boolean;
  on_schema_violation: boolean;
  on_refusal: boolean;
  on_truncation: boolean;
  escalate_on_plain_text_length: boolean;
  on_repetition: boolean;
  min_repetition_tokens: number;
  repetition_ngram: number;
  repetition_distinct_ratio: number;
  repetition_loop_count: number;
  on_low_confidence: boolean;
  max_mean_nll: number | null;
  min_logprob_tokens: number;
  expected_cost_gate: boolean;
  expected_cost_min_savings: number;
  conformal_alpha: number | null;
  conformal_calibration_scores: number[];
}

export interface RoutingCapabilityConfig {
  enabled: boolean;
  soft_lanes: boolean;
  soft_lane_alignment_scale?: number;
  soft_lane_cost_gamma?: number;
  marginal_gain_prior: boolean;
  marginal_gain_scale?: number;
  task_weight: number;
  use_escalation_prob: boolean;
  joint_effort: boolean;
  step_effort_scaling: boolean;
  effort_cost_multipliers: Record<string, number>;
  effort_quality_lifts: Record<string, number>;
  auto_sync_benchmarks: boolean;
  benchmark_refresh_interval_s: number;
  benchmark_url: string;
}

export interface BenchmarkSyncStatus {
  enabled: boolean;
  url: string;
  refresh_interval_s: number;
  last_synced_at: number | null;
  last_error: string | null;
  catalog_size: number;
  matched_count: number;
  total_auto_eligible: number;
}

export interface ModelRoutingProfileRead {
  effective_quality_tier: "ECONOMY" | "BALANCED" | "PREMIUM";
  quality_tier_source: "manual" | "benchmark" | "price";
  effective_overall_prior: number | null;
  synced_overall_prior: number | null;
  synced_task_capabilities: Record<string, number>;
  effective_task_capabilities: Record<string, number>;
  synced_agentic_prior: number | null;
  has_manual_overrides: boolean;
  benchmark_slug_override: string | null;
  matched_slug: string | null;
}

export interface ModelExperienceBucketRead {
  scope: string;
  bucket: string;
  samples: number;
  quality_samples: number;
  reward_mean: number;
  reliability: number;
  updated_at: number;
}

export interface ModelExperienceSummaryRead {
  model: string;
  samples: number;
  quality_samples: number;
  reward_mean: number;
  reliability: number;
  latency: number;
  cache_affinity: number;
  feedback: number;
  buckets: ModelExperienceBucketRead[];
}

export interface SmartRoutingStatusResponse {
  benchmarks: BenchmarkSyncStatus;
  profiles: Record<string, ModelRoutingProfileRead>;
  experience: ModelExperienceSummaryRead[];
}

export interface ExperienceResetResponse {
  cleared: number;
  model: string | null;
}

export interface RoutingImplicitFeedbackConfig {
  enabled: boolean;
}

export interface RoutingAsyncAuditorConfig {
  enabled: boolean;
  model: string;
  sample_rate: number;
  audit_on_implicit_anomaly: boolean;
  deadline_s: number;
  max_concurrent: number;
  max_prompt_chars: number;
  max_response_chars: number;
}

export interface RoutingCacheStickinessConfig {
  enabled: boolean;
  base_stickiness: number;
  span_stickiness: number;
  scale_tokens: number;
  max_stickiness: number;
  cache_write_premium_ratio: number;
  ratchet_enabled: boolean;
  ratchet_min_tokens: number;
}

export interface RoutingPrivacyConfig {
  enabled: boolean;
  detect_email: boolean;
  detect_phone: boolean;
  detect_cn_id_card: boolean;
  detect_api_key: boolean;
  detect_private_ip: boolean;
  detect_credit_card: boolean;
  private_providers: string[];
  private_models: string[];
  custom_patterns: string[];
  scan_all_user_turns: boolean;
  max_scan_chars: number;
}

export interface SmartRoutingConfig {
  enabled: boolean;
  mode_weights: Record<"fast" | "auto" | "best", number>;
  graceful_degradation?: boolean;
  judge: RoutingJudgeConfig;
  embedding_signal?: RoutingEmbeddingSignalConfig;
  semantic_signal?: RoutingLocalSemanticConfig;
  cascade?: RoutingCascadeConfig;
  capabilities?: RoutingCapabilityConfig;
  implicit_feedback?: RoutingImplicitFeedbackConfig;
  async_auditor?: RoutingAsyncAuditorConfig;
  cache_stickiness?: RoutingCacheStickinessConfig;
  privacy?: RoutingPrivacyConfig;
}

export type ProviderSelectionStrategy = "random" | "session_sticky" | "cost_optimized" | "balanced";

export interface ProviderSelectionConfig {
  strategy: ProviderSelectionStrategy;
}

export interface RequestPolicyConfig {
  unknown_fields_policy: "default" | "ignore" | "passthrough" | "error";
  unsupported_block_policy: "default" | "drop" | "degrade" | "error";
}

export interface McpSecurityPolicyConfig {
  require_key_mcp_permissions: boolean;
  allowed_commands: string[];
  blocked_commands: string[];
  allowed_env_keys: string[];
  blocked_env_keys: string[];
  blocked_url_hosts: string[];
  blocked_url_ips: string[];
}

interface CircuitBreakerConfig {
  enabled: boolean;
  failure_threshold: number;
  cooldown_seconds: number;
}

export interface ResilienceConfig {
  max_retries: number;
  max_fallback_attempts: number;
  circuit_breaker: CircuitBreakerConfig;
}

export interface SecurityConfig {
  models_endpoint_auth_required: boolean;
  login_lockout_enabled: boolean;
  max_failed_login_attempts: number;
  lockout_duration_seconds: number;
  api_key_lockout_enabled: boolean;
  max_failed_api_key_attempts: number;
  api_key_lockout_duration_seconds: number;
  auth_failure_delay_ms: number;
  rate_limit_disabled: boolean;
  redis_rate_limit_fail_closed: boolean;
  hsts_enabled: boolean;
  hsts_max_age: number;
  max_request_body_size_bytes: number;
  allowed_hosts: string[];
}

export interface KeepaliveConfig {
  enabled: boolean;
  grace_seconds: number;
  interval_seconds: number;
}

export interface RateLimitsConfig {
  /** Bucket name → "N/period" spec, e.g. "5/minute". */
  limits: Record<string, string>;
}

export interface CorsConfig {
  /** Allowed CORS origins; empty disables CORS. */
  origins: string[];
}

interface CircuitState {
  key: string;
  provider: string;
  model: string;
  index: number;
  state: "closed" | "open" | "half_open";
  failure_count: number;
  last_failure_time: number;
  last_state_change: number;
  cooldown_seconds: number;
}

export interface CircuitBreakerListResponse {
  enabled: boolean;
  config: CircuitBreakerConfig;
  circuits: CircuitState[];
}
