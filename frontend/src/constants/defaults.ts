import type {
  CorsConfig,
  KeepaliveConfig,
  LoggingConfig,
  McpSecurityPolicyConfig,
  ProviderSelectionConfig,
  RateLimitsConfig,
  RequestPolicyConfig,
  ResilienceConfig,
  RoutingJudgeConfig,
  SecurityConfig,
  SmartRoutingConfig,
  TracingConfig,
  WebSearchConfig,
} from "@/types/schemas";

export const BYTES_PER_MB = 1024 * 1024;

export const DEFAULT_TRACING: TracingConfig = {
  enabled: false,
  providers: [],
};

export const DEFAULT_LOGGING: LoggingConfig = {
  log_input_output: false,
  log_raw_stream: false,
  log_retention_days: 30,
  max_logged_body_bytes: BYTES_PER_MB,
  verbose_routing_logs: false,
  mask_sensitive_data: true,
  sampling_rate: 1.0,
  audit_sampling_rate: null,
  audit_retention_days: null,
  batch_retention_days: 30,
  sensitive_keys: "",
};

export const DEFAULT_WEB_SEARCH: WebSearchConfig = {
  enabled: false,
  provider: "",
};

// Mirrors the backend's RoutingJudgeConfig defaults: off, and shadowed when it
// is switched on, so enabling the feature starts as a measurement while the
// gate stays closed (ADR-0029). not_low_anchor is the ADR-0028 predicate, kept
// configurable for deployments whose rig run shows a judge-only band.
export const DEFAULT_ROUTING_JUDGE: RoutingJudgeConfig = {
  enabled: false,
  model: "",
  modes: ["auto", "best"],
  deadline_s: 2.0,
  confidence_below: null,
  complexity_between: null,
  not_low_anchor: false,
  always: false,
  shadow: true,
  shadow_sample_rate: 0.05,
  context_turns: 3,
  context_chars: 4000,
  ask_chars: 8000,
  judge_followups: true,
  max_consults_per_session: 2,
  min_steps_between_consults: 6,
  pivotal_step_consult: true,
  // Consumption bars off: obey every non-abstaining verdict. The measured
  // starting points live in the ADR — measure over your own shadow data first
  // (ADR-0029).
  apply_min_confidence: null,
  apply_min_escalation: null,
};

export const DEFAULT_SMART_ROUTING: SmartRoutingConfig = {
  enabled: false,
  mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
  graceful_degradation: false,
  judge: DEFAULT_ROUTING_JUDGE,
  embedding_signal: {
    enabled: false,
    model: "",
    deadline_s: 0.25,
    weight: 0.35,
    min_confidence: 0.45,
    cache_size: 1024,
    probe_path: null,
  },
  semantic_signal: {
    enabled: true,
    asset_path: null,
    weight: 0.08,
    min_confidence: 0.3,
    max_chars: 16000,
  },
  cascade: {
    enabled: false,
    streaming: true,
    max_escalations: 1,
    max_initial_tier: "MEDIUM",
    on_empty: true,
    on_invalid_tool_args: true,
    on_schema_violation: true,
    on_refusal: false,
    on_truncation: true,
    escalate_on_plain_text_length: false,
    on_repetition: true,
    min_repetition_tokens: 120,
    repetition_ngram: 5,
    repetition_distinct_ratio: 0.55,
    repetition_loop_count: 8,
    on_low_confidence: true,
    max_mean_nll: null,
    min_logprob_tokens: 16,
    expected_cost_gate: false,
    expected_cost_min_savings: 0,
    conformal_alpha: null,
    conformal_calibration_scores: [],
  },
  capabilities: {
    enabled: true,
    soft_lanes: true,
    soft_lane_alignment_scale: 0.35,
    soft_lane_cost_gamma: 1.0,
    marginal_gain_prior: true,
    marginal_gain_scale: 1.7,
    task_weight: 0.55,
    use_escalation_prob: true,
    joint_effort: true,
    step_effort_scaling: true,
    effort_cost_multipliers: {
      none: 0.8,
      minimal: 0.95,
      low: 1.15,
      medium: 1.6,
      high: 2.4,
      xhigh: 4.0,
      max: 4.0,
    },
    effort_quality_lifts: {
      none: 0,
      minimal: 0,
      low: 0.03,
      medium: 0.07,
      high: 0.12,
      xhigh: 0.16,
      max: 0.16,
    },
    auto_sync_benchmarks: true,
    benchmark_refresh_interval_s: 21600,
    benchmark_url: "https://openrouter.ai/api/v1/models",
  },
  implicit_feedback: {
    enabled: true,
  },
  async_auditor: {
    enabled: false,
    model: "",
    sample_rate: 0.02,
    audit_on_implicit_anomaly: true,
    deadline_s: 5.0,
    max_concurrent: 2,
    max_prompt_chars: 4000,
    max_response_chars: 4000,
  },
  cache_stickiness: {
    enabled: true,
    base_stickiness: 0.06,
    span_stickiness: 0.14,
    scale_tokens: 24000,
    max_stickiness: 0.2,
    cache_write_premium_ratio: 1.25,
    ratchet_enabled: true,
    ratchet_min_tokens: 32000,
  },
  privacy: {
    enabled: false,
    detect_email: true,
    detect_phone: true,
    detect_cn_id_card: true,
    detect_api_key: true,
    detect_private_ip: true,
    detect_credit_card: true,
    private_providers: ["ollama", "vllm", "sglang"],
    private_models: [],
    custom_patterns: [],
    scan_all_user_turns: true,
    max_scan_chars: 20000,
  },
};

export const DEFAULT_PROVIDER_SELECTION: ProviderSelectionConfig = {
  strategy: "session_sticky",
};

export const DEFAULT_REQUEST_POLICY: RequestPolicyConfig = {
  unknown_fields_policy: "default",
  unsupported_block_policy: "default",
};

export const DEFAULT_MCP_SECURITY: McpSecurityPolicyConfig = {
  require_key_mcp_permissions: true,
  allowed_commands: [],
  blocked_commands: [
    "bash",
    "sh",
    "zsh",
    "cmd.exe",
    "powershell.exe",
    "python",
    "python3",
    "node",
    "perl",
    "ruby",
  ],
  allowed_env_keys: [],
  blocked_env_keys: [
    "PATH",
    "LD_PRELOAD",
    "DYLD_INSERT_LIBRARIES",
    "PYTHONPATH",
    "NODE_OPTIONS",
    "SHELL",
    "HOME",
    "USER",
  ],
  blocked_url_hosts: [],
  blocked_url_ips: [
    "0.0.0.0/8",
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.169.254/32",
    "100.64.0.0/10",
    "::/128",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
    "::ffff:0:0/96",
  ],
};

export const DEFAULT_RESILIENCE: ResilienceConfig = {
  max_retries: 3,
  max_fallback_attempts: 10,
  circuit_breaker: {
    enabled: true,
    failure_threshold: 5,
    cooldown_seconds: 60.0,
  },
};

export const DEFAULT_SECURITY: SecurityConfig = {
  models_endpoint_auth_required: false,
  login_lockout_enabled: false,
  max_failed_login_attempts: 5,
  lockout_duration_seconds: 900,
  api_key_lockout_enabled: false,
  max_failed_api_key_attempts: 10,
  api_key_lockout_duration_seconds: 300,
  auth_failure_delay_ms: 100,
  rate_limit_disabled: false,
  redis_rate_limit_fail_closed: true,
  hsts_enabled: true,
  hsts_max_age: 31536000,
  max_request_body_size_bytes: 64 * 1024 * 1024,
  allowed_hosts: [],
};

export const DEFAULT_KEEPALIVE: KeepaliveConfig = {
  // Must match the runtime KeepaliveParams defaults (enabled / 60s / 15s);
  // this panel mirrors the effective config, it does not choose it.
  enabled: true,
  grace_seconds: 60.0,
  interval_seconds: 15.0,
};

export const DEFAULT_RATE_LIMITS: RateLimitsConfig = {
  limits: {
    "auth.login": "5/minute",
    "auth.setup": "5/minute",
    "auth.setup_status": "10/minute",
  },
};

export const DEFAULT_CORS: CorsConfig = {
  origins: [],
};
