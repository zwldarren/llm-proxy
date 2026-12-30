import { beforeEach, describe, expect, it, vi } from "vitest";
import { createPinia, setActivePinia } from "pinia";
import { DEFAULT_PROVIDER_SELECTION, DEFAULT_SMART_ROUTING } from "@/constants/defaults";

vi.mock("@/services/api/config", () => {
  const api = () => ({ getConfig: vi.fn(), updateConfig: vi.fn() });
  return {
    circuitBreakerApi: { ...api(), getStates: vi.fn(), reset: vi.fn(), resetAll: vi.fn() },
    configApi: api(),
    corsApi: api(),
    keepaliveApi: api(),
    mcpSecurityApi: api(),
    providerSelectionApi: api(),
    rateLimitsApi: api(),
    requestPolicyApi: api(),
    resilienceApi: api(),
    securityApi: api(),
    smartRoutingApi: api(),
    webSearchApi: { ...api(), getProviders: vi.fn() },
  };
});

import { providerSelectionApi, smartRoutingApi, webSearchApi } from "@/services/api/config";
import { useSettingsStore } from "./settings";

beforeEach(() => {
  setActivePinia(createPinia());
  vi.mocked(smartRoutingApi.getConfig).mockReset();
  vi.mocked(providerSelectionApi.getConfig).mockReset();
  vi.mocked(webSearchApi.getConfig).mockReset();
});

describe("settings store: web search", () => {
  it("preserves every stored provider block without materializing defaults", async () => {
    vi.mocked(webSearchApi.getConfig).mockResolvedValue({
      enabled: true,
      provider: "future",
      future: { api_key: "****", endpoint: "https://future.example" },
      nullable: null,
    } as never);

    const config = await useSettingsStore().fetchWebSearch();

    expect(config.provider).toBe("future");
    expect(config.future).toEqual({ api_key: "****", endpoint: "https://future.example" });
    expect(config.nullable).toBeNull();
    expect(config.searxng).toBeUndefined();
    expect(config.ollama).toBeUndefined();
    expect(config.deepseek).toBeUndefined();
  });
});

describe("settings store: smart routing judge", () => {
  it("fills the judge block from defaults for a row stored before it existed", async () => {
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValue({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
    } as never);

    const config = await useSettingsStore().fetchSmartRouting();

    expect(config.judge.enabled).toBe(false);
    expect(config.judge.model).toBe("");
    expect(config.judge.modes).toEqual(DEFAULT_SMART_ROUTING.judge.modes);
    expect(config.judge.shadow).toBe(true);
    expect(config.judge.confidence_below).toBeNull();
    expect(config.judge.judge_followups).toBe(true);
  });

  it("preserves a stored judge block, gate and all", async () => {
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValue({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      judge: {
        enabled: true,
        model: "tev1:0.8b",
        modes: ["auto"],
        deadline_s: 0.4,
        confidence_below: 0.6,
        complexity_between: null,
        not_low_anchor: false,
        always: false,
        shadow: false,
        shadow_sample_rate: 0,
        context_turns: 1,
        context_chars: 1000,
        ask_chars: 9000,
        apply_min_confidence: 0.9,
        apply_min_escalation: 0.5,
      },
    } as never);

    const config = await useSettingsStore().fetchSmartRouting();

    expect(config.judge).toEqual({
      enabled: true,
      model: "tev1:0.8b",
      modes: ["auto"],
      judge_followups: true,
      max_consults_per_session: 2,
      min_steps_between_consults: 6,
      pivotal_step_consult: true,
      deadline_s: 0.4,
      confidence_below: 0.6,
      complexity_between: null,
      not_low_anchor: false,
      always: false,
      shadow: false,
      shadow_sample_rate: 0,
      context_turns: 1,
      context_chars: 1000,
      ask_chars: 9000,
      apply_min_confidence: 0.9,
      apply_min_escalation: 0.5,
    });
  });

  it("copies the band instead of aliasing the response", async () => {
    const stored: [number, number] = [0.33, 0.67];
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValue({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      judge: { complexity_between: stored },
    } as never);

    const config = await useSettingsStore().fetchSmartRouting();

    expect(config.judge.complexity_between).toEqual(stored);
    expect(config.judge.complexity_between).not.toBe(stored);
  });

  it("preserves an explicitly empty judged-mode list", async () => {
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValue({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      judge: { enabled: true, model: "tev1:0.8b", modes: [] },
    } as never);

    const config = await useSettingsStore().fetchSmartRouting();

    // Empty is a meaningful choice (no virtual model is ever judged) and must
    // not be replaced by the defaults on the next load.
    expect(config.judge.modes).toEqual([]);
  });

  it("keeps implicit feedback settings from object and legacy boolean rows", async () => {
    const store = useSettingsStore();
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValueOnce({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      implicit_feedback: { enabled: false },
    } as never);
    expect((await store.fetchSmartRouting()).implicit_feedback).toEqual({ enabled: false });

    vi.mocked(smartRoutingApi.getConfig).mockResolvedValueOnce({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      implicit_feedback: false,
    } as never);
    expect((await store.fetchSmartRouting()).implicit_feedback).toEqual({ enabled: false });
  });

  it("preserves cache_stickiness, privacy, capabilities, and async_auditor blocks from stored rows", async () => {
    const storedPrivacyProviders = ["ollama"];
    vi.mocked(smartRoutingApi.getConfig).mockResolvedValueOnce({
      enabled: true,
      mode_weights: { fast: 0.35, auto: 0.65, best: 1.0 },
      cache_stickiness: { enabled: false, ratchet_min_tokens: 50000 },
      privacy: { enabled: true, private_providers: storedPrivacyProviders },
      capabilities: { step_effort_scaling: false },
      async_auditor: { enabled: true, model: "sysone-mini", sample_rate: 0.05 },
    } as never);

    const config = await useSettingsStore().fetchSmartRouting();

    expect(config.cache_stickiness?.enabled).toBe(false);
    expect(config.cache_stickiness?.ratchet_min_tokens).toBe(50000);
    expect(config.privacy?.enabled).toBe(true);
    expect(config.privacy?.private_providers).toEqual(["ollama"]);
    expect(config.privacy?.private_providers).not.toBe(storedPrivacyProviders);
    expect(config.capabilities?.step_effort_scaling).toBe(false);
    expect(config.async_auditor?.enabled).toBe(true);
    expect(config.async_auditor?.model).toBe("sysone-mini");
    expect(config.async_auditor?.sample_rate).toBe(0.05);
    expect(config.async_auditor?.audit_on_implicit_anomaly).toBe(true);
  });
});

describe("settings store: provider selection", () => {
  it("uses session sticky when a stored row has no strategy", async () => {
    expect(DEFAULT_PROVIDER_SELECTION.strategy).toBe("session_sticky");
    vi.mocked(providerSelectionApi.getConfig).mockResolvedValue({} as never);

    const config = await useSettingsStore().fetchProviderSelection();

    expect(config.strategy).toBe("session_sticky");
  });
});
