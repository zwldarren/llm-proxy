<script setup lang="ts">
import {
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  Trash2,
  Undo2,
  Unlink,
} from "@lucide/vue";
import { computed, nextTick, onBeforeUnmount, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { useForm, type InvalidSubmissionContext } from "vee-validate";
import { toast } from "vue-sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import BrandMark from "@/components/common/BrandMark.vue";
import PasswordInput from "@/components/common/PasswordInput.vue";
import ProviderQuotaPanel from "@/components/providers/ProviderQuotaPanel.vue";
import { supportsProviderQuota } from "@/components/providers/providerQuota";
import { useProviderTypes } from "@/composables/useProviderTypes";
import {
  DYNAMIC_AGENT_CLIENT_ID,
  OAUTH_LOOPBACK_REDIRECT_URI,
  OPENAI_CHATGPT_PROVIDER_TYPE,
  PLAN_USAGE_SCOPE,
  defaultOAuthRedirectUri,
} from "@/constants/providers";
import { configApi } from "@/services/api/config";
import { HttpError } from "@/services/http";
import { createProviderFormSchema, type ProviderFormValues } from "@/schemas/providerForm";
import { zodTypedSchema } from "@/schemas/typedSchema";
import { getErrorMessage } from "@/utils/error";
import { formatDate } from "@/utils/format";
import { isMessageForProvider, isSuccessMessage, parseOAuthPopupMessage } from "@/utils/oauthPopup";
import { safeHttpUrl } from "@/utils/safeUrl";
import type {
  AppAttribution,
  ProviderApiKeyWrite,
  ProviderCreate,
  ProviderKeyCooldown,
  ProviderOAuthStatus,
  ProviderRead,
  ProviderUpdate,
} from "@/types/schemas";

const props = defineProps<{
  open: boolean;
  provider?: ProviderRead | null;
}>();

const emit = defineEmits<{
  (e: "update:open", value: boolean): void;
  (e: "saved"): void;
}>();

const { t } = useI18n();
const { types, typeOptions, providerMark, ensureLoaded } = useProviderTypes();

const isLoading = ref(false);
const activeTab = ref("general");
const savedProvider = ref<ProviderRead | null>(null);
const activeProvider = computed(() => props.provider ?? savedProvider.value);
const isEditing = computed(() => !!activeProvider.value);
const showQuotaTab = computed(() => supportsProviderQuota(type.value, types?.value));

interface ProviderKeyRow {
  /** Client-side id, so DOM ids, focus targets and v-for keys survive removal. */
  uid: number;
  id: number | null;
  label: string;
  api_key: string;
  masked_api_key: string;
  weight: string;
  enabled: boolean;
  editing: boolean;
  revealed: boolean;
  removed: boolean;
  cooldown: ProviderKeyCooldown | null;
  secretError: string | null;
  weightError: string | null;
}

let keyRowSeq = 0;

function newProviderKeyRow(): ProviderKeyRow {
  keyRowSeq += 1;
  return {
    uid: keyRowSeq,
    id: null,
    label: "",
    api_key: "",
    masked_api_key: "",
    weight: "1",
    enabled: true,
    editing: true,
    revealed: false,
    removed: false,
    cooldown: null,
    secretError: null,
    weightError: null,
  };
}

const providerKeys = ref<ProviderKeyRow[]>([]);
const keyAction = ref<{ id: number; kind: "reveal" | "reset" } | null>(null);
/** Single key by default; the ring UI opens only when the operator opts in. */
const multiKeyMode = ref(false);

const activeKeyCount = computed(() => providerKeys.value.filter((row) => !row.removed).length);
const singleKeyRow = computed<ProviderKeyRow | null>(() => providerKeys.value[0] ?? null);

function setMultiKeyMode(enabled: boolean) {
  if (!enabled && activeKeyCount.value > 1) {
    toast.warning(t("providers.multiKeyModeLocked"));
    return;
  }
  multiKeyMode.value = enabled;
  if (enabled) return;
  // Keep pending removals in the list (hidden behind the single-key view) so
  // switching modes does not silently cancel a deletion the operator asked for.
  const live = providerKeys.value.filter((row) => !row.removed);
  const removed = providerKeys.value.filter((row) => row.removed);
  providerKeys.value = live.length > 0 ? [...live, ...removed] : [newProviderKeyRow(), ...removed];
  for (const row of providerKeys.value) {
    row.secretError = null;
    row.weightError = null;
  }
}

function hasStoredKey(row: ProviderKeyRow): boolean {
  return row.id !== null || row.masked_api_key !== "";
}

function setKeySecret(row: ProviderKeyRow, value: string | number | null | undefined): void {
  row.api_key = value === null || value === undefined ? "" : String(value);
  row.secretError = null;
}

function setKeyWeight(row: ProviderKeyRow, value: string | number | null | undefined): void {
  row.weight = value === null || value === undefined ? "" : String(value);
  row.weightError = null;
}

function setSingleKeySecret(value: string | number | null | undefined): void {
  const row = singleKeyRow.value;
  if (row) setKeySecret(row, value);
}

async function addKeyRow() {
  const row = newProviderKeyRow();
  providerKeys.value.push(row);
  await nextTick();
  document.getElementById(`key-value-${row.uid}`)?.focus();
}

function removeKeyRow(row: ProviderKeyRow) {
  if (row.id !== null) {
    // Existing keys are deleted when the sheet saves; keep a restorable
    // tombstone until then so a stray click cannot drop a credential.
    row.removed = true;
    return;
  }
  providerKeys.value = providerKeys.value.filter((candidate) => candidate.uid !== row.uid);
}

function restoreKeyRow(row: ProviderKeyRow) {
  row.removed = false;
}

function keyRowTitle(row: ProviderKeyRow, index: number) {
  if (row.label.trim()) return row.label.trim();
  if (row.id !== null) return t("providers.keyIdFallback", { id: row.id });
  return `${t("providers.keyValue")} ${index + 1}`;
}

/** Short identity for icon-button accessible names ("Reveal key #3"). */
function keyRowAriaName(row: ProviderKeyRow, index: number): string {
  if (row.label.trim()) return row.label.trim();
  if (row.id !== null) return `#${row.id}`;
  return String(index + 1);
}

function startReplaceKey(row: ProviderKeyRow) {
  row.editing = true;
  row.revealed = false;
  row.api_key = "";
  row.secretError = null;
  void nextTick(() => document.getElementById(`key-value-${row.uid}`)?.focus());
}

function cancelReplaceKey(row: ProviderKeyRow) {
  row.editing = false;
  row.revealed = false;
  row.api_key = "";
  row.secretError = null;
}

function hideKey(row: ProviderKeyRow) {
  row.revealed = false;
  row.api_key = "";
}

function isKeyActionPending(row: ProviderKeyRow): boolean {
  return keyAction.value?.id === row.id;
}

function isKeyAction(row: ProviderKeyRow, kind: "reveal" | "reset"): boolean {
  return keyAction.value?.id === row.id && keyAction.value.kind === kind;
}

async function revealKey(row: ProviderKeyRow) {
  const providerName = activeProvider.value?.name;
  if (!providerName || row.id === null) return;
  keyAction.value = { id: row.id, kind: "reveal" };
  try {
    const result = await configApi.revealProviderKey(providerName, row.id);
    // A row that entered replace mode (or was removed) while the request was
    // in flight must not receive the fetched secret.
    if (row.removed || row.editing) return;
    row.api_key = result.api_key;
    // Reveal is inspection only; editing stays false so saving does not
    // re-send a secret the operator only wanted to look at.
    row.revealed = true;
    toast.success(t("common.success"), { description: t("providers.keyRevealSuccess") });
  } catch (e: unknown) {
    toast.error(t("common.error"), { description: getErrorMessage(e) });
  } finally {
    keyAction.value = null;
  }
}

async function resetKeyCooldown(row: ProviderKeyRow) {
  const providerName = activeProvider.value?.name;
  if (!providerName || row.id === null) return;
  keyAction.value = { id: row.id, kind: "reset" };
  try {
    await configApi.resetProviderKeyCooldown(providerName, row.id);
    row.cooldown = null;
    toast.success(t("common.success"), { description: t("providers.keyResetCooldownSuccess") });
  } catch (e: unknown) {
    toast.error(t("common.error"), { description: getErrorMessage(e) });
  } finally {
    keyAction.value = null;
  }
}

function parseKeyWeight(row: ProviderKeyRow): number | null {
  const raw = row.weight.trim();
  if (raw === "") return null;
  const weight = Number(raw);
  return Number.isFinite(weight) && weight >= 0 ? weight : null;
}

/**
 * Validate the editable key rows in place. An untouched blank row is skipped
 * (creating a keyless provider is valid); a row with content but no secret is
 * an error the operator resolves instead of a silently dropped key.
 */
function validateKeys(): boolean {
  let firstInvalidId: string | null = null;
  for (const row of providerKeys.value) {
    row.secretError = null;
    row.weightError = null;
    if (row.removed) continue;
    const secret = row.api_key.trim();
    const weight = parseKeyWeight(row);
    const untouched =
      row.id === null && !secret && !row.label.trim() && row.enabled && weight === 1;
    if (untouched) continue;
    if (row.id === null && !secret) {
      row.secretError = t("providers.keyValueRequired");
      firstInvalidId ??= `key-value-${row.uid}`;
    }
    if (multiKeyMode.value && weight === null) {
      row.weightError = t("providers.keyWeightInvalid");
      firstInvalidId ??= `key-weight-${row.uid}`;
    }
  }
  if (firstInvalidId) {
    const targetId = firstInvalidId;
    void nextTick(() => document.getElementById(targetId)?.focus());
    return false;
  }
  return true;
}

function buildKeysPayload(): ProviderApiKeyWrite[] {
  const payload: ProviderApiKeyWrite[] = [];
  for (const row of providerKeys.value) {
    if (row.removed) continue;
    const secret = row.api_key.trim();
    if (row.id === null && !secret) continue;
    const weight = parseKeyWeight(row);
    const entry: ProviderApiKeyWrite = {
      id: row.id,
      label: row.label.trim() || null,
      weight: weight ?? 1,
      enabled: row.enabled,
    };
    // A revealed secret is for inspection only; send it back only when the
    // operator is actually creating or replacing that key.
    if (secret && (row.id === null || row.editing)) entry.api_key = secret;
    payload.push(entry);
  }
  return payload;
}

const oauthStatus = ref<ProviderOAuthStatus | null>(null);
const oauthLoading = ref(false);
const showOAuthOptions = ref(false);
const oauthRedirectUri = ref("");
const oauthClientId = ref("");
const oauthClientSecret = ref("");
const pendingAuthUrl = ref("");
const callbackUrlInput = ref("");

/**
 * Generation counter for OAuth status writes.
 *
 * The sheet is one reused instance, so opening it for another provider reuses
 * every ref: a response that lands after the switch would otherwise show one
 * provider's account, scope and expiry next to another provider's row.
 */
let oauthRequestSeq = 0;

/** The pending authorization URL, only when it is a navigable http(s) link. */
const safePendingAuthUrl = computed(() => safeHttpUrl(pendingAuthUrl.value));

function resetOAuthState(provider: ProviderRead | null) {
  oauthRequestSeq += 1;
  oauthStatus.value = provider?.oauth_status ?? null;
  oauthLoading.value = false;
  showOAuthOptions.value = false;
  oauthRedirectUri.value = defaultOAuthRedirectUri();
  oauthClientId.value = "";
  oauthClientSecret.value = "";
  pendingAuthUrl.value = "";
  callbackUrlInput.value = "";
}

/** Sheet teardown, shared by ``close()`` and the watcher's close branch. */
function resetOAuthSession() {
  savedProvider.value = null;
  // Drop any revealed plaintext and unsaved rows the moment the sheet closes.
  providerKeys.value = [];
  multiKeyMode.value = false;
  keyAction.value = null;
  resetOAuthState(null);
}

async function loadOAuthStatus(providerName: string) {
  const seq = ++oauthRequestSeq;
  try {
    const status = await configApi.getProviderOAuthStatus(providerName);
    if (seq === oauthRequestSeq) oauthStatus.value = status;
  } catch {
    // Keep existing status on transient fetch failures.
  }
}

function onOAuthPopupMessage(event: MessageEvent) {
  if (typeof window === "undefined" || event.origin !== window.location.origin) return;
  const data = parseOAuthPopupMessage(event.data);
  const providerName = activeProvider.value?.name;
  // Act only on a message that names the provider this sheet is showing: the
  // listener outlives the sheet, and the callback page posts `provider: null`
  // for setup failures it cannot attribute.
  if (!data || !providerName || !isMessageForProvider(data, providerName)) return;

  if (isSuccessMessage(data)) {
    pendingAuthUrl.value = "";
    callbackUrlInput.value = "";
    // Refresh the list whether or not the sheet is still open: the row's badge
    // is stale either way.
    emit("saved");
    void loadOAuthStatus(providerName);
    toast.success(t("common.success"), { description: t("providers.oauthConnectSuccess") });
  } else {
    toast.error(t("common.error"), {
      description: data.message || t("providers.oauthConnectFailed"),
    });
  }
}

if (typeof window !== "undefined") {
  window.addEventListener("message", onOAuthPopupMessage);
}

onBeforeUnmount(() => {
  if (typeof window !== "undefined") {
    window.removeEventListener("message", onOAuthPopupMessage);
  }
});

async function startOAuthFlow() {
  const providerName = activeProvider.value?.name;
  if (!providerName) return;
  // Open the window before the request, inside the click's user-gesture stack:
  // after an await, Safari blocks the popup outright and Chrome blocks it once
  // transient activation expires, both without telling us.
  const popup =
    typeof window === "undefined" ? null : window.open("", "_blank", "width=560,height=720");
  oauthLoading.value = true;
  try {
    const res = await configApi.startProviderOAuth(providerName, {
      redirect_uri: oauthRedirectUri.value.trim() || undefined,
      client_id: oauthClientId.value.trim() || undefined,
      client_secret: oauthClientSecret.value.trim() || undefined,
    });
    pendingAuthUrl.value = res.authorization_url;
    oauthRedirectUri.value = res.redirect_uri;
    const authUrl = safeHttpUrl(res.authorization_url);
    if (popup && authUrl) {
      popup.location.href = authUrl;
    } else {
      popup?.close();
      // The fallback link and the paste field render below once the URL arrives.
      toast.warning(t("providers.oauthPopupBlocked"), {
        description: t("providers.oauthPendingHint"),
      });
    }
  } catch (e: unknown) {
    popup?.close();
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.oauthConnectFailed"),
    });
  } finally {
    oauthLoading.value = false;
  }
}

async function completeOAuthManually() {
  const providerName = activeProvider.value?.name;
  const callbackUrl = callbackUrlInput.value.trim();
  if (!providerName || !callbackUrl) return;
  const seq = ++oauthRequestSeq;
  oauthLoading.value = true;
  try {
    const status = await configApi.completeProviderOAuth(providerName, {
      callback_url: callbackUrl,
    });
    if (seq === oauthRequestSeq) oauthStatus.value = status;
    pendingAuthUrl.value = "";
    callbackUrlInput.value = "";
    toast.success(t("common.success"), { description: t("providers.oauthConnectSuccess") });
    emit("saved");
  } catch (e: unknown) {
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.oauthConnectFailed"),
    });
  } finally {
    oauthLoading.value = false;
  }
}

async function refreshOAuthTokens() {
  const providerName = activeProvider.value?.name;
  if (!providerName) return;
  const seq = ++oauthRequestSeq;
  oauthLoading.value = true;
  try {
    const status = await configApi.refreshProviderOAuth(providerName);
    if (seq === oauthRequestSeq) oauthStatus.value = status;
    toast.success(t("common.success"), { description: t("providers.oauthRefreshSuccess") });
    emit("saved");
  } catch (e: unknown) {
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.oauthRefreshFailed"),
    });
  } finally {
    oauthLoading.value = false;
  }
}

async function disconnectOAuth() {
  const providerName = activeProvider.value?.name;
  if (!providerName) return;
  const seq = ++oauthRequestSeq;
  oauthLoading.value = true;
  try {
    await configApi.disconnectProviderOAuth(providerName);
    if (seq === oauthRequestSeq) {
      oauthStatus.value = {
        connected: false,
        has_plan_usage_scope: false,
        has_refresh_token: false,
      };
    }
    pendingAuthUrl.value = "";
    callbackUrlInput.value = "";
    toast.success(t("common.success"), { description: t("providers.oauthDisconnectSuccess") });
    emit("saved");
  } catch (e: unknown) {
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.oauthDisconnectFailed"),
    });
  } finally {
    oauthLoading.value = false;
  }
}

// The schema is rebuilt when the locale changes, and the adapter keeps
// vee-validate from mistaking it for an empty object schema.
const providerFormSchema = computed(() => createProviderFormSchema(t));
const validationSchema = computed(() => zodTypedSchema(providerFormSchema.value));

const { defineField, handleSubmit, resetForm, errors, setFieldError, setFieldValue } =
  useForm<ProviderFormValues>({
    validationSchema,
    initialValues: {
      name: "",
      type: "openai",
      api_key: "",
      base_url: "",
      icon_url: null,
    },
  });

/** Element ids of the fields the server can reject, for focus-on-error. */
const FIELD_INPUT_IDS: Partial<Record<keyof ProviderFormValues, string>> = {
  name: "name",
  type: "type",
  api_key: "apikey",
  base_url: "baseurl",
  icon_url: "iconurl",
};

function focusField(field: keyof ProviderFormValues) {
  const id = FIELD_INPUT_IDS[field];
  if (!id) return;
  void nextTick(() => document.getElementById(id)?.focus());
}

/**
 * Client-side validation failed: mark the first invalid field touched so its
 * inline message renders, then move focus to it instead of leaving the
 * operator at the Save button with no idea what to fix.
 */
function onInvalidSubmit({ errors: invalid }: InvalidSubmissionContext<ProviderFormValues>) {
  const first = (["name", "type", "base_url", "icon_url"] as const).find((field) => invalid[field]);
  if (first) focusField(first);
}

/**
 * Map a 422 body's Pydantic field errors back onto the inputs. The API returns
 * `{detail: [{loc: ["body", "name"], msg}]}`; showing that raw body made a
 * fixable field error look like a server fault.
 */
function applyServerFieldErrors(e: unknown): boolean {
  if (!(e instanceof HttpError) || e.status !== 422) return false;
  const detail = (e.data as { detail?: unknown })?.detail;
  if (!Array.isArray(detail)) return false;

  let mapped = false;
  for (const issue of detail as Array<{ loc?: unknown; msg?: unknown }>) {
    if (!Array.isArray(issue.loc)) continue;
    const field = issue.loc
      .filter((part): part is string => typeof part === "string" && part !== "body")
      .join(".") as keyof ProviderFormValues;
    if (!(field in FIELD_INPUT_IDS)) continue;
    const message =
      typeof issue.msg === "string"
        ? // Pydantic prefixes custom validators with "Value error, ".
          issue.msg.replace(/^Value error,\s*/, "")
        : t("errors.validation.invalidValue");
    setFieldError(field, message);
    if (!mapped) focusField(field);
    mapped = true;
  }
  return mapped;
}

const [name, nameAttrs] = defineField("name");
const [type] = defineField("type");
const [baseUrl, baseUrlAttrs] = defineField("base_url");
const [iconUrl, iconUrlAttrs] = defineField("icon_url");
const [nativeWebSearchEnabled] = defineField("native_web_search");

/**
 * Whether Save can commit.
 *
 * It used to depend on the in-flight flag alone, so a fresh Add Provider sheet
 * offered an enabled Save above an empty required Name field; pressing it
 * produced an inline error for a value the operator had not been asked for yet.
 * The gate mirrors the schema's two required fields, trimmed, the way the
 * submit handler trims them.
 */
const canSave = computed(() => {
  if (isLoading.value) return false;
  if ((name.value ?? "").trim() === "") return false;
  return (type.value ?? "") !== "";
});

/**
 * Preview of the mark the provider row will show: the URL being typed, else
 * whatever the type/name resolve to in the icon catalog.
 */
const iconPreview = computed(() =>
  providerMark({ type: type.value ?? "", name: name.value ?? "", icon_url: iconUrl.value })
);

/**
 * Gemini upstream API dialect switch (provider_metadata.api_variant).
 * ON = Google's GA Interactions API, OFF = legacy generateContent (default).
 * See docs/adr/0010-gemini-interactions-variant.md.
 */
const geminiInteractions = ref(false);

/**
 * Type selector options from the backend catalog.
 *
 * When editing a provider whose type is no longer in the catalog (e.g. its
 * adapter was removed from the backend), the current type is appended so the
 * form still renders and can be saved unchanged.
 */
const providerTypes = computed(() => {
  const options = [...typeOptions.value];
  const current = activeProvider.value?.type;
  if (current && !options.some((o) => o.value === current)) {
    options.push({ label: current, value: current });
  }
  return options;
});

const customHeaders = ref<{ key: string; value: string }[]>([]);
type EndpointType = "embeddings" | "chat_completion";
const endpointTypes = computed<{ label: string; value: EndpointType }[]>(() => [
  { label: t("providers.endpointEmbeddings"), value: "embeddings" },
  { label: t("providers.endpointChatCompletion"), value: "chat_completion" },
]);
const endpointBaseUrls = ref<{ type: EndpointType; url: string }[]>([]);

/**
 * App-attribution identity (OpenRouter's HTTP-Referer / X-OpenRouter-Title).
 *
 * Held as plain refs rather than vee-validate fields, mirroring
 * ``customHeaders``: the values map onto a nested request object, and the
 * backend applies its own defaults when a field is left empty. Categories are
 * edited as a comma-separated string because OpenRouter accepts at most two
 * per request and the header form is itself comma-separated.
 */
type AppAttributionVisibility = NonNullable<AppAttribution["visibility"]>;
type AppAttributionField = "url" | "title" | "categories";

const appAttributionUrl = ref("");
const appAttributionTitle = ref("");
const appAttributionCategories = ref("");
const appAttributionVisibility = ref<AppAttributionVisibility | null>(null);
const appAttributionErrors = ref<Partial<Record<AppAttributionField, string>>>({});

/**
 * HTTP header values accept printable ASCII only; a non-ASCII or control
 * character would make httpx reject every request through the provider.
 */
const HEADER_VALUE_UNSAFE = /[^\x20-\x7e]/;

function parseAppAttributionCategories(): string[] {
  return appAttributionCategories.value
    .split(",")
    .map((category) => category.trim())
    .filter(Boolean);
}

function buildAppAttribution(): AppAttribution {
  return {
    url: appAttributionUrl.value.trim() || null,
    title: appAttributionTitle.value.trim() || null,
    // OpenRouter accepts at most two categories; extras are surfaced as a
    // validation error before submit and never sent.
    categories: parseAppAttributionCategories().slice(0, 2),
    visibility: appAttributionVisibility.value,
  };
}

/**
 * Validate the attribution fields before submit. The values are sent verbatim
 * as HTTP headers, so malformed URLs and non-ASCII/control characters must be
 * caught here rather than failing the upstream request at runtime.
 */
function validateAppAttribution(): boolean {
  const nextErrors: Partial<Record<AppAttributionField, string>> = {};
  const url = appAttributionUrl.value.trim();
  if (url) {
    try {
      const parsed = new URL(url);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        nextErrors.url = t("providers.appAttributionUrlInvalid");
      }
    } catch {
      nextErrors.url = t("providers.appAttributionUrlInvalid");
    }
  }
  if (HEADER_VALUE_UNSAFE.test(url)) {
    nextErrors.url = t("providers.appAttributionHeaderInvalid");
  }
  if (HEADER_VALUE_UNSAFE.test(appAttributionTitle.value.trim())) {
    nextErrors.title = t("providers.appAttributionHeaderInvalid");
  }
  const categories = parseAppAttributionCategories();
  if (categories.length > 2) {
    nextErrors.categories = t("providers.appAttributionCategoriesMax");
  } else if (categories.some((category) => HEADER_VALUE_UNSAFE.test(category))) {
    nextErrors.categories = t("providers.appAttributionHeaderInvalid");
  }
  appAttributionErrors.value = nextErrors;
  return Object.keys(nextErrors).length === 0;
}

function setAppAttributionVisibility(value: unknown): void {
  appAttributionVisibility.value = value === "public" || value === "hidden" ? value : null;
}

const canAddEndpointUrl = computed(
  () => endpointBaseUrls.value.length < endpointTypes.value.length
);

function populateForm(provider: ProviderRead | null) {
  if (provider) {
    setFieldValue("name", provider.name);
    setFieldValue("type", provider.type);
    setFieldValue("api_key", "");
    setFieldValue("base_url", provider.base_url || "");
    setFieldValue("icon_url", provider.icon_url);
    setFieldValue("native_web_search", provider.native_web_search ?? false);
    geminiInteractions.value = provider.provider_metadata?.api_variant === "interactions";

    const keys = provider.api_keys ?? [];
    if (keys.length > 0) {
      multiKeyMode.value = keys.length > 1;
      providerKeys.value = keys.map((key) => ({
        ...newProviderKeyRow(),
        id: key.id ?? null,
        label: key.label ?? "",
        masked_api_key: key.masked_api_key ?? "",
        weight: String(key.weight ?? 1),
        enabled: key.enabled ?? true,
        editing: false,
        cooldown: key.cooldown ?? null,
      }));
    } else if (provider.masked_api_key) {
      multiKeyMode.value = false;
      providerKeys.value = [
        {
          ...newProviderKeyRow(),
          masked_api_key: provider.masked_api_key,
          editing: false,
        },
      ];
    } else {
      multiKeyMode.value = false;
      providerKeys.value = [newProviderKeyRow()];
    }
    customHeaders.value = Object.entries(provider.custom_headers || {}).map(([key, value]) => ({
      key,
      value,
    }));
    endpointBaseUrls.value = Object.entries(provider.endpoint_base_urls || {}).map(
      ([type, url]) => ({ type: type as EndpointType, url })
    );
    appAttributionUrl.value = provider.app_attribution?.url ?? "";
    appAttributionTitle.value = provider.app_attribution?.title ?? "";
    appAttributionCategories.value = (provider.app_attribution?.categories ?? []).join(", ");
    appAttributionVisibility.value = provider.app_attribution?.visibility ?? null;
    appAttributionErrors.value = {};
  } else {
    setFieldValue("name", "");
    setFieldValue("type", "openai");
    setFieldValue("api_key", "");
    setFieldValue("base_url", "");
    setFieldValue("icon_url", null);
    setFieldValue("native_web_search", false);
    geminiInteractions.value = false;
    multiKeyMode.value = false;

    providerKeys.value = [newProviderKeyRow()];
    customHeaders.value = [];
    endpointBaseUrls.value = [];
    appAttributionUrl.value = "";
    appAttributionTitle.value = "";
    appAttributionCategories.value = "";
    appAttributionVisibility.value = null;
    appAttributionErrors.value = {};
  }
}

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      activeTab.value = "general";
      savedProvider.value = null;
      resetForm(); // Reset validation state
      populateForm(props.provider ?? null);
      resetOAuthState(props.provider ?? null);
      seedDraftSnapshot();
      if (props.provider && props.provider.type === OPENAI_CHATGPT_PROVIDER_TYPE) {
        void loadOAuthStatus(props.provider.name);
      }
      // Warm the provider-type catalog so the type selector is populated
      // (cached after the first fetch; failure surfaces an empty selector
      // rather than stale data).
      void ensureLoaded();
    } else {
      resetOAuthSession();
    }
  }
);

// Snapshot every editable slice of the form so Esc / X / overlay / Cancel only
// prompt when something actually changed from the values on open.
const formSnapshot = ref<string | null>(null);
const showDiscardConfirm = ref(false);

function serializeDraft(): string {
  return JSON.stringify({
    name: name.value,
    type: type.value,
    baseUrl: baseUrl.value,
    iconUrl: iconUrl.value,
    nativeWebSearch: nativeWebSearchEnabled.value,
    geminiInteractions: geminiInteractions.value,
    multiKeyMode: multiKeyMode.value,
    providerKeys: providerKeys.value.map((row) => ({
      id: row.id,
      label: row.label,
      api_key: row.api_key,
      weight: row.weight,
      enabled: row.enabled,
      editing: row.editing,
      removed: row.removed,
    })),
    customHeaders: customHeaders.value,
    endpointBaseUrls: endpointBaseUrls.value,
    appAttributionUrl: appAttributionUrl.value,
    appAttributionTitle: appAttributionTitle.value,
    appAttributionCategories: appAttributionCategories.value,
    appAttributionVisibility: appAttributionVisibility.value,
  });
}

const isFormDirty = computed(
  () => formSnapshot.value !== null && serializeDraft() !== formSnapshot.value
);

function seedDraftSnapshot() {
  formSnapshot.value = serializeDraft();
}

function requestCloseSheet() {
  if (isFormDirty.value) {
    showDiscardConfirm.value = true;
    return;
  }
  close();
}

function onSheetOpenChange(value: boolean) {
  if (value) emit("update:open", true);
  else requestCloseSheet();
}

function close() {
  formSnapshot.value = null;
  showDiscardConfirm.value = false;
  resetOAuthSession();
  resetForm();
  emit("update:open", false);
}

function discardAndClose() {
  showDiscardConfirm.value = false;
  close();
}

/**
 * Build the endpoint_base_urls dict from the editable URL rows.
 */
function buildEndpointBaseUrls(): Record<string, string> {
  return endpointBaseUrls.value.reduce(
    (acc, curr) => {
      if (curr.type && curr.url) acc[curr.type] = curr.url;
      return acc;
    },
    {} as Record<string, string>
  );
}

/**
 * Build the full provider_metadata dict for the payload. Only called for
 * Gemini providers (the caller gates on the provider type).
 *
 * The backend stores parameter_overrides / endpoint_base_urls /
 * native_web_search INSIDE provider_metadata, and the update endpoint
 * replaces the whole dict when the field is present — so the payload must
 * carry every key, not just api_variant, or unrelated metadata would be
 * wiped. Unknown keys set via the API are preserved from the read model.
 */
function buildProviderMetadata(values: ProviderFormValues): Record<string, unknown> {
  const metadata: Record<string, unknown> = {
    ...(activeProvider.value?.provider_metadata || {}),
  };
  if (activeProvider.value?.parameter_overrides) {
    metadata.parameter_overrides = activeProvider.value.parameter_overrides;
  }
  const endpointUrls = buildEndpointBaseUrls();
  if (Object.keys(endpointUrls).length > 0) {
    metadata.endpoint_base_urls = endpointUrls;
  }
  metadata.native_web_search = values.native_web_search ?? false;
  if (geminiInteractions.value) {
    metadata.api_variant = "interactions";
  } else {
    delete metadata.api_variant;
  }
  return metadata;
}

const onSubmit = handleSubmit(async (values) => {
  if (!validateKeys()) return;
  if (!validateAppAttribution()) {
    toast.error(t("common.error"), {
      description: t("providers.appAttributionInvalid"),
    });
    return;
  }
  isLoading.value = true;
  try {
    const keyPayload = buildKeysPayload();
    const providerData: ProviderCreate = {
      // The schema trims for validation; send the trimmed value so the row and
      // the form agree (the backend also strips, but not every field does).
      name: values.name.trim(),
      type: values.type,
      base_url: values.base_url || "",
      icon_url: values.icon_url ?? null,
      native_web_search: values.native_web_search ?? false,
    };
    if (keyPayload.length > 0) {
      providerData.api_keys = keyPayload;
    } else {
      providerData.api_key = "";
    }

    // Process custom headers
    providerData.custom_headers = customHeaders.value.reduce(
      (acc, curr) => {
        if (curr.key) acc[curr.key] = curr.value;
        return acc;
      },
      {} as Record<string, string>
    );

    // Process endpoint base URLs
    providerData.endpoint_base_urls = buildEndpointBaseUrls();

    // App-attribution identity; unset fields fall back to the adapter defaults.
    providerData.app_attribution = buildAppAttribution();

    // Gemini API dialect switch; other provider types leave metadata untouched.
    if (values.type === "gemini") {
      providerData.provider_metadata = buildProviderMetadata(values);
    }

    if (isEditing.value && activeProvider.value) {
      const updateData: ProviderUpdate = {
        type: providerData.type,
        base_url: providerData.base_url,
        custom_headers: providerData.custom_headers,
        endpoint_base_urls: providerData.endpoint_base_urls,
        app_attribution: providerData.app_attribution,
        icon_url: providerData.icon_url,
        native_web_search: providerData.native_web_search,
      };
      if (providerData.provider_metadata) {
        updateData.provider_metadata = providerData.provider_metadata;
      }
      updateData.api_keys = keyPayload;
      await configApi.updateProvider(activeProvider.value.name, updateData);
      toast.success(t("common.success"), {
        description: t("providers.updateSuccess"),
      });
      emit("saved");
      close();
    } else {
      const created = await configApi.createProvider(providerData);
      toast.success(t("common.success"), {
        description: t("providers.createSuccess"),
      });
      emit("saved");
      if (supportsProviderQuota(values.type, types?.value)) {
        // Keep the sheet open on the Quota tab so the operator can inspect usage or link companion login.
        savedProvider.value = created;
        resetOAuthState(created);
        seedDraftSnapshot();
        if (values.type === OPENAI_CHATGPT_PROVIDER_TYPE) {
          void loadOAuthStatus(created.name);
        }
        activeTab.value = "quota";
      } else {
        close();
      }
    }
  } catch (e: unknown) {
    // A field-level rejection belongs under its input, with the entered values
    // left in place. Only errors the form cannot place become a toast.
    if (applyServerFieldErrors(e)) return;
    toast.error(t("common.error"), { description: getErrorMessage(e) });
  } finally {
    isLoading.value = false;
  }
}, onInvalidSubmit);
</script>

<template>
  <Sheet :open="open" @update:open="onSheetOpenChange">
    <SheetContent side="right" size="lg">
      <SheetHeader :icon="Server">
        <template #title>
          {{ isEditing ? t("providers.editProvider") : t("providers.addProvider") }}
        </template>
        <template #description>
          {{
            isEditing
              ? t("providers.editProviderDescription")
              : t("providers.addProviderDescription")
          }}
        </template>
      </SheetHeader>

      <form @submit="onSubmit" class="flex-1 flex flex-col min-h-0">
        <Tabs v-model="activeTab" class="flex-1 flex flex-col min-h-0 w-full">
          <div class="px-4 sm:px-6 pt-4 shrink-0">
            <TabsList
              class="grid w-full h-auto"
              :class="showQuotaTab ? 'grid-cols-3' : 'grid-cols-2'"
            >
              <TabsTrigger value="general">{{ t("common.general") }}</TabsTrigger>
              <TabsTrigger v-if="showQuotaTab" value="quota">{{
                t("providers.quotaTab")
              }}</TabsTrigger>
              <TabsTrigger value="advanced">{{ t("common.advanced") }}</TabsTrigger>
            </TabsList>
          </div>

          <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4">
            <TabsContent v-if="showQuotaTab" value="quota" class="mt-0">
              <ProviderQuotaPanel
                v-if="activeProvider"
                :key="`${activeProvider.name}:${activeProvider.type}`"
                :provider="activeProvider"
              />
              <p v-else class="text-sm text-muted-foreground">
                {{ t("providers.quotaSaveFirst") }}
              </p>
            </TabsContent>
            <TabsContent value="general" class="space-y-4 mt-0">
              <div class="grid gap-2">
                <Label for="name" :class="{ 'text-status-error': errors.name }"
                  >{{ t("providers.name") }} <span class="text-status-error">*</span></Label
                >
                <Input
                  id="name"
                  v-model="name"
                  v-bind="nameAttrs"
                  :placeholder="t('placeholders.providerName')"
                  :disabled="isEditing"
                  maxlength="255"
                  class="min-w-0"
                  :aria-invalid="!!errors.name"
                  :aria-describedby="errors.name ? 'provider-name-error' : undefined"
                />
                <p
                  v-if="errors.name"
                  id="provider-name-error"
                  role="alert"
                  class="text-sm text-status-error mt-1 wrap-break-word"
                >
                  {{ errors.name }}
                </p>
              </div>
              <div class="grid gap-2">
                <Label for="type"
                  >{{ t("providers.type") }} <span class="text-status-error">*</span></Label
                >
                <Select v-model="type">
                  <SelectTrigger
                    id="type"
                    class="w-full"
                    :aria-invalid="!!errors.type"
                    :aria-describedby="errors.type ? 'provider-type-error' : undefined"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem
                      v-for="typeOption in providerTypes"
                      :key="typeOption.value"
                      :value="typeOption.value"
                    >
                      {{ typeOption.label }}
                    </SelectItem>
                  </SelectContent>
                </Select>
                <p
                  v-if="errors.type"
                  id="provider-type-error"
                  role="alert"
                  class="text-sm text-status-error mt-1 wrap-break-word"
                >
                  {{ errors.type }}
                </p>
              </div>
              <div
                v-if="type === OPENAI_CHATGPT_PROVIDER_TYPE"
                class="grid gap-3 rounded-lg border border-border/60 p-3.5 bg-muted/20"
              >
                <div class="flex items-start justify-between gap-2">
                  <div>
                    <Label class="flex items-center gap-1.5">
                      <KeyRound class="w-3.5 h-3.5" />
                      {{ t("providers.oauthTitle") }}
                    </Label>
                    <p class="text-[11px] text-muted-foreground mt-0.5">
                      {{ t("providers.oauthDescription") }}
                    </p>
                  </div>
                  <Badge
                    v-if="isEditing"
                    :variant="oauthStatus?.connected ? 'secondary' : 'outline'"
                    class="text-[11px] shrink-0"
                  >
                    {{
                      oauthStatus?.connected
                        ? t("providers.oauthConnected")
                        : t("providers.oauthNotConnected")
                    }}
                  </Badge>
                </div>

                <p v-if="!isEditing" class="text-xs text-muted-foreground">
                  {{ t("providers.oauthSaveFirst") }}
                </p>

                <template v-else>
                  <div
                    v-if="oauthStatus?.connected"
                    class="space-y-1.5 rounded-md border border-border/50 bg-background/60 p-2.5 text-xs"
                  >
                    <div
                      v-if="oauthStatus.account_email || oauthStatus.account_name"
                      class="flex items-center justify-between gap-2"
                    >
                      <span class="text-muted-foreground">{{ t("providers.oauthAccount") }}</span>
                      <span class="font-mono truncate">{{
                        oauthStatus.account_email || oauthStatus.account_name
                      }}</span>
                    </div>
                    <div class="flex items-center justify-between gap-2">
                      <span class="text-muted-foreground">{{ t("providers.oauthPlanScope") }}</span>
                      <Badge variant="outline" class="font-mono text-[11px]">
                        {{
                          oauthStatus.has_plan_usage_scope
                            ? PLAN_USAGE_SCOPE
                            : t("providers.oauthScopeMissing")
                        }}
                      </Badge>
                    </div>
                    <div
                      v-if="oauthStatus.client_id"
                      class="flex items-center justify-between gap-2"
                    >
                      <span class="text-muted-foreground">{{ t("providers.oauthClientId") }}</span>
                      <span class="font-mono text-[11px] truncate max-w-[220px]">{{
                        oauthStatus.client_id
                      }}</span>
                    </div>
                    <div
                      v-if="oauthStatus.expires_at"
                      class="flex items-center justify-between gap-2"
                    >
                      <span class="text-muted-foreground">{{ t("providers.oauthExpiresAt") }}</span>
                      <span class="font-mono text-[11px]">{{
                        formatDate(oauthStatus.expires_at)
                      }}</span>
                    </div>
                  </div>

                  <div class="flex flex-wrap items-center gap-2">
                    <Button
                      type="button"
                      size="sm"
                      :disabled="oauthLoading"
                      @click="startOAuthFlow"
                    >
                      <ExternalLink class="w-3.5 h-3.5" />
                      {{
                        oauthStatus?.connected
                          ? t("providers.oauthReauthorize")
                          : t("providers.oauthSignIn")
                      }}
                    </Button>
                    <Button
                      v-if="oauthStatus?.connected && oauthStatus?.has_refresh_token"
                      type="button"
                      variant="outline"
                      size="sm"
                      :disabled="oauthLoading"
                      @click="refreshOAuthTokens"
                    >
                      <RefreshCw class="w-3.5 h-3.5" />
                      {{ t("providers.oauthRefresh") }}
                    </Button>
                    <Button
                      v-if="oauthStatus?.connected"
                      type="button"
                      variant="ghost"
                      size="sm"
                      class="text-destructive-ink hover:text-destructive-ink hover:bg-destructive/10"
                      :disabled="oauthLoading"
                      @click="disconnectOAuth"
                    >
                      <Unlink class="w-3.5 h-3.5" />
                      {{ t("providers.oauthDisconnect") }}
                    </Button>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      class="ml-auto text-xs"
                      @click="showOAuthOptions = !showOAuthOptions"
                    >
                      {{ t("providers.oauthOptions") }}
                    </Button>
                  </div>

                  <div v-if="showOAuthOptions" class="space-y-2.5 pt-2 border-t border-border/50">
                    <div class="grid gap-1">
                      <Label for="oauth-redirect-uri" class="text-xs">{{
                        t("providers.oauthRedirectUri")
                      }}</Label>
                      <Input
                        id="oauth-redirect-uri"
                        v-model="oauthRedirectUri"
                        type="url"
                        class="h-8 text-xs font-mono"
                      />
                      <p class="text-[11px] text-muted-foreground">
                        {{
                          t("providers.oauthRedirectUriHelp", { uri: OAUTH_LOOPBACK_REDIRECT_URI })
                        }}
                      </p>
                    </div>
                    <div class="grid gap-1">
                      <Label for="oauth-client-id" class="text-xs">{{
                        t("providers.oauthStaticClientId")
                      }}</Label>
                      <Input
                        id="oauth-client-id"
                        v-model="oauthClientId"
                        :placeholder="DYNAMIC_AGENT_CLIENT_ID"
                        class="h-8 text-xs font-mono"
                      />
                    </div>
                    <div class="grid gap-1">
                      <Label for="oauth-client-secret" class="text-xs">{{
                        t("providers.oauthClientSecret")
                      }}</Label>
                      <Input
                        id="oauth-client-secret"
                        v-model="oauthClientSecret"
                        type="password"
                        class="h-8 text-xs font-mono"
                      />
                    </div>
                  </div>

                  <div v-if="pendingAuthUrl" class="space-y-2 pt-2 border-t border-border/50">
                    <div class="flex items-center justify-between gap-2 text-xs">
                      <span class="text-muted-foreground">{{
                        t("providers.oauthPendingHint")
                      }}</span>
                      <a
                        v-if="safePendingAuthUrl"
                        :href="safePendingAuthUrl"
                        target="_blank"
                        rel="noreferrer"
                        class="inline-flex items-center gap-1 font-medium underline underline-offset-4"
                      >
                        {{ t("providers.oauthOpenLink") }}
                        <ExternalLink class="w-3 h-3" />
                      </a>
                    </div>
                    <div class="grid gap-1.5">
                      <Label for="oauth-callback-url" class="text-xs">{{
                        t("providers.oauthCallbackPaste")
                      }}</Label>
                      <div class="flex items-center gap-2">
                        <PasswordInput
                          id="oauth-callback-url"
                          v-model="callbackUrlInput"
                          autocomplete="off"
                          :placeholder="`${OAUTH_LOOPBACK_REDIRECT_URI}?code=...`"
                          class="flex-1 h-8 text-xs font-mono"
                        />
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          :disabled="oauthLoading || !callbackUrlInput.trim()"
                          @click="completeOAuthManually"
                        >
                          {{ t("providers.oauthCompleteManual") }}
                        </Button>
                      </div>
                    </div>
                  </div>
                </template>
              </div>
              <div v-else class="grid gap-3">
                <div class="flex items-center justify-between gap-2">
                  <div>
                    <Label id="provider-multi-key-label" for="provider-multi-key">
                      {{ t("providers.multiKeyMode") }}
                    </Label>
                    <p class="text-[11px] text-muted-foreground">
                      {{ t("providers.multiKeyModeHelp") }}
                    </p>
                  </div>
                  <Switch
                    id="provider-multi-key"
                    :model-value="multiKeyMode"
                    :aria-labelledby="'provider-multi-key-label'"
                    @update:model-value="(value: boolean) => setMultiKeyMode(value)"
                  />
                </div>
                <div class="grid gap-2" role="group" aria-labelledby="provider-keys-label">
                  <Label id="provider-keys-label">
                    {{ multiKeyMode ? t("providers.apiKeys") : t("providers.apiKey") }}
                  </Label>

                  <template v-if="!multiKeyMode && singleKeyRow">
                    <div class="grid gap-1">
                      <div class="flex items-start gap-2">
                        <div class="grid min-w-0 flex-1 gap-1">
                          <Input
                            v-if="
                              !singleKeyRow.editing &&
                              !singleKeyRow.revealed &&
                              hasStoredKey(singleKeyRow)
                            "
                            :id="`key-value-${singleKeyRow.uid}`"
                            :model-value="
                              singleKeyRow.masked_api_key || t('providers.apiKeyUnknown')
                            "
                            :aria-label="t('providers.keyValue')"
                            type="text"
                            readonly
                            class="bg-muted/50 font-mono text-xs"
                          />
                          <Input
                            v-else-if="singleKeyRow.revealed && !singleKeyRow.editing"
                            :id="`key-value-${singleKeyRow.uid}`"
                            :model-value="singleKeyRow.api_key"
                            :aria-label="t('providers.keyValue')"
                            type="text"
                            readonly
                            class="font-mono text-xs"
                          />
                          <PasswordInput
                            v-else
                            :id="`key-value-${singleKeyRow.uid}`"
                            :model-value="singleKeyRow.api_key"
                            autocomplete="off"
                            :placeholder="
                              singleKeyRow.id !== null
                                ? t('providers.keyReplacePlaceholder')
                                : t('providers.keyValuePlaceholder')
                            "
                            :aria-label="t('providers.keyValue')"
                            :aria-invalid="!!singleKeyRow.secretError"
                            :aria-describedby="
                              singleKeyRow.secretError
                                ? `key-value-${singleKeyRow.uid}-error`
                                : undefined
                            "
                            class="font-mono text-xs"
                            @update:model-value="setSingleKeySecret"
                          />
                          <p
                            v-if="singleKeyRow.secretError"
                            :id="`key-value-${singleKeyRow.uid}-error`"
                            role="alert"
                            class="text-[11px] text-status-error"
                          >
                            {{ singleKeyRow.secretError }}
                          </p>
                          <p
                            v-else-if="singleKeyRow.id !== null && singleKeyRow.editing"
                            class="text-[11px] text-muted-foreground"
                          >
                            {{ t("providers.keyEditHelp") }}
                          </p>
                        </div>
                        <div class="flex shrink-0 items-center gap-1">
                          <template v-if="singleKeyRow.editing">
                            <Button
                              v-if="singleKeyRow.id !== null"
                              type="button"
                              variant="ghost"
                              size="sm"
                              class="h-10 px-2.5 text-xs"
                              :aria-label="
                                t('providers.keyCancelReplaceNamed', {
                                  name: keyRowAriaName(singleKeyRow, 0),
                                })
                              "
                              @click="cancelReplaceKey(singleKeyRow)"
                            >
                              {{ t("common.cancel") }}
                            </Button>
                          </template>
                          <template v-else>
                            <Button
                              v-if="singleKeyRow.id !== null"
                              type="button"
                              variant="ghost"
                              size="icon"
                              class="text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                              :disabled="isKeyActionPending(singleKeyRow)"
                              :title="
                                singleKeyRow.revealed
                                  ? t('providers.keyHide')
                                  : t('providers.keyReveal')
                              "
                              :aria-label="
                                singleKeyRow.revealed
                                  ? t('providers.keyHideNamed', {
                                      name: keyRowAriaName(singleKeyRow, 0),
                                    })
                                  : t('providers.keyRevealNamed', {
                                      name: keyRowAriaName(singleKeyRow, 0),
                                    })
                              "
                              @click="
                                singleKeyRow.revealed
                                  ? hideKey(singleKeyRow)
                                  : revealKey(singleKeyRow)
                              "
                            >
                              <Loader2
                                v-if="isKeyAction(singleKeyRow, 'reveal')"
                                class="w-4 h-4 animate-spin"
                              />
                              <component
                                v-else
                                :is="singleKeyRow.revealed ? EyeOff : Eye"
                                class="w-4 h-4"
                              />
                            </Button>
                            <Button
                              v-if="hasStoredKey(singleKeyRow)"
                              type="button"
                              variant="ghost"
                              size="icon"
                              class="text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                              :disabled="isKeyActionPending(singleKeyRow)"
                              :title="t('providers.keyRotate')"
                              :aria-label="
                                t('providers.keyRotateNamed', {
                                  name: keyRowAriaName(singleKeyRow, 0),
                                })
                              "
                              @click="startReplaceKey(singleKeyRow)"
                            >
                              <Pencil class="w-4 h-4" />
                            </Button>
                          </template>
                        </div>
                      </div>
                      <div
                        v-if="
                          (singleKeyRow.cooldown?.cooling && singleKeyRow.id !== null) ||
                          !singleKeyRow.enabled
                        "
                        class="flex flex-wrap items-center gap-1.5"
                      >
                        <Badge
                          v-if="singleKeyRow.cooldown?.cooling && singleKeyRow.id !== null"
                          variant="warning"
                          class="text-[11px] tabular-nums"
                        >
                          {{
                            t("providers.keyCooling", {
                              seconds: Math.ceil(singleKeyRow.cooldown.remaining_seconds),
                            })
                          }}
                        </Badge>
                        <Badge
                          v-if="!singleKeyRow.enabled"
                          variant="outline"
                          class="text-[11px] text-muted-foreground"
                        >
                          {{ t("providers.keyDisabled") }}
                        </Badge>
                        <Button
                          v-if="singleKeyRow.cooldown?.cooling && singleKeyRow.id !== null"
                          type="button"
                          variant="ghost"
                          size="sm"
                          class="h-6 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
                          :disabled="isKeyActionPending(singleKeyRow)"
                          @click="resetKeyCooldown(singleKeyRow)"
                        >
                          <Loader2
                            v-if="isKeyAction(singleKeyRow, 'reset')"
                            class="w-3 h-3 animate-spin"
                          />
                          {{ t("providers.keyResetCooldown") }}
                        </Button>
                      </div>
                    </div>
                  </template>

                  <template v-else>
                    <p class="text-[11px] text-muted-foreground leading-normal text-pretty">
                      {{ t("providers.keyRingHelp") }}
                    </p>
                    <p
                      v-if="providerKeys.length === 0"
                      class="rounded-md border border-dashed border-border px-3 py-2 text-[11px] text-muted-foreground"
                    >
                      {{ t("providers.keyEmpty") }}
                    </p>
                    <div v-for="(row, index) in providerKeys" :key="row.uid">
                      <div
                        v-if="row.removed"
                        class="flex items-center justify-between gap-2 rounded-lg border border-dashed border-border/70 px-3 py-2"
                      >
                        <span class="min-w-0 truncate text-[11px] text-muted-foreground">
                          {{ t("providers.keyPendingRemoval", { name: keyRowTitle(row, index) }) }}
                        </span>
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          class="h-7 shrink-0 px-2 text-xs"
                          @click="restoreKeyRow(row)"
                        >
                          <Undo2 class="w-3.5 h-3.5" />
                          {{ t("common.undo") }}
                        </Button>
                      </div>
                      <div
                        v-else
                        class="space-y-2 rounded-lg border border-border/60 bg-muted/15 p-3"
                      >
                        <div class="flex min-h-6 items-center justify-between gap-2">
                          <Label :for="`key-value-${row.uid}`" class="text-xs">
                            {{ t("providers.keyValue") }}
                          </Label>
                          <div
                            v-if="(row.cooldown?.cooling && row.id !== null) || !row.enabled"
                            class="flex flex-wrap items-center justify-end gap-1.5"
                          >
                            <Badge
                              v-if="row.cooldown?.cooling && row.id !== null"
                              variant="warning"
                              class="text-[11px] tabular-nums"
                            >
                              {{
                                t("providers.keyCooling", {
                                  seconds: Math.ceil(row.cooldown.remaining_seconds),
                                })
                              }}
                            </Badge>
                            <Badge
                              v-if="!row.enabled"
                              variant="outline"
                              class="text-[11px] text-muted-foreground"
                            >
                              {{ t("providers.keyDisabled") }}
                            </Badge>
                            <Button
                              v-if="row.cooldown?.cooling && row.id !== null"
                              type="button"
                              variant="ghost"
                              size="sm"
                              class="h-6 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
                              :disabled="isKeyActionPending(row)"
                              @click="resetKeyCooldown(row)"
                            >
                              <Loader2
                                v-if="isKeyAction(row, 'reset')"
                                class="w-3 h-3 animate-spin"
                              />
                              {{ t("providers.keyResetCooldown") }}
                            </Button>
                          </div>
                        </div>
                        <div class="flex flex-wrap items-start gap-2">
                          <div class="grid min-w-0 flex-1 basis-40 gap-1">
                            <Input
                              v-if="!row.editing && !row.revealed && hasStoredKey(row)"
                              :id="`key-value-${row.uid}`"
                              :model-value="row.masked_api_key || t('providers.apiKeyUnknown')"
                              type="text"
                              readonly
                              class="h-8 bg-muted/50 font-mono text-xs"
                            />
                            <Input
                              v-else-if="row.revealed && !row.editing"
                              :id="`key-value-${row.uid}`"
                              :model-value="row.api_key"
                              type="text"
                              readonly
                              class="h-8 font-mono text-xs"
                            />
                            <PasswordInput
                              v-else
                              :id="`key-value-${row.uid}`"
                              :model-value="row.api_key"
                              autocomplete="off"
                              :placeholder="
                                row.id !== null
                                  ? t('providers.keyReplacePlaceholder')
                                  : t('providers.keyValuePlaceholder')
                              "
                              :aria-invalid="!!row.secretError"
                              :aria-describedby="
                                row.secretError ? `key-value-${row.uid}-error` : undefined
                              "
                              class="h-8 text-xs font-mono"
                              @update:model-value="(value) => setKeySecret(row, value)"
                            />
                            <p
                              v-if="row.secretError"
                              :id="`key-value-${row.uid}-error`"
                              role="alert"
                              class="text-[11px] text-status-error"
                            >
                              {{ row.secretError }}
                            </p>
                            <p
                              v-else-if="row.id !== null && row.editing"
                              class="text-[11px] text-muted-foreground"
                            >
                              {{ t("providers.keyEditHelp") }}
                            </p>
                          </div>
                          <div class="flex shrink-0 items-center gap-1">
                            <template v-if="row.editing">
                              <Button
                                v-if="row.id !== null"
                                type="button"
                                variant="ghost"
                                size="sm"
                                class="h-8 px-2 text-xs"
                                :aria-label="
                                  t('providers.keyCancelReplaceNamed', {
                                    name: keyRowAriaName(row, index),
                                  })
                                "
                                @click="cancelReplaceKey(row)"
                              >
                                {{ t("common.cancel") }}
                              </Button>
                            </template>
                            <template v-else>
                              <Button
                                v-if="row.id !== null"
                                type="button"
                                variant="ghost"
                                size="icon-sm"
                                class="h-8 w-8 text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                                :disabled="isKeyActionPending(row)"
                                :title="
                                  row.revealed ? t('providers.keyHide') : t('providers.keyReveal')
                                "
                                :aria-label="
                                  row.revealed
                                    ? t('providers.keyHideNamed', {
                                        name: keyRowAriaName(row, index),
                                      })
                                    : t('providers.keyRevealNamed', {
                                        name: keyRowAriaName(row, index),
                                      })
                                "
                                @click="row.revealed ? hideKey(row) : revealKey(row)"
                              >
                                <Loader2
                                  v-if="isKeyAction(row, 'reveal')"
                                  class="w-4 h-4 animate-spin"
                                />
                                <component
                                  v-else
                                  :is="row.revealed ? EyeOff : Eye"
                                  class="w-4 h-4"
                                />
                              </Button>
                              <Button
                                v-if="hasStoredKey(row)"
                                type="button"
                                variant="ghost"
                                size="icon-sm"
                                class="h-8 w-8 text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                                :disabled="isKeyActionPending(row)"
                                :title="t('providers.keyRotate')"
                                :aria-label="
                                  t('providers.keyRotateNamed', {
                                    name: keyRowAriaName(row, index),
                                  })
                                "
                                @click="startReplaceKey(row)"
                              >
                                <Pencil class="w-4 h-4" />
                              </Button>
                            </template>
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon-sm"
                              class="h-8 w-8 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
                              :title="t('providers.keyRemove')"
                              :aria-label="
                                t('providers.keyRemoveNamed', { name: keyRowAriaName(row, index) })
                              "
                              @click="removeKeyRow(row)"
                            >
                              <Trash2 class="w-4 h-4" />
                            </Button>
                          </div>
                        </div>
                        <div
                          v-if="multiKeyMode"
                          class="grid grid-cols-2 items-end gap-2 sm:grid-cols-[minmax(0,1fr)_92px_auto]"
                        >
                          <div class="col-span-2 grid gap-1 sm:col-span-1">
                            <Label
                              :for="`key-label-${row.uid}`"
                              class="text-[11px] font-medium text-muted-foreground"
                            >
                              {{ t("providers.keyLabel") }}
                            </Label>
                            <Input
                              :id="`key-label-${row.uid}`"
                              v-model="row.label"
                              :placeholder="t('providers.keyLabelPlaceholder')"
                              maxlength="100"
                              class="h-8 text-xs"
                            />
                          </div>
                          <div class="grid gap-1">
                            <Label
                              :for="`key-weight-${row.uid}`"
                              class="text-[11px] font-medium text-muted-foreground"
                            >
                              {{ t("providers.keyWeight") }}
                            </Label>
                            <Input
                              :id="`key-weight-${row.uid}`"
                              :model-value="row.weight"
                              type="number"
                              inputmode="decimal"
                              class="h-8 text-xs font-mono"
                              :aria-invalid="!!row.weightError"
                              :aria-describedby="
                                row.weightError ? `key-weight-${row.uid}-error` : undefined
                              "
                              @update:model-value="(value) => setKeyWeight(row, value)"
                            />
                          </div>
                          <div class="flex h-8 items-center gap-2 sm:justify-self-end">
                            <Switch :id="`key-enabled-${row.uid}`" v-model="row.enabled" />
                            <Label :for="`key-enabled-${row.uid}`" class="text-xs">
                              {{ t("providers.keyEnabled") }}
                            </Label>
                          </div>
                        </div>
                        <p
                          v-if="row.weightError"
                          :id="`key-weight-${row.uid}-error`"
                          role="alert"
                          class="text-[11px] text-status-error"
                        >
                          {{ row.weightError }}
                        </p>
                      </div>
                    </div>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      class="h-8 w-full border-dashed text-xs"
                      @click="addKeyRow"
                    >
                      <Plus class="w-3 h-3" />
                      {{ t("providers.addKey") }}
                    </Button>
                  </template>
                </div>
              </div>
              <div class="grid gap-2">
                <Label for="baseurl">{{ t("providers.baseUrl") }}</Label>
                <Input
                  id="baseurl"
                  v-model="baseUrl"
                  v-bind="baseUrlAttrs"
                  :placeholder="t('placeholders.baseUrl')"
                  maxlength="2048"
                  class="min-w-0"
                  type="url"
                  :aria-invalid="!!errors.base_url"
                  :aria-describedby="errors.base_url ? 'provider-base-url-error' : undefined"
                />
                <p
                  v-if="errors.base_url"
                  id="provider-base-url-error"
                  role="alert"
                  class="text-sm text-status-error mt-1 wrap-break-word"
                >
                  {{ errors.base_url }}
                </p>
                <p v-else class="text-[11px] text-muted-foreground wrap-break-word">
                  {{ t("providers.baseUrlHelp") }}
                </p>
              </div>
              <div class="grid gap-2">
                <div class="flex items-center justify-between gap-3">
                  <Label for="iconurl">{{ t("models.iconUrl") }}</Label>
                  <BrandMark :icon="iconPreview" :label="name || type || 'Provider'" size="lg" />
                </div>
                <Input
                  id="iconurl"
                  v-model="iconUrl"
                  v-bind="iconUrlAttrs"
                  :placeholder="t('models.iconUrlPlaceholder')"
                  maxlength="2048"
                  class="min-w-0"
                  type="url"
                  :aria-invalid="!!errors.icon_url"
                  :aria-describedby="errors.icon_url ? 'provider-icon-url-error' : undefined"
                />
                <p
                  v-if="errors.icon_url"
                  id="provider-icon-url-error"
                  role="alert"
                  class="text-sm text-status-error mt-1 wrap-break-word"
                >
                  {{ errors.icon_url }}
                </p>
                <p v-else class="text-[11px] text-muted-foreground wrap-break-word">
                  {{ t("providers.iconUrlHelp") }}
                </p>
              </div>
            </TabsContent>

            <TabsContent value="advanced" class="space-y-4 mt-0">
              <div v-if="type === 'gemini'" class="grid gap-2">
                <div class="flex items-center justify-between">
                  <div>
                    <Label for="provider-gemini-interactions">{{
                      t("providers.geminiInteractions")
                    }}</Label>
                    <p class="text-[11px] text-muted-foreground">
                      {{ t("providers.geminiInteractionsHelp") }}
                    </p>
                  </div>
                  <Switch id="provider-gemini-interactions" v-model="geminiInteractions" />
                </div>
              </div>
              <div
                v-if="type === 'openrouter'"
                class="grid gap-3 rounded-lg border border-border/60 p-3"
              >
                <div>
                  <Label>{{ t("providers.appAttribution") }}</Label>
                  <p class="text-[11px] text-muted-foreground">
                    {{ t("providers.appAttributionHelp") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="app-attribution-url" class="text-xs">{{
                    t("providers.appAttributionUrl")
                  }}</Label>
                  <Input
                    id="app-attribution-url"
                    v-model="appAttributionUrl"
                    type="url"
                    maxlength="2048"
                    :placeholder="t('providers.appAttributionUrlPlaceholder')"
                    class="h-8 text-xs font-mono"
                    :aria-invalid="!!appAttributionErrors.url"
                    :aria-describedby="
                      appAttributionErrors.url ? 'app-attribution-url-error' : undefined
                    "
                  />
                  <p
                    v-if="appAttributionErrors.url"
                    id="app-attribution-url-error"
                    role="alert"
                    class="text-sm text-status-error"
                  >
                    {{ appAttributionErrors.url }}
                  </p>
                  <p v-else class="text-[11px] text-muted-foreground">
                    {{ t("providers.appAttributionUrlHelp") }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="app-attribution-title" class="text-xs">{{
                    t("providers.appAttributionTitle")
                  }}</Label>
                  <Input
                    id="app-attribution-title"
                    v-model="appAttributionTitle"
                    maxlength="128"
                    :placeholder="t('providers.appAttributionTitlePlaceholder')"
                    class="h-8 text-xs"
                    :aria-invalid="!!appAttributionErrors.title"
                    :aria-describedby="
                      appAttributionErrors.title ? 'app-attribution-title-error' : undefined
                    "
                  />
                  <p
                    v-if="appAttributionErrors.title"
                    id="app-attribution-title-error"
                    role="alert"
                    class="text-sm text-status-error"
                  >
                    {{ appAttributionErrors.title }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="app-attribution-categories" class="text-xs">{{
                    t("providers.appAttributionCategories")
                  }}</Label>
                  <Input
                    id="app-attribution-categories"
                    v-model="appAttributionCategories"
                    maxlength="256"
                    :placeholder="t('providers.appAttributionCategoriesPlaceholder')"
                    class="h-8 text-xs font-mono"
                    :aria-invalid="!!appAttributionErrors.categories"
                    :aria-describedby="
                      appAttributionErrors.categories
                        ? 'app-attribution-categories-error'
                        : undefined
                    "
                  />
                  <p
                    v-if="appAttributionErrors.categories"
                    id="app-attribution-categories-error"
                    role="alert"
                    class="text-sm text-status-error"
                  >
                    {{ appAttributionErrors.categories }}
                  </p>
                </div>
                <div class="grid gap-2">
                  <Label for="app-attribution-visibility" class="text-xs">{{
                    t("providers.appAttributionVisibility")
                  }}</Label>
                  <Select
                    :model-value="appAttributionVisibility ?? 'default'"
                    @update:model-value="setAppAttributionVisibility"
                  >
                    <SelectTrigger id="app-attribution-visibility" class="h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="default">
                        {{ t("providers.appAttributionVisibilityDefault") }}
                      </SelectItem>
                      <SelectItem value="public">
                        {{ t("providers.appAttributionVisibilityPublic") }}
                      </SelectItem>
                      <SelectItem value="hidden">
                        {{ t("providers.appAttributionVisibilityHidden") }}
                      </SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <div class="grid gap-2">
                <div class="flex items-center justify-between">
                  <div>
                    <Label for="provider-native-web-search">{{
                      t("providers.nativeWebSearch")
                    }}</Label>
                    <p class="text-[11px] text-muted-foreground">
                      {{ t("providers.nativeWebSearchHelp") }}
                    </p>
                  </div>
                  <Switch
                    id="provider-native-web-search"
                    :model-value="nativeWebSearchEnabled"
                    @update:model-value="(val: boolean) => setFieldValue('native_web_search', val)"
                  />
                </div>
              </div>
              <div class="grid gap-2">
                <Label>{{ t("providers.customHeaders") }}</Label>
                <div class="space-y-2">
                  <div
                    v-for="(header, index) in customHeaders"
                    :key="index"
                    class="flex items-center gap-2"
                  >
                    <Input
                      v-model="header.key"
                      :placeholder="t('labels.key')"
                      class="flex-1 h-8 text-xs font-mono"
                    />
                    <Input
                      v-model="header.value"
                      :placeholder="t('labels.value')"
                      class="flex-1 h-8 text-xs font-mono"
                    />
                    <Button
                      variant="ghost"
                      size="icon"
                      class="h-10 w-10"
                      :aria-label="`${t('common.delete')} ${header.key || index + 1}`"
                      :title="t('common.delete')"
                      @click="customHeaders.splice(index, 1)"
                    >
                      <Trash2 class="w-4 h-4 icon-btn-muted hover:text-destructive" />
                    </Button>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    class="w-full border-dashed text-xs h-8"
                    @click="customHeaders.push({ key: '', value: '' })"
                  >
                    <Plus class="w-3 h-3" />
                    {{ t("common.add") }}
                  </Button>
                </div>
              </div>
              <div class="grid gap-2">
                <Label>{{ t("providers.endpointBaseUrls") }}</Label>
                <div class="space-y-2">
                  <div
                    v-for="(endpoint, index) in endpointBaseUrls"
                    :key="index"
                    class="flex items-center gap-2"
                  >
                    <Select v-model="endpoint.type">
                      <SelectTrigger class="h-8 text-xs w-32">
                        <SelectValue :placeholder="t('placeholders.selectEndpointType')" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem v-for="et in endpointTypes" :key="et.value" :value="et.value">
                          {{ et.label }}
                        </SelectItem>
                      </SelectContent>
                    </Select>
                    <Input
                      v-model="endpoint.url"
                      :placeholder="t('placeholders.endpointUrl')"
                      class="flex-1 h-8 text-xs font-mono"
                    />
                    <Button
                      variant="ghost"
                      size="icon"
                      class="h-10 w-10"
                      :aria-label="`${t('common.delete')} ${endpoint.url || index + 1}`"
                      :title="t('common.delete')"
                      @click="endpointBaseUrls.splice(index, 1)"
                    >
                      <Trash2 class="w-4 h-4 icon-btn-muted hover:text-destructive" />
                    </Button>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    class="w-full border-dashed text-xs h-8"
                    :disabled="!canAddEndpointUrl"
                    @click="endpointBaseUrls.push({ type: 'embeddings', url: '' })"
                  >
                    <Plus class="w-3 h-3" />
                    {{ t("common.add") }}
                  </Button>
                </div>
                <p class="text-[11px] text-muted-foreground">
                  {{ t("providers.endpointBaseUrlsHelp") }}
                </p>
              </div>
            </TabsContent>
          </div>
        </Tabs>

        <SheetFooter>
          <Button variant="outline" type="button" @click="requestCloseSheet">{{
            t("common.cancel")
          }}</Button>
          <Button type="submit" :disabled="!canSave">{{ t("common.save") }}</Button>
        </SheetFooter>
      </form>
    </SheetContent>
  </Sheet>

  <ConfirmDialog
    v-model:open="showDiscardConfirm"
    :title="t('providers.discardChangesTitle')"
    :description="t('providers.discardChangesConfirmation')"
    :confirm-text="t('providers.discardAndClose')"
    :cancel-text="t('common.stay')"
    @confirm="discardAndClose"
  />
</template>
