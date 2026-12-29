<script setup lang="ts">
import { ExternalLink, Loader2, RefreshCw, Unlink } from "@lucide/vue";
import { computed, onMounted, onBeforeUnmount, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { CODEX_COMPANION_REDIRECT_URI } from "@/constants/providers";
import { configApi } from "@/services/api/config";
import type { ProviderQuotaCompanionStatus, ProviderRead } from "@/types/schemas";
import { getErrorMessage } from "@/utils/error";
import { formatDate } from "@/utils/format";
import { safeHttpUrl } from "@/utils/safeUrl";

const props = defineProps<{ provider: ProviderRead }>();
const emit = defineEmits<{ changed: [] }>();

const { t } = useI18n();

const status = ref<ProviderQuotaCompanionStatus | null>(null);
const loading = ref(false);
const showSetup = ref(false);
const showAdvanced = ref(false);
const redirectUri = ref(CODEX_COMPANION_REDIRECT_URI);
const pendingAuthUrl = ref("");
const callbackUrlInput = ref("");

const safePendingAuthUrl = computed(() => safeHttpUrl(pendingAuthUrl.value));

function resetFlow() {
  status.value = null;
  loading.value = false;
  showSetup.value = false;
  showAdvanced.value = false;
  redirectUri.value = CODEX_COMPANION_REDIRECT_URI;
  pendingAuthUrl.value = "";
  callbackUrlInput.value = "";
}

function closeSetup() {
  showSetup.value = false;
  showAdvanced.value = false;
  pendingAuthUrl.value = "";
  callbackUrlInput.value = "";
}

let seq = 0;

async function loadStatus() {
  const current = ++seq;
  try {
    const next = await configApi.getProviderQuotaCompanionStatus(props.provider.name);
    if (current === seq) status.value = next;
  } catch {
    // Status chip stays at its last known value; the panel still renders quota or guidance.
  }
}

async function startFlow() {
  const popup =
    typeof window === "undefined" ? null : window.open("", "_blank", "width=560,height=720");
  loading.value = true;
  showSetup.value = true;
  try {
    const res = await configApi.startProviderQuotaCompanion(props.provider.name, {
      redirect_uri: redirectUri.value.trim() || CODEX_COMPANION_REDIRECT_URI,
    });
    pendingAuthUrl.value = res.authorization_url;
    redirectUri.value = res.redirect_uri;
    const authUrl = safeHttpUrl(res.authorization_url);
    if (popup && authUrl) {
      popup.location.href = authUrl;
    } else {
      popup?.close();
      toast.warning(t("providers.quotaCompanionPopupBlocked"), {
        description: t("providers.quotaCompanionPendingHint"),
      });
    }
  } catch (e) {
    popup?.close();
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.quotaCompanionConnectFailed"),
    });
  } finally {
    loading.value = false;
  }
}

async function completeFlow() {
  const callbackUrl = callbackUrlInput.value.trim();
  if (!callbackUrl || loading.value) return;
  loading.value = true;
  try {
    const next = await configApi.completeProviderQuotaCompanion(props.provider.name, callbackUrl);
    status.value = next;
    pendingAuthUrl.value = "";
    callbackUrlInput.value = "";
    showSetup.value = false;
    toast.success(t("common.success"), {
      description: t("providers.quotaCompanionConnectSuccess"),
    });
    emit("changed");
  } catch (e) {
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.quotaCompanionConnectFailed"),
    });
  } finally {
    loading.value = false;
  }
}

async function disconnect() {
  loading.value = true;
  try {
    await configApi.disconnectProviderQuotaCompanion(props.provider.name);
    status.value = { connected: false, has_refresh_token: false };
    pendingAuthUrl.value = "";
    callbackUrlInput.value = "";
    showSetup.value = false;
    toast.success(t("common.success"), {
      description: t("providers.quotaCompanionDisconnectSuccess"),
    });
    emit("changed");
  } catch (e) {
    toast.error(t("common.error"), {
      description: getErrorMessage(e) || t("providers.quotaCompanionConnectFailed"),
    });
  } finally {
    loading.value = false;
  }
}

watch(
  () => props.provider.name,
  () => {
    seq += 1;
    resetFlow();
    void loadStatus();
  }
);

onMounted(() => void loadStatus());
onBeforeUnmount(() => {
  seq += 1;
});
</script>

<template>
  <div class="space-y-3 border-t border-border/60 pt-4">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="space-y-0.5">
        <div class="flex items-center gap-2 text-sm font-medium text-foreground">
          {{ t("providers.quotaCompanionTitle") }}
          <Badge v-if="status?.connected" variant="secondary" class="text-[11px] font-medium">
            {{ t("providers.quotaCompanionConnected") }}
          </Badge>
          <Badge v-else variant="outline" class="text-[11px] font-medium text-muted-foreground">
            {{ t("providers.quotaCompanionNotConnected") }}
          </Badge>
        </div>
        <p class="text-xs text-muted-foreground">
          {{ t("providers.quotaCompanionDescription") }}
        </p>
      </div>
      <div class="flex flex-wrap items-center gap-1.5">
        <Button v-if="showSetup" variant="ghost" size="sm" class="h-8" @click="closeSetup">
          {{ t("common.cancel") }}
        </Button>
        <template v-if="status?.connected && !showSetup">
          <Button variant="outline" size="sm" class="h-8" :disabled="loading" @click="startFlow">
            <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': loading }" />
            {{ t("providers.quotaCompanionReauthorize") }}
          </Button>
          <Button
            variant="ghost"
            size="sm"
            class="h-8 text-muted-foreground hover:text-destructive-ink hover:bg-destructive/10"
            :disabled="loading"
            @click="disconnect"
          >
            <Unlink class="h-3.5 w-3.5" />
            {{ t("providers.quotaCompanionDisconnect") }}
          </Button>
        </template>
        <Button
          v-else-if="!showSetup"
          variant="outline"
          size="sm"
          class="h-8"
          :disabled="loading"
          @click="startFlow"
        >
          <ExternalLink class="h-3.5 w-3.5" />
          {{ t("providers.quotaCompanionConnect") }}
        </Button>
      </div>
    </div>

    <div
      v-if="status?.connected && !showSetup"
      class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground"
    >
      <span v-if="status.account_email" class="font-mono text-foreground">
        {{ status.account_email }}
      </span>
      <span v-if="status.expires_at">
        {{ t("providers.quotaCompanionExpiresAt") }}:
        <span class="font-mono text-foreground">{{ formatDate(status.expires_at) }}</span>
      </span>
    </div>

    <div v-if="showSetup" class="space-y-2.5 rounded-lg border border-border/60 bg-muted/20 p-3">
      <ol class="list-decimal space-y-1 pl-4 text-xs text-muted-foreground">
        <li>{{ t("providers.quotaCompanionStep1") }}</li>
        <li>{{ t("providers.quotaCompanionStep2") }}</li>
        <li>{{ t("providers.quotaCompanionStep3") }}</li>
      </ol>

      <div class="flex flex-wrap items-center gap-2">
        <Button size="sm" variant="secondary" :disabled="loading" @click="startFlow">
          <Loader2 v-if="loading" class="h-3.5 w-3.5 animate-spin" />
          <ExternalLink v-else class="h-3.5 w-3.5" />
          {{ t("providers.quotaCompanionOpenLogin") }}
        </Button>
        <a
          v-if="safePendingAuthUrl"
          :href="safePendingAuthUrl"
          target="_blank"
          rel="noopener noreferrer"
          class="rounded text-xs text-primary-ink underline decoration-border underline-offset-4 hover:decoration-current focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {{ t("providers.oauthOpenLink") }}
        </a>
        <Button
          variant="ghost"
          size="sm"
          class="h-7 px-2 text-xs text-muted-foreground"
          type="button"
          @click="showAdvanced = !showAdvanced"
        >
          {{ t("providers.oauthOptions") }}
        </Button>
      </div>

      <div v-if="showAdvanced" class="space-y-1">
        <Label for="companion-redirect-uri" class="text-xs">{{
          t("providers.oauthRedirectUri")
        }}</Label>
        <Input
          id="companion-redirect-uri"
          v-model="redirectUri"
          class="font-mono text-xs"
          :placeholder="CODEX_COMPANION_REDIRECT_URI"
        />
      </div>

      <div class="space-y-1.5 pt-1">
        <Label :for="`companion-callback-${provider.name}`" class="text-xs">
          {{ t("providers.quotaCompanionCallbackLabel") }}
        </Label>
        <div class="flex flex-col gap-2 sm:flex-row">
          <Input
            :id="`companion-callback-${provider.name}`"
            v-model="callbackUrlInput"
            class="font-mono text-xs"
            :placeholder="redirectUri + '?code=...&state=...'"
          />
          <Button
            type="button"
            size="sm"
            class="shrink-0"
            :disabled="loading || !callbackUrlInput.trim()"
            @click="completeFlow"
          >
            <Loader2 v-if="loading" class="h-3.5 w-3.5 animate-spin" />
            {{ t("providers.quotaCompanionComplete") }}
          </Button>
        </div>
      </div>
    </div>
  </div>
</template>
