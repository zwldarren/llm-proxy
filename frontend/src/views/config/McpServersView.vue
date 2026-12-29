<script setup lang="ts">
import { Plus, X, Zap } from "@lucide/vue";
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import EmptyState from "@/components/common/EmptyState.vue";
import McpIcon from "@/components/common/McpIcon.vue";
import FilterBar from "@/components/common/FilterBar.vue";
import TableSkeleton from "@/components/common/TableSkeleton.vue";
import PageHeader from "@/components/common/PageHeader.vue";
import ViewToggle from "@/components/common/ViewToggle.vue";
import McpServerList from "@/components/mcp/McpServerList.vue";
import McpServerTable from "@/components/mcp/McpServerTable.vue";
import McpPolicyNotice from "@/components/mcp/McpPolicyNotice.vue";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetFooter, SheetHeader } from "@/components/ui/sheet";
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
import { Textarea } from "@/components/ui/textarea";
import { useErrorHandler } from "@/composables/useErrorHandler";
import { useJsonField } from "@/composables/useJsonField";
import { useTableFilter } from "@/composables/useTableFilter";
import { useTableSort } from "@/composables/useTableSort";
import { useViewMode } from "@/composables/useViewMode";
import { useMcpServerStore } from "@/stores/mcpServers";
import { useSettingsStore } from "@/stores/settings";
import { STORAGE_KEYS } from "@/constants/storageKeys";
import { isStdioCommandUnavailable } from "@/utils/mcpPolicy";
import type {
  McpServerCreate,
  McpServerRead,
  McpServerStatus,
  McpServerUpdate,
} from "@/types/schemas";

const { t } = useI18n();
const { handleSaveError, handleDeleteError } = useErrorHandler();
const { parseJsonField, initJsonField } = useJsonField();
const mcpStore = useMcpServerStore();
const settingsStore = useSettingsStore();

// The security policy drives the inline guidance in the stdio form. It is
// loaded best-effort: the backend still enforces it on save if this fails.
const mcpSecurityPolicy = computed(() => settingsStore.mcpSecurityConfig);

const serverStatuses = ref<Record<string, McpServerStatus>>({});
const showCreateDialog = ref(false);

const servers = computed(() => mcpStore.mcpServers);
const isLoading = computed(() => mcpStore.loading && !mcpStore.ready);
const isSaving = ref(false);
const isDeleting = ref(false);

// The policy warning already says the server cannot be created; leaving Save
// enabled only produces a backend rejection after the operator fills the form.
const stdioCommandUnavailable = computed(() => {
  if (newServer.value.type !== "stdio") return false;
  return isStdioCommandUnavailable(
    newServer.value.command ?? "",
    argsList.value,
    mcpSecurityPolicy.value
  );
});

const loadingServers = ref<Set<string>>(new Set());
const showDeleteDialog = ref(false);
const deletingServerName = ref("");
const isEditing = ref(false);
const editingServerName = ref("");

const serverTypes = computed(() => [
  { label: t("mcpServers.stdio"), value: "stdio" },
  { label: t("mcpServers.streamableHttp"), value: "streamableHttp" },
]);

const {
  searchQuery,
  typeFilter,
  filteredItems: filteredServers,
  clearFilters: clearBaseFilters,
} = useTableFilter(servers, {
  searchFields: ["name", "type", "proxy_url"],
  typeField: "type",
});

function clearFilters() {
  clearBaseFilters();
  resetSort();
}

const viewMode = useViewMode(STORAGE_KEYS.MCP_SERVERS_VIEW_MODE);

type SortField = "name" | "type" | "status";

const statusRank = (status: string): number =>
  status === "running" ? 0 : status === "stopped" ? 1 : 2;

const {
  sortField,
  sortDir,
  onSort,
  sortedItems: sortedServers,
  resetSort,
} = useTableSort<McpServerRead, SortField>({
  items: filteredServers,
  initialField: "name",
  compare: (field, a, b, dir) => {
    switch (field) {
      case "status": {
        const ra = statusRank(serverStatuses.value[a.name]?.status || "stopped");
        const rb = statusRank(serverStatuses.value[b.name]?.status || "stopped");
        return (ra - rb || a.name.localeCompare(b.name)) * dir;
      }
      case "type":
        return (
          ((a.type ?? "").localeCompare(b.type ?? "") ||
            (a.name ?? "").localeCompare(b.name ?? "")) * dir
        );
      case "name":
      default:
        return a.name.localeCompare(b.name) * dir;
    }
  },
});

const newServer = ref<McpServerCreate>({
  name: "",
  type: "stdio",
  command: "",
  args: [],
  base_url: "",
  env: {},
  enabled: true,
});

const argsList = ref<string[]>([]);
const envJson = ref("{}");

interface McpFieldErrors {
  name?: string;
  command?: string;
  base_url?: string;
  env?: string;
}
const fieldErrors = ref<McpFieldErrors>({});

interface McpServerDraft {
  name: string;
  type: "stdio" | "streamableHttp";
  command: string;
  args: string[];
  base_url: string;
  envJson: string;
  enabled: boolean;
  serverName: string;
}

function draftStorageKey(kind: string): string {
  return `mcp-server-draft:${kind}`;
}

function currentDraftKey(): string {
  return draftStorageKey(isEditing.value ? `edit:${editingServerName.value}` : "create");
}

let initializingDraft = false;

function saveDraftNow() {
  if (typeof sessionStorage === "undefined") return;
  try {
    const draft: McpServerDraft = {
      name: newServer.value.name ?? "",
      type: newServer.value.type,
      command: newServer.value.command ?? "",
      args: [...argsList.value],
      base_url: newServer.value.base_url ?? "",
      envJson: envJson.value,
      enabled: newServer.value.enabled !== false,
      serverName: editingServerName.value,
    };
    sessionStorage.setItem(currentDraftKey(), JSON.stringify(draft));
  } catch {
    // Storage quota or privacy mode: draft persistence is best-effort.
  }
}

function clearDraft() {
  if (typeof sessionStorage === "undefined") return;
  try {
    sessionStorage.removeItem(currentDraftKey());
  } catch {
    // Ignore storage failures.
  }
}

function readDraft(key: string): McpServerDraft | null {
  if (typeof sessionStorage === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<McpServerDraft>;
    if (
      typeof parsed.name !== "string" ||
      (parsed.type !== "stdio" && parsed.type !== "streamableHttp")
    ) {
      return null;
    }
    return {
      name: parsed.name,
      type: parsed.type,
      command: typeof parsed.command === "string" ? parsed.command : "",
      args: Array.isArray(parsed.args) ? parsed.args.map(String) : [],
      base_url: typeof parsed.base_url === "string" ? parsed.base_url : "",
      envJson: typeof parsed.envJson === "string" ? parsed.envJson : "{}",
      enabled: parsed.enabled !== false,
      serverName: typeof parsed.serverName === "string" ? parsed.serverName : "",
    };
  } catch {
    return null;
  }
}

const draftRestored = ref(false);

watch(
  [newServer, argsList, envJson],
  () => {
    if (!showCreateDialog.value || initializingDraft) return;
    saveDraftNow();
  },
  { deep: true }
);

function persistDraftBeforeNavigate() {
  saveDraftNow();
}

function closeServerSheet() {
  clearDraft();
  showCreateDialog.value = false;
}

function onSheetOpenChange(value: boolean) {
  if (!value) clearDraft();
  showCreateDialog.value = value;
}

// Env keys currently typed by the operator, used to warn about keys that the
// security policy would silently drop. Invalid JSON is reported on save.
const envKeys = computed<string[]>(() => {
  try {
    const parsed = JSON.parse(envJson.value || "{}");
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return Object.keys(parsed);
    }
  } catch {
    // Ignore — the save handler surfaces the JSON syntax error.
  }
  return [];
});

async function fetchServerCapabilities(serverName: string) {
  try {
    const status = await mcpStore.getMcpServerStatus(serverName);
    serverStatuses.value[serverName] = status;
    if (status.status === "running") {
      try {
        const capabilities = await mcpStore.getMcpServerCapabilities(serverName);
        mcpStore.setCapabilities(serverName, capabilities);
        mcpStore.setCapabilitiesFailed(serverName, false);
      } catch {
        mcpStore.setCapabilities(serverName, {
          tools: [],
          prompts: [],
          resources: [],
        });
        mcpStore.setCapabilitiesFailed(serverName, true);
      }
    } else {
      mcpStore.removeCapabilities(serverName);
    }
  } catch {
    serverStatuses.value[serverName] = {
      name: serverName,
      status: "stopped",
      proxy_url: null,
      error_message: null,
    };
    mcpStore.removeCapabilities(serverName);
  }
}

const fetchServers = async () => {
  await mcpStore.fetchMcpServers();
  for (const server of servers.value) {
    await fetchServerCapabilities(server.name);
  }
};

const openCreateDialog = () => {
  initializingDraft = true;
  isEditing.value = false;
  editingServerName.value = "";
  newServer.value = {
    name: "",
    type: "stdio",
    command: "",
    args: [],
    base_url: "",
    env: {},
    enabled: true,
  };
  argsList.value = [];
  envJson.value = "{}";
  fieldErrors.value = {};
  draftRestored.value = false;

  const key = draftStorageKey("create");
  const draft = readDraft(key);
  if (draft) {
    newServer.value = {
      name: draft.name,
      type: draft.type,
      command: draft.command,
      args: [...draft.args],
      base_url: draft.base_url,
      env: {},
      enabled: draft.enabled,
    };
    argsList.value = [...draft.args];
    envJson.value = draft.envJson;
    draftRestored.value = true;
  }
  initializingDraft = false;
  showCreateDialog.value = true;
};

const openEditDialog = (server: McpServerRead) => {
  initializingDraft = true;
  isEditing.value = true;
  editingServerName.value = server.name;
  newServer.value = {
    name: server.name,
    type: server.type,
    command: server.command || "",
    args: server.args || [],
    base_url: server.base_url || "",
    env: server.env || {},
    enabled: server.enabled,
  };
  argsList.value = [...(server.args || [])];
  envJson.value = initJsonField(server.env || {});
  fieldErrors.value = {};
  draftRestored.value = false;

  const draft = readDraft(draftStorageKey(`edit:${server.name}`));
  if (draft) {
    newServer.value = {
      name: draft.name,
      type: draft.type,
      command: draft.command,
      args: [...draft.args],
      base_url: draft.base_url,
      env: server.env || {},
      enabled: draft.enabled,
    };
    argsList.value = [...draft.args];
    envJson.value = draft.envJson;
    draftRestored.value = true;
  }
  initializingDraft = false;
  showCreateDialog.value = true;
};

const saveServer = async () => {
  const nextErrors: McpFieldErrors = {};
  if (!newServer.value.name?.trim()) {
    nextErrors.name = t("errors.validation.nameRequired");
  }
  if (newServer.value.type === "stdio" && !newServer.value.command?.trim()) {
    nextErrors.command = t("mcpServers.commandRequired");
  }
  if (newServer.value.type === "streamableHttp" && !newServer.value.base_url?.trim()) {
    nextErrors.base_url = t("mcpServers.baseUrlRequired");
  }
  fieldErrors.value = nextErrors;
  if (Object.keys(nextErrors).length > 0) {
    const firstId = nextErrors.name ? "mcp-name" : nextErrors.command ? "command" : "baseurl";
    void nextTick(() => document.getElementById(firstId)?.focus());
    return;
  }

  isSaving.value = true;
  try {
    const serverData: McpServerCreate = { ...newServer.value };

    // Process args
    serverData.args = argsList.value.filter((arg) => arg.trim());

    // Process env vars
    const parsedEnv = parseJsonField(envJson.value, {
      errorTitle: t("mcpServers.invalidJsonError"),
      errorDescription: t("mcpServers.invalidJsonDescription"),
    });
    if (parsedEnv === undefined) {
      fieldErrors.value = { env: t("mcpServers.invalidJsonInline") };
      isSaving.value = false;
      void nextTick(() => document.getElementById("env")?.focus());
      return;
    }
    if (parsedEnv) {
      serverData.env = Object.fromEntries(
        Object.entries(parsedEnv).map(([k, v]) => [k, String(v)])
      ) as Record<string, string>;
    } else {
      serverData.env = {};
    }

    if (isEditing.value) {
      const updateData: McpServerUpdate = {
        type: serverData.type,
        command: serverData.command,
        args: serverData.args,
        base_url: serverData.base_url,
        env: serverData.env,
        enabled: serverData.enabled,
      };
      await mcpStore.updateMcpServer(editingServerName.value, updateData);
    } else {
      await mcpStore.createMcpServer(serverData);
    }

    clearDraft();
    showCreateDialog.value = false;
    toast.success(t("common.success"), {
      description: isEditing.value ? t("mcpServers.updateSuccess") : t("mcpServers.createSuccess"),
    });
  } catch (e) {
    handleSaveError(e);
  } finally {
    isSaving.value = false;
  }
};

const openDeleteDialog = (name: string) => {
  deletingServerName.value = name;
  showDeleteDialog.value = true;
};

const confirmDelete = async () => {
  const name = deletingServerName.value;
  isDeleting.value = true;
  try {
    await mcpStore.deleteMcpServer(name);
    showDeleteDialog.value = false;
    toast.success(t("common.success"), {
      description: t("mcpServers.deleteSuccess"),
    });
  } catch (e) {
    handleDeleteError(e);
  } finally {
    isDeleting.value = false;
  }
};

const toggleServerEnabled = async (server: McpServerRead, nextEnabled: boolean) => {
  // Set per-server loading state
  loadingServers.value.add(server.name);

  try {
    const updateData: McpServerUpdate = { enabled: nextEnabled };
    await mcpStore.updateMcpServer(server.name, updateData);

    // Fetch updated status in background without showing skeleton
    await fetchServerCapabilities(server.name);

    toast.success(t("common.success"), {
      description: nextEnabled ? t("mcpServers.enabledSuccess") : t("mcpServers.disabledSuccess"),
    });
  } catch (e) {
    handleSaveError(e);
  } finally {
    loadingServers.value.delete(server.name);
  }
};

onMounted(() => {
  settingsStore.fetchMcpSecurity().catch(() => {});
  fetchServers();
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar py-4">
        <PageHeader
          :title="t('mcpServers.title')"
          :description="t('mcpServers.description')"
          :icon="Zap"
        >
          <template #actions>
            <Button size="sm" @click="openCreateDialog">
              <Plus class="w-4 h-4" />
              {{ t("mcpServers.addServer") }}
            </Button>
          </template>
        </PageHeader>
      </header>
    </template>

    <!-- Toolbar band (flush) -->
    <div v-if="servers.length > 0 || isLoading" class="config-toolbar py-3">
      <FilterBar
        :search-placeholder="t('common.searchPlaceholder')"
        :type-filter-options="serverTypes"
        :type-filter-label="t('mcpServers.type')"
        @search="searchQuery = $event"
        @type-filter="typeFilter = $event"
        @clear-filters="clearFilters"
      >
        <ViewToggle v-model="viewMode" />
      </FilterBar>
    </div>

    <!-- Content area -->
    <div class="config-content">
      <div v-if="isLoading && servers.length === 0" class="h-full animate-fade-in">
        <TableSkeleton />
      </div>
      <div
        v-else-if="servers.length === 0"
        class="h-full flex items-center justify-center animate-fade-in px-6"
      >
        <EmptyState
          :icon="McpIcon"
          :text="t('mcpServers.noServers')"
          :show-cta="true"
          :cta-text="t('mcpServers.addServer')"
          @click="openCreateDialog"
        />
      </div>
      <template v-else>
        <!-- Table view (default) -->
        <McpServerTable
          v-if="viewMode === 'table'"
          :servers="sortedServers"
          :statuses="serverStatuses"
          :loading-servers="loadingServers"
          :server-capabilities="mcpStore.mcpServerCapabilities"
          :capabilities-failed="mcpStore.capabilitiesFailed"
          :sort-field="sortField"
          :sort-dir="sortDir"
          @edit="openEditDialog"
          @delete="openDeleteDialog"
          @toggle="toggleServerEnabled"
          @clear-filters="clearFilters"
          @sort="onSort"
        />

        <!-- List view -->
        <div v-else class="config-scroll">
          <McpServerList
            :servers="sortedServers"
            :statuses="serverStatuses"
            :loading-servers="loadingServers"
            :server-capabilities="mcpStore.mcpServerCapabilities"
            :capabilities-failed="mcpStore.capabilitiesFailed"
            @edit="openEditDialog"
            @delete="openDeleteDialog"
            @toggle="toggleServerEnabled"
            @clear-filters="clearFilters"
          />
        </div>
      </template>
    </div>

    <!-- Delete Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showDeleteDialog"
      :title="t('dialogs.confirmDeleteTitle')"
      :description="t('dialogs.confirmDelete', { name: deletingServerName })"
      :confirm-text="t('common.delete')"
      :cancel-text="t('common.cancel')"
      :loading="isDeleting"
      @confirm="confirmDelete"
    />

    <!-- Create/Edit Sheet (slides in from the right) -->
    <Sheet :open="showCreateDialog" @update:open="onSheetOpenChange">
      <SheetContent side="right" size="lg">
        <SheetHeader :icon="Zap">
          <template #title>
            {{ isEditing ? t("mcpServers.editServer") : t("mcpServers.addServer") }}
          </template>
          <template #description>
            {{
              isEditing
                ? t("mcpServers.editServerDescription")
                : t("mcpServers.addServerDescription")
            }}
          </template>
        </SheetHeader>

        <div class="flex-1 overflow-y-auto px-4 sm:px-6 py-4 space-y-4">
          <div
            v-if="draftRestored"
            class="flex items-center justify-between gap-3 rounded-lg border border-border/60 bg-muted/30 px-3 py-2 text-xs text-muted-foreground"
            role="status"
          >
            <span>{{ t("mcpServers.draftRestored") }}</span>
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              class="h-6 w-6 shrink-0"
              :aria-label="t('common.close')"
              @click="draftRestored = false"
            >
              <X class="size-3.5" />
            </Button>
          </div>

          <div class="grid gap-2">
            <Label for="mcp-name"
              >{{ t("mcpServers.name") }} <span class="text-status-error">*</span></Label
            >
            <Input
              id="mcp-name"
              v-model="newServer.name"
              :placeholder="t('placeholders.serverName')"
              :disabled="isEditing"
              :aria-invalid="!!fieldErrors.name"
              :aria-describedby="fieldErrors.name ? 'mcp-name-error' : undefined"
              @update:model-value="fieldErrors.name = undefined"
            />
            <p
              v-if="fieldErrors.name"
              id="mcp-name-error"
              role="alert"
              class="text-sm text-status-error mt-1"
            >
              {{ fieldErrors.name }}
            </p>
          </div>

          <div class="grid gap-2">
            <Label for="type"
              >{{ t("mcpServers.type") }} <span class="text-status-error">*</span></Label
            >
            <Select v-model="newServer.type">
              <SelectTrigger id="type">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem
                  v-for="typeOption in serverTypes"
                  :key="typeOption.value"
                  :value="typeOption.value"
                >
                  {{ typeOption.label }}
                </SelectItem>
              </SelectContent>
            </Select>
          </div>

          <!-- stdio-specific fields -->
          <div v-if="newServer.type === 'stdio'" class="space-y-4">
            <div class="grid gap-2">
              <Label for="command"
                >{{ t("mcpServers.command") }} <span class="text-status-error">*</span></Label
              >
              <Input
                id="command"
                v-model="newServer.command"
                :placeholder="t('placeholders.command')"
                :aria-invalid="!!fieldErrors.command"
                :aria-describedby="
                  fieldErrors.command
                    ? 'command-error'
                    : mcpSecurityPolicy
                      ? undefined
                      : 'command-help'
                "
                @update:model-value="fieldErrors.command = undefined"
              />
              <p
                v-if="fieldErrors.command"
                id="command-error"
                role="alert"
                class="text-sm text-status-error mt-1"
              >
                {{ fieldErrors.command }}
              </p>
              <p v-else id="command-help" class="text-[11px] text-muted-foreground">
                {{ t("mcpServers.commandHelp") }}
              </p>
              <McpPolicyNotice
                v-if="mcpSecurityPolicy"
                :policy="mcpSecurityPolicy"
                :command="newServer.command || ''"
                :args="argsList"
                :show-env="false"
                @navigate="persistDraftBeforeNavigate"
              />
            </div>

            <div class="grid gap-2">
              <Label>{{ t("mcpServers.args") }}</Label>
              <div class="space-y-2">
                <Input
                  v-for="(arg, index) in argsList"
                  :key="index"
                  v-model="argsList[index]"
                  :aria-label="t('mcpServers.argN', { n: index + 1 })"
                  :placeholder="t('mcpServers.argNPlaceholder', { n: index + 1 })"
                  class="font-mono"
                />
                <Button
                  variant="outline"
                  size="sm"
                  class="w-full border-dashed text-xs"
                  @click="argsList.push('')"
                >
                  <Plus class="w-3 h-3" />
                  {{ t("common.add") }}
                </Button>
              </div>
            </div>

            <div class="grid gap-2">
              <Label for="env">{{ t("mcpServers.envJson") }}</Label>
              <Textarea
                id="env"
                v-model="envJson"
                placeholder='{"KEY": "value"}'
                :aria-invalid="!!fieldErrors.env"
                :aria-describedby="fieldErrors.env ? 'env-error' : undefined"
                class="min-h-24 rounded-lg border-code-border bg-code-bg font-mono text-xs"
              />
              <p
                v-if="fieldErrors.env"
                id="env-error"
                role="alert"
                class="text-sm text-status-error mt-1"
              >
                {{ fieldErrors.env }}
              </p>
              <p v-else class="text-[11px] text-muted-foreground">{{ t("mcpServers.envHelp") }}</p>
              <McpPolicyNotice
                v-if="mcpSecurityPolicy"
                :policy="mcpSecurityPolicy"
                :env-keys="envKeys"
                :show-command="false"
                @navigate="persistDraftBeforeNavigate"
              />
            </div>
          </div>

          <!-- streamableHttp-specific fields -->
          <div v-if="newServer.type === 'streamableHttp'" class="space-y-4">
            <div class="grid gap-2">
              <Label for="baseurl"
                >{{ t("mcpServers.baseUrl") }} <span class="text-status-error">*</span></Label
              >
              <Input
                id="baseurl"
                v-model="newServer.base_url"
                :placeholder="t('placeholders.baseUrl')"
                :aria-invalid="!!fieldErrors.base_url"
                :aria-describedby="fieldErrors.base_url ? 'baseurl-error' : undefined"
                @update:model-value="fieldErrors.base_url = undefined"
              />
              <p
                v-if="fieldErrors.base_url"
                id="baseurl-error"
                role="alert"
                class="text-sm text-status-error mt-1"
              >
                {{ fieldErrors.base_url }}
              </p>
              <p v-else class="text-[11px] text-muted-foreground">
                {{ t("mcpServers.baseUrlHelp") }}
              </p>
            </div>
          </div>

          <!-- Common fields -->
          <div class="flex items-center justify-between">
            <Label for="enabled">{{ t("mcpServers.enabled") }}</Label>
            <Switch id="enabled" v-model="newServer.enabled" />
          </div>
        </div>

        <SheetFooter>
          <!-- The reason Save is dead lives in the policy notice far above; the
               operator who scrolled to the footer saw a button that just did
               nothing. -->
          <span
            v-if="stdioCommandUnavailable"
            class="text-[11px] text-muted-foreground sm:mr-auto"
            role="status"
          >
            {{ t("mcpServers.policy.saveBlockedHint") }}
          </span>
          <Button variant="outline" @click="closeServerSheet">{{ t("common.cancel") }}</Button>
          <Button @click="saveServer" :disabled="isSaving || stdioCommandUnavailable">
            {{ t("common.save") }}
          </Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  </AppLayout>
</template>
