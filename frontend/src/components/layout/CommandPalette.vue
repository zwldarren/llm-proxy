<script setup lang="ts">
import { computed, nextTick, ref, shallowRef, watch } from "vue";
import { useMagicKeys, whenever } from "@vueuse/core";
import { useI18n } from "vue-i18n";
import { useRouter } from "vue-router";
import { Search } from "@lucide/vue";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useCommandPalette } from "@/composables/useCommandPalette";
import { logsApi } from "@/services/api/logs";
import { useAuthStore } from "@/stores/auth";
import type { LogListItem } from "@/types/schemas";

const { t } = useI18n();
const router = useRouter();
const authStore = useAuthStore();

const { paletteOpen: open, toggleCommandPalette } = useCommandPalette();
const query = ref("");
const activeIndex = ref(0);
const inputEl = ref<HTMLInputElement | null>(null);

// Navigation commands — mirrors the sidebar's primary destinations, filtered
// by admin role. Each carries its router target so Enter can navigate.
interface Command {
  id: string;
  label: string;
  group: string;
  hint?: string;
  run: () => void;
}

const navCommands = computed<Command[]>(() => {
  // Mirrors the sidebar's role-aware placement: the merged /models page
  // reads as a catalog to viewers and as configuration to admins, and the
  // settings page is instance-wide (admin-only) configuration.
  const modelsCommand: Command = {
    id: "nav-models",
    label: t("nav.models"),
    group: authStore.isAdmin ? t("nav.config") : t("nav.catalog"),
    run: () => router.push("/models"),
  };
  const commands: Command[] = [
    {
      id: "nav-home",
      label: t("nav.usage"),
      group: t("nav.overview"),
      run: () => router.push("/"),
    },
    {
      id: "nav-logs",
      label: t("nav.logs"),
      group: t("nav.overview"),
      run: () => router.push("/logs"),
    },
  ];
  if (!authStore.isAdmin) {
    commands.push(modelsCommand);
  }
  commands.push(
    {
      id: "nav-chat",
      label: t("nav.chat"),
      group: t("nav.playground"),
      run: () => router.push("/chat"),
    },
    {
      id: "nav-images",
      label: t("nav.images"),
      group: t("nav.playground"),
      run: () => router.push("/images"),
    },
    {
      id: "nav-apikeys",
      label: t("nav.apiKeys"),
      group: t("nav.access"),
      run: () => router.push("/config/api-keys"),
    },
    // Personal destinations, not instance configuration: every signed-in
    // role reaches them, and Preferences is where theme and language live.
    {
      id: "nav-account",
      label: t("nav.account"),
      group: t("nav.account"),
      run: () => router.push("/account"),
    },
    {
      id: "nav-preferences",
      label: t("nav.preferences"),
      group: t("nav.account"),
      run: () => router.push("/account/preferences"),
    },
    {
      id: "nav-security",
      label: t("nav.security"),
      group: t("nav.account"),
      run: () => router.push("/account/security"),
    }
  );
  if (authStore.isAdmin) {
    commands.push(
      {
        id: "nav-team",
        label: t("team.title"),
        group: t("nav.access"),
        run: () => router.push("/team"),
      },
      {
        id: "nav-console-auth",
        label: t("nav.consoleAuth"),
        group: t("nav.access"),
        run: () => router.push("/config/console-auth"),
      },
      {
        id: "nav-providers",
        label: t("nav.providers"),
        group: t("nav.config"),
        run: () => router.push("/config/providers"),
      },
      modelsCommand,
      {
        id: "nav-mcp",
        label: t("nav.mcpServers"),
        group: t("nav.config"),
        run: () => router.push("/config/mcp-servers"),
      },
      {
        id: "nav-settings",
        label: t("nav.settings"),
        group: t("nav.config"),
        run: () => router.push("/config/settings"),
      }
    );
  }
  return commands;
});

// Recent logs fetched lazily when the palette opens. Bounded to a handful so the
// palette stays a keyboard accelerator, not a data table.
const recentLogs = shallowRef<LogListItem[]>([]);
const loadingLogs = ref(false);

async function loadRecentLogs() {
  loadingLogs.value = true;
  try {
    const res = await logsApi.getLogs({ page: 1, page_size: 6, log_type: "endpoint" });
    recentLogs.value = res.items ?? [];
  } catch {
    recentLogs.value = [];
  } finally {
    loadingLogs.value = false;
  }
}

const logCommands = computed<Command[]>(() =>
  recentLogs.value.map((log) => ({
    id: `log-${log.request_id}`,
    label: log.model || log.provider || log.request_id,
    group: t("nav.logs"),
    hint: `${log.status_code} · ${log.request_id}`,
    run: () => router.push({ path: "/logs", query: { tab: "proxy" } }),
  }))
);

const filtered = computed<Command[]>(() => {
  const q = query.value.trim().toLowerCase();
  const all = [...navCommands.value, ...logCommands.value];
  if (!q) return all;
  return all.filter(
    (c) =>
      c.label.toLowerCase().includes(q) ||
      c.group.toLowerCase().includes(q) ||
      (c.hint?.toLowerCase().includes(q) ?? false)
  );
});

// Reset state whenever the dialog opens/closes.
watch(open, (isOpen) => {
  if (isOpen) {
    query.value = "";
    activeIndex.value = 0;
    void loadRecentLogs();
    void nextTick(() => inputEl.value?.focus());
  }
});

watch(query, () => {
  activeIndex.value = 0;
});

const move = (delta: number) => {
  const n = filtered.value.length;
  if (n === 0) return;
  activeIndex.value = (activeIndex.value + delta + n) % n;
  // Scroll the active row into view.
  const el = document.querySelector<HTMLElement>(`[data-cmd-index="${activeIndex.value}"]`);
  el?.scrollIntoView({ block: "nearest" });
};

const setActive = (index: number) => {
  // `End` on an empty result set (log suggestions are still loading) would store
  // -1 and survive the async resolution: the list then becomes non-empty while
  // the query is unchanged, leaving no highlighted row and a dangling
  // aria-activedescendant.
  if (index < 0 || index >= filtered.value.length) return;
  // pointermove fires continuously; re-scrolling on every pass would fight the
  // user's own scroll.
  if (index === activeIndex.value) return;
  activeIndex.value = index;
  const el = document.querySelector<HTMLElement>(`[data-cmd-index="${index}"]`);
  el?.scrollIntoView({ block: "nearest" });
};

const runCommand = (cmd: Command) => {
  open.value = false;
  cmd.run();
};

const runActive = () => {
  const cmd = filtered.value[activeIndex.value];
  if (cmd) runCommand(cmd);
};

const onKeydown = (e: KeyboardEvent) => {
  if (e.key === "ArrowDown") {
    e.preventDefault();
    move(1);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    move(-1);
  } else if (e.key === "Home" && (e.ctrlKey || e.metaKey)) {
    // Focus stays in the search field, so a bare Home/End belongs to the caret;
    // only the modified jump targets the option list.
    e.preventDefault();
    setActive(0);
  } else if (e.key === "End" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    setActive(filtered.value.length - 1);
  } else if (e.key === "Enter") {
    e.preventDefault();
    runActive();
  }
};

// Global Cmd/Ctrl+K toggles the palette. useMagicKeys gives us a reactive
// flag without racing manual addEventListener cleanup.
const keys = useMagicKeys();
whenever(keys["ctrl_k"], toggleCommandPalette);
whenever(keys["meta_k"], toggleCommandPalette);
</script>

<template>
  <Dialog v-model:open="open">
    <DialogContent size="xl" layout="flush" variant="palette" @keydown="onKeydown">
      <!-- The dialog's own title/description must keep the ids Reka generates:
           an explicit id here overrides them, leaving DialogContent's
           aria-labelledby pointing at an element that does not exist. The
           combobox and listbox need their own named label, so that lives on a
           separate element with a stable id. -->
      <DialogTitle class="sr-only">{{ t("nav.commandPalette") }}</DialogTitle>
      <DialogDescription class="sr-only">{{
        t("nav.commandPaletteDescription")
      }}</DialogDescription>
      <span id="command-palette-title" class="sr-only">{{ t("nav.commandPalette") }}</span>
      <span id="command-palette-description" class="sr-only">{{
        t("nav.commandPaletteDescription")
      }}</span>

      <!-- Search field. The right gutter is reserved for the shell's close
           control (DialogSurface pins it at top-4 right-4), so the field never
           runs underneath it — 64px on a coarse pointer, where that control
           grows to its 44px target. The palette's keyboard hints live in the
           footer instead: a kbd sharing that corner would collide with the
           button. -->
      <div
        class="flex items-center gap-2.5 pl-3.5 pr-12 max-sm:pr-16 h-13 border-b border-border/60"
      >
        <Search class="size-4 text-muted-foreground shrink-0" aria-hidden="true" />
        <input
          ref="inputEl"
          v-model="query"
          type="text"
          role="combobox"
          aria-expanded="true"
          aria-controls="command-palette-list"
          aria-autocomplete="list"
          :aria-activedescendant="
            filtered.length > 0 ? `command-palette-option-${activeIndex}` : undefined
          "
          aria-labelledby="command-palette-title"
          aria-describedby="command-palette-description"
          :placeholder="t('nav.commandPalettePlaceholder')"
          class="flex-1 bg-transparent outline-none text-sm text-foreground placeholder:text-muted-foreground/70"
          autocomplete="off"
          spellcheck="false"
        />
      </div>

      <!-- Results. A listbox driven by a roving aria-activedescendant, not a
           stack of buttons: focus stays in the input, and ↑/↓/Home/End move the
           selection the way a combobox is expected to behave. -->
      <div
        id="command-palette-list"
        role="listbox"
        aria-labelledby="command-palette-title"
        :aria-busy="loadingLogs"
        class="max-h-80 overflow-y-auto overscroll-contain py-1.5"
      >
        <div
          v-if="filtered.length === 0"
          class="px-4 py-8 text-center text-sm text-muted-foreground"
        >
          {{ t("common.noResults") }}
        </div>
        <template v-else>
          <div
            v-for="(cmd, idx) in filtered"
            :id="`command-palette-option-${idx}`"
            :key="cmd.id"
            role="option"
            :aria-selected="idx === activeIndex"
            :data-cmd-index="idx"
            class="flex w-full items-center gap-3 px-3.5 py-2 text-left text-sm transition-colors outline-none cursor-pointer"
            :class="
              idx === activeIndex
                ? 'bg-muted/60 text-foreground'
                : 'text-foreground/80 hover:bg-muted/40'
            "
            @pointermove="setActive(idx)"
            @click="runCommand(cmd)"
          >
            <span class="flex-1 min-w-0">
              <span class="block truncate font-medium">{{ cmd.label }}</span>
              <span
                v-if="cmd.hint"
                class="block truncate font-mono text-[11px] text-muted-foreground"
              >
                {{ cmd.hint }}
              </span>
            </span>
            <span class="text-[11px] text-muted-foreground shrink-0">{{ cmd.group }}</span>
          </div>
        </template>
        <div v-if="loadingLogs" class="px-4 py-2 text-[11px] text-muted-foreground">
          {{ t("common.loading") }}…
        </div>
      </div>

      <!-- The result count is the palette's only live output: announcing rows
           individually would talk over the query the operator is typing. -->
      <div class="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {{ t("nav.commandPaletteResultCount", { count: filtered.length }) }}
      </div>

      <!-- Footer hints. Every key the palette listens for is taught here, which
           is also what keeps the close button's corner in the header free. -->
      <div
        class="flex items-center justify-between px-3.5 h-9 border-t border-border/60 bg-muted/20 text-[11px] text-muted-foreground"
      >
        <span class="flex items-center gap-3">
          <span class="flex items-center gap-2">
            <kbd class="font-mono">↑↓</kbd>
            <span>{{ t("nav.commandPaletteNav") }}</span>
          </span>
          <span class="hidden sm:flex items-center gap-2">
            <kbd class="font-mono">{{ t("common.esc") }}</kbd>
            <span>{{ t("nav.commandPaletteClose") }}</span>
          </span>
        </span>
        <span class="flex items-center gap-2">
          <kbd class="font-mono">↵</kbd>
          <span>{{ t("common.select") }}</span>
        </span>
      </div>
    </DialogContent>
  </Dialog>
</template>
