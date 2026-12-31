<script setup lang="ts">
import type { Component } from "vue";
import { computed, nextTick, ref, shallowRef, watch } from "vue";
import { useMagicKeys, whenever } from "@vueuse/core";
import { useI18n } from "vue-i18n";
import { useRouter } from "vue-router";
import {
  BarChart3,
  Check,
  Cpu,
  Database,
  ImageIcon,
  Key,
  KeyRound,
  Loader2,
  MessageSquare,
  Monitor,
  Moon,
  Palette,
  Search,
  ScrollText,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  UserRound,
  Users,
} from "@lucide/vue";
import McpIcon from "@/components/common/McpIcon.vue";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useCommandPalette } from "@/composables/useCommandPalette";
import { useTheme, type Theme } from "@/composables/useTheme";
import { THEME_PALETTES } from "@/constants/themes";
import { logsApi } from "@/services/api/logs";
import { useAuthStore } from "@/stores/auth";
import type { LogListItem } from "@/types/schemas";

const { t } = useI18n();
const router = useRouter();
const authStore = useAuthStore();
const { theme: colorMode, setTheme, palette, setPalette } = useTheme();

const { paletteOpen: open, toggleCommandPalette } = useCommandPalette();
const query = ref("");
const activeIndex = ref(0);
const inputEl = ref<HTMLInputElement | null>(null);

// Navigation commands — mirrors the sidebar's primary destinations, filtered
// by admin role. Each carries its router target and the sidebar's icon so a
// route looks the same here as it does in the rail.
interface Command {
  id: string;
  label: string;
  group: string;
  hint?: string;
  icon: Component;
  kind: "route" | "action" | "log";
  /** Marks the currently active option (e.g. the active theme) with a check. */
  selected?: boolean;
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
    icon: Cpu,
    kind: "route",
    run: () => router.push("/models"),
  };
  const commands: Command[] = [
    {
      id: "nav-home",
      label: t("nav.usage"),
      group: t("nav.overview"),
      icon: BarChart3,
      kind: "route",
      run: () => router.push("/"),
    },
    {
      id: "nav-logs",
      label: t("nav.logs"),
      group: t("nav.overview"),
      icon: ScrollText,
      kind: "route",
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
      icon: MessageSquare,
      kind: "route",
      run: () => router.push("/chat"),
    },
    {
      id: "nav-images",
      label: t("nav.images"),
      group: t("nav.playground"),
      icon: ImageIcon,
      kind: "route",
      run: () => router.push("/images"),
    },
    {
      id: "nav-apikeys",
      label: t("nav.apiKeys"),
      group: t("nav.access"),
      icon: Key,
      kind: "route",
      run: () => router.push("/config/api-keys"),
    },
    // Personal destinations, not instance configuration: every signed-in
    // role reaches them, and Preferences is where theme and language live.
    {
      id: "nav-account",
      label: t("nav.account"),
      group: t("nav.account"),
      icon: UserRound,
      kind: "route",
      run: () => router.push("/account"),
    },
    {
      id: "nav-preferences",
      label: t("nav.preferences"),
      group: t("nav.account"),
      icon: SlidersHorizontal,
      kind: "route",
      run: () => router.push("/account/preferences"),
    },
    {
      id: "nav-security",
      label: t("nav.security"),
      group: t("nav.account"),
      icon: ShieldCheck,
      kind: "route",
      run: () => router.push("/account/security"),
    }
  );
  if (authStore.isAdmin) {
    commands.push(
      {
        id: "nav-team",
        label: t("team.title"),
        group: t("nav.access"),
        icon: Users,
        kind: "route",
        run: () => router.push("/team"),
      },
      {
        id: "nav-console-auth",
        label: t("nav.consoleAuth"),
        group: t("nav.access"),
        icon: KeyRound,
        kind: "route",
        run: () => router.push("/config/console-auth"),
      },
      {
        id: "nav-providers",
        label: t("nav.providers"),
        group: t("nav.config"),
        icon: Database,
        kind: "route",
        run: () => router.push("/config/providers"),
      },
      modelsCommand,
      {
        id: "nav-mcp",
        label: t("nav.mcpServers"),
        group: t("nav.config"),
        icon: McpIcon,
        kind: "route",
        run: () => router.push("/config/mcp-servers"),
      },
      {
        id: "nav-settings",
        label: t("nav.settings"),
        group: t("nav.config"),
        icon: Settings,
        kind: "route",
        run: () => router.push("/config/settings"),
      }
    );
  }
  return commands;
});

// Theme commands sit after nav commands in `filtered` so the existing route
// indices stay stable, and close the palette immediately to show the result.
const themeCommands = computed<Command[]>(() => {
  const modeOptions: Array<{ value: Theme; labelKey: string; icon: Component }> = [
    { value: "light", labelKey: "theme.light", icon: Sun },
    { value: "dark", labelKey: "theme.dark", icon: Moon },
    { value: "system", labelKey: "theme.system", icon: Monitor },
  ];
  const modes = modeOptions.map((opt) => ({
    id: `theme-mode-${opt.value}`,
    label: `${t("settings.colorMode")}: ${t(opt.labelKey)}`,
    group: t("settings.theme"),
    icon: opt.icon,
    kind: "action" as const,
    selected: colorMode.value === opt.value,
    run: () => setTheme(opt.value),
  }));
  const palettes = THEME_PALETTES.map((item) => ({
    id: `theme-palette-${item.id}`,
    label: `${t("settings.palette")}: ${t(item.nameKey)}`,
    group: t("settings.theme"),
    icon: Palette,
    kind: "action" as const,
    selected: palette.value === item.id,
    run: () => setPalette(item.id),
  }));
  return [...modes, ...palettes];
});

// Recent logs fetched lazily when the palette opens. Bounded to a handful so the
// palette stays a keyboard accelerator, not a data table.
const recentLogs = shallowRef<LogListItem[]>([]);
const loadingLogs = ref(false);

async function loadRecentLogs() {
  loadingLogs.value = true;
  try {
    const res = await logsApi.getLogs({
      page: 1,
      page_size: 6,
      log_type: "endpoint",
      include_count: false,
    });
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
    icon: ScrollText,
    kind: "log",
    run: () => router.push({ path: "/logs", query: { tab: "proxy" } }),
  }))
);

const filtered = computed<Command[]>(() => {
  const q = query.value.trim().toLowerCase();
  const all = [...navCommands.value, ...themeCommands.value, ...logCommands.value];
  if (!q) return all;
  return all.filter(
    (c) =>
      c.label.toLowerCase().includes(q) ||
      c.group.toLowerCase().includes(q) ||
      (c.hint?.toLowerCase().includes(q) ?? false)
  );
});

// Sections render in the same order as `filtered` above so the flat selection
// index (arrow keys + aria-activedescendant) stays contiguous in visual order.
const indexedResults = computed(() => filtered.value.map((cmd, index) => ({ cmd, index })));
const routeResults = computed(() => indexedResults.value.filter(({ cmd }) => cmd.kind === "route"));
const themeResults = computed(() =>
  indexedResults.value.filter(({ cmd }) => cmd.kind === "action")
);
const logResults = computed(() => indexedResults.value.filter(({ cmd }) => cmd.kind === "log"));
const resultSections = computed(() =>
  [
    { key: "routes", label: t("nav.mainNavigation"), items: routeResults.value },
    { key: "theme", label: t("settings.theme"), items: themeResults.value },
    { key: "logs", label: t("nav.logs"), items: logResults.value },
  ].filter((section) => section.items.length > 0)
);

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

      <!-- Search field. Borderless and part of the dialog surface rather than a
           band pinned above it. The right gutter is reserved for the shell's
           close control (DialogSurface pins it at top-4 right-4), so the field
           never runs underneath it — 64px on a coarse pointer, where that
           control grows to its 44px target. The palette's keyboard hints live
           in the footer instead: a kbd sharing that corner would collide with
           the button. -->
      <div class="flex h-14 items-center gap-3 pl-5 pr-12 max-sm:pl-4 max-sm:pr-16">
        <Search class="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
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
          class="h-full min-w-0 flex-1 bg-transparent text-base font-medium text-foreground outline-none placeholder:text-muted-foreground/70"
          autocomplete="off"
          spellcheck="false"
        />
      </div>

      <!-- Results. A listbox driven by a roving aria-activedescendant, not a
           stack of buttons: focus stays in the input, and ↑/↓/Home/End move the
           selection the way a combobox is expected to behave. Routes and
           recent logs are separate named groups, but the selection index stays
           flat across both, in the same order they render. -->
      <div
        id="command-palette-list"
        role="listbox"
        aria-labelledby="command-palette-title"
        :aria-busy="loadingLogs"
        class="max-h-[min(21rem,50dvh)] overflow-y-auto overscroll-contain px-2 pb-2 pt-1"
      >
        <div
          v-if="filtered.length === 0"
          class="px-4 py-10 text-center text-sm text-muted-foreground"
        >
          {{ t("common.noResults") }}
        </div>
        <template v-else>
          <div
            v-for="section in resultSections"
            :key="section.key"
            role="group"
            :aria-label="section.label"
            class="mt-1 first:mt-0"
          >
            <p
              aria-hidden="true"
              class="px-2.5 pb-1 pt-1.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground/70"
            >
              {{ section.label }}
            </p>
            <div
              v-for="{ cmd, index: idx } in section.items"
              :id="`command-palette-option-${idx}`"
              :key="cmd.id"
              role="option"
              :aria-selected="idx === activeIndex"
              :data-cmd-index="idx"
              class="flex w-full cursor-pointer items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm outline-none transition-colors"
              :class="
                idx === activeIndex
                  ? 'bg-primary/15 text-foreground ring-1 ring-inset ring-primary/45'
                  : 'text-foreground/85 hover:bg-muted/45'
              "
              @pointermove="setActive(idx)"
              @click="runCommand(cmd)"
            >
              <span
                class="flex size-8 shrink-0 items-center justify-center rounded-md border transition-colors"
                :class="
                  idx === activeIndex
                    ? 'border-primary/30 bg-primary/15 text-primary'
                    : 'border-border/60 bg-muted/35 text-muted-foreground'
                "
              >
                <component :is="cmd.icon" class="size-4" aria-hidden="true" />
              </span>
              <span class="min-w-0 flex-1">
                <span class="block truncate font-medium">
                  {{ cmd.label }}
                  <span v-if="cmd.selected" class="sr-only">({{ t("theme.current") }})</span>
                </span>
                <span
                  v-if="cmd.hint"
                  class="block truncate font-mono text-[11px] tabular-nums text-muted-foreground"
                >
                  {{ cmd.hint }}
                </span>
              </span>
              <Check
                v-if="cmd.selected"
                class="size-4 shrink-0 text-primary-ink"
                aria-hidden="true"
              />
              <span
                v-if="idx === activeIndex"
                aria-hidden="true"
                class="shrink-0 font-mono text-xs text-primary-ink"
              >
                ↵
              </span>
            </div>
          </div>
        </template>
        <div
          v-if="loadingLogs"
          class="flex items-center gap-2 px-3 py-2 text-xs text-muted-foreground"
        >
          <Loader2 class="size-3.5 animate-spin" aria-hidden="true" />
          {{ t("common.loading") }}…
        </div>
      </div>

      <!-- The result count is the palette's only live output: announcing rows
           individually would talk over the query the operator is typing. -->
      <div class="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {{ t("nav.commandPaletteResultCount", { count: filtered.length }) }}
      </div>

      <!-- Footer hints. Every key the palette listens for is taught here, which
           is also what keeps the close button's corner in the header free. The
           kbd chips follow the sidebar's shortcut treatment and the labels sit
           on the 12px caption step. -->
      <div
        class="flex items-center justify-between gap-4 border-t border-border/55 px-4 py-2.5 text-xs text-muted-foreground"
      >
        <span class="flex items-center gap-4">
          <span class="flex items-center gap-1.5">
            <kbd
              class="rounded border border-border/60 bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] leading-none"
            >
              ↑↓
            </kbd>
            <span>{{ t("nav.commandPaletteNav") }}</span>
          </span>
          <span class="hidden items-center gap-1.5 sm:flex">
            <kbd
              class="rounded border border-border/60 bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] leading-none"
            >
              {{ t("common.esc") }}
            </kbd>
            <span>{{ t("nav.commandPaletteClose") }}</span>
          </span>
        </span>
        <span class="flex items-center gap-1.5">
          <kbd
            class="rounded border border-border/60 bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] leading-none"
          >
            ↵
          </kbd>
          <span>{{ t("common.select") }}</span>
        </span>
      </div>
    </DialogContent>
  </Dialog>
</template>
