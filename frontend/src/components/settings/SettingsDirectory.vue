<script setup lang="ts">
import { Search } from "@lucide/vue";
import { computed, ref } from "vue";
import { useI18n } from "vue-i18n";
import { Input } from "@/components/ui/input";
import { topicGroups, type SettingsTopic } from "./topics";

const props = defineProps<{ active: SettingsTopic; content: HTMLElement | null }>();
const emit = defineEmits<{ select: [topic: SettingsTopic, field?: HTMLElement] }>();
const { t } = useI18n();
const query = ref("");

// Index only localized labels, never input values, secrets or error messages.
function matches(topic: SettingsTopic, term: string) {
  if (!term) return [];
  const rows = props.content?.querySelectorAll<HTMLElement>(`#${topic.id} [data-setting-title]`);
  return Array.from(rows ?? []).filter((row) =>
    row.dataset.settingTitle?.toLowerCase().includes(term)
  );
}

const results = computed(() => {
  const term = query.value.trim().toLowerCase();
  return topicGroups
    .map((group) => ({
      label: t(group.label),
      items: group.topics
        .map((topic) => ({ topic, fields: matches(topic, term) }))
        .filter(
          ({ topic, fields }) =>
            fields.length ||
            [t(group.label), t(topic.label), topic.id].some((label) =>
              label.toLowerCase().includes(term)
            )
        ),
    }))
    .filter((group) => group.items.length);
});

function select(topic: SettingsTopic, field?: HTMLElement) {
  query.value = "";
  emit("select", topic, field);
}

function selectFirst() {
  const first = results.value[0]?.items[0];
  if (first) select(first.topic, first.fields[0]);
}
</script>

<template>
  <nav :aria-label="t('settings.sections')" class="flex min-h-0 flex-col gap-4">
    <div class="relative">
      <Search
        class="pointer-events-none absolute top-1/2 left-3 z-10 size-4 -translate-y-1/2 text-muted-foreground"
        aria-hidden="true"
      />
      <Input
        v-model="query"
        type="search"
        class="pl-9"
        :placeholder="t('settings.search')"
        :aria-label="t('settings.search')"
        @keydown.enter.prevent="!$event.isComposing && selectFirst()"
      />
    </div>
    <div class="min-h-0 max-h-[calc(100dvh-13rem)] space-y-4 overflow-y-auto overscroll-contain">
      <p v-if="!results.length" role="status" class="px-2 text-sm text-muted-foreground">
        {{ t("common.noResults") }}
      </p>
      <div v-for="group in results" :key="group.label" role="group" :aria-label="group.label">
        <div class="px-3 pb-1 text-xs font-semibold text-muted-foreground">{{ group.label }}</div>
        <div v-for="{ topic, fields } in group.items" :key="topic.id">
          <button
            type="button"
            :aria-current="topic.id === active.id ? 'location' : undefined"
            class="min-h-9 w-full rounded-md px-3 py-2 text-left text-sm hover:bg-muted/60 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring pointer-coarse:min-h-11"
            :class="topic.id === active.id && 'bg-primary/15 font-semibold text-primary-ink'"
            @click="select(topic)"
          >
            {{ t(topic.label) }}
          </button>
          <button
            v-for="(field, index) in fields"
            :key="index"
            type="button"
            class="min-h-9 w-full rounded-md py-1.5 pr-2 pl-6 text-left text-sm text-muted-foreground hover:bg-muted/60 hover:text-foreground focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring pointer-coarse:min-h-11"
            @click="select(topic, field)"
          >
            {{ field.dataset.settingTitle }}
          </button>
        </div>
      </div>
    </div>
  </nav>
</template>
