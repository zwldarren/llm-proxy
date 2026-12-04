<script setup lang="ts">
import { useI18n } from "vue-i18n";
import FlightCard from "@/components/common/FlightCard.vue";
import { Skeleton } from "@/components/ui/skeleton";

const { t } = useI18n();

// Deterministic widths so the four KPI cards read as distinct metrics.
const kpiValueWidths = ["w-20", "w-24", "w-16", "w-20"];
const kpiCaptionWidths = ["w-28", "w-24", "w-32", "w-28"];
const listRowWidths = ["w-3/4", "w-2/3", "w-4/5", "w-1/2", "w-2/3", "w-3/4", "w-1/2"];

// Top-to-bottom pulse cascade: each section continues the wave from the
// previous one, so the skeleton reads as a single flowing surface.
const delay = (step: number) => `${step * 70}ms`;
const kpiDelay = (i: number) => delay(i - 1);
const railDelay = (i: number) => delay(4 + i - 1);
const chartDelay = delay(8);
const breakdownDelay = (col: number, i: number) => delay(9 + (col - 1) * 4 + (i - 1));
</script>

<template>
  <!-- Mirrors the Flight-Plate Usage geometry: four bento KPI cards -> four-cell
       telemetry rail -> route-corridor chips -> two chart cards -> two breakdown
       cards. Same container queries, gutters and card chrome as the real page,
       so the first data paint does not shift a single row. -->
  <div class="w-full" role="status" aria-busy="true" :aria-label="t('common.loading')">
    <section class="@container flex flex-col gap-3 px-4 sm:px-6 pt-5 pb-3">
      <!-- Tier 1: four primary KPI cards -->
      <div class="grid grid-cols-1 @[24rem]:grid-cols-2 @[54rem]:grid-cols-4 gap-3.5">
        <div v-for="i in 4" :key="i" class="flight-card p-4">
          <div class="flex items-center justify-between gap-2">
            <Skeleton class="h-3 w-20" :style="{ animationDelay: kpiDelay(i) }" />
            <Skeleton class="size-7 rounded-lg" :style="{ animationDelay: kpiDelay(i) }" />
          </div>
          <Skeleton
            class="h-7 mt-2.5"
            :class="kpiValueWidths[i - 1]"
            :style="{ animationDelay: kpiDelay(i) }"
          />
          <Skeleton
            class="h-3 mt-2.5"
            :class="kpiCaptionWidths[i - 1]"
            :style="{ animationDelay: kpiDelay(i) }"
          />
        </div>
      </div>

      <!-- Tier 2: compact four-cell telemetry rail -->
      <FlightCard
        as="div"
        variant="rail"
        class="grid grid-cols-1 @[26rem]:grid-cols-2 @[64rem]:grid-cols-4 divide-y @[26rem]:divide-y-0 @[26rem]:divide-x divide-border/55"
      >
        <div v-for="i in 4" :key="i" class="px-4 py-3">
          <Skeleton class="h-3 w-24" :style="{ animationDelay: railDelay(i) }" />
          <div class="flex items-baseline justify-between gap-2 mt-1.5">
            <Skeleton class="h-5 w-16" :style="{ animationDelay: railDelay(i) }" />
            <Skeleton class="h-3 w-14" :style="{ animationDelay: railDelay(i) }" />
          </div>
        </div>
      </FlightCard>
    </section>

    <!-- Route-corridor chip row: providers on the left, fallback triage on the
         right. The magenta chip is the fallback handoff affordance. -->
    <div class="flex flex-none flex-wrap items-center justify-between gap-2 px-4 sm:px-6 pb-3">
      <div class="flex flex-wrap items-center gap-1.5">
        <Skeleton class="h-3 w-14 mr-1" :style="{ animationDelay: chartDelay }" />
        <Skeleton
          v-for="i in 4"
          :key="i"
          class="h-6 w-24 rounded-full"
          :style="{ animationDelay: `${chartDelay}` }"
        />
      </div>
      <Skeleton class="h-6 w-32 rounded-full bg-corridor-magenta/15" />
    </div>

    <!-- Chart row: side by side from `lg`, exactly as the real row does. -->
    <div class="grid flex-none grid-cols-1 lg:grid-cols-2 gap-4 px-4 sm:px-6 pb-4 items-start">
      <div v-for="panel in 2" :key="panel" class="flight-card overflow-hidden">
        <div
          class="flex min-h-14 items-center justify-between px-4 sm:px-5 py-3 border-b border-border/55"
        >
          <Skeleton class="h-4 w-32" :style="{ animationDelay: chartDelay }" />
          <Skeleton
            v-if="panel === 2"
            class="h-7 w-24 rounded-md"
            :style="{ animationDelay: chartDelay }"
          />
        </div>
        <div class="px-4 sm:px-5 pb-4 pt-3">
          <Skeleton
            class="h-72 md:h-85 w-full rounded-lg"
            :style="{ animationDelay: chartDelay }"
          />
        </div>
      </div>
    </div>

    <!-- Breakdown cards: provider / model lists with proportional row rails. -->
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 px-4 sm:px-6 pb-6">
      <div v-for="col in 2" :key="col" class="flight-card overflow-hidden">
        <div class="flex items-center px-4 sm:px-5 py-3 border-b border-border/55">
          <Skeleton class="h-4 w-28" :style="{ animationDelay: breakdownDelay(col, 0) }" />
        </div>
        <div
          class="flex items-center justify-between px-4 sm:px-5 py-2 border-b border-border/45 bg-muted/15"
        >
          <Skeleton class="h-3 w-16" :style="{ animationDelay: breakdownDelay(col, 0) }" />
          <div class="flex items-center gap-6">
            <Skeleton class="h-3 w-16" :style="{ animationDelay: breakdownDelay(col, 0) }" />
            <Skeleton class="h-3 w-12" :style="{ animationDelay: breakdownDelay(col, 0) }" />
          </div>
        </div>
        <div class="h-90 px-3 sm:px-4 py-2 space-y-1">
          <div v-for="i in 7" :key="i" class="rounded-lg px-2.5 py-2.5">
            <div class="flex items-center justify-between gap-3">
              <div class="flex items-center gap-2.5 min-w-0">
                <Skeleton class="h-3 w-5" :style="{ animationDelay: breakdownDelay(col, i) }" />
                <Skeleton class="h-3.5 w-24" :style="{ animationDelay: breakdownDelay(col, i) }" />
              </div>
              <Skeleton class="h-3 w-12" :style="{ animationDelay: breakdownDelay(col, i) }" />
            </div>
            <Skeleton
              class="h-1 mt-2"
              :class="listRowWidths[i - 1]"
              :style="{ animationDelay: breakdownDelay(col, i) }"
            />
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
