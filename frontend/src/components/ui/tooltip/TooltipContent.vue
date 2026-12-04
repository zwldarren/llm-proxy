<script setup lang="ts">
import { type HTMLAttributes, computed } from "vue";
import { TooltipContent, type TooltipContentProps, TooltipPortal } from "reka-ui";
import { cn } from "@/lib/utils";

const props = withDefaults(
  defineProps<
    TooltipContentProps & {
      class?: HTMLAttributes["class"];
      /**
       * Render nothing at all. SidebarMenuButton uses this to suppress the
       * collapsed-rail tooltips while the sidebar is expanded; declaring it
       * here keeps it out of `$attrs`, which otherwise lands on the portal's
       * teleport root and makes Vue warn on every sidebar item.
       */
      hidden?: boolean;
    }
  >(),
  {
    hidden: false,
    sideOffset: 4,
    side: "top",
    // Keep collision handling on: an absent Boolean prop is cast to `false` by
    // Vue and forwarded verbatim, which would disable reka-ui's shift/flip and
    // let edge-anchored tooltips overflow the viewport.
    avoidCollisions: true,
    collisionPadding: 8,
  }
);

const delegatedProps = computed(() => {
  const { class: _, hidden: __, ...delegated } = props;
  return delegated;
});
</script>

<template>
  <TooltipPortal v-if="!props.hidden">
    <TooltipContent
      v-bind="delegatedProps"
      :class="
        cn(
          'z-50 overflow-hidden rounded-md border border-border/80 bg-popover px-3 py-1.5 text-xs text-popover-foreground shadow-overlay animate-in fade-in-0 zoom-in-95 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[side=bottom]:slide-in-from-top-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2',
          props.class
        )
      "
    >
      <slot />
    </TooltipContent>
  </TooltipPortal>
</template>
