<script setup lang="ts">
import type { DialogContentEmits, DialogContentProps } from "reka-ui";
import type { HTMLAttributes } from "vue";
import { reactiveOmit } from "@vueuse/core";
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { injectDialogRootContext, useForwardPropsEmits } from "reka-ui";
import { cn } from "@/lib/utils";
import DialogSurface from "../dialog/DialogSurface.vue";
import type { SurfaceLayer } from "../dialog/layers";

interface SheetContentProps extends DialogContentProps {
  class?: HTMLAttributes["class"];
  side?: "top" | "right" | "bottom" | "left";
  size?: "sm" | "md" | "lg" | "xl" | "2xl" | "none";
  variant?: "default" | "sidebar";
  showCloseButton?: boolean;
  layer?: SurfaceLayer;
}

defineOptions({
  inheritAttrs: false,
});

const props = withDefaults(defineProps<SheetContentProps>(), {
  side: "right",
  size: "md",
  variant: "default",
  showCloseButton: true,
  layer: "base",
});
const emits = defineEmits<DialogContentEmits>();

const delegatedProps = reactiveOmit(
  props,
  "class",
  "side",
  "size",
  "variant",
  "showCloseButton",
  "layer"
);
const forwarded = useForwardPropsEmits(delegatedProps, emits);

// Sheets often open via a plain v-model button rather than DialogTrigger, so
// reka-ui has no trigger ref and its focus-before-open record can already be
// inside a previously open layer. Track the opener ourselves and return focus
// to it once the exit animation has released the background inert lock.
const rootContext = injectDialogRootContext(null);
let openerElement: HTMLElement | null = null;
let restoreTimer: ReturnType<typeof setTimeout> | null = null;

function currentActiveElement(): Element | null {
  return typeof document === "undefined" ? null : document.activeElement;
}

if (rootContext) {
  if (rootContext.open.value) {
    const active = currentActiveElement();
    if (active instanceof HTMLElement && active !== document.body) openerElement = active;
  }
  watch(
    () => rootContext.open.value,
    (isOpen, wasOpen) => {
      if (isOpen && !wasOpen) {
        const active = currentActiveElement();
        openerElement =
          active instanceof HTMLElement &&
          active !== document.body &&
          active !== document.documentElement
            ? active
            : null;
      }
    },
    { flush: "sync" }
  );
}

function handleCloseAutoFocus(event: Event) {
  if (event.defaultPrevented || !openerElement) return;
  const target = openerElement;
  if (!target.isConnected) return;
  event.preventDefault();
  if (restoreTimer) clearTimeout(restoreTimer);
  restoreTimer = setTimeout(() => {
    restoreTimer = null;
    if (!target.isConnected) return;
    // Another surface may have taken focus while this one was closing.
    const active = currentActiveElement();
    const closingContent = event.target instanceof HTMLElement ? event.target : null;
    const focusMovedElsewhere =
      active &&
      active !== document.body &&
      active !== document.documentElement &&
      active !== target &&
      !(closingContent && closingContent.contains(active));
    if (focusMovedElsewhere) return;
    target.focus({ preventScroll: true });
    if (currentActiveElement() !== target) {
      restoreTimer = setTimeout(() => {
        restoreTimer = null;
        if (target.isConnected) target.focus({ preventScroll: true });
      }, 350);
    }
  }, 0);
}

onBeforeUnmount(() => {
  if (restoreTimer) clearTimeout(restoreTimer);
});

const BASE_CLASS =
  "fixed flex flex-col gap-0 overflow-hidden border-border/80 bg-card p-0 text-card-foreground shadow-overlay transition ease-in-out pb-[env(safe-area-inset-bottom,0px)] data-[state=open]:animate-in data-[state=closed]:animate-out data-[state=closed]:duration-300 data-[state=open]:duration-500";

const SIDES = {
  right:
    "inset-y-0 right-0 h-full border-l data-[state=closed]:slide-out-to-right data-[state=open]:slide-in-from-right",
  left: "inset-y-0 left-0 h-full border-r data-[state=closed]:slide-out-to-left data-[state=open]:slide-in-from-left",
  top: "inset-x-0 top-0 h-auto border-b data-[state=closed]:slide-out-to-top data-[state=open]:slide-in-from-top",
  bottom:
    "inset-x-0 bottom-0 h-auto border-t data-[state=closed]:slide-out-to-bottom data-[state=open]:slide-in-from-bottom",
} as const;

const SIZES = {
  sm: "w-full sm:max-w-[440px]",
  md: "w-full sm:max-w-[480px]",
  lg: "w-full sm:max-w-[520px] lg:max-w-[600px]",
  xl: "w-full sm:max-w-[640px] lg:max-w-[760px]",
  "2xl": "w-full sm:max-w-[550px] md:max-w-[700px] lg:max-w-[850px] xl:max-w-[1000px]",
  none: "",
} as const;

const classes = computed(() => {
  const horizontal = props.side === "right" || props.side === "left";
  const sidebar = props.variant === "sidebar";
  return cn(
    BASE_CLASS,
    SIDES[props.side],
    horizontal && !sidebar ? SIZES[props.size] : SIZES.none,
    sidebar && "w-(--sidebar-width) bg-sidebar text-sidebar-foreground",
    props.class
  );
});
</script>

<template>
  <DialogSurface
    v-bind="{ ...$attrs, ...forwarded }"
    data-slot="sheet-content"
    :content-class="classes"
    :show-close-button="showCloseButton"
    :layer="layer"
    @close-auto-focus="handleCloseAutoFocus"
  >
    <slot />
  </DialogSurface>
</template>
