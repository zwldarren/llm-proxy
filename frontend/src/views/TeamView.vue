<script setup lang="ts">
import {
  Boxes,
  Check,
  ChevronDown,
  EllipsisVertical,
  Fingerprint,
  Gauge,
  KeyRound,
  Loader2,
  Mail,
  Plus,
  ShieldCheck,
  Trash2,
  UserCheck,
  UserPen,
  Users,
  UserX,
  Wallet,
} from "@lucide/vue";
import { useClipboard } from "@vueuse/core";
import { computed, onMounted, ref } from "vue";
import { useI18n } from "vue-i18n";
import { toast } from "vue-sonner";
import { useAuthStore } from "@/stores/auth";
import { invitationsApi } from "@/services/api/invitations";
import type { Invitation } from "@/types/schemas";
import { useModelStore } from "@/stores/models";
import { getErrorMessage } from "@/utils/error";
import { useRequestSequence } from "@/composables/useRequestSequence";
import { validatePasswordStrength } from "@/utils/password";
import AppLayout from "@/components/layout/AppLayout.vue";
import TeamBudgetSheet from "@/components/team/TeamBudgetSheet.vue";
import TeamCreateMemberSheet, {
  type CreateFieldErrors,
} from "@/components/team/TeamCreateMemberSheet.vue";
import TeamEmailSheet from "@/components/team/TeamEmailSheet.vue";
import TeamInviteMemberSheet from "@/components/team/TeamInviteMemberSheet.vue";
import TeamModelsSheet from "@/components/team/TeamModelsSheet.vue";
import TeamRateLimitSheet from "@/components/team/TeamRateLimitSheet.vue";
import TeamRenameSheet from "@/components/team/TeamRenameSheet.vue";
import TeamResetPasswordSheet from "@/components/team/TeamResetPasswordSheet.vue";
import ConfirmDialog from "@/components/common/ConfirmDialog.vue";
import EmptyState from "@/components/common/EmptyState.vue";
import EmptyTableRow from "@/components/common/EmptyTableRow.vue";
import FilterBar from "@/components/common/FilterBar.vue";
import TableSkeleton from "@/components/common/TableSkeleton.vue";
import MemberBudgetCell from "@/components/common/MemberBudgetCell.vue";
import PageHeader from "@/components/common/PageHeader.vue";
import PaginationBar from "@/components/common/PaginationBar.vue";
import StatusBadge from "@/components/common/StatusBadge.vue";
import SortableHead from "@/components/common/SortableHead.vue";
import TableCellActions from "@/components/common/TableCellActions.vue";
import TableCellName from "@/components/common/TableCellName.vue";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  teamApi,
  type TeamBudgetPeriod,
  type TeamMember,
  type TeamMemberBudgetUpdate,
  type TeamRole,
} from "@/services/api/team";
import { formatBudgetAmount } from "@/composables/useBudgetDisplay";
import { formatDate, formatFullDate } from "@/utils/format";

defineOptions({ name: "TeamView" });

const { t, locale } = useI18n();
const { copy } = useClipboard({ legacy: true });
const authStore = useAuthStore();
const modelStore = useModelStore();

// --- State ---
const members = ref<TeamMember[]>([]);
const isLoading = ref(true);
const loadError = ref<string | null>(null);

// Create member dialog
const showCreateDialog = ref(false);
const createUsername = ref("");
const createPassword = ref("");
const createConfirmPassword = ref("");
const createRole = ref<TeamRole>("viewer");
// null = unrestricted (all models), [] = deny all.
const createModels = ref<string[] | null>(null);
const createError = ref<string | null>(null);
const createFieldErrors = ref<CreateFieldErrors>({});
const createBudgetUsd = ref<number | string | null>(null);
const createBudgetPeriod = ref<BudgetPeriodChoice>("none");
const createBudgetResetDay = ref(1);
const createRateLimitRpm = ref<number | string | null>(null);
const isCreating = ref(false);

const normalizedCreateBudget = computed(() => {
  const value = createBudgetUsd.value;
  if (value === null || value === "") return null;
  const n = typeof value === "string" ? Number(value) : value;
  return Number.isFinite(n) ? n : null;
});

const normalizedCreateRateLimit = computed(() => {
  const value = createRateLimitRpm.value;
  if (value === null || value === "") return null;
  const n = typeof value === "string" ? Number(value) : value;
  return Number.isFinite(n) ? Math.trunc(n) : null;
});

// Invitation dialog
const showInviteDialog = ref(false);
const inviteEmail = ref("");
const inviteRole = ref<TeamRole>("viewer");
const inviteUrl = ref("");
const inviteError = ref<string | null>(null);
const inviteEmailError = ref<string | null>(null);
const isInviting = ref(false);
const inviteModels = ref<string[] | null>(null);
const inviteBudgetUsd = ref<number | string | null>(null);
const inviteBudgetPeriod = ref<BudgetPeriodChoice>("none");
const inviteBudgetResetDay = ref(1);
const invitations = ref<Invitation[]>([]);
const pendingInvitations = computed(() =>
  invitations.value.filter((invitation) => invitation.status === "pending")
);
// Accepted, revoked and expired rows are history, not actions: keeping them in
// the same strip is what makes "I already invited this person" answerable
// without reading the server logs.
const pastInvitations = computed(() =>
  invitations.value
    .filter((invitation) => invitation.status !== "pending")
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))
);

const INVITATION_STATUS_VARIANTS = {
  accepted: "success",
  revoked: "error",
  expired: "warning",
  pending: "unknown",
} as const;

function invitationStatusVariant(status: Invitation["status"]) {
  return INVITATION_STATUS_VARIANTS[status];
}

function formatInvitationDate(value: string | null | undefined): string {
  return value ? new Date(value).toLocaleDateString(locale.value) : "";
}

/** The date that explains a non-pending invitation's current state. */
function invitationResolvedAt(invitation: Invitation): string {
  if (invitation.status === "accepted") return invitation.accepted_at ?? invitation.created_at;
  if (invitation.status === "revoked") return invitation.revoked_at ?? invitation.created_at;
  return invitation.expires_at;
}

// Reset password dialog
const showResetDialog = ref(false);
const resettingMember = ref<TeamMember | null>(null);
const resetPassword = ref("");
const resetConfirmPassword = ref("");
const resetError = ref<string | null>(null);
const isResetting = ref(false);

// Rename username dialog
const showRenameDialog = ref(false);
const renamingMember = ref<TeamMember | null>(null);
const renameUsername = ref("");
const renameError = ref<string | null>(null);
const isRenaming = ref(false);

// Admin-attested login email (no-SMTP deployments)
const showEmailDialog = ref(false);
const emailMember = ref<TeamMember | null>(null);
const emailAddress = ref("");
const emailError = ref<string | null>(null);
const isSavingEmail = ref(false);

// Delete confirmation dialog
const showDeleteDialog = ref(false);
const deletingMember = ref<TeamMember | null>(null);
const isDeleting = ref(false);

// Role change confirmation dialog (the role cell dropdown picks the new role,
// the dialog confirms it because the member's sessions are revoked on change)
const showRoleDialog = ref(false);
const roleTarget = ref<TeamMember | null>(null);
const roleNewValue = ref<TeamRole>("viewer");
const isUpdatingRole = ref(false);

// Deactivate/reactivate confirmation dialogs
const showDeactivateDialog = ref(false);
const showReactivateDialog = ref(false);
const togglingMember = ref<TeamMember | null>(null);
const isTogglingActive = ref(false);

// Manage allowed models dialog (admin sets a member's per-user model allowlist).
// memberModels mirrors the API semantics: null = unrestricted, [] = deny all.
const showModelsDialog = ref(false);
const editingMember = ref<TeamMember | null>(null);
const memberModels = ref<string[] | null>(null);
const isSavingModels = ref(false);

// Manage account budget dialog (admin sets a member's account-level spend cap,
// enforced across all of the member's keys; key-level budgets stay self-service).
type BudgetPeriodChoice = TeamBudgetPeriod | "none"; // "none" = lifetime cap
const showBudgetDialog = ref(false);
const budgetMember = ref<TeamMember | null>(null);
const budgetUsd = ref<number | string | null>(null);
const budgetPeriod = ref<BudgetPeriodChoice>("monthly");
const budgetResetDay = ref(1);
const isSavingBudget = ref(false);
const isResettingBudget = ref(false);

// Manage account rate limit dialog (admin sets the member-wide rpm cap).
const showRateLimitDialog = ref(false);
const rateLimitMember = ref<TeamMember | null>(null);
const rateLimitRpm = ref<number | string | null>(null);
const isSavingRateLimit = ref(false);

// Admin recovery for a member's authentication factors. The backend refuses
// a passkey revoke that would leave the account with no way to sign in.
type MemberSecurityAction = "2fa" | "passkeys";
const securityMember = ref<TeamMember | null>(null);
const securityAction = ref<MemberSecurityAction | null>(null);
const isSecurityActionRunning = ref(false);

/** Normalize an optional number input: empty input maps to null ("no limit"). */
const normalizedBudgetUsd = computed(() => {
  const value = budgetUsd.value;
  if (value === null || value === "") return null;
  const n = typeof value === "string" ? Number(value) : value;
  return Number.isFinite(n) ? n : null;
});

const normalizedRateLimitRpm = computed(() => {
  const value = rateLimitRpm.value;
  if (value === null || value === "") return null;
  const n = typeof value === "string" ? Number(value) : value;
  return Number.isFinite(n) ? Math.trunc(n) : null;
});

const normalizedInviteBudget = computed(() => {
  const value = inviteBudgetUsd.value;
  if (value === null || value === "") return null;
  const n = typeof value === "string" ? Number(value) : value;
  return Number.isFinite(n) ? n : null;
});

// --- Table search, sorting & pagination (server-side) ---
type SortField = "username" | "role" | "status" | "created";
const sortField = ref<SortField>("username");
const sortDir = ref<"asc" | "desc">("asc");
const searchQuery = ref("");
const currentPage = ref(1);
const pageSize = 50;
const totalMembers = ref(0);
const totalPages = computed(() => Math.max(1, Math.ceil(totalMembers.value / pageSize)));

// The table is already in API order; the server applies search/sort/paging.
const sortedMembers = computed(() => members.value);

const defaultDirFor = (field: SortField): "asc" | "desc" => (field === "created" ? "desc" : "asc");

function onSort(field: string) {
  if (field === sortField.value) {
    sortDir.value = sortDir.value === "asc" ? "desc" : "asc";
  } else {
    sortField.value = field as SortField;
    sortDir.value = defaultDirFor(field as SortField);
  }
  reloadFromFirstPage();
}

const clearFilters = () => {
  searchQuery.value = "";
  sortField.value = "username";
  sortDir.value = "asc";
  reloadFromFirstPage();
};

// --- Model allowlist helpers ---
const availableModels = computed(() =>
  modelStore.models.map((m) => ({ id: m.name, name: m.name }))
);

// --- Role / status helpers ---
// Own-row actions (role change, deactivate) are disabled: the backend refuses
// them anyway, and hiding the affordance avoids a pointless error roundtrip.
const isSelf = (member: TeamMember) => member.username === authStore.username;

const roleLabel = (role: TeamRole) => (role === "admin" ? t("team.admin") : t("team.viewer"));

const ROLE_OPTIONS: TeamRole[] = ["admin", "viewer"];

/** Patch one member in place from an API response (role/active/flag changes). */
function patchMember(updated: TeamMember) {
  const idx = members.value.findIndex((m) => m.id === updated.id);
  if (idx !== -1) {
    members.value[idx] = updated;
  }
}

// --- Methods ---
const memberLoads = useRequestSequence();

async function loadMembers() {
  const sequence = memberLoads.begin();
  isLoading.value = true;
  loadError.value = null;
  try {
    const response = await teamApi.listMembers({
      limit: pageSize,
      offset: (currentPage.value - 1) * pageSize,
      search: searchQuery.value.trim() || undefined,
      sort_by: sortField.value,
      sort_dir: sortDir.value,
    });
    if (!memberLoads.isLatest(sequence)) return;
    // Deleting the last row of the last page can leave the cursor past the
    // end; clamp to the new final page and load it.
    if (response.total > 0 && (currentPage.value - 1) * pageSize >= response.total) {
      currentPage.value = Math.max(1, Math.ceil(response.total / pageSize));
      await loadMembers();
      return;
    }
    members.value = response.items;
    totalMembers.value = response.total;
  } catch {
    if (memberLoads.isLatest(sequence)) loadError.value = t("errors.fetchFailed");
  } finally {
    if (memberLoads.isLatest(sequence)) isLoading.value = false;
  }
}

const goToPage = (page: number) => {
  if (page === currentPage.value) return;
  currentPage.value = page;
  loadMembers();
};

const reloadFromFirstPage = () => {
  currentPage.value = 1;
  loadMembers();
};

function openCreateDialog() {
  createUsername.value = "";
  createPassword.value = "";
  createConfirmPassword.value = "";
  createRole.value = "viewer";
  createModels.value = null;
  createError.value = null;
  createFieldErrors.value = {};
  createBudgetUsd.value = null;
  createBudgetPeriod.value = "none";
  createBudgetResetDay.value = 1;
  createRateLimitRpm.value = null;
  if (modelStore.models.length === 0) void modelStore.fetchModels();
  showCreateDialog.value = true;
}

async function handleCreate() {
  createError.value = null;
  const fieldErrors: CreateFieldErrors = {};

  const username = createUsername.value.trim();
  if (!username) {
    fieldErrors.username = t("errors.validation.nameRequired");
  } else if (username.length > 64 || !/^[a-zA-Z0-9_-]+$/.test(username)) {
    fieldErrors.username = t("team.usernameInvalid");
  }
  if (!createPassword.value) {
    fieldErrors.password = t("team.passwordRequiredField");
  } else if (createPassword.value.length < 8) {
    fieldErrors.password = t("auth.passwordTooShort");
  } else {
    const strengthError = validatePasswordStrength(createPassword.value);
    if (strengthError) fieldErrors.password = strengthError;
  }
  if (!createConfirmPassword.value || createPassword.value !== createConfirmPassword.value) {
    fieldErrors.confirm = t("team.passwordMismatch");
  }
  if (normalizedCreateBudget.value !== null && normalizedCreateBudget.value <= 0) {
    fieldErrors.budget = t("team.budgetMustBePositive");
  }
  if (normalizedCreateRateLimit.value !== null && normalizedCreateRateLimit.value <= 0) {
    fieldErrors.rateLimit = t("team.rateLimitMustBePositive");
  }
  createFieldErrors.value = fieldErrors;
  if (Object.keys(fieldErrors).length > 0) return;

  isCreating.value = true;
  try {
    const created = await teamApi.createMember({
      username,
      password: createPassword.value,
      role: createRole.value,
      allowed_models: createModels.value,
    });
    // Optional limits ride the same endpoints the per-member sheets use.
    // A failure here leaves the account created, so warn rather than imply
    // the whole creation failed.
    const extras: Promise<unknown>[] = [];
    const budget = normalizedCreateBudget.value;
    if (budget !== null) {
      extras.push(
        teamApi.updateMemberBudget(created.id, {
          budget_usd: budget,
          budget_period: createBudgetPeriod.value === "none" ? null : createBudgetPeriod.value,
          budget_reset_day:
            createBudgetPeriod.value === "monthly" && createBudgetResetDay.value !== 1
              ? createBudgetResetDay.value
              : null,
        })
      );
    }
    const rpm = normalizedCreateRateLimit.value;
    if (rpm !== null) {
      extras.push(teamApi.updateMemberRateLimit(created.id, rpm));
    }
    if (extras.length > 0) {
      const results = await Promise.allSettled(extras);
      if (results.some((r) => r.status === "rejected")) {
        toast.warning(t("team.partialLimitsWarning"));
      }
    }
    showCreateDialog.value = false;
    // The admin chose the initial password, so the member is flagged to
    // replace it on first login.
    toast.success(t("team.createSuccess"), {
      description: t("team.memberMustSetPassword"),
    });
    await loadMembers();
  } catch (err: unknown) {
    createError.value = getErrorMessage(err) || t("errors.saveFailed");
  } finally {
    isCreating.value = false;
  }
}

function openResetDialog(member: TeamMember) {
  resettingMember.value = member;
  resetPassword.value = "";
  resetConfirmPassword.value = "";
  resetError.value = null;
  showResetDialog.value = true;
}

async function handleReset() {
  if (!resettingMember.value) return;
  resetError.value = null;

  if (resetPassword.value.length < 8) {
    resetError.value = t("auth.passwordTooShort");
    return;
  }
  if (resetPassword.value !== resetConfirmPassword.value) {
    resetError.value = t("team.passwordMismatch");
    return;
  }
  const strengthError = validatePasswordStrength(resetPassword.value);
  if (strengthError) {
    resetError.value = strengthError;
    return;
  }

  isResetting.value = true;
  try {
    await teamApi.resetPassword(resettingMember.value.id, resetPassword.value);
    showResetDialog.value = false;
    // An admin reset flags the member for a forced password change and
    // revokes their sessions; the table reflects it after the reload.
    toast.success(t("team.passwordResetSuccess"), {
      description: t("team.memberMustSetPassword"),
    });
    await loadMembers();
  } catch (err: unknown) {
    resetError.value = getErrorMessage(err) || t("errors.saveFailed");
  } finally {
    isResetting.value = false;
  }
}

function openRenameDialog(member: TeamMember) {
  renamingMember.value = member;
  renameUsername.value = "";
  renameError.value = null;
  showRenameDialog.value = true;
}

async function handleRename() {
  if (!renamingMember.value) return;
  renameError.value = null;

  const username = renameUsername.value.trim();
  if (!username) {
    renameError.value = t("errors.validation.nameRequired");
    return;
  }
  if (username.length > 64 || !/^[a-zA-Z0-9_-]+$/.test(username)) {
    renameError.value = t("team.usernameInvalid");
    return;
  }
  if (username.toLowerCase() === renamingMember.value.username.toLowerCase()) {
    renameError.value = t("team.usernameUnchanged");
    return;
  }

  isRenaming.value = true;
  try {
    const updated = await teamApi.updateUsername(renamingMember.value.id, username);
    const idx = members.value.findIndex((m) => m.id === renamingMember.value!.id);
    if (idx !== -1) {
      members.value[idx] = { ...members.value[idx], username: updated.username };
    }
    // Self-rename: the backend rotated the HttpOnly cookie, so re-read the
    // identity instead of parsing a token the page cannot access.
    if (updated.access_token) {
      await authStore.refreshSession();
    }
    showRenameDialog.value = false;
    toast.success(t("team.renameSuccess", { username: updated.username }));
  } catch (err: unknown) {
    const httpErr = err as { status?: number };
    if (httpErr.status === 409) {
      renameError.value = t("team.usernameTaken");
    } else {
      renameError.value = getErrorMessage(err) || t("errors.saveFailed");
    }
  } finally {
    isRenaming.value = false;
  }
}

function openDeleteDialog(member: TeamMember) {
  deletingMember.value = member;
  showDeleteDialog.value = true;
}

async function handleDelete() {
  if (!deletingMember.value) return;

  // Prevent self-deletion to avoid account lockout
  if (deletingMember.value.username === authStore.username) {
    toast.error(t("team.cannotDeleteSelf"));
    showDeleteDialog.value = false;
    return;
  }

  isDeleting.value = true;
  try {
    await teamApi.deleteMember(deletingMember.value.id);
    showDeleteDialog.value = false;
    toast.success(t("team.deleteSuccess"));
    await loadMembers();
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.deleteFailed"));
  } finally {
    isDeleting.value = false;
  }
}

function openRoleDialog(member: TeamMember, role: TeamRole) {
  if (member.role === role) return;
  roleTarget.value = member;
  roleNewValue.value = role;
  showRoleDialog.value = true;
}

async function handleRoleChange() {
  if (!roleTarget.value) return;

  isUpdatingRole.value = true;
  try {
    // On a real change the backend revokes the member's sessions, so they
    // must log in again at the new privilege level.
    const updated = await teamApi.updateRole(roleTarget.value.id, roleNewValue.value);
    patchMember(updated);
    showRoleDialog.value = false;
    toast.success(
      t("team.roleUpdated", { username: updated.username, role: roleLabel(updated.role) })
    );
  } catch (err: unknown) {
    // 400s (own role, last active admin) carry a descriptive backend message.
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isUpdatingRole.value = false;
  }
}

function openDeactivateDialog(member: TeamMember) {
  togglingMember.value = member;
  showDeactivateDialog.value = true;
}

function openReactivateDialog(member: TeamMember) {
  togglingMember.value = member;
  showReactivateDialog.value = true;
}

async function handleSetActive(activate: boolean) {
  if (!togglingMember.value) return;

  isTogglingActive.value = true;
  try {
    const updated = activate
      ? await teamApi.reactivateMember(togglingMember.value.id)
      : await teamApi.deactivateMember(togglingMember.value.id);
    patchMember(updated);
    if (activate) {
      showReactivateDialog.value = false;
    } else {
      showDeactivateDialog.value = false;
    }
    toast.success(
      t(activate ? "team.reactivateSuccess" : "team.deactivateSuccess", {
        username: updated.username,
      })
    );
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isTogglingActive.value = false;
  }
}

async function openModelsDialog(member: TeamMember) {
  editingMember.value = member;
  memberModels.value = member.allowed_models ? [...member.allowed_models] : null;
  await modelStore.fetchModels();
  showModelsDialog.value = true;
}

function openBudgetDialog(member: TeamMember) {
  budgetMember.value = member;
  budgetUsd.value = member.budget_usd;
  budgetPeriod.value = member.budget_period ?? "none";
  budgetResetDay.value = member.budget_reset_day ?? 1;
  showBudgetDialog.value = true;
}

async function saveMemberBudget() {
  if (!budgetMember.value) return;
  const amount = normalizedBudgetUsd.value;
  if (amount !== null && amount <= 0) {
    toast.error(t("team.budgetMustBePositive"));
    return;
  }
  isSavingBudget.value = true;
  try {
    // The dialog edits the full effective state, so send all fields: an empty
    // amount clears the budget (and its window) server-side; otherwise the
    // period/reset day are written together with the cap.
    const payload: TeamMemberBudgetUpdate =
      amount === null
        ? { budget_usd: null }
        : {
            budget_usd: amount,
            budget_period: budgetPeriod.value === "none" ? null : budgetPeriod.value,
            // The 1st is the implicit default and need not be stored; a reset
            // day is only meaningful for monthly windows.
            budget_reset_day:
              budgetPeriod.value === "monthly" && budgetResetDay.value !== 1
                ? budgetResetDay.value
                : null,
          };
    const updated = await teamApi.updateMemberBudget(budgetMember.value.id, payload);
    patchMember(updated);
    showBudgetDialog.value = false;
    toast.success(t("team.budgetSaved", { username: updated.username }));
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isSavingBudget.value = false;
  }
}

function openRateLimitDialog(member: TeamMember) {
  rateLimitMember.value = member;
  rateLimitRpm.value = member.rate_limit_rpm;
  showRateLimitDialog.value = true;
}

async function saveMemberRateLimit() {
  if (!rateLimitMember.value) return;
  const rpm = normalizedRateLimitRpm.value;
  if (rpm !== null && rpm <= 0) {
    toast.error(t("team.rateLimitMustBePositive"));
    return;
  }
  isSavingRateLimit.value = true;
  try {
    const updated = await teamApi.updateMemberRateLimit(rateLimitMember.value.id, rpm);
    patchMember(updated);
    showRateLimitDialog.value = false;
    toast.success(t("team.rateLimitSaved", { username: updated.username }));
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isSavingRateLimit.value = false;
  }
}

async function resetMemberBudgetWindow() {
  if (!budgetMember.value) return;
  isResettingBudget.value = true;
  try {
    const updated = await teamApi.resetMemberBudget(budgetMember.value.id);
    patchMember(updated);
    budgetMember.value = updated;
    toast.success(t("team.resetSpendSuccess", { username: updated.username }));
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isResettingBudget.value = false;
  }
}

async function saveMemberModels() {
  if (!editingMember.value) return;
  isSavingModels.value = true;
  try {
    // null = unrestricted (allow all), [] = deny all, non-empty = restrict.
    const updated = await teamApi.updateMemberModels(editingMember.value.id, memberModels.value);
    const idx = members.value.findIndex((m) => m.id === editingMember.value!.id);
    if (idx !== -1) {
      members.value[idx] = {
        ...members.value[idx],
        allowed_models: updated.allowed_models,
      };
    }
    showModelsDialog.value = false;
    toast.success(t("team.modelsUpdated"));
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isSavingModels.value = false;
  }
}

function openInviteDialog() {
  inviteEmail.value = "";
  inviteRole.value = "viewer";
  inviteUrl.value = "";
  inviteError.value = null;
  inviteEmailError.value = null;
  inviteModels.value = null;
  inviteBudgetUsd.value = null;
  inviteBudgetPeriod.value = "none";
  inviteBudgetResetDay.value = 1;
  if (modelStore.models.length === 0) void modelStore.fetchModels();
  showInviteDialog.value = true;
}

async function createInvitation() {
  inviteEmailError.value = null;
  const email = inviteEmail.value.trim();
  if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    inviteEmailError.value = t("accountSecurity.invalidEmail");
    return;
  }
  const budget = normalizedInviteBudget.value;
  if (budget !== null && budget <= 0) {
    inviteError.value = t("team.budgetMustBePositive");
    return;
  }
  isInviting.value = true;
  inviteError.value = null;
  try {
    const response = await invitationsApi.create({
      email: inviteEmail.value.trim(),
      role: inviteRole.value,
      allowed_models: inviteModels.value,
      budget_usd: budget,
      budget_period:
        budget === null || inviteBudgetPeriod.value === "none" ? null : inviteBudgetPeriod.value,
      budget_reset_day:
        budget !== null &&
        inviteBudgetPeriod.value === "monthly" &&
        inviteBudgetResetDay.value !== 1
          ? inviteBudgetResetDay.value
          : null,
    });
    inviteUrl.value = response.invite_url;
    toast.success(t("team.inviteCreated"));
    await loadInvitations();
  } catch (err: unknown) {
    inviteError.value = getErrorMessage(err) || t("errors.saveFailed");
  } finally {
    isInviting.value = false;
  }
}

async function copyInviteUrl() {
  // `legacy` falls back to execCommand on plain-HTTP deployments, where
  // navigator.clipboard is unavailable — exactly those LAN setups this invite
  // flow targets.
  try {
    await copy(inviteUrl.value);
    toast.success(t("team.inviteCopied"));
  } catch {
    toast.error(t("errors.saveFailed"));
  }
}

async function loadInvitations() {
  try {
    invitations.value = (await invitationsApi.list()).items;
  } catch {
    invitations.value = [];
  }
}

async function resendInvitation(id: string) {
  try {
    const response = await invitationsApi.resend(id);
    inviteUrl.value = response.invite_url;
    inviteError.value = null;
    showInviteDialog.value = true;
    toast.success(t("team.inviteCreated"));
    await loadInvitations();
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  }
}

async function revokeInvitation(id: string) {
  try {
    await invitationsApi.revoke(id);
    toast.success(t("team.inviteRevoked"));
    await loadInvitations();
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  }
}

function openSecurityAction(member: TeamMember, action: MemberSecurityAction) {
  securityMember.value = member;
  securityAction.value = action;
}

const securityDialogTitle = computed(() => {
  if (!securityMember.value || !securityAction.value) return "";
  return t(securityAction.value === "2fa" ? "team.resetTwoFactor" : "team.revokePasskeys");
});

const securityDialogDescription = computed(() => {
  if (!securityMember.value || !securityAction.value) return "";
  return t(
    securityAction.value === "2fa" ? "team.resetTwoFactorConfirm" : "team.revokePasskeysConfirm",
    { username: securityMember.value.username }
  );
});

async function runSecurityAction() {
  if (!securityMember.value || !securityAction.value) return;
  isSecurityActionRunning.value = true;
  const action = securityAction.value;
  const username = securityMember.value.username;
  try {
    if (action === "2fa") {
      await teamApi.resetMemberTwoFactor(securityMember.value.id);
      toast.success(t("team.resetTwoFactorSuccess", { username }));
    } else {
      await teamApi.revokeMemberPasskeys(securityMember.value.id);
      toast.success(t("team.revokePasskeysSuccess", { username }));
    }
    securityAction.value = null;
    securityMember.value = null;
  } catch (err: unknown) {
    toast.error(getErrorMessage(err) || t("errors.saveFailed"));
  } finally {
    isSecurityActionRunning.value = false;
  }
}

function openEmailDialog(member: TeamMember) {
  emailMember.value = member;
  emailAddress.value = member.email ?? "";
  emailError.value = null;
  showEmailDialog.value = true;
}

async function saveMemberEmail() {
  if (!emailMember.value) return;
  const email = emailAddress.value.trim();
  if (!email) {
    emailError.value = t("accountSecurity.invalidEmail");
    return;
  }
  isSavingEmail.value = true;
  emailError.value = null;
  try {
    const updated = await teamApi.setMemberEmail(emailMember.value.id, email);
    patchMember(updated);
    showEmailDialog.value = false;
    toast.success(t("team.emailSaved", { username: updated.username }));
  } catch (err: unknown) {
    emailError.value = getErrorMessage(err) || t("errors.saveFailed");
  } finally {
    isSavingEmail.value = false;
  }
}

onMounted(() => {
  void loadMembers();
  void loadInvitations();
});
</script>

<template>
  <AppLayout layoutMode="full">
    <template #header>
      <header class="config-header-bar py-4">
        <PageHeader :title="t('team.title')" :description="t('team.description')" :icon="Users">
          <template #actions>
            <!-- One entry point for adding teammates; the two onboarding flows
                 (email link vs password set by admin) differ by delivery, not by
                 whether a member is added. -->
            <DropdownMenu>
              <DropdownMenuTrigger as-child>
                <Button size="sm" :aria-label="t('team.addMemberMenuLabel')">
                  <Plus class="h-4 w-4" />
                  {{ t("team.addMemberMenuLabel") }}
                  <ChevronDown class="h-3.5 w-3.5 opacity-80" aria-hidden="true" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" class="w-64">
                <DropdownMenuItem class="items-center gap-2 py-2" @select="openInviteDialog">
                  <Mail class="h-4 w-4 shrink-0 text-muted-foreground" />
                  <span>{{ t("team.inviteByEmailAction") }}</span>
                </DropdownMenuItem>
                <DropdownMenuItem class="flex items-center gap-2 py-2" @select="openCreateDialog">
                  <KeyRound class="h-4 w-4 shrink-0 text-muted-foreground" />
                  <span>{{ t("team.createWithPasswordAction") }}</span>
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </template>
        </PageHeader>
      </header>
    </template>

    <!-- Invitations: actionable pending rows, then history -->
    <div v-if="invitations.length" class="flight-card mx-4 mt-3 px-4 py-3 sm:mx-6">
      <p v-if="pendingInvitations.length" class="mb-2 text-xs font-medium text-muted-foreground">
        {{ t("team.pendingInvitations") }}
      </p>
      <div v-if="pendingInvitations.length" class="flex flex-col gap-2">
        <div
          v-for="invitation in pendingInvitations"
          :key="invitation.id"
          class="flex flex-wrap items-center justify-between gap-2 text-sm"
        >
          <div class="flex min-w-0 items-center gap-2">
            <Mail class="h-4 w-4 shrink-0 text-muted-foreground" />
            <span class="truncate">{{ invitation.email }}</span>
            <Badge variant="outline">{{ roleLabel(invitation.role) }}</Badge>
          </div>
          <div class="flex items-center gap-2 text-xs text-muted-foreground">
            <span>{{
              t("team.expiresOn", { date: formatInvitationDate(invitation.expires_at) })
            }}</span>
            <Button variant="ghost" size="sm" @click="resendInvitation(invitation.id)">
              {{ t("team.inviteResend") }}
            </Button>
            <Button variant="ghost" size="sm" @click="revokeInvitation(invitation.id)">
              {{ t("team.inviteRevoke") }}
            </Button>
          </div>
        </div>
      </div>

      <details v-if="pastInvitations.length" class="mt-3 border-t border-border/50 pt-2">
        <summary class="cursor-pointer text-xs text-muted-foreground">
          {{ t("team.pastInvitations", { count: pastInvitations.length }) }}
        </summary>
        <div class="mt-2 flex max-h-64 flex-col gap-2 overflow-y-auto">
          <div
            v-for="invitation in pastInvitations"
            :key="invitation.id"
            class="flex flex-wrap items-center justify-between gap-2 text-sm"
          >
            <div class="flex min-w-0 items-center gap-2">
              <Mail class="h-4 w-4 shrink-0 text-muted-foreground" />
              <span class="truncate text-muted-foreground">{{ invitation.email }}</span>
              <Badge variant="outline">{{ roleLabel(invitation.role) }}</Badge>
            </div>
            <div class="flex items-center gap-2 text-xs text-muted-foreground">
              <span>{{ formatInvitationDate(invitationResolvedAt(invitation)) }}</span>
              <StatusBadge variant="status" :status="invitationStatusVariant(invitation.status)">
                {{ t(`team.invitationStatus.${invitation.status}`) }}
              </StatusBadge>
            </div>
          </div>
        </div>
      </details>
    </div>

    <!-- Toolbar band (flush) -->
    <div v-if="members.length > 0 || isLoading" class="config-toolbar py-3">
      <FilterBar
        v-model:search-query="searchQuery"
        :search-placeholder="t('common.searchPlaceholder')"
        @search="reloadFromFirstPage"
        @clear-filters="clearFilters"
      />
    </div>

    <!-- Content area -->
    <div class="config-content">
      <!-- Loading state -->
      <div v-if="isLoading && members.length === 0" class="h-full animate-fade-in">
        <TableSkeleton :icon="false" />
      </div>

      <!-- Error state -->
      <div
        v-else-if="loadError && members.length === 0"
        class="h-full flex items-center justify-center animate-fade-in px-6"
      >
        <EmptyState :text="loadError" :show-retry="true" @retry="loadMembers" />
      </div>

      <!-- Empty state (no members at all) -->
      <div
        v-else-if="members.length === 0"
        class="h-full flex items-center justify-center animate-fade-in px-6"
      >
        <EmptyState
          :icon="Users"
          :text="t('team.noMembers')"
          :show-cta="true"
          :cta-text="t('team.addMember')"
          @click="openCreateDialog"
        />
      </div>

      <!-- Members table -->
      <template v-else>
        <div class="flex h-full min-h-0 flex-col">
          <Table
            class="table-modern table-sticky-actions"
            container-class="@container flex-1 min-h-0 border-0 bg-transparent rounded-none overflow-x-auto"
          >
            <TableHeader class="config-thead">
              <TableRow class="bg-transparent hover:bg-transparent hover:border-l-transparent">
                <SortableHead
                  :label="t('team.username')"
                  sort-key="username"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  @sort="onSort"
                />
                <SortableHead
                  :label="t('team.role')"
                  sort-key="role"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  @sort="onSort"
                />
                <SortableHead
                  :label="t('team.status')"
                  sort-key="status"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  @sort="onSort"
                />
                <TableHead class="hidden @min-[768px]:table-cell">{{
                  t("team.allowedModels")
                }}</TableHead>
                <TableHead class="hidden @min-[1024px]:table-cell">{{
                  t("team.budget")
                }}</TableHead>
                <TableHead class="hidden @min-[1280px]:table-cell">{{
                  t("team.rateLimit")
                }}</TableHead>
                <SortableHead
                  class="hidden @min-[768px]:table-cell"
                  :label="t('apiKeys.created')"
                  sort-key="created"
                  :active-field="sortField"
                  :active-dir="sortDir"
                  @sort="onSort"
                />
                <TableHead class="w-24 text-right">{{ t("common.actions") }}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody class="row-stagger">
              <TableRow v-for="member in sortedMembers" :key="member.id" class="group">
                <TableCellName class="whitespace-normal">
                  <div class="truncate">{{ member.username }}</div>
                  <div
                    v-if="member.email"
                    class="truncate text-xs font-normal text-muted-foreground"
                  >
                    {{ member.email }}
                  </div>
                  <!-- Phone: the columns the desktop table drops (scope, budget,
                       created) come back on a second line, so a phone is not
                       missing the member's permissions. The cell has to be
                       allowed to wrap, or the nowrap rule widens the whole
                       column past the viewport. -->
                  <dl
                    class="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 whitespace-normal text-[11px] text-muted-foreground lg:hidden"
                  >
                    <!-- Compact values, no labels: the column headers they
                         repeat are off-screen on a phone, and a label plus a
                         value does not fit in the username column. -->
                    <dd class="truncate">
                      {{
                        member.allowed_models == null
                          ? t("team.allModels")
                          : member.allowed_models.length === 0
                            ? t("team.noModels")
                            : member.allowed_models.slice(0, 2).join(", ")
                      }}
                    </dd>
                    <dd v-if="member.budget_usd !== null" class="text-data">
                      {{ formatBudgetAmount(member.budget_spend_usd, locale) }}
                      /
                      {{ formatBudgetAmount(member.budget_usd, locale) }}
                    </dd>
                    <dd class="text-data">{{ formatFullDate(member.created_at) }}</dd>
                  </dl>
                </TableCellName>
                <TableCell>
                  <!-- Role change: dropdown on the badge (hidden on the current
                     admin's own row), confirmed by dialog below. -->
                  <DropdownMenu v-if="!isSelf(member)">
                    <DropdownMenuTrigger as-child>
                      <button
                        type="button"
                        class="cursor-pointer rounded-full transition-colors hover:opacity-80 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                        :aria-label="t('team.changeRole')"
                      >
                        <Badge variant="outline" class="font-medium">
                          {{ roleLabel(member.role) }}
                        </Badge>
                      </button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="start">
                      <DropdownMenuItem
                        v-for="option in ROLE_OPTIONS"
                        :key="option"
                        :disabled="member.role === option"
                        class="cursor-pointer"
                        @click="openRoleDialog(member, option)"
                      >
                        <Check
                          class="h-4 w-4"
                          :class="member.role === option ? 'opacity-100' : 'opacity-0'"
                        />
                        <span>{{ roleLabel(option) }}</span>
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                  <Badge v-else variant="outline" class="font-medium">
                    {{ roleLabel(member.role) }}
                  </Badge>
                </TableCell>
                <TableCell>
                  <div class="flex flex-wrap items-center gap-1.5">
                    <!-- Same status component as the API-key table and the log
                         table: one vocabulary for "active" across the console. -->
                    <StatusBadge
                      variant="status"
                      :status="member.is_active ? 'success' : 'unknown'"
                      class="text-[11px]"
                    >
                      {{ member.is_active ? t("team.active") : t("team.inactive") }}
                    </StatusBadge>
                    <Badge
                      v-if="member.must_change_password"
                      variant="outline"
                      class="border-status-warning/60 text-status-warning font-normal"
                    >
                      {{ t("team.passwordChangePending") }}
                    </Badge>
                  </div>
                </TableCell>
                <TableCell class="hidden @min-[768px]:table-cell">
                  <!-- Clicking the scope summary opens the manage dialog directly -->
                  <component
                    :is="member.role !== 'admin' ? 'button' : 'div'"
                    :type="member.role !== 'admin' ? 'button' : undefined"
                    :aria-label="
                      member.role !== 'admin'
                        ? t('team.manageModelsFor', { name: member.username })
                        : undefined
                    "
                    :title="member.role !== 'admin' ? t('team.manageModels') : undefined"
                    class="-m-1 flex flex-wrap items-center gap-1.5 rounded-md p-1 text-left transition-colors"
                    :class="{
                      'cursor-pointer hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50':
                        member.role !== 'admin',
                    }"
                    @click="member.role !== 'admin' && openModelsDialog(member)"
                  >
                    <Badge
                      v-if="member.allowed_models == null"
                      variant="secondary"
                      class="font-normal"
                    >
                      {{ t("team.allModels") }}
                    </Badge>
                    <Badge
                      v-else-if="member.allowed_models.length === 0"
                      variant="outline"
                      class="border-status-warning/40 text-status-warning font-normal"
                    >
                      {{ t("team.noModels") }}
                    </Badge>
                    <template v-else>
                      <Badge
                        v-for="model in member.allowed_models.slice(0, 3)"
                        :key="model"
                        variant="outline"
                        class="font-mono text-[11px]"
                      >
                        {{ model }}
                      </Badge>
                      <Badge
                        v-if="member.allowed_models.length > 3"
                        variant="outline"
                        class="font-normal text-muted-foreground"
                      >
                        +{{ member.allowed_models.length - 3 }}
                      </Badge>
                    </template>
                  </component>
                </TableCell>
                <!-- Account budget: click-through to the manage-budget sheet -->
                <TableCell class="hidden @min-[1024px]:table-cell">
                  <button
                    type="button"
                    :aria-label="t('team.manageBudgetFor', { member: member.username })"
                    class="-m-1 rounded-md p-1 text-left transition-colors cursor-pointer hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                    @click="openBudgetDialog(member)"
                  >
                    <MemberBudgetCell :member="member" />
                  </button>
                </TableCell>
                <TableCell class="hidden @min-[1280px]:table-cell">
                  <button
                    type="button"
                    :aria-label="t('team.manageRateLimitFor', { member: member.username })"
                    class="-m-1 rounded-md p-1 text-left text-data transition-colors cursor-pointer hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
                    @click="openRateLimitDialog(member)"
                  >
                    <span v-if="member.rate_limit_rpm == null" class="text-muted-foreground">
                      {{ t("team.rateLimitUnlimited") }}
                    </span>
                    <span v-else class="font-mono">{{ member.rate_limit_rpm }} RPM</span>
                  </button>
                </TableCell>
                <TableCell class="hidden @min-[768px]:table-cell text-data text-muted-foreground">
                  {{ formatDate(member.created_at) }}
                </TableCell>
                <TableCellActions>
                  <DropdownMenu>
                    <DropdownMenuTrigger as-child>
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        :aria-label="t('team.memberActionsFor', { name: member.username })"
                      >
                        <EllipsisVertical class="h-4 w-4 icon-btn-muted" />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end" class="w-56">
                      <DropdownMenuLabel
                        class="text-[11px] font-medium uppercase tracking-wide text-muted-foreground"
                      >
                        {{ t("team.groupAccess") }}
                      </DropdownMenuLabel>
                      <DropdownMenuItem
                        v-if="member.role !== 'admin'"
                        class="cursor-pointer"
                        @click="openModelsDialog(member)"
                      >
                        <Boxes class="h-4 w-4" />
                        {{ t("team.manageModels") }}
                        <span class="sr-only"> · {{ member.username }}</span>
                      </DropdownMenuItem>
                      <DropdownMenuItem class="cursor-pointer" @click="openBudgetDialog(member)">
                        <Wallet class="h-4 w-4" />
                        {{ t("team.manageBudget") }}
                        <span class="sr-only"> · {{ member.username }}</span>
                      </DropdownMenuItem>
                      <DropdownMenuItem class="cursor-pointer" @click="openRateLimitDialog(member)">
                        <Gauge class="h-4 w-4" />
                        {{ t("team.manageRateLimit") }}
                        <span class="sr-only"> · {{ member.username }}</span>
                      </DropdownMenuItem>

                      <DropdownMenuSeparator />
                      <DropdownMenuLabel
                        class="text-[11px] font-medium uppercase tracking-wide text-muted-foreground"
                      >
                        {{ t("team.groupAccount") }}
                      </DropdownMenuLabel>
                      <DropdownMenuItem class="cursor-pointer" @click="openRenameDialog(member)">
                        <UserPen class="h-4 w-4" />
                        {{ t("team.renameUsername") }}
                      </DropdownMenuItem>
                      <DropdownMenuItem class="cursor-pointer" @click="openEmailDialog(member)">
                        <Mail class="h-4 w-4" />
                        {{ t("team.setEmail") }}
                      </DropdownMenuItem>
                      <DropdownMenuItem class="cursor-pointer" @click="openResetDialog(member)">
                        <KeyRound class="h-4 w-4" />
                        {{ t("team.resetPassword") }}
                      </DropdownMenuItem>

                      <template v-if="!isSelf(member)">
                        <DropdownMenuSeparator />
                        <DropdownMenuLabel
                          class="text-[11px] font-medium uppercase tracking-wide text-muted-foreground"
                        >
                          {{ t("team.groupSecurity") }}
                        </DropdownMenuLabel>
                        <DropdownMenuItem
                          class="cursor-pointer"
                          @click="openSecurityAction(member, '2fa')"
                        >
                          <ShieldCheck class="h-4 w-4" />
                          {{ t("team.resetTwoFactor") }}
                        </DropdownMenuItem>
                        <DropdownMenuItem
                          class="cursor-pointer"
                          @click="openSecurityAction(member, 'passkeys')"
                        >
                          <Fingerprint class="h-4 w-4" />
                          {{ t("team.revokePasskeys") }}
                        </DropdownMenuItem>
                      </template>

                      <DropdownMenuSeparator />
                      <DropdownMenuItem
                        v-if="member.is_active"
                        class="cursor-pointer"
                        :disabled="isSelf(member)"
                        @click="openDeactivateDialog(member)"
                      >
                        <UserX class="h-4 w-4" />
                        {{ t("team.deactivateMember") }}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        v-else
                        class="cursor-pointer"
                        @click="openReactivateDialog(member)"
                      >
                        <UserCheck class="h-4 w-4" />
                        {{ t("team.reactivateMember") }}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        variant="destructive"
                        class="cursor-pointer"
                        @click="openDeleteDialog(member)"
                      >
                        <Trash2 class="h-4 w-4" />
                        {{ t("team.deleteMember") }}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </TableCellActions>
              </TableRow>
              <EmptyTableRow v-if="sortedMembers.length === 0" :colspan="8" @clear="clearFilters" />
            </TableBody>
          </Table>
          <footer
            v-if="sortedMembers.length > 0"
            class="flex-none border-t border-border/60 bg-muted/15 px-4 sm:px-6 py-2"
          >
            <PaginationBar
              :current-page="currentPage"
              :total-pages="totalPages"
              :total-items="totalMembers"
              :items-per-page="pageSize"
              :disabled="isLoading"
              class="w-full border-0 bg-transparent p-0 shadow-none"
              @go-to-page="goToPage"
            />
          </footer>
        </div>
      </template>
    </div>

    <TeamCreateMemberSheet
      v-model:open="showCreateDialog"
      v-model:username="createUsername"
      v-model:password="createPassword"
      v-model:confirm-password="createConfirmPassword"
      v-model:role="createRole"
      v-model:models="createModels"
      v-model:budget-usd="createBudgetUsd"
      v-model:budget-period="createBudgetPeriod"
      v-model:budget-reset-day="createBudgetResetDay"
      v-model:rate-limit-rpm="createRateLimitRpm"
      :role-options="ROLE_OPTIONS"
      :role-label="roleLabel"
      :available-models="availableModels"
      :normalized-budget="normalizedCreateBudget"
      :field-errors="createFieldErrors"
      :server-error="createError"
      :is-creating="isCreating"
      @submit="handleCreate"
    />

    <TeamInviteMemberSheet
      v-model:open="showInviteDialog"
      v-model:email="inviteEmail"
      v-model:role="inviteRole"
      v-model:models="inviteModels"
      v-model:budget-usd="inviteBudgetUsd"
      v-model:budget-period="inviteBudgetPeriod"
      v-model:budget-reset-day="inviteBudgetResetDay"
      :role-options="ROLE_OPTIONS"
      :role-label="roleLabel"
      :available-models="availableModels"
      :normalized-budget="normalizedInviteBudget"
      :invite-url="inviteUrl"
      :error="inviteError"
      :email-error="inviteEmailError"
      :is-inviting="isInviting"
      @submit="createInvitation"
      @copy="copyInviteUrl"
    />

    <TeamEmailSheet
      v-model:open="showEmailDialog"
      v-model:email="emailAddress"
      :member="emailMember"
      :error="emailError"
      :is-saving="isSavingEmail"
      @save="saveMemberEmail"
    />

    <TeamRenameSheet
      v-model:open="showRenameDialog"
      v-model:username="renameUsername"
      :member="renamingMember"
      :error="renameError"
      :is-saving="isRenaming"
      @save="handleRename"
    />

    <TeamResetPasswordSheet
      v-model:open="showResetDialog"
      v-model:password="resetPassword"
      v-model:confirm-password="resetConfirmPassword"
      :member="resettingMember"
      :error="resetError"
      :is-saving="isResetting"
      @save="handleReset"
    />

    <TeamModelsSheet
      v-model:open="showModelsDialog"
      v-model:models="memberModels"
      :member="editingMember"
      :available-models="availableModels"
      :is-saving="isSavingModels"
      @save="saveMemberModels"
    />

    <TeamBudgetSheet
      v-model:open="showBudgetDialog"
      v-model:budget-usd="budgetUsd"
      v-model:budget-period="budgetPeriod"
      v-model:budget-reset-day="budgetResetDay"
      :member="budgetMember"
      :normalized-budget-usd="normalizedBudgetUsd"
      :is-saving="isSavingBudget"
      :is-resetting="isResettingBudget"
      @save="saveMemberBudget"
      @reset="resetMemberBudgetWindow"
    />

    <TeamRateLimitSheet
      v-model:open="showRateLimitDialog"
      v-model:rate-limit-rpm="rateLimitRpm"
      :member="rateLimitMember"
      :is-saving="isSavingRateLimit"
      @save="saveMemberRateLimit"
    />

    <!-- Delete Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showDeleteDialog"
      :title="t('team.deleteMember')"
      :description="
        deletingMember
          ? t(deletingMember.role === 'admin' ? 'team.deleteAdminConfirm' : 'team.deleteConfirm', {
              username: deletingMember.username,
            })
          : ''
      "
      :confirm-text="t('team.deleteMember')"
      variant="destructive"
      :loading="isDeleting"
      @confirm="handleDelete"
    />

    <!-- Role Change Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showRoleDialog"
      :title="t('team.changeRole')"
      :description="
        roleTarget
          ? t('team.changeRoleConfirm', {
              username: roleTarget.username,
              role: roleLabel(roleNewValue),
            })
          : ''
      "
      :confirm-text="t('team.changeRole')"
      variant="default"
      :loading="isUpdatingRole"
      @confirm="handleRoleChange"
    />

    <!-- Deactivate Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showDeactivateDialog"
      :title="t('team.deactivateMember')"
      :description="
        togglingMember ? t('team.deactivateConfirm', { username: togglingMember.username }) : ''
      "
      :confirm-text="t('team.deactivateMember')"
      variant="destructive"
      :loading="isTogglingActive"
      @confirm="handleSetActive(false)"
    />

    <!-- Reactivate Confirmation Dialog -->
    <ConfirmDialog
      v-model:open="showReactivateDialog"
      :title="t('team.reactivateMember')"
      :description="
        togglingMember ? t('team.reactivateConfirm', { username: togglingMember.username }) : ''
      "
      :confirm-text="t('team.reactivateMember')"
      variant="default"
      :loading="isTogglingActive"
      @confirm="handleSetActive(true)"
    />

    <!-- Member factor recovery (reset TOTP / revoke passkeys) -->
    <ConfirmDialog
      :open="!!securityAction"
      :title="securityDialogTitle"
      :description="securityDialogDescription"
      :confirm-text="securityAction === '2fa' ? t('team.resetTwoFactor') : t('team.revokePasskeys')"
      :loading="isSecurityActionRunning"
      @update:open="(open) => !open && (securityAction = null)"
      @confirm="runSecurityAction"
      @cancel="securityAction = null"
    />
  </AppLayout>
</template>
