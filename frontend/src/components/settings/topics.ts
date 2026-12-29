export const topicGroups = [
  {
    label: "nav.general",
    topics: [
      { id: "server", label: "settings.serverLogs" },
      { id: "webSearch", label: "settings.webSearch" },
      { id: "mcpSecurity", label: "mcpSecurity.title" },
      { id: "about", label: "about.title" },
    ],
  },
  {
    label: "settings.groupRouting",
    topics: [
      { id: "requestPolicy", label: "requestPolicy.title" },
      { id: "smartRouting", label: "smartRouting.title" },
      { id: "providerSelection", label: "providerSelection.title" },
    ],
  },
  {
    label: "settings.groupResilience",
    topics: [
      { id: "retryFallback", label: "resilience.title" },
      { id: "circuitBreaker", label: "circuitBreaker.title" },
      { id: "keepalive", label: "keepalive.title" },
    ],
  },
  {
    label: "settings.groupAccess",
    topics: [
      { id: "security", label: "security.title" },
      { id: "rateLimits", label: "rateLimits.title" },
      { id: "cors", label: "cors.title" },
    ],
  },
] as const;

export type SettingsTopic = (typeof topicGroups)[number]["topics"][number];
export const topics = topicGroups.flatMap<SettingsTopic>((group) => group.topics);

export function resolveTopic(hash: string, tab: unknown): SettingsTopic {
  // A fragment or explicit topic id takes precedence over the legacy General/Advanced tabs.
  return (
    topics.find((topic) => `#${topic.id}` === hash) ??
    topics.find((topic) => topic.id === tab) ??
    (tab === "advanced" ? topicGroups[1].topics[0] : topicGroups[0].topics[0])
  );
}
