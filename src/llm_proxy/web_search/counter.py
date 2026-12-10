"""Per-attempt web search counter shared by the streaming and retry paths."""

from dataclasses import dataclass


@dataclass
class SearchCounter:
    """Web searches charged against ``max_uses`` for one upstream attempt.

    One instance travels through every continuation turn of the attempt, so the
    budget covers the attempt instead of restarting on each turn. A search is
    charged when it starts, because the use it spends is gone even if the
    provider then fails; billable searches are counted separately, from
    ``WebSearchExecutionResult.web_search_count``.
    """

    attempts: int = 0

    def charge(self) -> int:
        """Count one started search and return the new attempt total."""
        self.attempts += 1
        return self.attempts
