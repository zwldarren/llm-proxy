"""Config wiring tests for semantic thresholds and local classification."""

import pytest

from llm_proxy.routing.api import classify


def test_semantic_min_confidence_gates_vote_but_keeps_continuous_signals():
    messages = [{"role": "user", "content": "What year was the Eiffel Tower built?"}]
    default = classify(messages, None)
    assert default.v2.local_vote is not None
    strict = classify(messages, None, semantic_min_confidence=1.0)
    assert strict.v2.local_vote is None
    assert strict.v2.task_type == default.v2.task_type
    assert strict.v2.escalation_prob == pytest.approx(default.v2.escalation_prob)
