"""Tests for OpenRouter's System One support."""

from typing import Any

import pytest

from llm_proxy.models.systemone import InternalSystemOneRequest
from llm_proxy.providers.openrouter.adapter import OpenRouterAdapter

QUESTION = {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Payments"}}


def _request(**extra: Any) -> InternalSystemOneRequest:
    return InternalSystemOneRequest(
        model="typesafe/jev-1.13",
        state={"ticket": "checkout blank screen"},
        questions={"team": QUESTION},
        extra=dict(extra),
    )


@pytest.fixture
def adapter() -> OpenRouterAdapter:
    return OpenRouterAdapter(api_key="sk-or-test")


class TestOpenRouterSystemOne:
    def test_endpoint_url(self, adapter):
        assert adapter._systemone_url(_request()) == "https://openrouter.ai/api/v1/systemone"

    def test_decisions_endpoint_uses_the_graduated_decisions_route(self, adapter):
        """``/v1/decisions`` uses OpenRouter's Decisions route for this envelope.

        OpenRouter serves the System One envelope on ``/api/v1/decisions`` (the
        former alpha route remains reachable through an override).
        """
        assert adapter._systemone_decisions_url(_request()) == (
            "https://openrouter.ai/api/v1/decisions"
        )

    def test_the_route_is_overridable_without_moving_systemone(self):
        """The Decisions override sits outside ``/api/v1`` and moves one endpoint only."""
        adapter = OpenRouterAdapter(
            api_key="sk-or-test",
            endpoint_base_urls={"decisions": "https://openrouter.ai/api/alpha/decisions"},
        )
        assert adapter._systemone_decisions_url(_request()) == (
            "https://openrouter.ai/api/alpha/decisions"
        )
        assert adapter._systemone_url(_request()) == "https://openrouter.ai/api/v1/systemone"

    def test_client_assets_survive_the_field_policy(self, adapter):
        # OpenRouter documents TypeSafe's assets map on both evaluation routes.
        assets = {"p": {"format": "jpg", "data_base64": "/9j/4AAQ"}}
        outbound = adapter._build_outbound_body(_request(assets=assets), request_type="systemone")
        assert outbound.json_body["assets"] == assets

    def test_body_forwards_openrouter_only_fields(self, adapter):
        outbound = adapter._build_outbound_body(
            _request(
                provider={"order": ["TypeSafe"]},
                session_id="s1",
                trace={"trace_id": "t1"},
                user="u1",
            ),
            request_type="systemone",
        )
        assert outbound.json_body == {
            "model": "typesafe/jev-1.13",
            "state": {"ticket": "checkout blank screen"},
            "questions": {"team": QUESTION},
            "provider": {"order": ["TypeSafe"]},
            "session_id": "s1",
            "trace": {"trace_id": "t1"},
            "user": "u1",
        }

    async def test_systemone_posts_and_extracts_cost(self, adapter, mock_response_cls, monkeypatch):
        captured: dict[str, Any] = {}

        async def mock_post(url, **kwargs):
            captured["url"] = url
            captured["json"] = kwargs["json"]
            response = mock_response_cls(
                json_data={
                    "answers": {"team": {"type": "choice", "choice": "billing"}},
                    "id": "gen-dec-1",
                    "model": "typesafe/jev-1.13-20260917",
                    "provider": "TypeSafe",
                    "usage": {"cost": 0.00002, "input_tokens": 476, "output_tokens": 70},
                }
            )
            response.headers = {"x-ratelimit-remaining": "10"}
            return response

        client = await adapter._get_client()
        monkeypatch.setattr(client, "post", mock_post)

        result = await adapter.systemone(_request(session_id="s1"))

        assert captured["url"] == "https://openrouter.ai/api/v1/systemone"
        assert captured["json"]["session_id"] == "s1"
        assert result.id == "gen-dec-1"
        assert result.provider == "TypeSafe"
        assert result.provider_info["openrouter_cost"] == 0.00002
        assert result.provider_info["_rate_limit_headers"] == {"x-ratelimit-remaining": "10"}

    async def test_annotations_are_preserved_from_response(
        self, adapter, mock_response_cls, monkeypatch
    ):
        annotations = [
            {
                "type": "url_citation",
                "url_citation": {"url": "https://example.com", "title": "src"},
            }
        ]

        async def mock_post(url, **kwargs):
            response = mock_response_cls(
                json_data={
                    "model": "typesafe/jev-1.13",
                    "answers": {"team": {"type": "choice", "choice": "billing", "confidence": 0.9}},
                    "annotations": annotations,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            )
            response.headers = {}
            return response

        client = await adapter._get_client()
        monkeypatch.setattr(client, "post", mock_post)
        result = await adapter.systemone(_request())
        assert result.provider_info["systemone_annotations"] == annotations

    def test_multi_choice_question_is_forwarded_verbatim(self, adapter):
        question = {
            "type": "multi_choice",
            "instructions": "Select all.",
            "criteria": {"a": "A", "b": "B"},
        }
        outbound = adapter._build_outbound_body(
            InternalSystemOneRequest(
                model="microsoft/decision-1.1",
                state="x",
                questions={"tags": question},
            ),
            request_type="systemone",
        )
        assert outbound.json_body["questions"]["tags"] == question
