"""Gemini API client version (#7472).

google-genai 3.x defaults the Gemini Developer API to ``v1``, which does not
serve ``cachedContents``, so every context-cache create 404s and the call falls
back to an uncached request. The client must target ``v1beta`` (the 2.x
default) unless the user picked a version with ``GOOGLE_GENAI_API_VERSION``.
"""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("google.genai")


def _client_kwargs() -> dict:
    with patch("hindsight_api.engine.providers.gemini_llm.genai.Client") as mock_client_cls:
        mock_client_cls.return_value = MagicMock()
        from hindsight_api.engine.providers.gemini_llm import GeminiLLM

        GeminiLLM(provider="gemini", api_key="fake-api-key", base_url="", model="gemini-2.5-flash")
        mock_client_cls.assert_called_once()
        return mock_client_cls.call_args.kwargs


def test_gemini_client_targets_v1beta_for_context_cache(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)

    kwargs = _client_kwargs()

    assert kwargs["api_key"] == "fake-api-key"
    assert kwargs["http_options"].api_version == "v1beta"


def test_gemini_client_keeps_user_chosen_api_version(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")

    kwargs = _client_kwargs()

    assert kwargs.get("http_options") is None
