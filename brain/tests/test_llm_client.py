"""
Tests for brain.llm.client.SmolLM2Client.

These test the client's mechanical behavior (loading, response shape,
token counts, max_new_tokens, etc.) rather than the content quality
of SmolLM2-360M's outputs. SmolLM2-360M is too small to give reliable
factual answers, but it's perfectly fine for testing the client API.

Tests are skipped if transformers / torch isn't installed (so CI on
minimal environments doesn't fail).
"""

import pytest

# Skip the whole module if torch/transformers aren't available
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from brain.llm.client import LocalLLMClient, ChatResponse


# Module-level client — model loads once, tests reuse it.
# Loading takes ~2s; running 10 tests with fresh load each would be slow.
_shared_client = None


def get_client():
    global _shared_client
    if _shared_client is None:
        _shared_client = LocalLLMClient(max_new_tokens=20)
    return _shared_client


class TestClientLifecycle:
    def test_import_does_not_load(self):
        """Constructing a client doesn't load the model."""
        client = LocalLLMClient()
        assert not client.is_loaded()

    def test_chat_loads_model(self):
        """First chat() call loads the model."""
        client = get_client()
        client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert client.is_loaded()

    def test_subsequent_calls_reuse_model(self):
        """Second chat() call is fast because model is already loaded."""
        client = get_client()
        # Warm up
        client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        # Second call should not reload
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert isinstance(r, ChatResponse)


class TestChatResponse:
    def test_returns_chat_response(self):
        client = get_client()
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert isinstance(r, ChatResponse)

    def test_response_has_text(self):
        client = get_client()
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert isinstance(r.text, str)
        # Don't assert content — SmolLM2-360M is unreliable

    def test_response_has_token_counts(self):
        client = get_client()
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert r.tokens_in > 0
        assert r.tokens_out > 0
        assert r.tokens_out <= 5  # capped by max_new_tokens

    def test_response_has_elapsed_time(self):
        client = get_client()
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=5)
        assert r.elapsed_s >= 0
        assert r.elapsed_s < 30  # generous upper bound for 5 tokens on CPU


class TestMaxNewTokens:
    def test_max_new_tokens_caps_output(self):
        client = get_client()
        r = client.chat(
            [{"role": "user", "content": "Tell me a long story."}],
            max_new_tokens=3,
        )
        assert r.tokens_out <= 3

    def test_max_new_tokens_defaults_from_constructor(self):
        client = LocalLLMClient(max_new_tokens=4)
        r = client.chat([{"role": "user", "content": "Tell me a long story."}])
        assert r.tokens_out <= 4


class TestMessageHandling:
    def test_system_and_user_messages(self):
        client = get_client()
        r = client.chat(
            [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Hello."},
            ],
            max_new_tokens=5,
        )
        assert isinstance(r, ChatResponse)

    def test_multi_turn_conversation(self):
        client = get_client()
        r = client.chat(
            [
                {"role": "user", "content": "Hi."},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How are you?"},
            ],
            max_new_tokens=5,
        )
        assert isinstance(r, ChatResponse)


class TestRepr:
    def test_response_repr_includes_key_fields(self):
        client = get_client()
        r = client.chat([{"role": "user", "content": "hi"}], max_new_tokens=3)
        s = repr(r)
        assert "ChatResponse" in s
        assert "tokens_in" in s
        assert "elapsed" in s
