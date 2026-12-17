"""Installed SDK contracts over a mocked HTTP transport; no provider connections."""

import importlib.util
import json
import unittest
from unittest.mock import patch

from ._test_storage import configure_test_storage

configure_test_storage()

from .config import EngineConfig
from .rewriter import _call_openai, _call_anthropic


class TestInstalledSDKProfiles(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("openai"), "Install the openai profile to check its SDK")
    def test_openai_sdk_deserializes_completion_and_binds_selected_model_and_usage(self):
        import httpx2 as httpx
        captured = []

        def response(request, **kwargs):
            captured.append(json.loads(request.content))
            return httpx.Response(200, request=request, json={"id": "synthetic", "object": "chat.completion", "created": 0,
                "model": "synthetic-model", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Grounded synthetic CV content"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}})

        cfg = EngineConfig(llm_provider="openai", openai_api_key="synthetic-key", openai_model="synthetic-model")
        with patch("httpx2.Client.send", side_effect=response):
            completion = _call_openai("system", "synthetic candidate", cfg)
        self.assertEqual(completion.content, "Grounded synthetic CV content")
        self.assertEqual(completion.usage_info["total_tokens"], 20)
        self.assertEqual(captured[0]["model"], "synthetic-model")
        self.assertIn("max_completion_tokens", captured[0])

    @unittest.skipUnless(importlib.util.find_spec("anthropic"), "Install the claude profile to check its SDK")
    def test_claude_sdk_deserializes_text_and_preserves_truncation_status(self):
        import httpx2 as httpx

        def response(request, **kwargs):
            return httpx.Response(200, request=request, json={"id": "synthetic", "type": "message", "role": "assistant",
                "model": "synthetic-model", "content": [{"type": "text", "text": "Synthetic truncated text"}],
                "stop_reason": "max_tokens", "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 8}})

        cfg = EngineConfig(llm_provider="claude", anthropic_api_key="synthetic-key", anthropic_model="synthetic-model")
        with patch("httpx2.Client.send", side_effect=response):
            completion = _call_anthropic("system", "synthetic candidate", cfg)
        self.assertTrue(completion.is_truncated)
        self.assertEqual(completion.content, "Synthetic truncated text")
        self.assertEqual(completion.usage_info["prompt_tokens"], 12)
