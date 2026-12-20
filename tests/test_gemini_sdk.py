"""Exercise the installed SDK's HTTP and SSE parsing through an in-memory transport."""

import json
import unittest
from unittest.mock import Mock, call, patch

import httpx2
from google import genai
from google.genai import types
from google.genai._interactions_errors import APIStatusError

from proteovox.config import GenerationConfig
from proteovox.providers.gemini import GeminiProvider
from tests.test_gemini import MODEL


DEFAULT_USAGE = {"total_input_tokens": 5, "total_output_tokens": 2, "total_tokens": 7}


def interaction_reply(interaction_id="first", *, token_usage=DEFAULT_USAGE, status="completed"):
    payload = {
        "id": interaction_id,
        "status": status,
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Ответ"}]}],
    }
    if token_usage is not None:
        payload["usage"] = token_usage
    if status == "failed":
        payload["errors"] = [{"code": "INTERNAL", "message": "offline failure"}]
    return httpx2.Response(200, json=payload)


def sse_reply(*events):
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def text_event(text):
    return {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": text}}


def completion_event(interaction_id="streamed", *, token_usage=DEFAULT_USAGE, status="completed"):
    interaction = {"id": interaction_id, "status": status}
    if token_usage is not None:
        interaction["usage"] = token_usage
    return {"event_type": "interaction.completed", "interaction": interaction}


def http_error(code):
    return httpx2.Response(code, json={"error": {"code": code, "message": "offline HTTP error"}})


class TestGeminiSdkIntegration(unittest.TestCase):
    def setUp(self):
        # The real SDK receives a dummy credential, a non-Gemini base URL, and an
        # in-memory HTTP transport. Any unexpected socket connection fails the test.
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.socket.connect_ex", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("DNS blocked")))
        self.enterContext(patch("proteovox.providers.gemini.load_dotenv"))
        self.handler = Mock()
        self.real_client = genai.Client
        self.client_factory = self.enterContext(patch(
            "proteovox.providers.gemini.genai.Client", side_effect=self.create_offline_client,
        ))
        self.sleep = self.enterContext(patch("proteovox.providers.gemini.time.sleep"))
        self.provider = GeminiProvider(MODEL)
        self.config = GenerationConfig(temperature=1.1, top_p=0.4, max_output_tokens=50)

    def create_offline_client(self, *, http_options=None):
        transport = httpx2.MockTransport(self.handler)
        http = self.enterContext(httpx2.Client(transport=transport))
        # Preserve whatever retry policy the production provider passes to the SDK.
        options = (http_options or types.HttpOptions()).model_copy(update={
            "base_url": "https://proteovox.invalid", "httpx_client": http,
        })
        return self.enterContext(self.real_client(
            enterprise=False, api_key="offline-test-placeholder", http_options=options,
        ))

    def request_body(self, index=-1):
        return json.loads(self.handler.call_args_list[index].args[0].content)

    def test_sdk_serializes_generation_config_and_context(self):
        self.handler.side_effect = [interaction_reply("one"), interaction_reply("two")]
        self.assertEqual(self.provider.generate("Привет", self.config), "Ответ")
        self.assertEqual(self.provider.generate("Продолжай", self.config), "Ответ")
        body = self.request_body(0)
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["input"], "Привет")
        self.assertEqual(body["generation_config"], {
            "temperature": 1.1, "top_p": 0.4, "max_output_tokens": 50,
        })
        self.assertNotIn("previous_interaction_id", body)
        self.assertNotIn("stream", body["generation_config"])
        self.assertEqual(self.request_body(1)["previous_interaction_id"], "one")
        request = self.handler.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertTrue(request.url.path.endswith("/interactions"))
        self.assertEqual(self.provider.previous_interaction_id, "two")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 2, "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
        })

    def test_sdk_parses_streamed_sse_events(self):
        self.handler.return_value = sse_reply(text_event("При"), text_event("вет"), completion_event())
        self.assertEqual(list(self.provider.stream("prompt", self.config)), ["При", "вет"])
        self.assertTrue(self.request_body()["stream"])
        self.assertEqual(self.provider.previous_interaction_id, "streamed")
        self.assertEqual(self.provider.get_session_stats()["total_tokens"], 7)

    def test_sdk_http_model_listing(self):
        self.handler.return_value = httpx2.Response(200, json={"models": [{"name": f"models/{MODEL}"}]})
        self.assertEqual(self.provider.list_models(), [MODEL])
        request = self.handler.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertTrue(request.url.path.endswith("/models"))

    def test_sdk_retryable_http_error_reaches_provider(self):
        self.handler.side_effect = [http_error(503), http_error(429), interaction_reply()]
        self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
        self.assertEqual(self.handler.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(self.provider.get_session_stats()["requests"], 1)

    def test_default_sdk_retries_respect_three_attempt_limit(self):
        self.handler.side_effect = lambda request: http_error(503)
        with self.assertRaises(APIStatusError) as error:
            self.provider.generate("prompt", self.config)
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(self.handler.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(self.provider.get_session_stats()["requests"], 0)

    def test_sdk_stream_503_has_only_one_http_attempt(self):
        self.handler.side_effect = lambda request: http_error(503)
        with self.assertRaises(APIStatusError) as error:
            list(self.provider.stream("prompt", self.config))
        self.assertEqual(error.exception.status_code, 503)
        self.handler.assert_called_once()
        self.sleep.assert_not_called()
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        })

    def test_sdk_transport_connection_error_reaches_provider(self):
        self.handler.side_effect = [httpx2.ConnectError("offline connection"), interaction_reply()]
        self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
        self.assertEqual(self.handler.call_count, 2)
        self.sleep.assert_called_once_with(1)
        self.assertEqual(self.provider.get_session_stats()["requests"], 1)

    def test_sdk_non_retryable_http_error_reaches_provider(self):
        self.handler.return_value = http_error(401)
        with self.assertRaises(APIStatusError) as error:
            self.provider.generate("prompt", self.config)
        self.assertEqual(error.exception.status_code, 401)
        self.handler.assert_called_once()
        self.sleep.assert_not_called()
        self.assertEqual(self.provider.get_session_stats()["requests"], 0)

    def test_generate_without_usage_still_counts_successful_request(self):
        self.handler.return_value = interaction_reply(token_usage=None)
        self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
        self.assertEqual(self.provider.previous_interaction_id, "first")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 1, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        })
        self.assertEqual(self.provider.get_token_usage(), {})

    def test_stream_without_usage_still_counts_successful_request(self):
        self.handler.return_value = sse_reply(text_event("ok"), completion_event(token_usage=None))
        self.assertEqual(list(self.provider.stream("prompt", self.config)), ["ok"])
        self.assertEqual(self.provider.previous_interaction_id, "streamed")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 1, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        })
        self.assertEqual(self.provider.get_token_usage(), {})

    def test_generate_with_partial_usage_preserves_success_and_known_tokens(self):
        self.handler.return_value = interaction_reply(token_usage={"total_input_tokens": 5})
        self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
        self.assertEqual(self.provider.previous_interaction_id, "first")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 1, "input_tokens": 5, "output_tokens": 0, "total_tokens": 0,
        })
        self.assertEqual(self.provider.get_token_usage(), {
            "input_tokens": 5, "output_tokens": 0, "total_tokens": 0,
        })

    def test_stream_with_partial_usage_preserves_success_and_known_tokens(self):
        self.handler.return_value = sse_reply(text_event("ok"), completion_event(token_usage={"total_input_tokens": 5}))
        self.assertEqual(list(self.provider.stream("prompt", self.config)), ["ok"])
        self.assertEqual(self.provider.previous_interaction_id, "streamed")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 1, "input_tokens": 5, "output_tokens": 0, "total_tokens": 0,
        })
        self.assertEqual(self.provider.get_token_usage(), {
            "input_tokens": 5, "output_tokens": 0, "total_tokens": 0,
        })

    def test_session_totals_remain_consistent_with_partial_and_missing_usage(self):
        self.handler.side_effect = [
            interaction_reply("one"),
            interaction_reply("two", token_usage={"total_output_tokens": 3}),
            interaction_reply("three", token_usage=None),
        ]
        for prompt in ("one", "two", "three"):
            self.assertEqual(self.provider.generate(prompt, self.config), "Ответ")
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": 3, "input_tokens": 5, "output_tokens": 5, "total_tokens": 7,
        })
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assertEqual(self.provider.previous_interaction_id, "three")
        self.assertEqual([self.request_body(i).get("previous_interaction_id") for i in range(3)],
                         [None, "one", "two"])

    def test_failed_interaction_does_not_replace_valid_context(self):
        self.handler.side_effect = [interaction_reply("old"), interaction_reply("failed", status="failed")]
        self.provider.generate("first", self.config)
        before = self.provider.get_session_stats()
        with self.assertRaisesRegex(Exception, "offline failure|failed"):
            self.provider.generate("failed", self.config)
        self.assertEqual(self.provider.previous_interaction_id, "old")
        self.assertEqual(self.provider.get_session_stats(), before)

    def test_failed_stream_completion_does_not_replace_valid_context(self):
        self.handler.side_effect = [interaction_reply("old"), sse_reply(completion_event("failed", status="failed"))]
        self.provider.generate("first", self.config)
        before = self.provider.get_session_stats()
        with self.assertRaisesRegex(Exception, "failed"):
            list(self.provider.stream("failed", self.config))
        self.assertEqual(self.provider.previous_interaction_id, "old")
        self.assertEqual(self.provider.get_session_stats(), before)

    def test_stream_error_event_preserves_specific_api_message(self):
        self.handler.return_value = sse_reply({
            "event_type": "error", "error": {"code": "INTERNAL", "message": "offline failure"},
        })
        with self.assertRaisesRegex(Exception, "offline failure"):
            list(self.provider.stream("prompt", self.config))
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assertEqual(self.provider.get_session_stats()["requests"], 0)
