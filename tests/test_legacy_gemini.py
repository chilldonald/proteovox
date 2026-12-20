"""Six original unit tests reconstructed from the legacy test_gemini bytecode."""

import unittest
from unittest.mock import call, patch

from google.genai._interactions_errors import APIStatusError

from proteovox.config import GenerationConfig
from proteovox.providers.gemini import GeminiProvider
from tests.test_gemini import MODEL, delta, response, status_error, usage


class TestErrorHandling(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("proteovox.providers.gemini.load_dotenv"))
        self.enterContext(patch("proteovox.providers.gemini.genai.Client"))
        self.sleep = self.enterContext(patch("proteovox.providers.gemini.time.sleep"))
        self.provider = GeminiProvider(MODEL)
        self.config = GenerationConfig()
        self.create = self.provider.client.interactions.create

    def make_response(self):
        # The installed SDK requires a status; the original fixture omitted it.
        return response("test-interaction-id", text="Hello!", token_usage=usage(10, 5, 15))

    def test_retry_success(self):
        self.create.side_effect = [status_error(503), status_error(503), self.make_response()]
        result = self.provider.generate("Hello", self.config)
        self.assertEqual(result, "Hello!")
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(self.provider.request_count, 1)

    def test_non_retryable_error(self):
        self.create.side_effect = status_error(400)
        with self.assertRaises(APIStatusError):
            self.provider.generate("Hello", self.config)
        self.assertEqual(self.create.call_count, 1)
        self.sleep.assert_not_called()

    def test_retry_exhausted(self):
        self.create.side_effect = status_error(503)
        with self.assertRaises(APIStatusError):
            self.provider.generate("Hello", self.config)
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])

    def test_streaming_failure(self):
        def broken_stream():
            yield delta("Partial response")
            raise status_error(503)

        self.create.return_value = broken_stream()
        stream = self.provider.stream("Hello", self.config)
        self.assertEqual(next(stream), "Partial response")
        with self.assertRaises(APIStatusError):
            next(stream)
        self.assertEqual(self.create.call_count, 1)
        self.assertEqual(self.provider.request_count, 0)
        self.sleep.assert_not_called()

    def test_session_state_preservation(self):
        self.create.return_value = self.make_response()
        self.provider.generate("Hello", self.config)
        previous_id = self.provider.previous_interaction_id
        previous_stats = self.provider.get_session_stats()
        self.create.side_effect = status_error(503)
        with self.assertRaises(APIStatusError):
            self.provider.generate("Hello again", self.config)
        self.assertEqual(self.provider.previous_interaction_id, previous_id)
        self.assertEqual(self.provider.get_session_stats(), previous_stats)
        self.assertEqual(self.provider.get_token_usage(), {})

    def test_incomplete_stream(self):
        self.create.return_value = iter([])
        with self.assertRaises(RuntimeError):
            list(self.provider.stream("Hello", self.config))
        self.assertEqual(self.provider.request_count, 0)
        self.assertIsNone(self.provider.previous_interaction_id)
