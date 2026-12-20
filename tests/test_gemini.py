import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from google.genai import types
from google.genai._interactions_errors import APIConnectionError, APIStatusError

from proteovox.config import GenerationConfig
from proteovox.providers.base import BaseProvider
from proteovox.providers.gemini import GeminiProvider


MODEL = "gemini-3.5-flash-lite"


def usage(input_tokens=4, output_tokens=2, total_tokens=6):
    return SimpleNamespace(total_input_tokens=input_tokens,
                           total_output_tokens=output_tokens,
                           total_tokens=total_tokens)


def response(interaction_id="first", text="Ответ", token_usage=None):
    return SimpleNamespace(id=interaction_id, output_text=text, status="completed",
                           usage=token_usage if token_usage is not None else usage())


def delta(text):
    return SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text=text))


def completed(interaction_id="streamed", token_usage=None):
    return SimpleNamespace(event_type="interaction.completed",
                           interaction=response(interaction_id, token_usage=token_usage))


def status_error(code):
    http_response = Mock(status_code=code, headers={}, request=Mock())
    return APIStatusError(f"HTTP {code}", response=http_response, body=None)


def connection_error():
    return APIConnectionError(request=Mock())


class TestGeminiProvider(unittest.TestCase):
    def setUp(self):
        self.dotenv = self.enterContext(patch("proteovox.providers.gemini.load_dotenv"))
        self.client_factory = self.enterContext(patch("proteovox.providers.gemini.genai.Client"))
        self.sleep = self.enterContext(patch("proteovox.providers.gemini.time.sleep"))
        self.provider = GeminiProvider(MODEL)
        self.client = self.client_factory.return_value
        self.create = self.client.interactions.create
        self.config = GenerationConfig(temperature=1.2, top_p=0.5, max_output_tokens=200)
        self.payload = {"temperature": 1.2, "top_p": 0.5, "max_output_tokens": 200}

    def assert_stats(self, requests, input_tokens, output_tokens, total_tokens):
        self.assertEqual(self.provider.get_session_stats(), {
            "requests": requests, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "total_tokens": total_tokens,
        })

    def test_provider_implements_base_contract(self):
        self.assertIsInstance(self.provider, BaseProvider)
        with self.assertRaises(TypeError):
            BaseProvider("base", MODEL)

    def test_initial_state(self):
        self.dotenv.assert_called_once_with()
        self.client_factory.assert_called_once_with(
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.assertEqual(self.provider.name, "gemini")
        self.assertEqual(self.provider.model, MODEL)
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assert_stats(0, 0, 0, 0)

    def test_generate_sends_config_and_returns_unicode_text(self):
        self.config.stream = False
        self.create.return_value = response()
        self.assertEqual(self.provider.generate("Привет", self.config), "Ответ")
        self.create.assert_called_once_with(previous_interaction_id=None, model=MODEL,
                                            input="Привет", generation_config=self.payload)
        self.assertEqual(self.provider.previous_interaction_id, "first")
        self.assertEqual(self.provider.get_token_usage(), {
            "input_tokens": 4, "output_tokens": 2, "total_tokens": 6,
        })
        self.assert_stats(1, 4, 2, 6)

    def test_stream_yields_ordered_chunks_and_ignores_non_text(self):
        self.create.return_value = iter([
            SimpleNamespace(event_type="interaction.created"), delta("При"),
            SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="image")),
            delta("вет"), completed(),
        ])
        self.assertEqual(list(self.provider.stream("Привет", self.config)), ["При", "вет"])
        self.create.assert_called_once_with(previous_interaction_id=None, model=MODEL,
                                            input="Привет", generation_config=self.payload, stream=True)
        self.assertEqual(self.provider.previous_interaction_id, "streamed")
        self.assert_stats(1, 4, 2, 6)

    def test_stream_does_not_commit_before_completion(self):
        self.create.return_value = iter([delta("a"), delta("b"), completed()])
        stream = self.provider.stream("prompt", self.config)
        self.assertEqual(next(stream), "a")
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assert_stats(0, 0, 0, 0)
        self.assertEqual(list(stream), ["b"])
        self.assertEqual(self.provider.previous_interaction_id, "streamed")
        self.assert_stats(1, 4, 2, 6)

    def test_context_survives_switch_between_generation_modes(self):
        self.create.side_effect = [response("one"), iter([delta("b"), completed("two")]),
                                   response("three")]
        self.provider.generate("A", self.config)
        list(self.provider.stream("B", self.config))
        self.provider.generate("C", self.config)
        self.assertEqual([item.kwargs["previous_interaction_id"] for item in self.create.call_args_list],
                         [None, "one", "two"])
        self.assertEqual(self.provider.previous_interaction_id, "three")

    def test_context_isolated_between_provider_instances(self):
        self.create.return_value = response()
        self.provider.generate("first conversation", self.config)
        other = GeminiProvider(MODEL)
        other.generate("other conversation", self.config)
        self.assertIsNone(self.create.call_args.kwargs["previous_interaction_id"])
        self.assertEqual(other.get_session_stats()["requests"], 1)
        self.assertEqual(self.provider.get_session_stats()["requests"], 1)

    def test_session_totals_and_last_usage_are_distinct(self):
        self.create.side_effect = [response(token_usage=usage(1, 3, 5)),
                                   iter([completed(token_usage=usage(7, 2, 11))])]
        self.provider.generate("A", self.config)
        list(self.provider.stream("B", self.config))
        self.assert_stats(2, 8, 5, 16)
        self.assertEqual(self.provider.get_token_usage(), {
            "input_tokens": 7, "output_tokens": 2, "total_tokens": 11,
        })

    def test_zero_usage_is_valid(self):
        self.create.return_value = response(token_usage=usage(0, 0, 0))
        self.provider.generate("prompt", self.config)
        self.assert_stats(1, 0, 0, 0)

    def test_stats_snapshot_cannot_mutate_session(self):
        self.provider.get_session_stats()["requests"] = 999
        self.assert_stats(0, 0, 0, 0)

    def test_reset_clears_usage_and_context_and_preserves_model(self):
        self.create.return_value = response()
        self.provider.generate("before", self.config)
        self.provider.reset()
        self.provider.reset()
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assert_stats(0, 0, 0, 0)
        self.assertEqual(self.provider.model, MODEL)
        self.assertIs(self.provider.client, self.client)
        self.provider.generate("after", self.config)
        self.assertIsNone(self.create.call_args.kwargs["previous_interaction_id"])
        self.assert_stats(1, 4, 2, 6)

    def test_list_models_normalizes_names(self):
        self.client.models.list.return_value = iter([
            SimpleNamespace(name="models/gemini-test"), SimpleNamespace(name="another"),
            SimpleNamespace(name=None), SimpleNamespace(name=""),
        ])
        self.assertEqual(self.provider.list_models(), ["gemini-test", "another"])
        self.client.models.list.assert_called_once_with()

    def test_list_models_propagates_api_error(self):
        self.client.models.list.side_effect = status_error(403)
        with self.assertRaises(APIStatusError):
            self.provider.list_models()

    def test_retryable_http_statuses_retry_then_succeed(self):
        for code in (429, 500, 502, 503, 504):
            with self.subTest(code=code):
                self.provider.reset()
                self.create.reset_mock()
                self.sleep.reset_mock()
                self.create.side_effect = [status_error(code), response()]
                self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
                self.assertEqual(self.create.call_count, 2)
                self.sleep.assert_called_once_with(1)
                self.assert_stats(1, 4, 2, 6)

    def test_connection_errors_use_exponential_backoff(self):
        self.create.side_effect = [connection_error(), connection_error(), response()]
        self.assertEqual(self.provider.generate("prompt", self.config), "Ответ")
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assert_stats(1, 4, 2, 6)

    def test_non_retryable_http_statuses_fail_immediately(self):
        for code in (400, 401, 403, 404, 422):
            with self.subTest(code=code):
                self.create.reset_mock()
                self.create.side_effect = status_error(code)
                with self.assertRaises(APIStatusError) as error:
                    self.provider.generate("prompt", self.config)
                self.assertEqual(error.exception.status_code, code)
                self.assertEqual(self.create.call_count, 1)
                self.sleep.assert_not_called()
                self.assert_stats(0, 0, 0, 0)

    def test_retry_limit_and_state_after_exhaustion(self):
        self.create.side_effect = [response(), status_error(503), status_error(503), status_error(503)]
        self.provider.generate("first", self.config)
        with self.assertRaises(APIStatusError):
            self.provider.generate("second", self.config)
        self.assertEqual(self.create.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(self.provider.previous_interaction_id, "first")
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assert_stats(1, 4, 2, 6)
        self.assertEqual([item.kwargs["previous_interaction_id"] for item in self.create.call_args_list[1:]],
                         ["first", "first", "first"])

    def test_unknown_exception_is_not_retried(self):
        self.create.side_effect = RuntimeError("unexpected failure")
        with self.assertRaisesRegex(RuntimeError, "unexpected failure"):
            self.provider.generate("prompt", self.config)
        self.create.assert_called_once()
        self.sleep.assert_not_called()

    def test_generation_recovers_after_api_error(self):
        self.create.side_effect = [response("old"), status_error(400), response("new")]
        self.provider.generate("first", self.config)
        with self.assertRaises(APIStatusError):
            self.provider.generate("failed", self.config)
        self.assertEqual(self.provider.generate("next", self.config), "Ответ")
        self.assertEqual(self.create.call_args.kwargs["previous_interaction_id"], "old")
        self.assertEqual(self.provider.previous_interaction_id, "new")
        self.assert_stats(2, 8, 4, 12)

    def test_stream_incomplete_preserves_previous_session(self):
        self.create.side_effect = [response("old"), iter([delta("partial")])]
        self.provider.generate("first", self.config)
        with self.assertRaisesRegex(RuntimeError, "Stream ended before completion"):
            list(self.provider.stream("failed", self.config))
        self.assertEqual(self.provider.previous_interaction_id, "old")
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assert_stats(1, 4, 2, 6)

    def test_stream_interruption_after_output_is_not_retried_and_recovers(self):
        def interrupted():
            yield delta("partial")
            raise connection_error()

        self.create.side_effect = [response("old"), interrupted(), iter([delta("new"), completed("new")])]
        self.provider.generate("first", self.config)
        stream = self.provider.stream("failed", self.config)
        self.assertEqual(next(stream), "partial")
        with self.assertRaises(APIConnectionError):
            next(stream)
        self.sleep.assert_not_called()
        self.assertEqual(self.create.call_count, 2)
        self.assertEqual(self.provider.previous_interaction_id, "old")
        self.assert_stats(1, 4, 2, 6)
        self.assertEqual(list(self.provider.stream("next", self.config)), ["new"])
        self.assertEqual(self.create.call_args.kwargs["previous_interaction_id"], "old")
        self.assertEqual(self.provider.previous_interaction_id, "new")
        self.assert_stats(2, 8, 4, 12)

    def test_stream_non_retryable_creation_error(self):
        self.create.side_effect = status_error(401)
        with self.assertRaises(APIStatusError):
            list(self.provider.stream("prompt", self.config))
        self.create.assert_called_once()
        self.sleep.assert_not_called()
        self.assert_stats(0, 0, 0, 0)

    def test_stream_creation_error_before_any_text_is_not_retried(self):
        failure = status_error(503)
        self.create.side_effect = [failure, iter([delta("ok"), completed()])]
        with self.assertRaises(APIStatusError) as error:
            list(self.provider.stream("prompt", self.config))
        self.assertIs(error.exception, failure)
        self.create.assert_called_once()
        self.sleep.assert_not_called()
        self.assertIsNone(self.provider.previous_interaction_id)
        self.assertEqual(self.provider.get_token_usage(), {})
        self.assert_stats(0, 0, 0, 0)

    def test_stream_connection_error_is_not_retried_before_or_after_text(self):
        for after_text in (False, True):
            with self.subTest(after_text=after_text):
                self.provider.reset()
                self.create.reset_mock()
                self.sleep.reset_mock()
                failure = connection_error()

                def interrupted():
                    yield SimpleNamespace(event_type="interaction.created")
                    if after_text:
                        yield delta("partial")
                    raise failure

                self.create.side_effect = [interrupted(), iter([delta("ok"), completed()])]
                stream = self.provider.stream("prompt", self.config)
                if after_text:
                    self.assertEqual(next(stream), "partial")
                with self.assertRaises(APIConnectionError) as error:
                    list(stream)
                self.assertIs(error.exception, failure)
                self.create.assert_called_once()
                self.sleep.assert_not_called()
                self.assertIsNone(self.provider.previous_interaction_id)
                self.assertEqual(self.provider.get_token_usage(), {})
                self.assert_stats(0, 0, 0, 0)
