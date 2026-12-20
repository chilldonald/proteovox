import io
import os
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google import genai
from rich.console import Console

from proteovox.main import ProteovoxCLI
from tests.test_gemini import MODEL, completed, delta, response, status_error


ALTERNATIVE = "gemini-2.5-flash"


class TestProteovoxCLI(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("proteovox.providers.gemini.load_dotenv"))
        self.real_client = genai.Client
        factory = self.enterContext(patch("proteovox.providers.gemini.genai.Client"))
        self.enterContext(patch("proteovox.providers.gemini.time.sleep"))
        self.cli = ProteovoxCLI()
        self.client = factory.return_value
        self.create = self.client.interactions.create
        self.client.models.list.return_value = [
            SimpleNamespace(name=f"models/{MODEL}"), SimpleNamespace(name=f"models/{ALTERNATIVE}"),
        ]
        self.output = io.StringIO()
        self.cli.console = Console(file=self.output, width=100, color_system=None,
                                   force_terminal=False)

    def assert_output(self, *parts):
        for part in parts:
            self.assertIn(part, self.output.getvalue())

    def test_banner(self):
        self.cli.show_banner()
        self.assert_output("Many minds. One voice.", "gemini", MODEL, "0.1.0", "/help")

    def test_help_lists_all_commands(self):
        self.cli.handle_command("/help")
        expected = {"/help", "/model", "/config", "/temperature", "/top_p", "/max_tokens",
                    "/stream", "/stats", "/reset", "/exit"}
        self.assertEqual(set(self.cli.commands), expected)
        self.assert_output(*expected)

    def test_config_displays_active_values(self):
        self.cli.handle_command("/temperature 1.5")
        self.cli.handle_command("/top_p 0.3")
        self.cli.handle_command("/max_tokens 155")
        self.cli.handle_command("/stream")
        self.output.truncate(0)
        self.output.seek(0)
        self.cli.handle_command("/config")
        self.assert_output("Generation Configuration", "temperature", "1.5", "top_p", "0.3",
                           "max_output_tokens", "155", "stream", "False")

    def test_temperature_command_accepts_boundaries(self):
        for value in (0, 2):
            with self.subTest(value=value):
                self.cli.handle_command(f"/temperature {value}")
                self.assertEqual(self.cli.config.temperature, value)

    def test_top_p_command_accepts_boundaries(self):
        for value in (0, 1):
            with self.subTest(value=value):
                self.cli.handle_command(f"/top_p {value}")
                self.assertEqual(self.cli.config.top_p, value)

    def test_max_tokens_command_accepts_positive_integers(self):
        for value in (1, 2000):
            with self.subTest(value=value):
                self.cli.handle_command(f"/max_tokens {value}")
                self.assertEqual(self.cli.config.max_output_tokens, value)

    def test_invalid_temperature_preserves_previous_value(self):
        self.cli.config.temperature = 0.8
        for command in ("/temperature", "/temperature bad", "/temperature -1",
                        "/temperature 2.1", "/temperature nan", "/temperature inf"):
            with self.subTest(command=command), patch.object(self.cli, "show_error") as error:
                self.cli.handle_command(command)
                error.assert_called_once()
                self.assertEqual(self.cli.config.temperature, 0.8)

    def test_invalid_top_p_preserves_previous_value(self):
        self.cli.config.top_p = 0.5
        for command in ("/top_p", "/top_p abc", "/top_p -0.1", "/top_p 1.1", "/top_p nan"):
            with self.subTest(command=command), patch.object(self.cli, "show_error") as error:
                self.cli.handle_command(command)
                error.assert_called_once()
                self.assertEqual(self.cli.config.top_p, 0.5)

    def test_invalid_max_tokens_preserves_previous_value(self):
        self.cli.config.max_output_tokens = 50
        for command in ("/max_tokens", "/max_tokens abc", "/max_tokens 0",
                        "/max_tokens -2", "/max_tokens 1.5", "/max_tokens 1 2"):
            with self.subTest(command=command), patch.object(self.cli, "show_error") as error:
                self.cli.handle_command(command)
                error.assert_called_once()
                self.assertEqual(self.cli.config.max_output_tokens, 50)

    def test_invalid_input_is_rendered_as_error(self):
        self.cli.handle_command("/temperature banana")
        self.assert_output("Error", "banana")

    def test_stream_toggles_both_ways(self):
        self.cli.handle_command("/stream")
        self.assertFalse(self.cli.config.stream)
        self.cli.handle_command("/stream")
        self.assertTrue(self.cli.config.stream)
        self.assert_output("False", "True")

    def test_model_lists_available_models(self):
        self.cli.handle_command("/model")
        self.assert_output(MODEL, ALTERNATIVE)
        self.assertEqual(self.cli.provider.model, MODEL)
        self.client.models.list.assert_called_once()

    def test_model_switch_resets_session_and_uses_new_model(self):
        self.create.return_value = response()
        self.cli.config.stream = False
        self.cli.config.temperature = 1.5
        self.cli.handle_prompt("before")
        self.cli.handle_command(f"/model {ALTERNATIVE}")
        self.assertEqual(self.cli.provider.model, ALTERNATIVE)
        self.assertIsNone(self.cli.provider.previous_interaction_id)
        self.assertTrue(all(value == 0 for value in self.cli.provider.get_session_stats().values()))
        self.assertEqual(self.cli.config.temperature, 1.5)
        self.assertFalse(self.cli.config.stream)
        self.cli.handle_prompt("after")
        self.assertEqual(self.create.call_args.kwargs["model"], ALTERNATIVE)
        self.assertIsNone(self.create.call_args.kwargs["previous_interaction_id"])
        self.assert_output("Active model", ALTERNATIVE)

    def test_selecting_active_model_preserves_session(self):
        self.create.return_value = response()
        self.cli.provider.generate("prompt", self.cli.config)
        self.cli.handle_command(f"/model {MODEL}")
        self.assertEqual(self.cli.provider.previous_interaction_id, "first")
        self.assertEqual(self.cli.provider.get_session_stats()["requests"], 1)
        self.assert_output("Model is already active")

    def test_unknown_model_preserves_session(self):
        self.create.return_value = response()
        self.cli.provider.generate("prompt", self.cli.config)
        self.cli.handle_command("/model nonexistent")
        self.assertEqual(self.cli.provider.model, MODEL)
        self.assertEqual(self.cli.provider.previous_interaction_id, "first")
        self.assert_output("not found", "nonexistent")

    def test_list_models_error_is_displayed_and_cli_recovers(self):
        available = self.client.models.list.return_value
        self.client.models.list.side_effect = [status_error(403), available]
        self.cli.handle_command(f"/model {ALTERNATIVE}")
        self.assertEqual(self.cli.provider.model, MODEL)
        self.assert_output("Error", "HTTP 403")
        self.cli.handle_command(f"/model {ALTERNATIVE}")
        self.assertEqual(self.cli.provider.model, ALTERNATIVE)
        self.assertTrue(self.cli.running)

    def test_stats_displays_session_usage(self):
        self.create.return_value = response()
        self.cli.provider.generate("prompt", self.cli.config)
        self.cli.handle_command("/stats")
        self.assert_output("Session Statistics", "Requests", "Input Tokens", "Output Tokens", "Total Tokens")
        lines = self.output.getvalue().splitlines()
        for name, value in (("Requests", 1), ("Input Tokens", 4), ("Output Tokens", 2), ("Total Tokens", 6)):
            with self.subTest(name=name):
                self.assertTrue(any(name in line and str(value) in line for line in lines))

    def test_reset_command_starts_new_context_but_keeps_config(self):
        self.create.return_value = response()
        self.cli.config.temperature = 1.1
        self.cli.provider.generate("before", self.cli.config)
        self.cli.handle_command("/reset")
        self.assertIsNone(self.cli.provider.previous_interaction_id)
        self.assertEqual(self.cli.provider.get_token_usage(), {})
        self.assertTrue(all(value == 0 for value in self.cli.provider.get_session_stats().values()))
        self.assertEqual(self.cli.config.temperature, 1.1)
        self.assertEqual(self.cli.provider.model, MODEL)
        self.assert_output("Session reset successfully")

    def test_exit_command(self):
        self.cli.handle_command("/exit")
        self.assertFalse(self.cli.running)

    def test_command_names_are_case_insensitive(self):
        self.cli.handle_command("/TeMpErAtUrE   1.2")
        self.assertEqual(self.cli.config.temperature, 1.2)

    def test_unknown_command_is_not_sent_as_prompt(self):
        self.cli.handle_command("/unknown")
        self.assert_output("Unknown command: /unknown")
        self.create.assert_not_called()
        self.assertTrue(self.cli.running)

    def test_non_streaming_prompt_is_rendered(self):
        self.cli.config.stream = False
        self.create.return_value = response(text="**Ответ**")
        self.cli.handle_prompt("Привет")
        self.assert_output("Gemini", "Ответ")
        self.assertEqual(self.create.call_args.kwargs["input"], "Привет")
        self.assertNotIn("stream", self.create.call_args.kwargs)

    def test_streaming_prompt_is_rendered(self):
        self.create.return_value = iter([delta("При"), delta("вет"), completed()])
        self.cli.handle_prompt("prompt")
        self.assert_output("Gemini", "Привет")
        self.assertTrue(self.create.call_args.kwargs["stream"])

    def test_cli_loop_ignores_blank_input_and_trims_whitespace(self):
        self.cli.config.stream = False
        self.create.return_value = response()
        with patch.object(self.cli.console, "input", side_effect=["", "  \t", "  Привет  ", " /exit "]):
            self.cli.run()
        self.create.assert_called_once()
        self.assertEqual(self.create.call_args.kwargs["input"], "Привет")
        self.assertFalse(self.cli.running)
        self.assert_output("Session closed")

    def test_cli_loop_recovers_after_generation_error(self):
        self.cli.config.stream = False
        self.create.side_effect = [response("old"), status_error(400), response("new", text="Recovered")]
        with patch.object(self.cli.console, "input", side_effect=["first", "bad", "next", "/exit"]):
            self.cli.run()
        self.assert_output("HTTP 400", "Recovered", "Session closed")
        self.assertEqual(self.create.call_args.kwargs["previous_interaction_id"], "old")
        self.assertEqual(self.cli.provider.previous_interaction_id, "new")
        self.assertEqual(self.cli.provider.get_session_stats()["requests"], 2)

    def test_reset_recovers_from_expired_conversation_context(self):
        self.cli.config.stream = False
        self.create.side_effect = [response("expired"), status_error(404), response("new", text="Recovered")]
        with patch.object(self.cli.console, "input", side_effect=["first", "stale", "/reset", "again", "/exit"]):
            self.cli.run()
        self.assert_output("HTTP 404", "Session reset successfully", "Recovered")
        contexts = [item.kwargs["previous_interaction_id"] for item in self.create.call_args_list]
        self.assertEqual(contexts, [None, "expired", None])
        self.assertEqual(self.cli.provider.previous_interaction_id, "new")
        self.assertEqual(self.cli.provider.get_session_stats()["requests"], 1)

    def test_cli_loop_recovers_after_incomplete_stream(self):
        self.create.side_effect = [iter([delta("partial")]), iter([delta("Recovered"), completed()])]
        with patch.object(self.cli.console, "input", side_effect=["bad", "next", "/exit"]):
            self.cli.run()
        self.assert_output("Stream ended before completion", "Recovered")
        self.assertEqual(self.cli.provider.get_session_stats()["requests"], 1)
        self.assertIsNone(self.create.call_args.kwargs["previous_interaction_id"])

    def test_keyboard_interrupt_and_eof_close_session(self):
        for error in (KeyboardInterrupt, EOFError):
            with self.subTest(error=error):
                self.cli.running = True
                with patch.object(self.cli.console, "input", side_effect=error):
                    self.cli.run()
                self.assertFalse(self.cli.running)
                self.assert_output("Session closed")
        self.create.assert_not_called()

    def test_api_error_markup_is_displayed_literally(self):
        message = "API returned an invalid marker [/]"
        self.create.side_effect = RuntimeError(message)
        self.cli.config.stream = False
        self.cli.handle_prompt("prompt")
        self.assert_output(message)

    def test_missing_credentials_at_startup_has_controlled_diagnostic(self):
        output = io.StringIO()
        entrypoint = Path(__file__).resolve().parents[1] / "proteovox" / "main.py"
        with patch("proteovox.providers.gemini.genai.Client",
                   side_effect=ValueError("No API credentials configured")):
            with redirect_stdout(output), redirect_stderr(output), self.assertRaises(SystemExit) as error:
                runpy.run_path(str(entrypoint), run_name="__main__")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Initialization error", output.getvalue())
        self.assertIn("No API credentials configured", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())

    def test_real_sdk_startup_without_api_key_exits_cleanly(self):
        output = io.StringIO()
        entrypoint = Path(__file__).resolve().parents[1] / "proteovox" / "main.py"
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.socket.connect_ex", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("Network blocked")))
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("DNS blocked")))
        with patch("proteovox.providers.gemini.genai.Client", self.real_client):
            with redirect_stdout(output), redirect_stderr(output), self.assertRaises(SystemExit) as error:
                runpy.run_path(str(entrypoint), run_name="__main__")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Initialization error", output.getvalue())
        self.assertIn("No API key", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
