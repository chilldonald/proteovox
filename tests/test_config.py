import unittest

from pydantic import ValidationError

from proteovox.config import GenerationConfig


class TestGenerationConfig(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(GenerationConfig().model_dump(), {
            "temperature": 0.7, "top_p": 0.9,
            "max_output_tokens": 1024, "stream": True,
        })

    def test_temperature_boundaries(self):
        for value in (0, 0.7, 2):
            with self.subTest(value=value):
                self.assertEqual(GenerationConfig(temperature=value).temperature, value)

    def test_top_p_boundaries(self):
        for value in (0, 0.9, 1):
            with self.subTest(value=value):
                self.assertEqual(GenerationConfig(top_p=value).top_p, value)

    def test_valid_output_tokens(self):
        for value in (1, 1024, 8192):
            with self.subTest(value=value):
                self.assertEqual(GenerationConfig(max_output_tokens=value).max_output_tokens, value)

    def test_invalid_temperature(self):
        for value in (-0.01, 2.01, float("nan"), float("inf"), "bad", None):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    GenerationConfig(temperature=value)

    def test_invalid_top_p(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), "bad", None):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    GenerationConfig(top_p=value)

    def test_invalid_output_tokens(self):
        for value in (0, -1, 1.5, "bad", None):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    GenerationConfig(max_output_tokens=value)

    def test_invalid_stream(self):
        for value in ("invalid", 7, None):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    GenerationConfig(stream=value)

    def test_valid_assignment(self):
        config = GenerationConfig()
        config.temperature = 2
        config.top_p = 0
        config.max_output_tokens = 1
        config.stream = False
        self.assertEqual(config.model_dump(), {
            "temperature": 2.0, "top_p": 0.0,
            "max_output_tokens": 1, "stream": False,
        })

    def test_invalid_assignment_preserves_config(self):
        config = GenerationConfig()
        original = config.model_dump()
        for field, value in (("temperature", 3), ("top_p", -1),
                             ("max_output_tokens", 0), ("stream", "bad")):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    setattr(config, field, value)
                self.assertEqual(config.model_dump(), original)
