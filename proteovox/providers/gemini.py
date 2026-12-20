from google import genai
from dotenv import load_dotenv
from collections.abc import Iterator
import time
from google.genai._interactions_errors import (
    APIStatusError,
    APIConnectionError
)
from google.genai import types

from proteovox.providers.base import BaseProvider
from proteovox.config import GenerationConfig


class GeminiProvider(BaseProvider):
    def __init__(self, model: str):
        super().__init__(name="gemini", model=model)

        load_dotenv()

        self.last_usage = None
        self.previous_interaction_id = None
        self.session_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }
        self.request_count = 0
        self.client = genai.Client(
            http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
            )
        )

    def _update_session_usage(self):
        self.request_count += 1
        usage = self.get_token_usage()
    
        if not usage:
            return

        for k in usage:
            self.session_usage[k] += usage[k]

    def _is_retryable(self, error: Exception) -> bool:
        if isinstance(error, APIConnectionError):
            return True

        if isinstance(error, APIStatusError):
            return error.status_code in {429, 500, 502, 503, 504}

        return False


    def generate(self, prompt:str, config:GenerationConfig):
        self.last_usage = None
        max_attempts = 3

        for attempt in range(max_attempts):
            try:
                interaction = self.client.interactions.create(
                    previous_interaction_id=self.previous_interaction_id,
                    model=self.model,
                    input=prompt,
                    generation_config=config.model_dump(exclude={"stream"})
                )
                if interaction.status == "failed":
                    raise RuntimeError("Gemini interaction failed.")
                
                self.last_usage = interaction.usage
                self._update_session_usage()
                self.previous_interaction_id = interaction.id
                return interaction.output_text
                
            except (APIConnectionError, APIStatusError) as error:
                if not self._is_retryable(error):
                    raise

                if attempt == max_attempts - 1:
                    raise

                delay = 2 ** attempt
                time.sleep(delay)   

    def stream(self, prompt, config):
        self.last_usage = None
        completed = False

        interaction = self.client.interactions.create(
            previous_interaction_id=self.previous_interaction_id,
            model=self.model,
            input=prompt,
            generation_config=config.model_dump(exclude={"stream"}),
            stream=True
        )

        for event in interaction:
            if event.event_type == "step.delta":
                if event.delta.type == "text":
                    yield event.delta.text

            elif event.event_type == "interaction.completed":
                if event.interaction.status == "failed":
                    raise RuntimeError("Gemini interaction failed.")
                
                self.last_usage = event.interaction.usage
                self.previous_interaction_id = event.interaction.id
                self._update_session_usage()
                completed = True

            elif event.event_type == "error":
                error = getattr(event, "error", None)
                message = getattr(error, "message", None)

                raise RuntimeError(
                    message or str(error or "Gemini streaming error.")
                )
            

        if not completed:
            raise RuntimeError("Stream ended before completion")

    def reset(self):
        self.previous_interaction_id = None
        self.last_usage = None
        self.request_count = 0
        self.session_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }


    def list_models(self):
        return [model.name.removeprefix("models/") for model in self.client.models.list() if model.name]

    def get_token_usage(self):
        if self.last_usage is None:
            return {}
    
        return {
            "input_tokens": self.last_usage.total_input_tokens or 0,
            "output_tokens": self.last_usage.total_output_tokens or 0,
            "total_tokens": self.last_usage.total_tokens or 0
        }

    def get_session_stats(self):
        return {"requests": self.request_count, **self.session_usage}

    

