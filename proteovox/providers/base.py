from abc import ABC, abstractmethod
from collections.abc import Iterator
from proteovox.config import GenerationConfig

from abc import ABC, abstractmethod
from collections.abc import Iterator
from proteovox.config import GenerationConfig


class BaseProvider(ABC):
    def __init__(self, name: str, model: str):
        self.name = name
        self.model = model

    @abstractmethod
    def generate(self, prompt: str, config: GenerationConfig) -> str:
        pass

    @abstractmethod
    def stream(self, prompt: str, config: GenerationConfig) -> Iterator[str]:
        pass

    @abstractmethod
    def list_models(self) -> list[str]:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def get_session_stats(self) -> dict[str, int]:
        pass