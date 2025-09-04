from abc import ABC, abstractmethod
from typing import Any


class AbstractProcessor(ABC):
    @abstractmethod
    def process(self) -> Any:
        pass
