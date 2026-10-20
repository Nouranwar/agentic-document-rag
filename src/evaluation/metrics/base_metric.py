from abc import ABC, abstractmethod


class BaseMetric(ABC):
    name: str = "base"

    @abstractmethod
    def compute(self, reference: str, generated: str) -> dict[str, float]:
        """
        Returns:
            A dict mapping metric names to float values
            (e.g. {"f1": 0.87, "precision": 0.85}).
        """
        raise NotImplementedError

    def warmup(self) -> None:
        """
        Called once before the evaluation loop starts.
        """
        return None
