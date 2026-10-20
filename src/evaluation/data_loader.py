import json
from pathlib import Path


class GoldenDatasetLoader:

    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = dataset_path

    def load(self) -> list[dict]:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with self.dataset_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            data = data.get("qa_pairs")

        if not isinstance(data, list) or not data:
            raise ValueError("Dataset must contain a non-empty list under 'qa_pairs'.")

        return data
