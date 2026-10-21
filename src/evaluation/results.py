import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


# Models
@dataclass
class EvaluationResult:
    """Outcome of evaluating one question."""

    id: int | str
    question: str
    reference_answer: str
    generated_answer: str | None = None
    error: str | None = None
    searched_query: str | None = None

    cosine_similarity: float | None = None
    bertscore_precision: float | None = None
    bertscore_recall: float | None = None
    bertscore_f1: float | None = None

    def to_dict(self, rounded: int = 4) -> dict:
        def _r(v: float | None) -> float | None:
            return round(v, rounded) if v is not None else None

        return {
            "id": self.id,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "generated_answer": self.generated_answer,
            "searched_query": self.searched_query,
            "cosine_similarity": _r(self.cosine_similarity),
            "bertscore_precision": _r(self.bertscore_precision),
            "bertscore_recall": _r(self.bertscore_recall),
            "bertscore_f1": _r(self.bertscore_f1),
            "error": self.error,
        }

    @property
    def is_success(self) -> bool:
        return self.error is None and self.cosine_similarity is not None


@dataclass
class EvaluationSummary:
    """Aggregate statistics for the whole run."""

    total: int = 0
    successful: int = 0
    failed: int = 0

    avg_cosine: float | None = None
    avg_bertscore_precision: float | None = None
    avg_bertscore_recall: float | None = None
    avg_bertscore_f1: float | None = None

    def to_dict(self, rounded: int = 4) -> dict:
        def _r(v: float | None) -> float | None:
            return round(v, rounded) if v is not None else None

        return {
            "total": self.total,
            "successful": self.successful,
            "failed": self.failed,
            "avg_cosine": _r(self.avg_cosine),
            "avg_bertscore_precision": _r(self.avg_bertscore_precision),
            "avg_bertscore_recall": _r(self.avg_bertscore_recall),
            "avg_bertscore_f1": _r(self.avg_bertscore_f1),
        }


# Functions
def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return mean(clean) if clean else None


def build_summary(results: list[EvaluationResult]) -> EvaluationSummary:
    successful = [r for r in results if r.is_success]

    return EvaluationSummary(
        total=len(results),
        successful=len(successful),
        failed=len(results) - len(successful),
        avg_cosine=_avg([r.cosine_similarity for r in successful]),
        avg_bertscore_precision=_avg([r.bertscore_precision for r in successful]),
        avg_bertscore_recall=_avg([r.bertscore_recall for r in successful]),
        avg_bertscore_f1=_avg([r.bertscore_f1 for r in successful]),
    )


def save_results(
    results: list[EvaluationResult],
    output_path: Path,
    summary: EvaluationSummary | None = None,
) -> None:
    """Write results (and optional summary) to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {"results": [r.to_dict() for r in results]}
    if summary is not None:
        payload["summary"] = summary.to_dict()

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def print_summary(summary: EvaluationSummary) -> None:
    def _fmt(v: float | None) -> str:
        return f"{v:.4f}" if v is not None else "N/A"

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total questions:          {summary.total}")
    print(f"Successfully evaluated:   {summary.successful}")
    print(f"Failed evaluations:       {summary.failed}")
    print("-" * 60)
    print(f"Avg Cosine Similarity:    {_fmt(summary.avg_cosine)}")
    print(f"Avg BERTScore Precision:  {_fmt(summary.avg_bertscore_precision)}")
    print(f"Avg BERTScore Recall:     {_fmt(summary.avg_bertscore_recall)}")
    print(f"Avg BERTScore F1:         {_fmt(summary.avg_bertscore_f1)}")
    print("=" * 60)
