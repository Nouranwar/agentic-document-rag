from bert_score import BERTScorer
from src.evaluation.metrics.base_metric import BaseMetric


class BERTScoreMetric(BaseMetric):
    name = "bertscore"

    def __init__(
        self,
        lang: str = "en",
        model_type: str | None = None,
        rescale_with_baseline: bool = False,
    ) -> None:
        self.lang = lang
        self.model_type = model_type
        self.rescale_with_baseline = rescale_with_baseline
        self.scorer: BERTScorer | None = None

    # Lazy singleton
    def getscorer(self) -> BERTScorer:
        if self.scorer is None:
            kwargs: dict = {
                "lang": self.lang,
                "rescale_with_baseline": self.rescale_with_baseline,
            }
            if self.model_type:
                kwargs["model_type"] = self.model_type

            self.scorer = BERTScorer(**kwargs)
        return self.scorer

    def warmup(self) -> None:
        """Preload the model before the evaluation loop starts."""
        self.getscorer()

    # Compute
    def compute(self, reference: str, generated: str) -> dict[str, float]:
        if not reference.strip() or not generated.strip():
            raise ValueError("Reference and generated answers must be non-empty.")

        scorer = self.getscorer()
        P, R, F1 = scorer.score([generated], [reference])

        return {
            "bertscore_precision": float(P[0].item()),
            "bertscore_recall": float(R[0].item()),
            "bertscore_f1": float(F1[0].item()),
        }
