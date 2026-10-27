from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

from src.evaluation.config import EvaluationConfig
from src.evaluation.data_loader import GoldenDatasetLoader
from src.evaluation.metrics import BaseMetric
from src.evaluation.metrics.bertscore_metric import BERTScoreMetric
from src.evaluation.metrics.cosine_metric import CosineSimilarityMetric
from src.evaluation.results import (
    EvaluationResult,
    EvaluationSummary,
    build_summary,
    print_summary,
    save_results,
)

from src.llm.llm_factory import LLMFactory
from src.RAG.RAGpipline import RAGPipeline

cfg = EvaluationConfig


# Evaluator
class Evaluator:
    """Runs the evaluation loop over a golden dataset."""

    def __init__(
        self,
        data_loader: GoldenDatasetLoader,
        rag_pipeline: RAGPipeline,
        metrics: list[BaseMetric],
        results_path,
        retrieval_k: int = 3,
        query_rewriter=None,
    ) -> None:
        self.data_loader = data_loader
        self.rag_pipeline = rag_pipeline
        self.metrics = metrics
        self.results_path = results_path
        self.retrieval_k = retrieval_k
        self.query_rewriter = query_rewriter

    def run(self, limit: int | None = None) -> EvaluationSummary:
        data = self.data_loader.load()
        if limit is not None:
            data = data[:limit]

        for metric in self.metrics:
            metric.warmup()

        results: list[EvaluationResult] = []

        for item in data:
            result = self._evaluate_one(
                question_id=item.get("id"),
                question=item["question"].strip(),
                reference=item["answer"].strip(),
            )
            results.append(result)

        summary = build_summary(results)
        save_results(results, self.results_path, summary=summary)
        print_summary(summary)
        return summary

    def _evaluate_one(
        self,
        question_id,
        question: str,
        reference: str,
    ) -> EvaluationResult:
        result = EvaluationResult(
            id=question_id,
            question=question,
            reference_answer=reference,
        )
        # OFF searches the raw question, ON searches the rewritten one
        searched = self.query_rewriter.rewrite(question) if self.query_rewriter else question
        result.searched_query = searched

        try:
            response = self.rag_pipeline.ask(searched, k=self.retrieval_k)
            generated = response.get("answer").strip()
            if not generated:
                raise ValueError("RAGPipeline returned an empty answer.")

            result.generated_answer = generated

            for metric in self.metrics:
                for key, value in metric.compute(reference, generated).items():
                    setattr(result, key, value)

        except Exception as exc:
            result.error = str(exc)

        return result


# Wiring
def build_evaluator(db: Database) -> Evaluator:

    data_loader = GoldenDatasetLoader(cfg.DATASET_PATH)

    llm = LLMFactory.create(cfg.LLM_MODEL)

    vector_factory = VectorDBProviderFactory(
        embedding_size=cfg.EMBEDDING_SIZE, db_client=db
    )
    vector_db = vector_factory.create()
    vector_db.connect()

    rag_pipeline = RAGPipeline(llm=llm, vector_db_provider=vector_db)

    metrics: list[BaseMetric] = [
        CosineSimilarityMetric(embedding_provider=llm),
        BERTScoreMetric(lang=cfg.BERTSCORE_LANG)
    ]

    return Evaluator(
        data_loader=data_loader,
        rag_pipeline=rag_pipeline,
        metrics=metrics,
        results_path=cfg.RESULTS_PATH,
        retrieval_k=cfg.RETRIEVAL_K,
    )


# Entry point
def main() -> None:
    db = Database(dsn=cfg.DATABASE_URL)
    with db:
        build_evaluator(db).run()


if __name__ == "__main__":
    main()
