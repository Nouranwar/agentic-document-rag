"""A/B test for query rewriting: run the same QA file twice through the RAG
evaluation pipeline - once with query rewriting OFF (raw question is searched)
and once with it ON (rewritten question is searched) - then write both runs and
a side-by-side comparison to a single text file.

Usage:
    python scripts/test_rewrite_ab.py                     # full dataset
    python scripts/test_rewrite_ab.py --limit 5           # first 5 questions
    python scripts/test_rewrite_ab.py --dataset docs/ai_history_qa.json
    python scripts/test_rewrite_ab.py --out results/my_test.txt
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.configdb import settings
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.evaluation.config import EvaluationConfig as cfg
from src.evaluation.data_loader import GoldenDatasetLoader
from src.evaluation.metrics import BaseMetric
from src.evaluation.metrics.cosine_metric import CosineSimilarityMetric
from src.evaluation.results import (
    EvaluationResult,
    EvaluationSummary,
    build_summary,
    print_summary,
)
from src.llm.llm_factory import LLMFactory
from src.RAG.RAGpipline import RAGPipeline
from src.RAG.query_rewriter import QueryRewritingLLM


def build_metrics(llm) -> list[BaseMetric]:
    """Cosine similarity always; BERTScore only if the package is available."""
    metrics: list[BaseMetric] = [CosineSimilarityMetric(embedding_provider=llm)]
    try:
        from src.evaluation.metrics.bertscore_metric import BERTScoreMetric
        metrics.append(BERTScoreMetric(lang=cfg.BERTSCORE_LANG))
    except Exception as exc:  # bert_score not installed
        print(f"NOTE: BERTScore unavailable ({exc}) - cosine similarity only.")
    return metrics


def run_pass(evaluator, label: str, limit: int | None) -> list[EvaluationResult]:
    """Same loop as Evaluator.run(), but returns the raw results so this script
    can put both passes into one text report (run() only keeps the last pass)."""
    data = evaluator.data_loader.load()
    if limit is not None:
        data = data[:limit]

    for metric in evaluator.metrics:
        metric.warmup()

    results: list[EvaluationResult] = []
    total = len(data)
    for i, item in enumerate(data, start=1):
        started = time.perf_counter()
        result = evaluator._evaluate_one(
            question_id=item.get("id"),
            question=item["question"].strip(),
            reference=item["answer"].strip(),
        )
        elapsed = time.perf_counter() - started
        score = f"{result.cosine_similarity:.4f}" if result.cosine_similarity is not None else "ERR "
        rewritten = (
            " -> " + result.searched_query
            if result.searched_query and result.searched_query != result.question
            else ""
        )
        print(f"[{label} {i:>3}/{total}] cos={score}  {elapsed:5.1f}s  "
              f"{result.question[:70]}{rewritten[:90]}")
        results.append(result)
    return results


def _fmt(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A"


def comparison_block(
    off_results: list[EvaluationResult], off_summary: EvaluationSummary,
    on_results: list[EvaluationResult], on_summary: EvaluationSummary,
) -> list[str]:
    pairs = list(zip(off_results, on_results))
    rewrites_changed = sum(
        1 for r in on_results
        if r.searched_query and r.searched_query != r.question
    )
    on_wins = sum(
        1 for off, on in pairs
        if off.cosine_similarity is not None and on.cosine_similarity is not None
        and on.cosine_similarity > off.cosine_similarity
    )
    off_wins = sum(
        1 for off, on in pairs
        if off.cosine_similarity is not None and on.cosine_similarity is not None
        and off.cosine_similarity > on.cosine_similarity
    )
    ties = len(pairs) - on_wins - off_wins
    both = [p for p in pairs if all(r.cosine_similarity is not None for r in p)]
    avg_delta = (
        sum(on.cosine_similarity - off.cosine_similarity for off, on in both) / len(both)
        if both else None
    )

    return [
        "=" * 78,
        "COMPARISON  (rewrite OFF vs rewrite ON)",
        "=" * 78,
        f"{'':<34}{'OFF':>16}{'ON':>16}",
        f"{'avg cosine similarity':<34}{_fmt(off_summary.avg_cosine):>16}"
        f"{_fmt(on_summary.avg_cosine):>16}",
        f"{'avg bertscore f1':<34}{_fmt(off_summary.avg_bertscore_f1):>16}"
        f"{_fmt(on_summary.avg_bertscore_f1):>16}",
        f"{'successful / total':<34}{f'{off_summary.successful}/{off_summary.total}':>16}"
        f"{f'{on_summary.successful}/{on_summary.total}':>16}",
        f"{'failed':<34}{off_summary.failed:>16}{on_summary.failed:>16}",
        "-" * 78,
        f"Questions where the rewriter changed the query:  {rewrites_changed}/{len(on_results)}",
        f"Per-question cosine:  ON better = {on_wins},  OFF better = {off_wins},  ties = {ties}",
        f"Average cosine delta (ON - OFF):  "
        f"{f'{avg_delta:+.4f}' if avg_delta is not None else 'N/A'}",
        "=" * 78,
    ]


def detail_block(label: str, results: list[EvaluationResult]) -> list[str]:
    lines = [f"{'=' * 78}", f"RUN: query rewriting {label}", "=" * 78, ""]
    for r in results:
        lines.append(f"[Q{r.id}] {r.question}")
        if r.searched_query and r.searched_query != r.question:
            lines.append(f"    searched for: {r.searched_query}")
        if r.error:
            lines.append(f"    ERROR: {r.error}")
        lines.append(
            f"    cosine={_fmt(r.cosine_similarity)}   "
            f"bertscore_f1={_fmt(r.bertscore_f1)}"
        )
        answer = " ".join((r.generated_answer or "").split())
        lines.append(f"    answer: {answer}")
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B test query rewriting (OFF vs ON)")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "docs" / "ai_llm_rag_qa_2.json"),
                        help="QA json file with a 'qa_pairs' list")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N questions")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results" / "rewrite_ab_test.txt"),
                        help="single text file receiving both runs")
    parser.add_argument("--k", type=int, default=cfg.RETRIEVAL_K,
                        help=f"retrieval top-k (default {cfg.RETRIEVAL_K})")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    out_path = Path(args.out)

    print(f"Dataset: {dataset}")
    print(f"Questions: {args.limit or 'all'}   retrieval_k={args.k}")
    print(f"Output:    {out_path}\n")

    db = Database(dsn=settings.require_database_url())
    with db:
        llm = LLMFactory.create(cfg.LLM_MODEL)

        vector_factory = VectorDBProviderFactory(
            embedding_size=cfg.EMBEDDING_SIZE, db_client=db
        )
        vector_db = vector_factory.create()
        vector_db.connect()
        rag = RAGPipeline(llm=llm, vector_db_provider=vector_db)

        data_loader = GoldenDatasetLoader(dataset)
        metrics = build_metrics(llm)

        evaluator_off = _make_evaluator(
            data_loader, rag, metrics, args.k, query_rewriter=None
        )
        evaluator_on = _make_evaluator(
            data_loader, rag, metrics, args.k,
            query_rewriter=QueryRewritingLLM(llm, enabled=True),
        )

        print(f"{'-' * 30} PASS 1: rewrite OFF {'-' * 30}")
        off_results = run_pass(evaluator_off, "OFF", args.limit)
        print(f"\n{'-' * 30} PASS 2: rewrite ON {'-' * 31}")
        on_results = run_pass(evaluator_on, "ON", args.limit)

    off_summary = build_summary(off_results)
    on_summary = build_summary(on_results)
    print_summary(off_summary)
    print_summary(on_summary)

    # ---------- one text file with both runs ----------
    header = [
        "QUERY REWRITING A/B TEST",
        f"generated:  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"dataset:    {dataset.name}  ({len(off_results)} questions, limit={args.limit})",
        f"model:      llm={cfg.LLM_MODEL}   retrieval_k={args.k}   "
        f"embeddings=Qwen/Qwen3-Embedding-0.6B (1024)",
        f"PASS 1 = rewriting OFF (raw question searched)",
        f"PASS 2 = rewriting ON  (QueryRewritingLLM rewrites each question first)",
        "",
    ]
    lines = header + comparison_block(off_results, off_summary, on_results, on_summary)
    lines += [""] + detail_block("OFF", off_results)
    lines += [""] + detail_block("ON", on_results)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nBoth runs written to: {out_path}")


def _make_evaluator(data_loader, rag, metrics, retrieval_k, query_rewriter):
    # Local import to avoid a circular/unused import at module level
    from src.evaluation.evaluator import Evaluator

    return Evaluator(
        data_loader=data_loader,
        rag_pipeline=rag,
        metrics=metrics,
        results_path=cfg.RESULTS_PATH,  # unused: this script writes its own report
        retrieval_k=retrieval_k,
        query_rewriter=query_rewriter,
    )


if __name__ == "__main__":
    main()
