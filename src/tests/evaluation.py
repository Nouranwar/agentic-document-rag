import json
import os
import random
import re

from dotenv import load_dotenv
from ..configdb import settings
from ..database.connection import Database
from ..database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from ..llm.llm_factory import LLMFactory
from ..RAG.RAGpipline import RAGPipeline

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))               # .../src/tests
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))  # folder that contains src and docs
EVAL_PATH = os.path.join(PROJECT_ROOT, "docs", "ai_history_qa.json")

COLLECTION = "documents_collection"
KS_BASE = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21)  # the total chunk count is added at runtime
ANSWER_OVERLAP = 0.35  # share of the answer's key terms a chunk must contain; fix it, then don't change it between runs
MAX_LIMIT = 100_000    # must be larger than the number of chunks; lower it if the provider rejects it

SWEEP = (0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2)  # cutoffs compared in the sensitivity table
SWEEP_KS = (1, 3, 5)
SPOT_CHECK_N = 8       # random questions printed for reading by eye

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "is", "are",
    "was", "were", "be", "been", "that", "this", "it", "as", "at", "from", "which", "his",
    "her", "their", "also", "has", "have", "had", "not", "but", "into", "than", "then",
}


def load_eval(path: str) -> list[dict]:
    """Return [{'q': str, 'file': str|None, 'answer': str|None}] from several JSON layouts."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print("JSON top-level type:", type(data).__name__)

    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            data = lists[0]
        else:  # {"question": "answer", ...}
            data = [{"q": k, "answer": v} for k, v in data.items()]

    items = []
    for entry in data:
        if isinstance(entry, str):
            items.append({"q": entry, "file": None, "answer": None})
        elif isinstance(entry, dict):
            q = entry.get("q") or entry.get("question") or entry.get("query")
            if not q:
                print("Skipping entry with no question key:", list(entry.keys()))
                continue
            items.append({
                "q": q,
                "file": entry.get("file") or entry.get("file_name") or entry.get("source"),
                "answer": entry.get("answer") or entry.get("expected_answer") or entry.get("a"),
            })
    print(f"Loaded {len(items)} questions. First item: {items[0] if items else None}")
    return items


def file_of(hit):
    name = getattr(hit, "file_name", None)
    if name is None and isinstance(getattr(hit, "metadata", None), dict):
        name = hit.metadata.get("file_name")
    return name


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9\u0600-\u06FF]{4,}", str(text).lower())
    return {w for w in words if w not in STOPWORDS}


def overlap_score(hit, item: dict) -> float:
    """Share of the expected answer's key terms found in the chunk (0..1)."""
    terms = key_terms(item["answer"] or "")
    if not terms:
        return 0.0
    return len(terms & key_terms(hit.text)) / len(terms)


def is_relevant(hit, item: dict) -> bool:
    """File label if we have one, otherwise key-term overlap with the expected answer."""
    if item["file"]:
        return file_of(hit) == item["file"]
    if item["answer"]:
        return overlap_score(hit, item) >= ANSWER_OVERLAP
    return False


def f1_score(p: float, r: float) -> float:
    """Harmonic mean of precision and recall (0 when both are 0)."""
    return 2 * p * r / (p + r) if (p + r) else 0.0


if __name__ == "__main__":
    items = load_eval(EVAL_PATH)
    if not items:
        raise SystemExit("No questions loaded; check the JSON structure.")

    llm = LLMFactory.create("qwen")
    embedding_size = len(llm.embed_safe("dimension probe").embedding)
    db = Database(dsn=settings.database_url)

    with db:
        provider = VectorDBProviderFactory(embedding_size=embedding_size, db_client=db).create()
        provider.connect()
        pipeline = RAGPipeline(llm, vector_db_provider=provider, collection_name=COLLECTION)

        # number of chunks in the collection = how many rows a huge-limit search returns
        probe = pipeline.embed_query("probe")
        all_hits = provider.search_by_vector(
            collection_name=COLLECTION, vector=probe.tolist(), limit=MAX_LIMIT
        )
        if not isinstance(all_hits, (list, tuple)) or not all_hits:
            raise SystemExit(f"Could not count chunks; search returned {all_hits!r}")
        N = len(all_hits)
        KS = tuple(sorted(set(k for k in KS_BASE if k <= N) | {N}))
        print(f"Chunks in collection: {N} | evaluating k = {KS} | ANSWER_OVERLAP = {ANSWER_OVERLAP}")

        accuracy = {k: 0.0 for k in KS}   # at least one relevant chunk in the top k
        precision = {k: 0.0 for k in KS}  # share of the top k that is relevant
        recall = {k: 0.0 for k in KS}     # share of all relevant chunks found in the top k
        f1 = {k: 0.0 for k in KS}         # per-question F1, averaged over answerable questions
        answerable = 0                    # questions with >= 1 relevant chunk (recall and F1 are defined only for these)
        ranks, rr_total, scored, rows = [], 0.0, 0, []
        all_overlaps = []                 # per question: overlap score of every ranked chunk (for the sweep)
        audit = []                        # (item, overlaps, hits) for the spot check

        for item in items:
            if not (item["file"] or item["answer"]):
                continue  # no ground truth
            scored += 1

            q = pipeline.embed_query(item["q"])
            hits = provider.search_by_vector(
                collection_name=COLLECTION, vector=q.tolist(), limit=N
            )
            if not isinstance(hits, (list, tuple)) or not hits:
                print(f"No results for: {item['q'][:60]}")
                rows.append((item["q"][:60], None, 0, None))
                continue

            rel = [is_relevant(h, item) for h in hits]
            total_rel = sum(rel)
            if total_rel:
                answerable += 1

            for k in KS:
                top = rel[:k]
                p_k = sum(top) / k
                accuracy[k] += 1.0 if any(top) else 0.0
                precision[k] += p_k
                if total_rel:
                    r_k = sum(top) / total_rel
                    recall[k] += r_k
                    f1[k] += f1_score(p_k, r_k)

            rank = next((i + 1 for i, r in enumerate(rel) if r), None)
            if rank:
                ranks.append(rank)
            rr_total += (1 / rank) if rank else 0.0
            rows.append((item["q"][:60], rank, total_rel, float(hits[0].score)))

            if item["answer"]:  # the sweep and spot check need an expected answer to compare against
                overlaps = [overlap_score(h, item) for h in hits]
                all_overlaps.append(overlaps)
                audit.append((item, overlaps, hits))

        # ---------------- main table ----------------
        n = scored or 1
        m = answerable or 1
        print(f"\nQuestions scored: {scored} | with at least one relevant chunk: {answerable}")
        print(f"\n{'k':>8} | {'accuracy@k':>10} | {'precision@k':>11} | {'recall@k':>8} | {'f1@k':>6}")
        for k in KS:
            label = f"{k} (all)" if k == N else str(k)
            print(
                f"{label:>8} | {accuracy[k] / n:>10.2f} | {precision[k] / n:>11.2f} | "
                f"{recall[k] / m:>8.2f} | {f1[k] / m:>6.2f}"
            )

        best_k = max(KS, key=lambda k: f1[k])
        print(f"\nBest F1: {f1[best_k] / m:.2f} at k={best_k} "
              f"(precision {precision[best_k] / n:.2f}, recall {recall[best_k] / m:.2f})")
        print(f"MRR: {rr_total / n:.2f}")

        if ranks:
            ranks_sorted = sorted(ranks)
            print(f"Rank of first relevant chunk: median={ranks_sorted[len(ranks) // 2]}, "
                  f"worst={ranks_sorted[-1]}, found for {len(ranks)}/{scored} questions")

        never = [r for r in rows if r[1] is None]
        print(f"\nQuestions with NO relevant chunk anywhere ({len(never)}): data/chunking problem")
        for q, _, _, _ in never:
            print(f"  - {q}")

        late = [r for r in rows if r[1] is not None and r[1] > 5]
        print(f"\nQuestions whose relevant chunk exists but ranks beyond 5 ({len(late)}): ranking problem")
        for q, rank, _, _ in late:
            print(f"  - rank {rank}: {q}")

        # ---------------- threshold sweep ----------------
        if all_overlaps:
            total_q = len(all_overlaps)
            print(f"\nThreshold sweep over {total_q} questions with expected answers "
                  "(same retrieval, different relevance cutoff)")
            header = " | ".join(f"acc@{k:<2} rec@{k:<2} f1@{k:<2}" for k in SWEEP_KS)
            print(f"{'cutoff':>6} | {header} | no-match Qs")
            for thr in SWEEP:
                acc = {k: 0.0 for k in SWEEP_KS}
                rec = {k: 0.0 for k in SWEEP_KS}
                f1s = {k: 0.0 for k in SWEEP_KS}
                ans, none_found = 0, 0
                for ovs in all_overlaps:
                    rel_t = [o >= thr for o in ovs]
                    tot = sum(rel_t)
                    if not tot:
                        none_found += 1
                        continue
                    ans += 1
                    for k in SWEEP_KS:
                        hit_k = sum(rel_t[:k])
                        acc[k] += 1.0 if hit_k else 0.0
                        rec[k] += hit_k / tot
                        f1s[k] += f1_score(hit_k / k, hit_k / tot)
                cells = " | ".join(
                    f"{acc[k] / total_q:.2f}   {rec[k] / max(ans, 1):.2f}   {f1s[k] / max(ans, 1):.2f}  "
                    for k in SWEEP_KS
                )
                marker = "  <- current" if abs(thr - ANSWER_OVERLAP) < 1e-9 else ""
                print(f"{thr:>6} | {cells} | {none_found}{marker}")
            print("If the numbers keep climbing smoothly as the cutoff drops, the metric is "
                  "loosening, not the retrieval improving.")

            # ---------------- spot check ----------------
            random.seed(0)
            print(f"\nSpot check: best-overlapping chunk for {min(SPOT_CHECK_N, len(audit))} "
                  f"random questions (cutoff {ANSWER_OVERLAP})")
            for item, ovs, hits in random.sample(audit, min(SPOT_CHECK_N, len(audit))):
                best = max(range(len(ovs)), key=lambda i: ovs[i])
                verdict = "COUNTED" if ovs[best] >= ANSWER_OVERLAP else "not counted"
                print(f"\nQ: {item['q'][:90]}")
                print(f"Expected: {' '.join(str(item['answer']).split())[:140]}")
                print(f"Best chunk (overlap {ovs[best]:.2f}, rank {best + 1}, {verdict}): "
                      f"{' '.join(hits[best].text.split())[:220]}")