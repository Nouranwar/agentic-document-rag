import os
import sys
import json

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
CHUNKS_PATH = os.path.join(PROJECT_ROOT, "docs", "ai_history_chunks.json")

KNOWN_FIELDS = {
    "source", "title", "author", "page", "chapter", "section",
    "era", "topics", "entities", "years", "chunk_index",
}
RANGE_OPS = ("gte", "lte", "gt", "lt")


def load_chunks(path=CHUNKS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- matching
def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _in_range(v, cond):
    if "gte" in cond and not v >= cond["gte"]:
        return False
    if "lte" in cond and not v <= cond["lte"]:
        return False
    if "gt" in cond and not v > cond["gt"]:
        return False
    if "lt" in cond and not v < cond["lt"]:
        return False
    return True


def _match(meta, field, cond):
    """
    Supported conditions for any field:
      "ai_winters"                      equals (or, for list fields, contains)
      ["birth", "ai_winters"]           any of
      {"all": ["risks", "geopolitics"]} must contain ALL (list fields)
      {"any": [...]}                    must contain ANY
      {"contains": "war"}               case-insensitive substring
      {"gte": 30, "lte": 40}            numeric range (for `years`: any year in range)
      {"not": <any condition above>}    negation
    Several operators in one dict are combined with AND.
    """
    if field not in KNOWN_FIELDS:
        raise ValueError(f"Unknown filter field: {field!r}. Valid: {sorted(KNOWN_FIELDS)}")

    values = _as_list(meta.get(field))

    if isinstance(cond, dict):
        if "not" in cond:
            return not _match(meta, field, cond["not"])

        ok = True
        if "all" in cond:
            ok = ok and all(c in values for c in cond["all"])
        if "any" in cond:
            ok = ok and any(c in values for c in cond["any"])
        if "contains" in cond:
            needle = str(cond["contains"]).lower()
            ok = ok and any(needle in str(v).lower() for v in values)
        if any(op in cond for op in RANGE_OPS):
            ok = ok and any(_in_range(v, cond) for v in values if isinstance(v, (int, float)))
        return ok

    wanted = cond if isinstance(cond, list) else [cond]
    return any(w in values for w in wanted)


def filter_chunks(chunks, filters, keyword=None):
    """Return chunks whose metadata satisfies ALL filters (and contain `keyword`, if given)."""
    filters = filters or {}
    kw = keyword.lower() if keyword else None
    return [
        c for c in chunks
        if all(_match(c["metadata"], f, cond) for f, cond in filters.items())
        and (kw is None or kw in c["text"].lower())
    ]


# ---------------------------------------------------------------- inspection helpers
def available_values(chunks, field):
    """Counts of every value a field takes, to see what you can filter on."""
    counts = {}
    for c in chunks:
        for v in _as_list(c["metadata"].get(field)):
            counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def show(result, limit=3):
    for c in result[:limit]:
        m = c["metadata"]
        print(f"    p.{m['page']} | {m['chapter']} > {m['section']} | {c['text'][:70]!r}")
    if len(result) > limit:
        print(f"    ... and {len(result) - limit} more")


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    chunks = load_chunks()
    print(f"total chunks: {len(chunks)}\n")

    # Optional: python -m src.metadata.filterating_metadata '{"era": "ai_winters"}' [keyword]
    if len(sys.argv) > 1:
        filters = json.loads(sys.argv[1])
        keyword = sys.argv[2] if len(sys.argv) > 2 else None
        result = filter_chunks(chunks, filters, keyword)
        print(f"{filters}  keyword={keyword!r}  ->  {len(result)} chunks")
        show(result, limit=10)
        sys.exit(0)

    print("available values")
    for field in ("era", "topics", "entities"):
        print(f"  {field}: {available_values(chunks, field)}")
    print()

    examples = [
        {"era": "ai_winters"},
        {"topics": ["warfare"]},
        {"topics": {"all": ["risks", "geopolitics"]}},
        {"entities": {"all": ["OpenAI", "Anthropic"]}},
        {"entities": ["Anthropic"]},
        {"era": ["birth", "ai_winters"]},
        {"page": {"gte": 30, "lte": 40}},
        {"years": {"gte": 1990, "lte": 2010}},
        {"chapter": {"contains": "warfare"}},
        {"topics": ["warfare"], "era": {"not": "contemporary_2026"}},
        {"chapter": "Countries Dominating Artificial Intelligence", "entities": ["China"]},
    ]

    for f in examples:
        result = filter_chunks(chunks, f)
        print(f"{f}  ->  {len(result)} chunks")
        show(result, limit=2)
        print()

    # filter + keyword search combined
    result = filter_chunks(chunks, {"era": "ai_winters"}, keyword="expert systems")
    print(f"era=ai_winters + keyword 'expert systems'  ->  {len(result)} chunks")
    show(result, limit=2)