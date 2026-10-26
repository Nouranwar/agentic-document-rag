# pip install pymupdf
"""
Generic PDF -> chunks + metadata. Nothing is hardcoded to one document.
The LLM step (summary, topics, entities per chapter) is ON by default and can be fully FREE.

Terminal:
    python pdf_metadata.py                      # opens a file window: pick one or several PDFs
    python pdf_metadata.py --folder             # pick a folder of PDFs instead
    python pdf_metadata.py --provider groq      # ollama | groq | qwen | custom | anthropic (default: auto)
    python pdf_metadata.py --no-llm             # rule-based metadata only, no LLM, no API calls
    python pdf_metadata.py --force              # re-process PDFs that were already processed
    python pdf_metadata.py --models             # list the exact model names your provider offers (for LLM_MODEL)
    python pdf_metadata.py --headings           # diagnostics: shows fonts and detected headings (writes nothing)

FREE options (put the settings in .env; the script reads .env itself):

  1) Ollama - runs on your own computer, no account, no limits
        install from ollama.com, then in a terminal:   ollama pull qwen2.5:7b
        .env:   LLM_PROVIDER=ollama          (optional: LLM_MODEL=qwen2.5:3b for a smaller/faster model)
     With nothing else configured, Ollama is what the script tries.

  2) Groq - free API tier (rate limited, the script waits and retries on its own)
        .env:   LLM_PROVIDER=groq
                GROQ_API_KEY=gsk_...
                GROQ_MODEL=qwen/qwen3.8-27b           (optional, this is the default; any Groq model name works)

  3) Any other OpenAI-compatible service (OpenRouter ":free" models, Google Gemini, ...)
        .env:   LLM_PROVIDER=custom
                LLM_BASE_URL=https://openrouter.ai/api/v1            (Gemini: https://generativelanguage.googleapis.com/v1beta/openai)
                LLM_API_KEY=...
                LLM_MODEL=<a model name from that service>
     Free tiers and model names change often: check the service's own page.

Paid options: LLM_PROVIDER=qwen (QWEN_API_KEY, DashScope) or LLM_PROVIDER=anthropic (ANTHROPIC_API_KEY).

From code or an upload UI (bytes in, records out):
    records = process_bytes(data, filename)                    # LLM on, provider from .env
    records = process_bytes(data, filename, llm_fn=my_fn)      # your own LLM: my_fn(prompt: str) -> str
    records = process_bytes(data, filename, use_llm=False)     # rule-based only

If the LLM can't be used, it prints one warning and continues without it.

Output: docs/metadata/<pdf name>_metadata.json  (list of {id, text, embed_text, metadata})
"""
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

import pymupdf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")
OUTPUT_DIR = os.path.join(DOCS_DIR, "metadata")

# ---------------------------------------------------------------- config (generic, not per-document)
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 80
TOP_KEYWORDS = 5            # keywords per chunk
MIN_ENTITY_COUNT = 2        # a name must appear this often in the document to count as an entity
MAX_ENTITIES_PER_DOC = 300
MAX_ENTITIES_PER_CHUNK = 10

SKIP_CHAPTERS = re.compile(r"^(\d+\.?\s*)?(references|bibliography|works cited|index)$", re.I)
BAD_TITLE = re.compile(r"(^microsoft word|\.(docx?|pdf|tex|indd)$|^untitled)", re.I)
CITATION_RE = re.compile(r"\((?:[A-Z][^()]*?)\d{4}[a-z]?[^()]*\)")      # (Author, 2015)
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})s?\b")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']{2,}")
PROPER_RE = re.compile(r"\b[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)*\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")

STOPWORDS = set("""
a about above after again all also among an and any are as at be because been before being between both but by
can could did do does during each even few first for from further had has have having he her here his how however
i if in into is it its like many may more most much must new no nor not of often on one only or other our out over
own per same she should since so some still such than that the their them then there these they this those three
through to too two under until up use used using very via was we well were what when where which while who whom why
will with within without would you your
""".split())


# ---------------------------------------------------------------- small helpers
def bytes_hash(data):
    return hashlib.sha1(data).hexdigest()[:12]


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "doc"


def pretty_stem(path):
    return re.sub(r"[_\-]+", " ", os.path.splitext(os.path.basename(path))[0]).strip()


def title_years(*titles):
    found = set()
    for t in titles:
        found.update(int(y) for y in YEAR_RE.findall(t))
    return found


# ---------------------------------------------------------------- 1. read lines with font info
def join_spans(spans):
    out, prev = "", None
    for s in spans:
        t = s["text"]
        if prev is not None and t:
            gap = s["bbox"][0] - prev["bbox"][2]
            if (gap > 0.12 * max(s["size"], 1)
                    and not out.endswith((" ", "\u00a0"))
                    and not t.startswith((" ", "\u00a0"))):
                out += " "
        out += t
        prev = s
    return out.strip()


def read_lines(doc):
    lines = []
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = join_spans(line["spans"])
                if not text:
                    continue
                main = max(line["spans"], key=lambda s: len(s["text"].strip()))
                bold = bool(main["flags"] & 16) or "bold" in main["font"].lower()
                lines.append({
                    "page": page_no,
                    "text": text,
                    "size": round(main["size"] * 2) / 2,
                    "bold": bold,
                })
    return lines


def drop_noise(lines, n_pages):
    """Remove page numbers and running headers/footers (same line on many pages)."""
    def norm(t):
        return re.sub(r"\d+", "#", t.lower())

    pages_seen = defaultdict(set)
    for l in lines:
        pages_seen[norm(l["text"])].add(l["page"])
    repeated = set()
    if n_pages >= 4:
        repeated = {k for k, p in pages_seen.items() if len(p) >= max(3, 0.4 * n_pages)}

    page_no_re = re.compile(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", re.I)
    return [l for l in lines
            if not page_no_re.fullmatch(l["text"].strip()) and norm(l["text"]) not in repeated]


# ---------------------------------------------------------------- 2. detect headings from font statistics
def tag_headings(lines):
    weight = Counter()
    for l in lines:
        weight[l["size"]] += len(l["text"])
    body = weight.most_common(1)[0][0]                          # most common size = body text
    bold_share = sum(len(l["text"]) for l in lines if l["bold"]) / max(1, sum(weight.values()))
    use_bold = bold_share < 0.4                                 # if most text is bold, bold means nothing

    for l in lines:
        t = l["text"]
        if len(t) < 2 or len(t) > 90 or t[0].islower():
            l["heading"] = False
        elif l["size"] >= body * 1.15:
            l["heading"] = True
        else:
            l["heading"] = (use_bold and l["bold"] and l["size"] >= body
                            and len(t) < 70 and not t.endswith((".", ",", ";", ":")))
    return lines


def group_items(lines):
    """Merge wrapped multi-line headings; everything else stays a text line."""
    items = []
    for l in lines:
        if l["heading"]:
            last = items[-1] if items else None
            if (last and last["kind"] == "heading" and last["size"] == l["size"]
                    and last["page"] == l["page"] and len(last["text"]) < 90):
                last["text"] += " " + l["text"]
            else:
                items.append({"kind": "heading", "text": l["text"], "size": l["size"], "page": l["page"]})
        else:
            items.append({"kind": "text", "text": l["text"], "page": l["page"]})
    return items


def heading_levels(items):
    """Biggest heading size = level 1, next = level 2, ... A lone biggest heading is the doc title."""
    counts = Counter(i["size"] for i in items if i["kind"] == "heading")
    sizes = sorted(counts, reverse=True)
    if len(sizes) > 1 and counts[sizes[0]] == 1:
        sizes = sizes[1:]
    return {s: min(n, 3) for n, s in enumerate(sizes, start=1)}


# ---------------------------------------------------------------- 3. chapters with subsection/page positions
def new_chapter(title, page):
    return {"title": title, "page": page, "text": "",
            "parts": [{"offset": 0, "title": title, "page": page}],
            "pages": [(0, page)]}


def add_text(ch, text, page):
    if ch["pages"][-1][1] != page:
        ch["pages"].append((len(ch["text"]), page))
    ch["text"] += text + "\n"


def add_subsection(ch, title, page):
    if ch["pages"][-1][1] != page:
        ch["pages"].append((len(ch["text"]), page))
    ch["parts"].append({"offset": len(ch["text"]), "title": title, "page": page})
    ch["text"] += title + "\n"


def locate(ch, pos):
    title, page = ch["title"], ch["page"]
    for p in ch["parts"]:
        if p["offset"] <= pos:
            title = p["title"]
    for off, pg in ch["pages"]:
        if off <= pos:
            page = pg
    return title, page


def build_chapters(items, levels):
    chapters, cur = [], None
    for it in items:
        if it["kind"] == "heading":
            lvl = levels.get(it["size"], 0)
            if lvl == 0:
                continue                                         # document title
            if cur is not None and lvl == 1 and not cur["text"].strip():
                cur["title"] += " – " + it["text"]               # stacked titles: "Chapter 3" + "Origins"
                cur["parts"][0]["title"] = cur["title"]
            elif lvl == 1 or cur is None:
                cur = new_chapter(it["text"], it["page"])
                chapters.append(cur)
            else:
                add_subsection(cur, it["text"], it["page"])
        else:
            if cur is None:
                cur = new_chapter("Front matter", it["page"])
                chapters.append(cur)
            add_text(cur, it["text"], it["page"])
    return chapters


def filter_chapters(chapters):
    keep = [c for c in chapters
            if not SKIP_CHAPTERS.match(c["title"].strip()) and len(c["text"].strip()) >= MIN_CHUNK_CHARS]
    if len(keep) > 1 and keep[0]["title"] == "Front matter" and len(keep[0]["text"]) < 800:
        keep = keep[1:]                                          # cover page
    return keep


# ---------------------------------------------------------------- 4. document-level metadata
def doc_info(doc, pdf_path, lines):
    md = doc.metadata or {}
    title = (md.get("title") or "").strip()
    if BAD_TITLE.search(title):
        title = ""
    author = (md.get("author") or "").strip()

    first = [l for l in lines if l["page"] == 1]
    if not title and first:
        big = max(l["size"] for l in first)
        title = " ".join(l["text"] for l in first if l["size"] == big)[:150]
    if not author and first:
        m = re.search(r"\b[Bb]y\s+((?:[A-Z][\w.'\-]*\s?){2,4})", " ".join(l["text"] for l in first[:15]))
        if m:
            author = m.group(1).strip()

    return {
        "title": title or pretty_stem(pdf_path),
        "author": author or "unknown",
        "total_pages": len(doc),
    }


# ---------------------------------------------------------------- 5. chunking
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """[(start_offset, chunk_text)], cut at sentence/line ends and never mid-word."""
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = start + int(size * 0.75)
            cut = max(text.rfind(". ", window, end), text.rfind("\n", window, end))
            if cut != -1:
                end = cut + 1
        chunks.append((start, text[start:end].strip()))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        while start < n and not text[start].isspace():
            start += 1
    return chunks


# ---------------------------------------------------------------- 6. automatic keywords (TF-IDF over the doc's own chunks)
def candidates(text):
    grams = []
    for frag in re.split(r"[.,;:!?()\[\]\"“”\n]+", CITATION_RE.sub(" ", text).lower()):
        words = TOKEN_RE.findall(frag)
        for i, w in enumerate(words):
            if w in STOPWORDS:
                continue
            grams.append(w)
            if i + 1 < len(words) and words[i + 1] not in STOPWORDS:
                grams.append(f"{w} {words[i + 1]}")
    return grams


def extract_keywords(chunks, k=TOP_KEYWORDS):
    per_chunk = [Counter(candidates(c)) for c in chunks]
    df = Counter(g for c in per_chunk for g in c)
    n = len(chunks)
    result = []
    for counts in per_chunk:
        scored = []
        for g, tf in counts.items():
            is_bigram = " " in g
            if is_bigram and df[g] < 2:                       # phrase must recur to be a topic
                continue
            if not is_bigram and n >= 5 and df[g] > 0.6 * n:  # too common to be informative
                continue
            idf = math.log((n + 1) / df[g]) + 1
            scored.append((tf * idf * (1.5 if is_bigram else 1.0), g))
        scored.sort(reverse=True)

        picked = []
        for _, g in scored:
            if any(set(g.split()) & set(p.split()) for p in picked):   # avoid near-duplicates
                continue
            picked.append(g)
            if len(picked) == k:
                break
        result.append(picked)
    return result


# ---------------------------------------------------------------- 7. automatic entities (recurring proper nouns + acronyms)
def flat_text(text):
    """For entity detection: re-join lines broken mid-sentence and drop (Author, 2020) citations."""
    text = re.sub(r"(?<![.!?:])\n", " ", text)
    text = CITATION_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text)


def find_entities(full_text):
    full_text = flat_text(full_text)
    counts = Counter()
    for m in PROPER_RE.finditer(full_text):
        tokens = m.group(0).split()
        stripped = False
        while tokens and tokens[0].lower() in STOPWORDS:        # "The Netherlands" -> "Netherlands"
            tokens.pop(0)
            stripped = True
        while tokens and tokens[-1].lower() in STOPWORDS:       # "AI The" (heading + next line) -> "AI"
            tokens.pop()
        if not tokens:
            continue
        if len(tokens) == 1 and not stripped:
            before = full_text[:m.start()].rstrip()
            if not before or before[-1] in ".!?:":              # sentence start: can't tell if it's a name
                continue
        counts[" ".join(tokens)] += 1
    for a in ACRONYM_RE.findall(full_text):
        if a.lower() not in STOPWORDS:
            counts[a] += 1

    top = [(e, c) for e, c in counts.most_common() if c >= MIN_ENTITY_COUNT][:MAX_ENTITIES_PER_DOC]
    return dict(top)


def chunk_entities(chunk, entity_counts, pattern):
    if pattern is None:
        return []
    seen = list(dict.fromkeys(pattern.findall(flat_text(chunk))))
    seen.sort(key=lambda e: -entity_counts[e])
    return seen[:MAX_ENTITIES_PER_CHUNK]


# ---------------------------------------------------------------- 7b. optional LLM enrichment (one call per chapter)
LLM_MODEL = os.getenv("PDF_META_MODEL", "claude-haiku-5-5")

CHAPTER_PROMPT = """You are indexing a document for search. Read this chapter and return ONLY a JSON object:
{{"summary": "1-2 sentences, max 40 words",
  "topics": ["3-6 lowercase tags, 1-3 words each, naming what the chapter is about"],
  "entities": ["up to 10 proper names (people, organizations, products, places) that appear in the text"]}}
Write in the same language as the text. Do not invent entities that are not in the text.

Chapter title: {title}
Chapter text:
{text}"""

DOC_PROMPT = """Below are one-line summaries of the chapters of a document titled "{title}".
Return ONLY a JSON object: {{"summary": "2-3 sentences about the whole document",
"topics": ["4-8 lowercase tags, 1-3 words each"]}}
Write in the same language as the summaries.

{summaries}"""


def load_env():
    """Read KEY=VALUE lines from .env files (this folder and the ones above it, plus the current folder).
    Real environment variables win. Returns the .env files that were found."""
    folders, d = [], BASE_DIR
    for _ in range(4):
        folders.append(d)
        d = os.path.dirname(d)
    folders.append(os.getcwd())

    found = []
    for folder in folders:
        path = os.path.join(folder, ".env")
        if path in found or not os.path.isfile(path):
            continue
        found.append(path)
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:]
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = (x.strip() for x in line.split("=", 1))
                quoted = re.match(r"""^(["'])(.*?)\1(?:\s+#.*)?$""", value)
                if quoted:
                    value = quoted.group(2)
                elif " #" in value:
                    value = value.split(" #", 1)[0].strip()
                if key and value and not os.environ.get(key):
                    os.environ[key] = value
    return found


def anthropic_llm(model=LLM_MODEL):
    """Default LLM: pip install anthropic, and set ANTHROPIC_API_KEY. Returns a function prompt -> text."""
    env_files = load_env()
    if not os.getenv("ANTHROPIC_API_KEY"):
        where = f"found {', '.join(env_files)} but it has no ANTHROPIC_API_KEY=... line" if env_files \
            else "no .env file found next to the project or in the current folder"
        raise RuntimeError(f"ANTHROPIC_API_KEY is not set ({where})")
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("the 'anthropic' package is missing (pip install anthropic)")
    client = anthropic.Anthropic()

    def call(prompt):
        r = client.messages.create(model=model, max_tokens=700,
                                   messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    return call


# OpenAI-compatible services. Every setting can be overridden in .env (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY,
# or <PROVIDER>_BASE_URL / <PROVIDER>_MODEL / <PROVIDER>_API_KEY).
PRESETS = {
    "ollama": {"base": "http://localhost:11434/v1", "model": "qwen2.5:7b"},
    "groq":   {"base": "https://api.groq.com/openai/v1", "model": "qwen/qwen3.8-27b"},
    "qwen":   {"base": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "custom": {"base": None, "model": None},
}
# Groq sits behind Cloudflare, which rejects Python's default "Python-urllib" User-Agent with 403 / error 1010.
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_WAITS = (3, 10, 30)                                       # seconds, used when the server gives no Retry-After


def check_ollama(base, model):
    """Fail early, with the fix, if Ollama isn't running or the model isn't downloaded."""
    root = base[:-3] if base.endswith("/v1") else base
    try:
        with urllib.request.urlopen(f"{root}/api/tags", timeout=3) as r:
            names = [m.get("name", "") for m in json.load(r).get("models", [])]
    except Exception:
        raise RuntimeError("Ollama isn't running. Install it from ollama.com, start it, "
                           f"then run: ollama pull {model}")
    wanted = {model, model + ":latest"}
    if not any(n in wanted for n in names):
        raise RuntimeError(f"model '{model}' is not downloaded in Ollama. Run: ollama pull {model}")


def endpoint_settings(provider):
    """(base_url, model, api_key, is_local) for an OpenAI-compatible provider, from .env / environment / presets."""
    load_env()
    preset, prefix = PRESETS.get(provider, PRESETS["custom"]), provider.upper()
    base = (os.getenv("LLM_BASE_URL") or os.getenv(f"{prefix}_BASE_URL") or preset["base"] or "").rstrip("/")
    model = os.getenv("LLM_MODEL") or os.getenv(f"{prefix}_MODEL") or preset["model"]
    key = os.getenv("LLM_API_KEY") or os.getenv(f"{prefix}_API_KEY") or \
        (os.getenv("DASHSCOPE_API_KEY") if provider == "qwen" else None)
    return base, model, key, any(h in base for h in ("localhost", "127.0.0.1"))


def openai_compatible_llm(provider):
    """Any OpenAI-style /chat/completions endpoint (Ollama, Groq, DashScope, OpenRouter, Gemini...). No extra package."""
    base, model, key, local = endpoint_settings(provider)
    if not base:
        raise RuntimeError("LLM_BASE_URL is not set")
    if not model:
        raise RuntimeError("LLM_MODEL is not set")
    if not key and not local:
        raise RuntimeError(f"{provider.upper()}_API_KEY (or LLM_API_KEY) is not set")
    if provider == "ollama":
        check_ollama(base, model)

    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    timeout = 300 if local else 120                             # a local model can be slow on its first call

    # Qwen3 models "think" first, which can use up the whole answer budget: switch thinking off.
    qwen3 = "qwen3" in model.lower()
    opts = {"reasoning_effort": "none"} if (provider == "groq" and qwen3) else {}
    suffix = "\n/no_think" if qwen3 else ""

    def call(prompt):
        for attempt in range(len(RETRY_WAITS) + 2):
            body = json.dumps({"model": model, "temperature": 0, "max_tokens": 1000, **opts,
                               "messages": [{"role": "user", "content": prompt + suffix}]}).encode("utf-8")
            req = urllib.request.Request(f"{base}/chat/completions", data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode("utf-8", "ignore")
                if e.code == 400 and opts and "reasoning" in detail.lower():
                    opts.clear()                                # this model doesn't accept reasoning_effort
                    continue
                if e.code in RETRY_STATUS and attempt < len(RETRY_WAITS):    # free tiers: rate limited, wait and retry
                    try:
                        wait = min(float(e.headers.get("Retry-After")), 60)
                    except (TypeError, ValueError):
                        wait = RETRY_WAITS[attempt]
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"{provider} API HTTP {e.code}: {detail[:200]}")
            except urllib.error.URLError as e:
                raise RuntimeError(f"cannot reach {base}: {e.reason}")
    return call


def list_models(provider=None):
    """Print the model names the configured provider offers, so you can copy the exact one into LLM_MODEL."""
    load_env()
    provider = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower() or detect_provider()
    if provider == "anthropic":
        print("Anthropic models: see docs.claude.com (set PDF_META_MODEL).")
        return
    base, model, key, local = endpoint_settings(provider)
    if not base or (not key and not local):
        print(f"[err] {provider}: base URL or API key is not set (see the top of pdf_metadata.py).")
        return
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base}/models", headers=headers), timeout=30) as r:
            ids = sorted(m["id"] for m in json.load(r)["data"])
    except urllib.error.HTTPError as e:
        print(f"[err] {provider} HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}")
        return
    except Exception as e:
        print(f"[err] cannot list models from {base}: {e}")
        return
    print(f"{provider}: {len(ids)} models at {base}   (current LLM_MODEL = {model!r}, "
          f"{'available' if model in ids else 'NOT in this list'})")
    for i in ids:
        print("  ", i)


PROVIDERS = {"anthropic": anthropic_llm,
             **{name: (lambda n=name: openai_compatible_llm(n)) for name in PRESETS}}


def detect_provider():
    """Pick whatever is set up. If nothing is, try free local Ollama."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_BASE_URL"):
        return "qwen"
    if os.getenv("LLM_BASE_URL"):
        return "custom"
    return "ollama"


def resolve_llm(use_llm=True, llm_fn=None, provider=None):
    """Return the function to call the LLM with, or None (with one warning) if it can't be used."""
    if not use_llm:
        return None
    if llm_fn is not None:
        return llm_fn

    load_env()
    provider = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower() or detect_provider()
    if provider not in PROVIDERS:
        print(f"[warn] LLM step disabled: unknown provider {provider!r} (use one of {sorted(PROVIDERS)}).")
        return None
    try:
        fn = PROVIDERS[provider]()
    except RuntimeError as e:
        print(f"[warn] LLM step disabled: {e}. Continuing with rule-based metadata "
              "(use --no-llm to silence this; free options are listed at the top of pdf_metadata.py).")
        return None
    print(f"[info] LLM provider: {provider}")
    return fn


def llm_json(llm_fn, prompt):
    text = re.sub(r"<think>.*?</think>", "", llm_fn(prompt), flags=re.S)      # reasoning models (Qwen3...)
    raw = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0))


def clean_list(value, limit, lower=False):
    if not isinstance(value, list):
        return []
    out = [str(v).strip().lower() if lower else str(v).strip() for v in value if str(v).strip()]
    return list(dict.fromkeys(out))[:limit]


def sample_text(text, head=4000, tail=2000):
    return text if len(text) <= head + tail else text[:head] + "\n[...]\n" + text[-tail:]


def enrich(chapters, info, llm_fn):
    """Adds ch['llm'] = {summary, topics, entities} per chapter, and info['summary'/'topics'] for the document."""
    failures = 0
    for ch in chapters:
        try:
            d = llm_json(llm_fn, CHAPTER_PROMPT.format(title=ch["title"], text=sample_text(ch["text"])))
            ch["llm"] = {
                "summary": str(d.get("summary", "")).strip(),
                "topics": clean_list(d.get("topics"), 6, lower=True),
                "entities": clean_list(d.get("entities"), 10),
            }
        except Exception as e:
            failures += 1
            print(f"[warn] LLM skipped for chapter '{ch['title'][:40]}': {e}")
            if failures >= 3:
                print("[warn] too many LLM failures, continuing without it")
                break

    done = [ch for ch in chapters if ch.get("llm")]
    info["llm"] = bool(done)
    summaries = [ch["llm"]["summary"] for ch in done if ch["llm"]["summary"]]
    if len(summaries) > 1:
        try:
            lines = "\n".join(f"- {ch['title']}: {ch['llm']['summary']}" for ch in done if ch["llm"]["summary"])
            d = llm_json(llm_fn, DOC_PROMPT.format(title=info["title"], summaries=lines))
            info["summary"] = str(d.get("summary", "")).strip()
            info["topics"] = clean_list(d.get("topics"), 8, lower=True)
        except Exception as e:
            print(f"[warn] LLM document summary skipped: {e}")
    elif summaries:
        info["summary"], info["topics"] = summaries[0], done[0]["llm"]["topics"]


# ---------------------------------------------------------------- 8. records
def build_records(chapters, info, source_name, fhash):
    doc_id = f"{slug(os.path.splitext(source_name)[0])}_{fhash[:6]}"

    raw = []
    for ch in chapters:
        for start, chunk in chunk_text(ch["text"]):
            if len(chunk) >= MIN_CHUNK_CHARS:
                raw.append((ch, start, chunk))
    if not raw:
        return []

    keywords = extract_keywords([c for _, _, c in raw])
    entity_counts = find_entities("\n".join(ch["text"] for ch in chapters))
    pattern = None
    if entity_counts:
        alts = sorted(entity_counts, key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(re.escape(e) for e in alts) + r")\b")

    records = []
    for n, ((ch, start, chunk), kws) in enumerate(zip(raw, keywords)):
        title, page = locate(ch, start + len(chunk) // 2)
        years = sorted({int(y) for y in YEAR_RE.findall(CITATION_RE.sub(" ", chunk))}
                       | title_years(ch["title"], title))
        label = ch["title"] if title == ch["title"] else f'{ch["title"]} > {title}'
        llm = ch.get("llm", {})
        llm_ents = [e for e in llm.get("entities", []) if re.search(rf"\b{re.escape(e)}\b", flat_text(chunk), re.I)]
        ents = list(dict.fromkeys(llm_ents + chunk_entities(chunk, entity_counts, pattern)))[:MAX_ENTITIES_PER_CHUNK + 2]
        records.append({
            "id": f"{doc_id}_{n}",
            "text": chunk,
            "embed_text": f"{label}\n{chunk}",
            "metadata": {
                "source": source_name,
                "doc_id": doc_id,
                "title": info["title"],
                "author": info["author"],
                "total_pages": info["total_pages"],
                "page": page,
                "chapter": ch["title"],
                "section": title,
                "keywords": kws,
                "topics": llm.get("topics", []),
                "entities": ents,
                "chapter_summary": llm.get("summary", ""),
                "doc_summary": info.get("summary", ""),
                "doc_topics": info.get("topics", []),
                "years": years,
                "chunk_index": n,
                "file_hash": fhash,
                "llm": bool(info.get("llm")),
            },
        })
    return records


# ---------------------------------------------------------------- pipeline
def safe_name(filename):
    """Keep only the file name (no folders) and a filesystem-safe stem."""
    stem = os.path.splitext(os.path.basename(filename or "upload.pdf"))[0]
    return (re.sub(r"[^\w\-. ]+", "_", stem).strip() or "upload") + ".pdf"


def extract_records(data, filename, llm_fn=None):
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        lines = read_lines(doc)
        if not lines:
            raise ValueError("no extractable text (scanned PDF? it needs OCR first)")
        lines = drop_noise(lines, len(doc))
        if not lines:
            raise ValueError("no text left after removing headers/footers")
        info = doc_info(doc, filename, lines)
        lines = tag_headings(lines)
        items = group_items(lines)
        chapters = filter_chapters(build_chapters(items, heading_levels(items)))
        if llm_fn and chapters:
            enrich(chapters, info, llm_fn)
    finally:
        doc.close()
    return build_records(chapters, info, filename, bytes_hash(data))


def output_path(filename, out_dir=OUTPUT_DIR):
    return os.path.join(out_dir, f"{os.path.splitext(filename)[0]}_metadata.json")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def process_bytes(data, filename, out_dir=OUTPUT_DIR, force=False, use_llm=True, llm_fn=None):
    """Uploaded PDF (raw bytes) -> records, saved to docs/metadata/<name>_metadata.json."""
    filename = safe_name(filename)
    out = output_path(filename, out_dir)
    h = bytes_hash(data)
    llm_fn = resolve_llm(use_llm, llm_fn)
    use_llm = llm_fn is not None
    if not force and os.path.exists(out):
        try:
            old = load_json(out)
            if old and old[0]["metadata"]["file_hash"] == h and (old[0]["metadata"].get("llm") or not use_llm):
                print(f"[skip] {filename} unchanged")
                return old
        except Exception:
            pass

    records = extract_records(data, filename, llm_fn)
    os.makedirs(out_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    chapters = list(dict.fromkeys(r["metadata"]["chapter"] for r in records))
    print(f"[ok]   {filename}: {len(chapters)} chapters, {len(records)} chunks -> {out}")
    return records


def load_all(out_dir=OUTPUT_DIR):
    """For other modules: reads every saved metadata file and returns texts, embed_texts, metas, ids."""
    texts, embed_texts, metas, ids = [], [], [], []
    for p in sorted(glob.glob(os.path.join(out_dir, "*_metadata.json"))):
        for r in load_json(p):
            texts.append(r["text"])
            embed_texts.append(r["embed_text"])
            metas.append(r["metadata"])
            ids.append(r["id"])
    return texts, embed_texts, metas, ids


def debug_headings(data, limit=60):
    """Show how fonts and headings were read, to see why chapters/sections came out the way they did."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        lines = drop_noise(read_lines(doc), len(doc))
    finally:
        doc.close()
    if not lines:
        print("No text found.")
        return
    tag_headings(lines)
    weight = Counter()
    for l in lines:
        weight[(l["size"], l["bold"])] += len(l["text"])
    print("font sizes (size, bold): characters of text")
    for (size, bold), n in sorted(weight.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {size:>5} {'bold' if bold else '    '}  {n}")
    heads = [l for l in lines if l["heading"]]
    print(f"\n{len(heads)} heading lines detected (first {limit}):")
    for l in heads[:limit]:
        print(f"  p.{l['page']:<3} {l['size']:>5} {'bold' if l['bold'] else '    '}  {l['text'][:80]}")


def pick_pdfs(folder=False):
    """Open a native file/folder window and return the chosen PDF paths (nothing to type)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        raise SystemExit("No file window available (tkinter missing). Use process_bytes() from code instead.")

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                           # keep the dialog in front of the terminal
    try:
        if folder:
            chosen = filedialog.askdirectory(title="Choose a folder with PDFs")
            paths = []
            for dirpath, _, files in os.walk(chosen) if chosen else []:
                paths += [os.path.join(dirpath, f) for f in files if f.lower().endswith(".pdf")]
            return sorted(paths)
        return list(filedialog.askopenfilenames(title="Choose PDF file(s)", filetypes=[("PDF files", "*.pdf")]))
    finally:
        root.destroy()


def process_files(paths, force=False, use_llm=True, llm_fn=None):
    if not paths:
        print("Nothing selected.")
        return
    llm_fn = resolve_llm(use_llm, llm_fn)                       # checked once, not per file
    use_llm = llm_fn is not None
    ok = 0
    for p in paths:
        try:
            with open(p, "rb") as f:                            # the file itself, read as bytes
                process_bytes(f.read(), os.path.basename(p), force=force, use_llm=use_llm, llm_fn=llm_fn)
            ok += 1
        except Exception as e:
            print(f"[err]  {os.path.basename(p)}: {e}")
    print(f"Done: {ok}/{len(paths)} processed -> {OUTPUT_DIR}")


if __name__ == "__main__":
    if "--provider" in sys.argv:
        i = sys.argv.index("--provider")
        if i + 1 < len(sys.argv):
            os.environ["LLM_PROVIDER"] = sys.argv[i + 1]
    if "--models" in sys.argv:                                  # list the models your provider offers
        list_models()
    elif "--headings" in sys.argv:                                # diagnostics only, writes nothing
        for p in pick_pdfs():
            print(f"\n=== {os.path.basename(p)}")
            with open(p, "rb") as f:
                debug_headings(f.read())
    else:
        process_files(pick_pdfs(folder="--folder" in sys.argv), force="--force" in sys.argv, use_llm="--no-llm" not in sys.argv)