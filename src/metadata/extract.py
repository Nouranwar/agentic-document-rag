import glob
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

try:
    import pymupdf
except ImportError:  # older PyMuPDF
    import fitz as pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "docs"))     # PDFs are read from here
OUTPUT_DIR = os.path.join(DOCS_DIR, "metadata")

CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_CHARS = 900, 150, 80
MIN_CHAPTER_CHARS = 300          # shorter chapters are merged into the previous one
TOP_KEYWORDS = 5
MIN_ENTITY_COUNT = 2             # a name must appear this often in the document
MAX_ENTITIES_PER_CHUNK = 10

# Sections to drop: references / bibliography / index / table of contents (EN, FR, ES, DE, AR)
SKIP_CHAPTERS = re.compile(
    r"^(?:(?:chapter|section|part|appendix|chapitre|cap[i\u00ed]tulo|kapitel|\u0641\u0635\u0644|\u0645\u0644\u062d\u0642)\s*)?"
    r"[\dIVXLivxl]*[\s.\u2013:\-]*"
    r"(?:references?|bibliography|works cited|index|(?:table of )?contents|"
    r"r[\u00e9e]f[\u00e9e]rences?|bibliographie|table des mati[\u00e8e]res|sommaire|"
    r"referencias?|bibliograf[\u00eda]a|[\u00edi]ndice|"
    r"literatur(?:verzeichnis)?|quellen|inhalt(?:sverzeichnis)?|"
    r"\u0627\u0644\u0645\u0631\u0627\u062c\u0639|\u0627\u0644\u0645\u0635\u0627\u062f\u0631|"
    r"\u0642\u0627\u0626\u0645\u0629 \u0627\u0644\u0645\u0631\u0627\u062c\u0639|\u0641\u0647\u0631\u0633|"
    r"\u0627\u0644\u0645\u062d\u062a\u0648\u064a\u0627\u062a)$", re.I)
BAD_TITLE = re.compile(r"(^microsoft word|\.(docx?|pdf|tex|indd)$|^untitled)", re.I)
# "Figure 3", "Table 2", "Fig. 1", "Abb. 4", "Figura 2", "\u0634\u0643\u0644 3", "\u062c\u062f\u0648\u0644 1"
CAPTION_RE = re.compile(
    r"^(fig(?:ure|ura)?\.?|tab(?:le|la|leau|elle)?\.?|chart|abb\.?|\u0634\u0643\u0644|\u062c\u062f\u0648\u0644|\u0631\u0633\u0645)\s*\d", re.I)
CITATION_RE = re.compile(r"\((?:[A-Z][^()]*?)\d{4}[a-z]?[^()]*\)")                 # (Author, 2015)
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})s?\b")
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'\u2019][^\W\d_]+)*")                       # unicode-aware words
SENT_BREAK = re.compile(r"(?:[.!?\u061F\u2026][\"')\]\u201d\u2019]?\s|[\u3002\uff01\uff1f][\u300d\u201d]?)")
SENT_END = (".", "!", "?", ":", '"', "\u201d", ")", "\u2026", "\u061F", "\u06D4", "\u3002", "\uff01", "\uff1f")
BULLET_RE = re.compile(r"^([\u2022\u25aa\u25cf\u25e6\-\u2013*]|\(?\d{1,3}[.)])\s+")
PAGE_NO_RE = re.compile(
    r"(?:(?:page|p\.?|p\u00e1g\.?|seite|\u0635\u0641\u062d\u0629)\s*\d{1,4}|\d{1,3}"
    r"|\d{1,4}\s*(?:of|/|de|von|\u0645\u0646)\s*\d{1,4}|[-\u2013\u2014]\s*\d{1,4}\s*[-\u2013\u2014])", re.I)

STOPWORDS = set("""
a about above after again all also among an and any are as at be because been before being between both but by
can could did do does during each even few first for from further had has have having he her here his how however
i if in into is it its like many may more most much must new no nor not of often on one only or other our out over
own per same she should since so some still such than that the their them then there these they this those three
through to too two under until up use used using very via was we well were what when where which while who whom why
will with within without would you your
""".split())

#pdf has been processed and metadata has been extracted
def bytes_hash(data):
    return hashlib.sha1(data).hexdigest()[:12]

#name of file
def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "doc"


def save_json(path, data):
    """Atomic write, so a crash can't leave a corrupt cache file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

#reconstruct pdf text from spans, adding spaces where the PDF had a gap between words
def join_spans(spans):
    out, prev = "", None
    for s in spans:
        t = s["text"]
        if (prev and t and s["bbox"][0] - prev["bbox"][2] > 0.12 * max(s["size"], 1)
                and not out.endswith((" ", "\u00a0")) and not t.startswith((" ", "\u00a0"))):
            out += " "
        out += t
        prev = s
    return out.strip()

#Extract text from a PDF while preserving information about each line's page, font size, and bold styling.
def read_lines(doc):
    lines = []
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = join_spans(line["spans"])
                if text:
                    main = max(line["spans"], key=lambda s: len(s["text"].strip()))
                    lines.append({"page": page_no, "text": text, "size": round(main["size"] * 2) / 2,
                                  "bold": bool(main["flags"] & 16) or "bold" in main["font"].lower()})
    return lines



#redundancy removal: drop page numbers and repeated headers/footers (e.g., "Chapter 3" on every page)
def drop_noise(lines, n_pages):
    """Remove page numbers and running headers/footers."""
    norm = lambda t: re.sub(r"\d+", "#", t.lower())
    pages_seen = defaultdict(set)
    for l in lines:
        pages_seen[norm(l["text"])].add(l["page"])
    repeated = set()
    if n_pages >= 4:
        repeated = {k for k, p in pages_seen.items() if len(p) >= max(3, 0.4 * n_pages)}
    return [l for l in lines
            if not PAGE_NO_RE.fullmatch(l["text"].strip()) and norm(l["text"]) not in repeated]


#uses font size and bold styling to identify headings.
def tag_headings(lines):
    weight = Counter()
    for l in lines:
        weight[l["size"]] += len(l["text"])
    body = weight.most_common(1)[0][0]
    use_bold = sum(len(l["text"]) for l in lines if l["bold"]) / max(1, sum(weight.values())) < 0.4

    for l in lines:
        t = l["text"]
        if (len(t) < 2 or len(t) > 90 or t[0].islower()
                or not any(c.isalpha() for c in t) or CAPTION_RE.match(t)):
            l["heading"] = False
        elif l["size"] >= body * 1.15:
            l["heading"] = True
        else:
            l["heading"] = (use_bold and l["bold"] and l["size"] >= body
                            and len(t) < 70 and not t.endswith((".", ",", ";", ":")))
    return lines

#headings that are split across multiple lines are merged into a single heading, while other lines remain as text lines.
def group_items(lines):
    """Merge wrapped multi-line headings; everything else stays a text line."""
    items = []
    for l in lines:
        last = items[-1] if items else None
        if not l["heading"]:
            items.append({"kind": "text", "text": l["text"], "page": l["page"]})
        elif (last and last["kind"] == "heading" and last["size"] == l["size"]
              and last["page"] == l["page"] and len(last["text"]) < 90):
            last["text"] += " " + l["text"]
        else:
            items.append({"kind": "heading", "text": l["text"], "size": l["size"], "page": l["page"]})
    return items


def heading_levels(items):
    """Biggest heading size = level 1, next = 2... A lone biggest heading is the document title."""
    counts = Counter(i["size"] for i in items if i["kind"] == "heading")
    sizes = sorted(counts, reverse=True)
    if len(sizes) > 1 and counts[sizes[0]] == 1:
        sizes = sizes[1:]
    return {s: min(n, 3) for n, s in enumerate(sizes, start=1)}


# ---------------------------------------------------------------- 3. chapters
# ch["marks"] = [(text_offset, page, section_title), ...] -> lets us find page/section of any position.
# Create an empty chapter structure
def new_chapter(title, page):
    return {"title": title, "text": "", "open": False, "marks": [(0, page, title)]}

#Record the location of a page or section boundary within a chapter's text.
def mark(ch, page, section=None):
    _, last_page, last_sec = ch["marks"][-1]
    section = section or last_sec
    if (page, section) != (last_page, last_sec):
        ch["marks"].append((len(ch["text"]), page, section))

#Append a text line to a chapter while joining lines into paragraphs and repairing words broken by PDF line wrapping.
#exam-
#ple
def add_text(ch, text, page):
    """Append a line, re-flowing PDF hard line-breaks into paragraphs (and fixing 'exam-\\nple')."""
    if ch["open"] and not BULLET_RE.match(text):
        prev = ch["text"].rstrip("\n")
        if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha() and text[:1].islower():
            ch["text"] = prev[:-1]
        else:
            ch["text"] = prev + " "
    mark(ch, page)
    ch["text"] += text + "\n"
    ch["open"] = not text.rstrip().endswith(SENT_END)


def add_subsection(ch, title, page):
    mark(ch, page, title)
    ch["text"] += title + "\n"
    ch["open"] = False

#Merge a very short chapter into the previous chapter without losing its content or section-location information.
def merge_into(prev, ch):
    """Fold a tiny chapter into the previous one so its text isn't lost."""
    base = len(prev["text"])
    body = base + len(ch["title"]) + 1
    prev["marks"] += [(base, ch["marks"][0][1], ch["title"])] + [(body + o, p, s) for o, p, s in ch["marks"]]
    prev["text"] += ch["title"] + "\n" + ch["text"]


def locate(ch, pos):
    _, page, section = [m for m in ch["marks"] if m[0] <= pos][-1]
    return section, page


def build_chapters(items, levels):
    chapters, cur = [], None
    for it in items:
        if it["kind"] == "heading":
            lvl = levels.get(it["size"], 0)
            if lvl == 0:
                continue                                        # document title
            if cur is not None and lvl == 1 and not cur["text"].strip():
                cur["title"] += " \u2013 " + it["text"]         # stacked titles: "Chapter 3" + "Origins"
                cur["marks"][0] = (0, cur["marks"][0][1], cur["title"])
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
    keep = [c for c in chapters if not SKIP_CHAPTERS.match(c["title"].strip())]
    if len(keep) > 1 and keep[0]["title"] == "Front matter" and len(keep[0]["text"]) < 800:
        keep = keep[1:]                                         # cover page
    merged = []
    for c in keep:
        if merged and len(c["text"].strip()) < MIN_CHAPTER_CHARS:
            merge_into(merged[-1], c)
        else:
            merged.append(c)
    return [c for c in merged if len(c["text"].strip()) >= MIN_CHUNK_CHARS]


#Determine the document's title, author, and total number of pages.
def doc_info(doc, filename, lines):
    title = ((doc.metadata or {}).get("title") or "").strip()
    if BAD_TITLE.search(title):
        title = ""
    first = [l for l in lines if l["page"] == 1]
    if not title and first:
        big = max(l["size"] for l in first)
        title = " ".join(l["text"] for l in first if l["size"] == big)[:150]
    return {
        "title": title or re.sub(r"[_\-]+", " ", os.path.splitext(filename)[0]).strip(),
        "author": ((doc.metadata or {}).get("author") or "").strip() or "unknown",
        "total_pages": len(doc),
    }


# Split chapter text into chunks while trying to preserve sentence and word boundaries.
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """[(start_offset, chunk_text)], cut at sentence/line/word ends, never mid-word."""
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window, cut = start + int(size * 0.75), -1
            for m in SENT_BREAK.finditer(text, window, end):
                cut = m.end()
            if cut == -1:
                nl = text.rfind("\n", window, end)
                cut = nl + 1 if nl != -1 else text.rfind(" ", window, end)
            if cut > start:
                end = cut
        chunks.append((start, text[start:end].strip()))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        while start < n and not text[start].isspace():
            start += 1
    return chunks


#  keywords (TF-IDF over the doc's own chunks)
def candidates(text):
    grams = []
    for frag in re.split(r"[.,;:!?()\[\]\"\u201c\u201d\n]+", CITATION_RE.sub(" ", text).lower()):
        words = [w for w in TOKEN_RE.findall(frag) if len(w) >= 3]
        for i, w in enumerate(words):
            if w in STOPWORDS:
                continue
            grams.append(w)
            if i + 1 < len(words) and words[i + 1] not in STOPWORDS:
                grams.append(f"{w} {words[i + 1]}")
    return grams

#Rank keyword candidates for each chunk and select the top keywords.
def extract_keywords(chunks, k=TOP_KEYWORDS):
    per_chunk = [Counter(candidates(c)) for c in chunks]
    df = Counter(g for c in per_chunk for g in c)
    n = len(chunks)
    result = []
    for counts in per_chunk:
        scored = []
        for g, tf in counts.items():
            bigram = " " in g
            if (bigram and df[g] < 2) or (not bigram and n >= 5 and df[g] > 0.5 * n):
                continue                                        # lone phrase / too common to be informative
            scored.append((tf * (math.log((n + 1) / df[g]) + 1) * (1.5 if bigram else 1.0), g))
        picked = []
        for _, g in sorted(scored, reverse=True):
            if not any(set(g.split()) & set(p.split()) for p in picked):
                picked.append(g)
                if len(picked) == k:
                    break
        result.append(picked)
    return result


#  entities (recurring proper nouns + acronyms)
#Artificial intelligence is a field of
#computer science.
def flat_text(text):
    """Re-join lines broken mid-sentence and drop (Author, 2020) citations."""
    return re.sub(r"\s+", " ", CITATION_RE.sub(" ", re.sub(r"(?<![.!?:])\n", " ", text)))

# capitalized_runs() finds sequences of capitalized words in the text, which may indicate proper nouns or acronyms. It returns a list of tuples containing the starting index and the list of capitalized words in each run.
def capitalized_runs(text):
    """[(start, [words])]: runs of Capitalized words separated by one space (Latin, Cyrillic, Greek...)."""
    runs, cur, end = [], None, -2
    for m in TOKEN_RE.finditer(text):
        w = m.group(0)
        if len(w) > 1 and w[0].isupper():
            if cur and m.start() == end + 1 and text[end] == " ":
                cur[1].append(w)
            else:
                cur = (m.start(), [w])
                runs.append(cur)
            end = m.end()
        else:
            cur = None
    return runs

#that is found 2 or more than 2
def find_entities(full_text):
    """Recurring capitalized names + acronyms. Caseless scripts (Arabic, CJK) rely on the LLM entities instead."""
    full_text = flat_text(full_text)
    counts = Counter()
    for start, tokens in capitalized_runs(full_text):
        if len(tokens) == 1 and tokens[0].isupper():
            continue                                            # acronyms are counted below
        stripped = False
        while tokens and tokens[0].lower() in STOPWORDS:
            tokens.pop(0)
            stripped = True
        while tokens and tokens[-1].lower() in STOPWORDS:
            tokens.pop()
        if not tokens:
            continue
        if len(tokens) == 1 and not stripped:
            i = start - 1
            while i >= 0 and full_text[i].isspace():
                i -= 1
            if i < 0 or full_text[i] in ".!?:\u061F":            # sentence start: can't tell if it's a name
                continue
        counts[" ".join(tokens)] += 1
    counts.update(w for w in TOKEN_RE.findall(full_text)
                  if 2 <= len(w) <= 6 and w.isupper() and w.lower() not in STOPWORDS)
    return {e: c for e, c in counts.most_common(300) if c >= MIN_ENTITY_COUNT}


# ---------------------------------------------------------------- 8. optional LLM enrichment (Qwen on Groq)
DEFAULT_MODEL = "qwen/qwen3.8-27b"                              # override with GROQ_MODEL in .env
GROQ_BASE_URL = "https://api.groq.com/openai/v1"                # override with GROQ_BASE_URL in .env
# Groq's Cloudflare rejects Python's default User-Agent with 403 / error 1010.
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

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


def qwen_llm():
    """Returns prompt -> text. Needs GROQ_API_KEY (env var or .env)."""
    try:
        from dotenv import find_dotenv, load_dotenv
        load_dotenv(find_dotenv(usecwd=True) or find_dotenv(), override=True, encoding="utf-8-sig")
    except ImportError:
        pass                                                    # fall back to real environment variables
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    model = (os.getenv("GROQ_MODEL") or DEFAULT_MODEL).strip()
    url = (os.getenv("GROQ_BASE_URL") or GROQ_BASE_URL).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT, "Authorization": f"Bearer {key}"}
    qwen3 = "qwen3" in model.lower()                            # Qwen3 "thinks" first: switch that off
    print(f"[info] LLM: {model} via Groq")

    def call(prompt):
        payload = {"model": model, "temperature": 0, "max_tokens": 1000,
                   "messages": [{"role": "user", "content": prompt + ("\n/no_think" if qwen3 else "")}]}
        if qwen3:
            payload["reasoning_effort"] = "none"
        req = urllib.request.Request(url, json.dumps(payload).encode("utf-8"), headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep((3, 10, 30)[attempt])            # rate limited / server hiccup
                    continue
                raise RuntimeError(f"Groq HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}")
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < 3:
                    time.sleep((3, 10, 30)[attempt])
                    continue
                raise RuntimeError(f"cannot reach Groq: {e}")
    return call


def resolve_llm(use_llm=True, llm_fn=None):
    """The function to call the LLM with, or None (with one warning) if it can't be used."""
    if not use_llm:
        return None
    if llm_fn:
        return llm_fn
    try:
        return qwen_llm()
    except RuntimeError as e:
        print(f"[warn] LLM step disabled: {e}. Continuing with rule-based metadata.")
        return None


def llm_json(llm_fn, prompt):
    text = re.sub(r"<think>.*?</think>", "", llm_fn(prompt), flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the model answer")
    return json.loads(m.group(0))

#Clean a list of values returned by the LLM, remove empty items and duplicates, and enforce a maximum length.
def clean_list(value, limit, lower=False):
    if not isinstance(value, list):
        return []
    out = [str(v).strip().lower() if lower else str(v).strip() for v in value if str(v).strip()]
    return list(dict.fromkeys(out))[:limit]


#Enrich each chapter with an LLM-generated summary, topics, and entities, then optionally generate a summary for the whole document.
def enrich(chapters, info, llm_fn):
    """Adds ch['llm'] = {summary, topics, entities} per chapter, plus info['summary'/'topics']."""
    failures = 0
    for ch in chapters:
        text = ch["text"] if len(ch["text"]) <= 6000 else ch["text"][:4000] + "\n[...]\n" + ch["text"][-2000:]
        try:
            d = llm_json(llm_fn, CHAPTER_PROMPT.format(title=ch["title"], text=text))
            ch["llm"] = {"summary": str(d.get("summary", "")).strip(),
                         "topics": clean_list(d.get("topics"), 6, lower=True),
                         "entities": clean_list(d.get("entities"), 10)}
            failures = 0
        except Exception as e:
            failures += 1
            print(f"[warn] LLM skipped for chapter '{ch['title'][:40]}': {e}")
            if failures >= 3:
                print("[warn] LLM keeps failing, continuing without it")
                break

    done = [ch for ch in chapters if ch.get("llm", {}).get("summary")]
    info["llm"] = any(ch.get("llm") for ch in chapters)
    if len(done) > 1:
        try:
            lines = "\n".join(f"- {ch['title']}: {ch['llm']['summary']}" for ch in done)
            d = llm_json(llm_fn, DOC_PROMPT.format(title=info["title"], summaries=lines))
            info["summary"] = str(d.get("summary", "")).strip()
            info["topics"] = clean_list(d.get("topics"), 8, lower=True)
        except Exception as e:
            print(f"[warn] LLM document summary skipped: {e}")
    elif done:
        info["summary"], info["topics"] = done[0]["llm"]["summary"], done[0]["llm"]["topics"]


# ---------------------------------------------------------------- 9. records
def build_records(chapters, info, source_name, fhash):
    doc_id = f"{slug(os.path.splitext(source_name)[0])}_{fhash[:6]}"
    raw = [(ch, start, chunk) for ch in chapters for start, chunk in chunk_text(ch["text"])
           if len(chunk) >= MIN_CHUNK_CHARS]
    if not raw:
        return []

    keywords = extract_keywords([c for _, _, c in raw])
    entity_counts = find_entities("\n".join(ch["text"] for ch in chapters))
    pattern = None
    if entity_counts:
        pattern = re.compile(r"\b(" + "|".join(re.escape(e) for e in sorted(entity_counts, key=len, reverse=True)) + r")\b")

    records = []
    for n, ((ch, start, chunk), kws) in enumerate(zip(raw, keywords)):
        section, page = locate(ch, start + len(chunk) // 2)
        flat = flat_text(chunk)
        years = sorted({int(y) for y in YEAR_RE.findall(CITATION_RE.sub(" ", chunk) + f" {ch['title']} {section}")})
        label = ch["title"] if section == ch["title"] else f'{ch["title"]} > {section}'
        llm = ch.get("llm", {})
        llm_ents = [e for e in llm.get("entities", []) if re.search(rf"\b{re.escape(e)}\b", flat, re.I)]
        rule_ents = []
        if pattern:
            seen = list(dict.fromkeys(pattern.findall(flat)))
            rule_ents = sorted(seen, key=lambda e: -entity_counts[e])[:MAX_ENTITIES_PER_CHUNK]
        ents = list(dict.fromkeys(llm_ents + rule_ents))[:MAX_ENTITIES_PER_CHUNK + 2]
        records.append({
            "id": f"{doc_id}_{n}",
            "text": chunk,
            "embed_text": f"{label}\n{chunk}",
            "metadata": {
                "source": source_name, "doc_id": doc_id, "title": info["title"], "author": info["author"],
                "total_pages": info["total_pages"], "page": page, "chapter": ch["title"], "section": section,
                "keywords": kws, "topics": llm.get("topics", []), "entities": ents,
                "chapter_summary": llm.get("summary", ""), "doc_summary": info.get("summary", ""),
                "doc_topics": info.get("topics", []), "years": years, "chunk_index": n,
                "file_hash": fhash, "llm": bool(info.get("llm")),
            },
        })
    return records


# ---------------------------------------------------------------- pipeline
def safe_name(filename):
    """File name only (no folders), with a filesystem-safe stem."""
    stem = os.path.splitext(os.path.basename(filename or "upload.pdf"))[0]
    return (re.sub(r"[^\w\-. ]+", "_", stem).strip() or "upload") + ".pdf"

#Coordinate the PDF extraction and metadata-building steps for one PDF.
def extract_records(data, filename, llm_fn=None):
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password-protected")
        lines = read_lines(doc)
        if not lines:
            raise ValueError("no extractable text (scanned PDF? it needs OCR first)")
        lines = drop_noise(lines, len(doc))
        if not lines:
            raise ValueError("no text left after removing headers/footers")
        info = doc_info(doc, filename, lines)
        items = group_items(tag_headings(lines))
        chapters = filter_chapters(build_chapters(items, heading_levels(items)))
        if len(chapters) == 1 and chapters[0]["title"] == "Front matter":      # no headings found at all
            chapters[0]["title"] = info["title"]
            chapters[0]["marks"][0] = (0, chapters[0]["marks"][0][1], info["title"])
        if llm_fn and chapters:
            enrich(chapters, info, llm_fn)
    finally:
        doc.close()
    return build_records(chapters, info, filename, bytes_hash(data))

#Process a PDF, save its metadata records to JSON, and reuse cached results when the PDF hasn't changed.
def process_bytes(data, filename, out_dir=OUTPUT_DIR, force=False, use_llm=True, llm_fn=None):
    """PDF bytes -> records, saved to <out_dir>/<name>_metadata.json (skipped if unchanged)."""
    filename = safe_name(filename)
    out = os.path.join(out_dir, f"{os.path.splitext(filename)[0]}_metadata.json")
    llm_fn = resolve_llm(use_llm, llm_fn)
    if not force and os.path.exists(out):
        try:
            old = load_json(out)
            meta = old[0]["metadata"]
            if meta["file_hash"] == bytes_hash(data) and (meta.get("llm") or not llm_fn):
                print(f"[skip] {filename} unchanged")
                return old
        except Exception:
            pass

    records = extract_records(data, filename, llm_fn)
    if not records:
        raise ValueError("no chunks produced (document too short?)")
    save_json(out, records)
    n_chapters = len({r["metadata"]["chapter"] for r in records})
    print(f"[ok]   {filename}: {n_chapters} chapters, {len(records)} chunks -> {out}")
    return records


def load_all(out_dir=OUTPUT_DIR):
    """For other modules: every saved record as (texts, embed_texts, metas, ids)."""
    texts, embed_texts, metas, ids = [], [], [], []
    for p in sorted(glob.glob(os.path.join(out_dir, "*_metadata.json"))):
        try:
            records = load_json(p)
        except Exception as e:
            print(f"[warn] cannot read {p}: {e}")
            continue
        for r in records:
            texts.append(r["text"])
            embed_texts.append(r["embed_text"])
            metas.append(r["metadata"])
            ids.append(r["id"])
    return texts, embed_texts, metas, ids


def pick_pdfs():
    """Open a native file window and return the chosen PDF paths."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                           # keep the dialog in front of the terminal
    try:
        return list(filedialog.askopenfilenames(title="Choose PDF file(s)", filetypes=[("PDF files", "*.pdf")]))
    finally:
        root.destroy()


def main():
    paths = pick_pdfs()
    if not paths:
        print("Nothing selected.")
        return
    llm_fn = resolve_llm()                                      # resolved once, not per file
    ok = 0
    for p in paths:
        try:
            with open(p, "rb") as f:
                process_bytes(f.read(), os.path.basename(p), llm_fn=llm_fn)
            ok += 1
        except Exception as e:
            print(f"[err]  {os.path.basename(p)}: {e}")
    print(f"Done: {ok}/{len(paths)} processed -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()