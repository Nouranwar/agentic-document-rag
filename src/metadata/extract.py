# pip install pymupdf
import os
import re
import sys
import json
from collections import Counter

import pymupdf

# Avoid Windows console encoding errors with characters like – and ’
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))                 # .../src/metadata
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))    # folder containing src and docs
PDF_PATH = os.path.join(PROJECT_ROOT, "docs", "The-History-of-Artificial-Intelligence.pdf")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "docs", "ai_history_chunks.json")

SOURCE_NAME = "The-History-of-Artificial-Intelligence.pdf"
DOC_TITLE = "History of Artificial Intelligence"
DOC_AUTHOR = "Dr. Lucky Ogoo"

# ---------------------------------------------------------------- config
CHAPTERS = [
    "Abstract", "Executive Summary", "What Is Artificial Intelligence?",
    "Origins of AI (Before 1950)",
    "Birth of Artificial Intelligence (1950s–1960s)",
    "AI Winters (1970s–1990s)",
    "Rise of Machine Learning (1990s–2010)",
    "Deep Learning Revolution (2012–2020)",
    "Generative AI Revolution (2020–2026)",
    "Humanoid Artificial Intelligence and Robotics",
    "Artificial Intelligence Drones and Autonomous Systems",
    "Artificial Intelligence in Modern Warfare",
    "Countries Dominating Artificial Intelligence",
    "The Most Powerful Artificial Intelligence Companies (2026)",
    "Major Artificial Intelligence Tools and Technologies",
    "Threats and Risks of Artificial Intelligence",
    "What the World Should Be Worried About",
    "The Future of Artificial Intelligence Beyond 2026",
    "Conclusion",
    "References",
]


HEADING_KEYWORDS = {
    "history":     ["origins", "birth of", "dartmouth", "winter"],
    "ml_methods":  ["machine learning", "neural", "deep learning", "statistical"],
    "robotics":    ["humanoid", "robot"],
    "warfare":     ["warfare", "military", "weapons", "drone"],
    "geopolitics": ["countries", "geopolit", "arms race", "strategic implications"],
    "risks":       ["risk", "threat", "worried", "alignment", "displacement", "regulation"],
    "llm":         ["large language", "chatgpt", "generative"],
    "companies":   ["companies", "openai", "deepmind", "anthropic", "nvidia", "microsoft"],
}

# Headings the detector missed: this subsection marks where a chapter starts
CHAPTER_TRIGGERS = {
    "Machine Learning (ML)": "Modern Branches and Technologies of AI",
}

ERA_BY_CHAPTER = {
    "Origins of AI": "origins",
    "Birth of Artificial Intelligence": "birth",
    "AI Winters": "ai_winters",
    "Rise of Machine Learning": "machine_learning",
    "Deep Learning Revolution": "deep_learning",
    "Generative AI Revolution": "generative_ai",
    "The Future of Artificial Intelligence": "future",
}

TOPIC_KEYWORDS = {
    "history":     ["dartmouth", "turing", "mccarthy", "minsky", "eliza", "symbolic", "expert system"],
    "ml_methods":  ["machine learning", "neural network", "deep learning", "gpu", "backpropagation",
                    "reinforcement learning", "training"],
    "robotics":    ["humanoid", "robot", "boston dynamics", "optimus", "figure ai", "agility"],
    "warfare":     ["warfare", "autonomous weapons", "drone", "military", "swarm", "lethal"],
    "geopolitics": ["china", "united states", "european union", "arms race", "geopolit", "india", "israel"],
    "risks":       ["alignment", "deepfake", "job displacement", "superintelligence", "misinformation",
                    "inequality", "regulation", "arms race"],
    "llm":         ["large language model", "transformer", "chatgpt", "llm", "generative"],
    "companies":   ["openai", "deepmind", "anthropic", "nvidia", "microsoft", "amazon", "xai", "tesla"],
}

ENTITIES = [
    "OpenAI", "DeepMind", "Anthropic", "NVIDIA", "Microsoft", "Meta", "Amazon",
    "Tesla", "xAI", "Google", "Boston Dynamics", "Figure AI", "Agility Robotics",
    "Alan Turing", "John McCarthy", "Marvin Minsky", "Claude Shannon",
    "United States", "China", "European Union", "United Kingdom", "India", "Israel",
]

JUNK_TITLES = {"Core Strength", "Front matter"}

MIN_TOPIC_HITS = 2                                                   # keyword hits needed to tag a topic from body text
CITATION_RE = re.compile(r"\((?:[A-Z][^()]*?)\d{4}[a-z]?[^()]*\)")   # (Author, 2015) style citations
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})s?\b")                 # matches 1990 and 1990s


CATEGORY_BY_CHAPTER = {
    "Abstract": "overview", "Executive Summary": "overview",
    "What Is Artificial Intelligence?": "fundamentals",
    "Modern Branches and Technologies of AI": "fundamentals",
    "Humanoid Artificial Intelligence and Robotics": "robotics",
    "Artificial Intelligence Drones and Autonomous Systems": "drones",
    "Artificial Intelligence in Modern Warfare": "warfare",
    "Countries Dominating Artificial Intelligence": "countries",
    "The Most Powerful Artificial Intelligence Companies (2026)": "companies",
    "Major Artificial Intelligence Tools and Technologies": "tools",
    "Threats and Risks of Artificial Intelligence": "risks",
    "What the World Should Be Worried About": "risks",
    "The Future of Artificial Intelligence Beyond 2026": "future",
    "Conclusion": "conclusion",
}

def category_for(chapter):
    return CATEGORY_BY_CHAPTER.get(chapter, "history")   # historical chapters


# ---------------------------------------------------------------- helpers
def era_for(chapter):
    for key, value in ERA_BY_CHAPTER.items():
        if key in chapter:
            return value
    return "contemporary_2026"   # humanoids, drones, warfare, countries, companies, tools, risks


def is_heading(span):
    return span["size"] >= 14 or (span["flags"] & 16 and len(span["text"]) < 80)


def is_junk_title(title):
    return (
        title in JUNK_TITLES
        or title[:1].islower()      # line fragment
        or "et al" in title         # citation bullet
        or len(title) > 90
    )


def title_years(*titles):
    """Years mentioned in chapter/section titles, e.g. '(1990s–2010)' -> {1990, 2010}."""
    found = set()
    for t in titles:
        found.update(int(y) for y in YEAR_RE.findall(t))
    return found


def new_section(title, page):
    return {
        "title": title,
        "page": page,
        "text": "",
        "parts": [{"offset": 0, "title": title, "page": page}],   # where each subsection starts
        "pages": [(0, page)],                                     # where each page starts
    }


def absorb(prev, s, as_subsection):
    """Append section `s` to `prev`, keeping subsection/page positions correct."""
    base = len(prev["text"])
    header = f"\n{s['title']}\n"
    prev["text"] += header + s["text"]
    shift = base + len(header)

    if as_subsection:
        prev["parts"].append({"offset": base + 1, "title": s["title"], "page": s["page"]})
        for p in s["parts"][1:]:
            prev["parts"].append({"offset": shift + p["offset"], "title": p["title"], "page": p["page"]})

    for off, pg in s["pages"]:
        prev["pages"].append((base + 1 if off == 0 else shift + off, pg))


def locate(section, pos):
    """Subsection title and page for a character position inside a (merged) section."""
    title, page = section["title"], section["page"]
    for p in section["parts"]:
        if p["offset"] <= pos:
            title = p["title"]
    for off, pg in section["pages"]:
        if off <= pos:
            page = pg
    return title, page


# ---------------------------------------------------------------- extraction
def join_spans(spans):
    """Join the spans of one line, inserting a space where the PDF left a visible gap."""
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
def extract_sections(pdf_path):
    doc = pymupdf.open(pdf_path)
    sections, current = [], new_section("Front matter", 1)
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                if not spans:
                    continue
                text = join_spans(spans)
                if not text:
                    continue
                if re.fullmatch(r"\d{1,3}", text):          # stray page numbers
                    continue
                if is_heading(spans[0]):
                    if current["text"].strip():
                        sections.append(current)
                    current = new_section(text, page_no)
                else:
                    if current["pages"][-1][1] != page_no:
                        current["pages"].append((len(current["text"]), page_no))
                    current["text"] += text + "\n"
    sections.append(current)
    return sections


def clean_sections(sections):
    # 1) fold junk "headings" back into the previous section's text
    out = []
    for s in sections:
        if out and is_junk_title(s["title"]):
            absorb(out[-1], s, as_subsection=False)
        else:
            out.append(s)

    # 2) assign chapters
    chapter = "Front matter"
    for s in out:
        if s["title"] in CHAPTERS:
            chapter = s["title"]
        elif s["title"] in CHAPTER_TRIGGERS:
            chapter = CHAPTER_TRIGGERS[s["title"]]
        s["chapter"] = chapter

    # 3) drop references and empty front matter
    return [s for s in out if s["chapter"] not in ("References", "Front matter")]


def merge_small(sections, min_chars=500):
    merged = []
    for s in sections:
        if merged and len(s["text"]) < min_chars and s["chapter"] == merged[-1]["chapter"]:
            absorb(merged[-1], s, as_subsection=True)
        else:
            merged.append(s)
    return merged


# ---------------------------------------------------------------- chunking + metadata
def chunk_text(text, size=900, overlap=150):
    """Returns [(start_offset, chunk_text)], cut at sentence/line ends and never mid-word."""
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
        while start < n and not text[start].isspace():      # move to a word boundary
            start += 1
    return chunks


def build_metadata(chunk, section, idx, pos):
    title, page = locate(section, pos)
    low = chunk.lower()
    heading_low = f'{section["chapter"]} {title}'.lower()
    body = CITATION_RE.sub(" ", chunk)                      # ignore citation years

    topics = [
        t for t, kws in TOPIC_KEYWORDS.items()
        if sum(low.count(k) for k in kws) >= MIN_TOPIC_HITS
        or any(k in heading_low for k in HEADING_KEYWORDS.get(t, []))
    ]
    entities = [
        e for e in ENTITIES
        if re.search(rf"\b{re.escape(e)}\b", chunk, flags=re.IGNORECASE)
    ]
    years = sorted(
        {int(y) for y in YEAR_RE.findall(body)}
        | title_years(section["chapter"], title)                 # period the heading covers
    )

    return {
        "source": SOURCE_NAME,
        "title": DOC_TITLE,
        "author": DOC_AUTHOR,
        "page": page,
        "chapter": section["chapter"],
        "section": title,
        "era": era_for(section["chapter"]),
        "topics": topics,
        "entities": entities,
        "years": years,
        "chunk_index": idx,
    }


def build_records(sections):
    texts, embed_texts, metas, ids = [], [], [], []
    n = 0
    for sec in sections:
        for start, chunk in chunk_text(sec["text"]):
            if len(chunk) < 80:
                continue
            pos = start + len(chunk) // 2                   # label by the middle of the chunk
            meta = build_metadata(chunk, sec, n, pos)
            texts.append(chunk)
            # location prefix helps ambiguous chunks ("OpenAI", "Key strengths") embed better
            label = meta["chapter"] if meta["section"] == meta["chapter"] else f'{meta["chapter"]} > {meta["section"]}'
            embed_texts.append(f"{label}\n{chunk}")
            metas.append(meta)
            ids.append(f"ai_history_{n}")
            n += 1
    return texts, embed_texts, metas, ids


def save_records(path, texts, embed_texts, metas, ids):
    records = [
        {"id": i, "text": t, "embed_text": e, "metadata": m}
        for i, t, e, m in zip(ids, texts, embed_texts, metas)
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def load_all():
    """Convenience for other modules: returns texts, embed_texts, metas, ids."""
    sections = merge_small(clean_sections(extract_sections(PDF_PATH)))
    return build_records(sections)


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    sections = merge_small(clean_sections(extract_sections(PDF_PATH)))
    texts, embed_texts, metas, ids = build_records(sections)

    print(f"{len(sections)} sections -> {len(texts)} chunks")
    print("eras:  ", dict(Counter(m["era"] for m in metas)))
    print("topics:", dict(Counter(t for m in metas for t in m["topics"])))
    print("chunks with no topic:", sum(1 for m in metas if not m["topics"]))

    # sanity checks
    for t, m in zip(texts, metas):
        if "Anthropic was founded" in t:
            print("\nAnthropic chunk ->", m["page"], "|", m["section"])
            break
    ml_chunks = [m for m in metas if any(1990 <= y <= 2010 for y in m["years"])]
    print("chunks with a year in 1990-2010:", len(ml_chunks))
    both = [m for m in metas if "risks" in m["topics"] and "geopolitics" in m["topics"]]
    print("chunks tagged risks + geopolitics:", len(both))

    print("\nSample metadata:")
    print(json.dumps(metas[40], indent=2, ensure_ascii=False))
    print("\nSample text:\n", texts[40][:200])

    save_records(OUTPUT_PATH, texts, embed_texts, metas, ids)
    print(f"\nSaved to {OUTPUT_PATH}")