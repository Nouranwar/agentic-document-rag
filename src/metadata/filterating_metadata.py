import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
METADATA_DIR = os.path.join(PROJECT_ROOT, "docs", "metadata")
FILTERED_DIR = os.path.join(PROJECT_ROOT, "docs", "filteredMetadata")

RANGE_OPS = ("gte", "lte", "gt", "lt")
VALID_OPS = {"all", "any", "contains", "not", *RANGE_OPS}
WHERE_RE = re.compile(r"^\s*([\w.-]+)\s*(>=|<=|!=|~|=|>|<)\s*(.+?)\s*$")
OP_NAMES = {">=": "gte", "<=": "lte", ">": "gt", "<": "lt"}


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _key(value):
    return str(value).strip().lower()


def _num(raw):
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def _in_range(value, condition):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if "gte" in condition and number < float(condition["gte"]):
        return False
    if "lte" in condition and number > float(condition["lte"]):
        return False
    if "gt" in condition and number <= float(condition["gt"]):
        return False
    if "lt" in condition and number >= float(condition["lt"]):
        return False
    return True


def _match(metadata, field, condition):
    values = _as_list(metadata.get(field))
    keys = [_key(value) for value in values]

    if isinstance(condition, dict):
        unknown = set(condition) - VALID_OPS
        if unknown:
            raise ValueError(
                f"Unknown operator(s) {sorted(unknown)} for {field!r}. "
                f"Valid operators: {sorted(VALID_OPS)}"
            )
        matched = True
        if "not" in condition:
            matched = matched and not _match(metadata, field, condition["not"])
        if "all" in condition:
            wanted = [_key(value) for value in _as_list(condition["all"])]
            matched = matched and all(value in keys for value in wanted)
        if "any" in condition:
            wanted = [_key(value) for value in _as_list(condition["any"])]
            matched = matched and any(value in keys for value in wanted)
        if "contains" in condition:
            needle = _key(condition["contains"])
            matched = matched and any(needle in value for value in keys)
        if any(op in condition for op in RANGE_OPS):
            matched = matched and any(_in_range(value, condition) for value in values)
        return matched

    wanted = [_key(value) for value in _as_list(condition)]
    # For metadata list fields, equality means any requested value matches.
    return any(value in keys for value in wanted)


def parse_where(expressions):
    """Parse conditions such as chapter~assessment, page>=10, topics=a+b."""
    filters = {}
    for expression in expressions or []:
        match = WHERE_RE.match(expression)
        if not match:
            raise ValueError(
                f"Cannot parse {expression!r}. Examples: chapter~war, page>=30, topics=a+b"
            )
        field, operator, raw = match.groups()
        condition = filters.setdefault(field, {})
        if operator in OP_NAMES:
            condition[OP_NAMES[operator]] = _num(raw)
        elif operator == "~":
            condition["contains"] = raw
        else:
            values = [_num(value.strip()) for value in raw.split("+" if "+" in raw else ",")]
            part = {"all" if "+" in raw else "any": values}
            if operator == "=":
                condition.update(part)
            else:
                condition["not"] = part
    return filters


def load_chunks_file(path):
    """Read one metadata JSON. Accepts either a list or {'chunks': [...]} format."""
    with open(path, "r", encoding="utf-8-sig") as file:
        data = json.load(file)
    if isinstance(data, dict):
        chunks = data.get("chunks")
        if not isinstance(chunks, list):
            raise ValueError(f"{path}: expected a list in the top-level 'chunks' field")
    elif isinstance(data, list):
        chunks = data
    else:
        raise ValueError(f"{path}: JSON must be a list or an object containing 'chunks'")

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"{path}: chunk #{index} is not a JSON object")
        if not isinstance(chunk.get("metadata", {}), dict):
            raise ValueError(f"{path}: chunk #{index} has a non-object 'metadata' field")
    return chunks


def filter_chunks(chunks, filters=None, keywords=None):
    """Keep chunks matching every metadata filter and every text keyword."""
    filters = filters or {}
    known_fields = {
        field
        for chunk in chunks
        for field in (chunk.get("metadata") or {}).keys()
    }
    unknown_fields = set(filters) - known_fields
    if unknown_fields:
        raise ValueError(
            f"Unknown metadata field(s): {sorted(unknown_fields)}. "
            f"Available fields in this file: {sorted(known_fields)}"
        )

    required_keywords = [_key(keyword) for keyword in _as_list(keywords) if str(keyword).strip()]
    result = []
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        text_value = str(chunk.get("text", "")).lower()
        if all(_match(metadata, field, condition) for field, condition in filters.items()) \
                and all(keyword in text_value for keyword in required_keywords):
            result.append(chunk)
    return result


def output_name(input_path):
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if stem.endswith("_metadata"):
        stem = stem[:-len("_metadata")]
    return f"{stem}_filtered_metadata.json"


def save_filtered(input_path, chunks, filters, keywords, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "source_file": os.path.basename(input_path),
        "filters": filters,
        "keywords": keywords or [],
        "created": datetime.now().isoformat(timespec="seconds"),
        "count": len(chunks),
        "chunks": chunks,
    }
    output_path = os.path.join(out_dir, output_name(input_path))
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Filter all *_metadata.json files individually and save results in filteredMetadata."
    )
    parser.add_argument("--path", default=METADATA_DIR, help="Input metadata folder")
    parser.add_argument("--out", default=FILTERED_DIR, help="Output folder")
    parser.add_argument("--where", action="append", default=[], help='Metadata condition, e.g. "chapter~assessment"')
    parser.add_argument("--json", help='Metadata filters as JSON, e.g. \'{"topics": ["psychiatry"]}\'')
    parser.add_argument("--keyword", action="append", default=[], help="Required text keyword; repeat to require multiple keywords")
    parser.add_argument("--source", help="Process only the metadata file whose name/source matches this value")
    parser.add_argument("--skip-empty", action="store_true", help="Do not save output files with zero matching chunks")
    args = parser.parse_args()

    if os.path.isfile(args.path):
        input_files = [args.path]
    elif os.path.isdir(args.path):
        input_files = sorted(glob.glob(os.path.join(args.path, "*_metadata.json")))
    else:
        parser.error(f"Input path does not exist: {args.path}")

    if args.source:
        source_key = _key(args.source)
        input_files = [path for path in input_files if source_key in _key(os.path.basename(path))]

    if not input_files:
        parser.error(f"No *_metadata.json files found in: {args.path}")

    try:
        filters = json.loads(args.json) if args.json else {}
        if not isinstance(filters, dict):
            raise ValueError("--json must contain a JSON object, for example {\"topics\": [\"psychiatry\"]}")
        for field, condition in parse_where(args.where).items():
            if field in filters:
                raise ValueError(f"Field {field!r} is specified in both --json and --where")
            filters[field] = condition
    except (ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    total_input = 0
    total_output = 0
    files_saved = 0
    print(f"Input folder : {os.path.abspath(args.path)}")
    print(f"Output folder: {os.path.abspath(args.out)}")
    print(f"Files found  : {len(input_files)}")
    print(f"Filters      : {filters or '(none — keep all chunks)'}")
    print(f"Keywords     : {args.keyword or '(none)'}\n")

    for input_path in input_files:
        try:
            chunks = load_chunks_file(input_path)
            filtered = filter_chunks(chunks, filters, args.keyword)
            total_input += len(chunks)
            total_output += len(filtered)

            if args.skip_empty and not filtered:
                print(f"[SKIP] {os.path.basename(input_path)}: 0/{len(chunks)} chunks matched")
                continue

            saved_path = save_filtered(input_path, filtered, filters, args.keyword, args.out)
            files_saved += 1
            print(f"[OK]   {os.path.basename(input_path)}: {len(filtered)}/{len(chunks)} chunks -> {saved_path}")
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
            print(f"[ERROR] {os.path.basename(input_path)}: {error}", file=sys.stderr)

    print("\nBatch complete")
    print(f"  Input chunks matched against filters: {total_input}")
    print(f"  Chunks saved                            : {total_output}")
    print(f"  Output files written                    : {files_saved}/{len(input_files)}")


if __name__ == "__main__":
    main()
