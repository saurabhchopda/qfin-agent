"""Rebuild evals/corpus.jsonl from EDGAR-CORPUS (Apache-2.0) at a pinned revision.

    uv run python scripts/build_eval_corpus.py --download DIR   # streams about 4 GB, keeps 5 MB
    uv run python scripts/build_eval_corpus.py --source DIR     # rebuild from kept rows

The text is Item 7 of real 10-K filings. Tables were already removed by the source dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "evals"
REVISION = "7e90f0f342569b35213445f809cfaf3b91f9964f"
BASE = f"https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/{REVISION}"
YEARS, SPLITS = (2019, 2020), ("validate", "test", "train")
MIN_WORDS, MAX_WORDS = 60, 180


def download(folder: Path, ciks: set[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rb'"cik": ?"(\d+)"')
    for year in YEARS:
        for split in SPLITS:
            with (
                urllib.request.urlopen(f"{BASE}/{year}/{split}.jsonl") as stream,  # noqa: S310
                (folder / f"{year}.{split}.jsonl").open("wb") as out,
            ):
                for line in stream:
                    match = pattern.search(line[:200])
                    if match and match.group(1).decode() in ciks:
                        out.write(line)


def paragraphs(text: str) -> list[tuple[str, str]]:
    """Return (heading, text) spans of roughly 60 to 180 words, cut at paragraph or sentence ends."""
    spans: list[tuple[str, str]] = []
    heading, buffer = "", []

    def flush() -> None:
        if len(" ".join(buffer).split()) >= 12:
            spans.append((heading, " ".join(buffer)))
        buffer.clear()

    for raw in text.split("\n"):
        line = " ".join(raw.replace("\u2022", " ").split())
        if not line or re.fullmatch(r"[\W\d_]+", line):
            continue
        words = line.split()
        if len(words) <= 9 and not line.endswith((".", ";", ",", ":")):
            if len(" ".join(buffer).split()) >= MIN_WORDS // 2:
                flush()
            heading = line
            continue
        pieces = re.split(r"(?<=[.;])\s+(?=[A-Z])", line) if len(words) > MAX_WORDS else [line]
        for piece in pieces:
            if len(" ".join([*buffer, piece]).split()) > MAX_WORDS:
                flush()
            buffer.append(piece)
        if len(" ".join(buffer).split()) >= MIN_WORDS:
            flush()
    flush()
    return spans


def check_period(filing: dict, text: str) -> None:
    """Refuse text from another fiscal year. The dataset files some issuers a year apart from others."""

    def mentions(year: int) -> int:
        return len(re.findall(rf"(?:fiscal (?:year )?|in |during |for ){year}\b", text, re.IGNORECASE))

    year = filing["fiscal_year"]
    if mentions(year) == 0 or mentions(year + 1) > mentions(year) / 4:
        raise SystemExit(f"{filing['source_file']} does not read like fiscal {year}; fix filings.json")


def build(folder: Path, filings: dict) -> None:
    rows = {}
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            rows[row["filename"]] = row["section_7"]
    out = []
    for filing in filings["filings"]:
        text = rows[filing["source_file"]]
        check_period(filing, text)
        filing["item7_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        for number, (heading, body) in enumerate(paragraphs(text), start=1):
            passage_id = f"{filing['doc_id']}#{number:03d}"
            out.append({"passage_id": passage_id, "doc_id": filing["doc_id"], "heading": heading, "text": body})
    (ROOT / "corpus.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8")
    (ROOT / "filings.json").write_text(json.dumps(filings, indent=2) + "\n", "utf-8")
    print(f"{len(out)} passages from {len(filings['filings'])} filings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", type=Path)
    group.add_argument("--source", type=Path)
    args = parser.parse_args()
    filings = json.loads((ROOT / "filings.json").read_text("utf-8"))
    if args.download:
        download(args.download, {f["cik"] for f in filings["filings"]})
    build(args.download or args.source, filings)


if __name__ == "__main__":
    main()
