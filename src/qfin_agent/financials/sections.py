"""Find MD&A in an inline XBRL document without indexing tables or hidden disclosures."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256

from bs4 import BeautifulSoup, Tag

from qfin_agent.financials.contracts import PassageRow

EXTRACTOR_VERSION = "mda-1"
_ITEM = re.compile(r"^(?:part\s+[iv]+\s*[-.:]?\s*)?item\s*(\d+[a-z]?)\b[.\s:\u2013-]*", re.I)
_TITLE = re.compile(r"management.{0,6}discussion|\bMD&A\b", re.I)
_STYLE = re.compile(r"font-weight\s*:\s*(?:bold|[6-9]00)|text-decoration\s*:\s*underline", re.I)
_HIDDEN = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
_FURNITURE = re.compile(r"(?:table of contents|(?:page )?\d+(?: of \d+)?)", re.I)
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCKS = {"p", "div", "li", "table", *_HEADINGS}


class ExtractionError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Section:
    headings: list[str]
    paragraphs: list[str]


def _blocks(html: str) -> Iterator[tuple[int, str]]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(True):
        if not tag.name:
            continue
        if (
            tag.name in {"script", "style", "ix:header", "ix:hidden", "header", "footer", "noscript", "head"}
            or tag.has_attr("hidden")
            or tag.get("aria-hidden") == "true"
            or _HIDDEN.search(str(tag.get("style", "")))
        ):
            tag.decompose()
    for table in soup.find_all("table"):
        if not table.name:
            continue
        # Some filers put the item number and heading in two adjacent table cells.
        title = " ".join(table.get_text(" ", strip=True).split())
        marker = soup.new_tag("p")
        marker.string = title if len(title) < 230 and _ITEM.match(title) else "[table]"
        table.replace_with(marker)
    for tag in soup.find_all(list(_BLOCKS)):
        if tag.find(list(_BLOCKS)):
            continue
        text = " ".join(tag.get_text(" ", strip=True).split())
        if not text or _FURNITURE.fullmatch(text):
            continue
        yield _level(tag, text), text


def _level(tag: Tag, text: str) -> int:
    if tag.name in _HEADINGS:
        return int(tag.name[-1])
    if len(text) > 175 or len(text.split()) > 20:
        return 0
    if _STYLE.search(str(tag.get("style", ""))):
        return 3
    emphasis = tag.find(["b", "strong", "u"]) or tag.find(style=_STYLE)
    if emphasis and " ".join(emphasis.stripped_strings) == text:
        return 3
    return 0


def extract_mda(html: str, form: str) -> list[Section]:
    target = {"10-Q": "2", "10-K": "7"}.get(form.removesuffix("/A"))
    # Page headers can repeat the current item number on every page.
    blocks = []
    current = ""
    for level, text in _blocks(html):
        if len(text) < 230 and (match := _ITEM.match(text)):
            if match[1].lower() == current and match.end() == len(text):
                continue
            current = match[1].lower()
        blocks.append((level, text))
    indices = [(i, m[1].lower()) for i, (_, t) in enumerate(blocks) if len(t) < 230 and (m := _ITEM.match(t))]
    candidates = []
    for index, (i, item) in enumerate(indices):
        if item != target:
            continue
        stop = indices[index + 1][0] if index + 1 < len(indices) else len(blocks)
        intro = " ".join(t for _, t in blocks[i : min(stop, i + 3)])
        if not _TITLE.search(intro):
            continue
        length = sum(len(t.split()) for _, t in blocks[i + 1 : stop] if t != "[table]")
        candidates.append((length, i, stop))
    if not candidates:
        raise ExtractionError("MDA_NOT_FOUND")
    length, start, stop = max(candidates)
    if length < 500:
        raise ExtractionError("MDA_TOO_SHORT")
    path = {0: blocks[start][1]}
    sections = []
    paragraphs: list[str] = []
    for level, text in blocks[start + 1 : stop]:
        if level or text == "[table]":
            if paragraphs:
                sections.append(Section(list(path.values()), paragraphs))
                paragraphs = []
            if level:
                path = {k: v for k, v in path.items() if k < level}
                path[level] = text
        else:
            paragraphs.append(text)
    if paragraphs:
        sections.append(Section(list(path.values()), paragraphs))
    return sections


def _chunks(paragraphs: Sequence[str]) -> Iterator[str]:
    words: list[str] = []
    length = 0
    for paragraph in paragraphs:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph):
            part = sentence.split()
            if words and (len(words) + len(part) > 180 or length + len(sentence) > 1499):
                yield " ".join(words)
                words = []
                length = 0
            for word in part:
                if len(words) == 180 or length + len(word) > 1499:
                    if words:
                        yield " ".join(words)
                    words = []
                    length = 0
                if len(word) > 1499:
                    continue
                words.append(word)
                length += len(word) + 1
        if len(words) >= 60:
            yield " ".join(words)
            words = []
            length = 0
    if words:
        yield " ".join(words)


def to_passages(sections: Sequence[Section], accession: str) -> list[PassageRow]:
    result: list[PassageRow] = []
    for section in sections:
        for text in _chunks(section.paragraphs):
            ordinal = len(result) + 1
            result.append(
                PassageRow(
                    passage_id=f"{accession}#mda-{ordinal}@{EXTRACTOR_VERSION}",
                    accession=accession,
                    ordinal=ordinal,
                    headings=section.headings,
                    text=text,
                    text_sha256=sha256(text.encode()).hexdigest(),
                    extractor_version=EXTRACTOR_VERSION,
                )
            )
    return result
