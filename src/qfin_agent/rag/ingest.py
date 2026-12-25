"""Live news ingestion. Records what each provider actually said about issuer and time."""

from __future__ import annotations

import asyncio
import hashlib
import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx
import structlog
from pydantic import BaseModel, Field

from qfin_agent.config import Settings
from qfin_agent.rag.retriever import Passage

logger = structlog.get_logger(__name__)
TIMEOUT_S = 10.0
FINNHUB_LOOKBACK_DAYS = 7


class NewsBatch(BaseModel):
    """Usable passages plus everything that was left out and why."""

    passages: list[Passage] = Field(default_factory=list)
    failed_sources: list[str] = Field(default_factory=list)
    dropped_undated: int = 0
    dropped_other_issuer: int = 0


def _passage(ticker: str, title: str, summary: str, link: str, published: datetime | None) -> Passage:
    clean = re.sub(r"<[^>]+>", " ", f"{title}\n\n{summary}").strip()[:4000]
    doc_id = "news-" + hashlib.sha256(f"{link}|{title}".encode()).hexdigest()[:16]
    return Passage(
        passage_id=doc_id, doc_id=doc_id, issuer=ticker, text=clean, title=title, source=link, published_at=published
    )


def mentions(ticker: str, text: str) -> bool:
    """Case-sensitive whole-word match, so AAPL matches but a lowercase word does not."""
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])", text) is not None


async def ingest_news(
    ticker: str, settings: Settings, *, client: httpx.AsyncClient | None = None, max_articles: int = 25
) -> NewsBatch:
    """Fetch recent news. One failing source is reported and does not hide the others."""
    batch = NewsBatch()
    owned = client or httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=True)
    try:
        jobs = {feed.split("?")[0]: _rss(owned, ticker, feed) for feed in settings.parsed_rss_feeds}
        if settings.finnhub_api_key:
            jobs["finnhub"] = _finnhub(owned, ticker, settings.finnhub_api_key.get_secret_value())
        results = await asyncio.gather(*jobs.values(), return_exceptions=True)
    finally:
        if client is None:
            await owned.aclose()

    found: dict[str, Passage] = {}
    for source, result in zip(jobs, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("news_source_failed", source=source, error_type=type(result).__name__)
            batch.failed_sources.append(source)
            continue
        issuer_specific, passages = result
        for passage in passages:
            if not issuer_specific and not mentions(ticker, passage.text):
                batch.dropped_other_issuer += 1
            elif passage.published_at is None:
                batch.dropped_undated += 1
            else:
                found.setdefault(passage.doc_id, passage)
    newest = sorted(found.values(), key=lambda p: (p.published_at, p.passage_id), reverse=True)
    batch.passages = newest[:max_articles]
    return batch


async def _rss(client: httpx.AsyncClient, ticker: str, template: str) -> tuple[bool, list[Passage]]:
    import feedparser

    response = await client.get(template.replace("{ticker}", ticker))
    response.raise_for_status()
    entries = feedparser.parse(response.content).entries[:10]
    passages = [
        _passage(
            ticker,
            entry.get("title", "Untitled"),
            entry.get("summary", ""),
            entry.get("link", ""),
            parse_published(entry.get("published")),
        )
        for entry in entries
    ]
    # Only a feed that was asked for this ticker can vouch for the issuer.
    return "{ticker}" in template, passages


async def _finnhub(client: httpx.AsyncClient, ticker: str, api_key: str) -> tuple[bool, list[Passage]]:
    today = datetime.now(UTC).date()
    response = await client.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": ticker, "from": str(today - timedelta(days=FINNHUB_LOOKBACK_DAYS)), "to": str(today)},
        headers={"X-Finnhub-Token": api_key},
    )
    response.raise_for_status()
    return True, [
        _passage(
            ticker,
            item.get("headline", "Untitled"),
            item.get("summary", ""),
            item.get("url", ""),
            datetime.fromtimestamp(item["datetime"], UTC) if item.get("datetime") else None,
        )
        for item in response.json()[:10]
    ]


def parse_published(value: str | None) -> datetime | None:
    """Parse an RFC 2822 date. A date without a zone is unknown, not assumed UTC."""
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else None
