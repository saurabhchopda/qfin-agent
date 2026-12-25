"""Application settings and logging configuration."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache

import structlog
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from qfin_agent.policy import PolicyConfig


class Settings(BaseSettings):
    """Environment-backed settings for the live research path. The offline demo reads none of them."""

    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    agent_llm_model: str = Field(default="gpt-5.1", alias="AGENT_LLM_MODEL")
    embeddings_model: str = Field(default="text-embedding-3-small", alias="EMBEDDINGS_MODEL")
    finnhub_api_key: SecretStr | None = Field(default=None, alias="FINNHUB_API_KEY")
    sec_user_agent: str | None = Field(default=None, alias="SEC_USER_AGENT")
    rss_feeds: str = Field(
        default=(
            "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US,"
            "https://www.marketwatch.com/rss/topstories"
        ),
        alias="RSS_FEEDS",
    )

    max_position_weight: float = Field(default=0.15, gt=0, le=1, allow_inf_nan=False)
    max_gross_exposure: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    max_drawdown_pct: float = Field(default=0.2, gt=0, le=1, allow_inf_nan=False)
    default_target_weight: float = Field(default=0.05, gt=0, le=1, allow_inf_nan=False)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True, env_ignore_empty=True
    )

    @property
    def parsed_rss_feeds(self) -> list[str]:
        return [item.strip() for item in self.rss_feeds.split(",") if item.strip()]

    @property
    def policy(self) -> PolicyConfig:
        return PolicyConfig(
            max_position_weight=self.max_position_weight,
            max_gross_exposure=self.max_gross_exposure,
            max_drawdown_pct=self.max_drawdown_pct,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def configure_logging(level: int = logging.INFO) -> None:
    """Send JSON logs to stderr so stdout carries only results."""
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)
    # httpx logs full request URLs at INFO, which would print any key sent as a query parameter.
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
        # Look up stderr on each call: a stream captured here may be replaced or closed later.
        logger_factory=lambda *_: structlog.PrintLogger(sys.stderr),
    )
