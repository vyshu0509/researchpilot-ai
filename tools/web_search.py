"""Replaceable web search service supporting Mock Mode and Tavily Search."""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from typing import Any, Protocol

from dotenv import load_dotenv
from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch
from langchain_tavily._utilities import TavilySearchAPIWrapper
from pydantic import BaseModel, Field, SecretStr

from tools.source_extractor import SourceMetadata, normalize_search_results

_PLACEHOLDER_TAVILY_KEYS = {"your_tavily_api_key_here"}


def _clean_tavily_key(raw_key: str | None) -> SecretStr | None:
    """Return a SecretStr for non-empty, non-placeholder Tavily API keys."""
    cleaned = (raw_key or "").strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_TAVILY_KEYS:
        return None
    return SecretStr(cleaned)


def _redact_secret(text: str, secret: str) -> str:
    """Ensure secret values are never leaked into exception messages."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


class SearchError(Exception):
    """Base exception for search service failures."""


class SearchConfigurationError(SearchError):
    """Raised when required search configuration or API keys are missing."""


class SearchRateLimitError(SearchError):
    """Raised when the search API reports rate limiting or quota exhaustion."""


class SearchServiceError(SearchError):
    """Raised when the upstream search service returns an unexpected error."""


class SearchConfig(BaseModel):
    """Configuration for the web search provider."""

    provider: str = Field(default="tavily")
    max_results: int = Field(default=5, ge=1, le=10)
    search_depth: str = Field(default="basic")
    mock_mode: bool = Field(default=True)
    api_key: SecretStr | None = Field(default=None)

    @classmethod
    def from_env(cls) -> "SearchConfig":
        """Load search configuration from environment variables."""
        load_dotenv()
        mock_raw = os.getenv("MOCK_MODE", "true").strip().lower()
        mock_mode = mock_raw in {"1", "true", "yes", "on"}
        raw_key = os.getenv("TAVILY_API_KEY", "").strip()
        return cls(
            provider=os.getenv("SEARCH_PROVIDER", "tavily").strip() or "tavily",
            mock_mode=mock_mode,
            api_key=_clean_tavily_key(raw_key),
        )


class SearchResponse(BaseModel):
    """Structured output returned by any SearchProvider."""

    query: str
    subtopic: str
    provider: str
    sources: list[SourceMetadata] = Field(default_factory=list)
    error: str | None = None


class SearchProvider(Protocol):
    """Interface that all replaceable search providers must implement."""

    def search(
        self,
        query: str,
        subtopic: str,
        max_results: int = 5,
        start_index: int = 1,
    ) -> SearchResponse:
        """Execute a search query and return normalized SourceMetadata records."""
        ...


def _slugify_subtopic(subtopic: str, max_length: int = 80) -> str:
    """Create a deterministic, URL-safe, collision-resistant slug from a subtopic."""
    normalized_space = " ".join(subtopic.split())
    digest = hashlib.sha256(normalized_space.encode("utf-8")).hexdigest()[:8]

    decomposed = unicodedata.normalize("NFKD", normalized_space)
    without_combining = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    ascii_text = without_combining.encode("ascii", "ignore").decode("ascii").lower()

    base = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    if len(base) > max_length:
        clipped = base[:max_length].rsplit("-", 1)[0]
        base = clipped or base[:max_length]
    base = base or "topic"
    return f"{base}-{digest}"


class MockSearchProvider:
    """Deterministic search provider for offline development and automated tests."""

    def __init__(
        self,
        custom_results: dict[str, list[dict[str, Any]]] | None = None,
        return_empty: bool = False,
        error_to_raise: Exception | None = None,
    ) -> None:
        self.custom_results = custom_results or {}
        self.return_empty = return_empty
        self.error_to_raise = error_to_raise

    def search(
        self,
        query: str,
        subtopic: str,
        max_results: int = 5,
        start_index: int = 1,
    ) -> SearchResponse:
        """Return deterministic mock search results matching the query and subtopic."""
        if self.error_to_raise is not None:
            raise self.error_to_raise

        if self.return_empty:
            return SearchResponse(
                query=query,
                subtopic=subtopic,
                provider="mock_search",
                sources=[],
            )

        raw = self.custom_results.get(query)
        if raw is None:
            slug = _slugify_subtopic(subtopic)
            raw = [
                {
                    "title": f"{subtopic}: Empirical Findings and Industry Survey",
                    "url": f"https://research.example.org/reports/{slug}-survey",
                    "publisher": "research.example.org",
                    "published_date": "2026-02-15",
                    "content": (
                        f"Mock primary study examining '{query}'. Surveyed engineering teams "
                        f"reported measurable workflow changes alongside verification overhead "
                        f"in {subtopic}."
                    ),
                },
                {
                    "title": f"Critical Review of {subtopic} Limitations",
                    "url": f"https://engineering.example.edu/papers/{slug}-review",
                    "publisher": "engineering.example.edu",
                    "published_date": "2026-05-10",
                    "content": (
                        f"Academic analysis of '{query}' highlighting mixed outcomes, "
                        f"methodological limits, and areas requiring human oversight in {subtopic}."
                    ),
                },
            ]

        sources = normalize_search_results(
            raw[:max_results],
            subtopic=subtopic,
            start_index=start_index,
        )
        return SearchResponse(
            query=query,
            subtopic=subtopic,
            provider="mock_search",
            sources=sources,
        )


class TavilySearchProvider:
    """Web search provider backed by the official langchain-tavily integration."""

    def __init__(self, config: SearchConfig, tool: Any | None = None) -> None:
        self._secret_value = (
            config.api_key.get_secret_value().strip() if config.api_key is not None else ""
        )
        if tool is not None:
            self._tool = tool
        else:
            if (
                not self._secret_value
                or self._secret_value.lower() in _PLACEHOLDER_TAVILY_KEYS
            ):
                raise SearchConfigurationError(
                    "TAVILY_API_KEY is missing. Set TAVILY_API_KEY in .env or enable MOCK_MODE=true."
                )
            try:
                wrapper = TavilySearchAPIWrapper(tavily_api_key=config.api_key)
                self._tool = TavilySearch(
                    max_results=config.max_results,
                    topic="general",
                    search_depth=config.search_depth,
                    api_wrapper=wrapper,
                )
            except Exception as exc:
                safe_msg = _redact_secret(str(exc), self._secret_value)
                raise SearchConfigurationError(
                    f"Failed to initialize Tavily search client: {safe_msg}"
                ) from exc

    def _classify_error(self, message: str) -> SearchError:
        """Map raw Tavily errors into explicit SearchError subclasses without leaking keys."""
        safe_msg = _redact_secret(message, self._secret_value)
        lower = safe_msg.lower()
        if "429" in lower or "rate limit" in lower or "quota" in lower:
            return SearchRateLimitError(f"Tavily rate limit reached: {safe_msg}")
        if (
            "401" in lower
            or "403" in lower
            or "unauthorized" in lower
            or "invalid api key" in lower
            or "api key" in lower
        ):
            return SearchConfigurationError(f"Tavily authentication failed: {safe_msg}")
        return SearchServiceError(f"Tavily search request failed: {safe_msg}")

    def search(
        self,
        query: str,
        subtopic: str,
        max_results: int = 5,
        start_index: int = 1,
    ) -> SearchResponse:
        """Query Tavily and normalize results into validated SourceMetadata records."""
        if not query.strip():
            return SearchResponse(query=query, subtopic=subtopic, provider="tavily", sources=[])

        try:
            payload = self._tool.invoke({"query": query})
        except ToolException as exc:
            message = str(exc)
            if "no search results found" in message.lower():
                return SearchResponse(
                    query=query, subtopic=subtopic, provider="tavily", sources=[]
                )
            raise self._classify_error(message) from exc
        except Exception as exc:
            raise self._classify_error(str(exc)) from exc

        raw_results: list[dict[str, Any]]
        if isinstance(payload, dict):
            if payload.get("error") is not None:
                raise self._classify_error(str(payload["error"]))
            raw_results = list(payload.get("results", []))
        elif isinstance(payload, list):
            raw_results = payload
        else:
            raw_results = []

        sources = normalize_search_results(
            raw_results[:max_results],
            subtopic=subtopic,
            start_index=start_index,
        )
        return SearchResponse(
            query=query,
            subtopic=subtopic,
            provider="tavily",
            sources=sources,
        )


def get_search_provider(config: SearchConfig | None = None) -> SearchProvider:
    """Create the configured search provider (MockSearchProvider or TavilySearchProvider)."""
    resolved = config or SearchConfig.from_env()

    if resolved.mock_mode:
        return MockSearchProvider()

    if resolved.provider == "tavily":
        return TavilySearchProvider(resolved)

    raise SearchConfigurationError(f"Unsupported search provider: '{resolved.provider}'.")
