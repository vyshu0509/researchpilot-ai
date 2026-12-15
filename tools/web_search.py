"""Replaceable web search service supporting Mock Mode and Tavily Search."""

from __future__ import annotations

import os
from typing import Any, Protocol

from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_tavily._utilities import TavilySearchAPIWrapper
from pydantic import BaseModel, Field, SecretStr

from tools.source_extractor import SourceMetadata, normalize_search_results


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
            api_key=SecretStr(raw_key) if raw_key else None,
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
            slug = "-".join(word.lower() for word in subtopic.split()[:4] if word.isalnum()) or "topic"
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
        if tool is not None:
            self._tool = tool
        else:
            if config.api_key is None or not config.api_key.get_secret_value():
                raise SearchConfigurationError(
                    "TAVILY_API_KEY is missing. Set TAVILY_API_KEY in .env or enable MOCK_MODE=true."
                )
            wrapper = TavilySearchAPIWrapper(tavily_api_key=config.api_key)
            self._tool = TavilySearch(
                max_results=config.max_results,
                topic="general",
                search_depth=config.search_depth,
                api_wrapper=wrapper,
            )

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
        except Exception as exc:
            message = str(exc)
            lower = message.lower()
            if "429" in lower or "rate limit" in lower or "quota" in lower:
                raise SearchRateLimitError(f"Tavily rate limit reached: {message}") from exc
            raise SearchServiceError(f"Tavily search request failed: {message}") from exc

        raw_results: list[dict[str, Any]]
        if isinstance(payload, dict):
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
