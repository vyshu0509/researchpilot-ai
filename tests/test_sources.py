"""Unit tests for web search providers and source metadata validation."""

import pytest
from pydantic import SecretStr, ValidationError

from tools.source_extractor import (
    SourceMetadata,
    extract_domain,
    normalize_search_results,
    sanitize_retrieved_text,
)
from tools.web_search import (
    MockSearchProvider,
    SearchConfig,
    SearchConfigurationError,
    SearchRateLimitError,
    SearchServiceError,
    TavilySearchProvider,
    get_search_provider,
)


def test_extract_domain_strips_www_and_validates_scheme() -> None:
    """Domain extraction should strip www. and reject non-HTTP URLs."""
    assert extract_domain("https://www.arxiv.org/abs/2501.00001") == "arxiv.org"
    with pytest.raises(ValueError, match="Invalid HTTP/HTTPS URL"):
        extract_domain("javascript:alert(1)")


def test_source_metadata_rejects_invalid_url_and_sanitizes_control_chars() -> None:
    """SourceMetadata must enforce HTTP/HTTPS URLs and clean untrusted text."""
    with pytest.raises(ValidationError):
        SourceMetadata(
            source_id="S1",
            title="Bad Source",
            url="ftp://files.example.com/data",
            publisher="files.example.com",
            retrieved_info="Some text",
            subtopic="Testing",
        )

    clean = sanitize_retrieved_text("Hello\x00\x07   world\n\tfrom   web")
    assert clean == "Hello world from web"


def test_normalize_search_results_deduplicates_and_skips_bad_entries() -> None:
    """Malformed or duplicate raw results should be skipped without failing valid items."""
    raw = [
        {"title": "Valid 1", "url": "https://example.org/a", "content": "Evidence A"},
        {"title": "Duplicate", "url": "https://example.org/a", "content": "Duplicate"},
        {"title": "No URL", "url": "", "content": "Missing URL"},
        {"title": "Bad Scheme", "url": "file:///etc/passwd", "content": "Unsafe"},
        {"title": "No Content", "url": "https://example.org/b", "content": ""},
        {"title": "Valid 2", "url": "https://www.docs.python.org/3/", "content": "Evidence B"},
    ]

    sources = normalize_search_results(raw, subtopic="Software Testing", start_index=3)
    assert len(sources) == 2
    assert sources[0].source_id == "S3"
    assert sources[0].publisher == "example.org"
    assert sources[1].source_id == "S4"
    assert sources[1].publisher == "docs.python.org"


def test_get_search_provider_returns_mock_in_mock_mode() -> None:
    """Mock mode should return deterministic SearchResponse objects with no API keys."""
    provider = get_search_provider(SearchConfig(mock_mode=True))
    assert isinstance(provider, MockSearchProvider)

    response = provider.search(query="AI code review impact", subtopic="Automated Testing")
    assert response.provider == "mock_search"
    assert len(response.sources) == 2
    assert response.sources[0].source_id == "S1"
    assert response.sources[0].url.startswith("https://")


def test_get_search_provider_raises_when_live_mode_missing_tavily_key() -> None:
    """Live Tavily mode without TAVILY_API_KEY must raise SearchConfigurationError."""
    config = SearchConfig(provider="tavily", mock_mode=False, api_key=None)
    with pytest.raises(SearchConfigurationError, match="TAVILY_API_KEY"):
        get_search_provider(config)


def test_tavily_provider_handles_empty_results_rate_limit_and_errors() -> None:
    """TavilySearchProvider should classify rate limits, errors, and empty payloads."""
    config = SearchConfig(provider="tavily", mock_mode=False, api_key=SecretStr("fake-key"))

    class EmptyTool:
        def invoke(self, _args):
            return {"results": []}

    empty_provider = TavilySearchProvider(config, tool=EmptyTool())
    empty_resp = empty_provider.search("obscure query", subtopic="Testing")
    assert empty_resp.sources == []

    class RateLimitTool:
        def invoke(self, _args):
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    rate_provider = TavilySearchProvider(config, tool=RateLimitTool())
    with pytest.raises(SearchRateLimitError, match="rate limit"):
        rate_provider.search("query", subtopic="Testing")

    class BrokenTool:
        def invoke(self, _args):
            raise RuntimeError("Connection timeout")

    broken_provider = TavilySearchProvider(config, tool=BrokenTool())
    with pytest.raises(SearchServiceError, match="Connection timeout"):
        broken_provider.search("query", subtopic="Testing")
