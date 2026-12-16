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


def test_mock_search_slug_preserves_words_normalizes_punctuation_and_spaces() -> None:
    """MockSearchProvider should preserve meaningful words across punctuation and whitespace."""
    provider = MockSearchProvider()

    resp_commas = provider.search(
        query="trade offs",
        subtopic="Quality, Verification, and Technical Trade-offs",
    )
    url_commas = resp_commas.sources[0].url
    assert "quality-verification-and-technical-trade-offs-" in url_commas

    resp_periods = provider.search(
        query="alpha beta",
        subtopic="Alpha, Beta. Gamma.",
    )
    assert "alpha-beta-gamma-" in resp_periods.sources[0].url

    resp_hyphen = provider.search(
        query="microservices",
        subtopic="End-to-End Micro-Services",
    )
    assert "end-to-end-micro-services-" in resp_hyphen.sources[0].url

    resp_spaces = provider.search(
        query="cloud",
        subtopic="  Cloud   Security\t\n  Challenges  ",
    )
    assert "cloud-security-challenges-" in resp_spaces.sources[0].url


def test_mock_search_slug_handles_unicode_collisions_and_determinism() -> None:
    """MockSearchProvider slugs should handle Unicode, avoid collisions, and stay deterministic."""
    provider = MockSearchProvider()

    unicode_resp = provider.search(query="cafe", subtopic="Café & Naïve Résumé — Über")
    unicode_url = unicode_resp.sources[0].url
    assert unicode_url.startswith("https://research.example.org/reports/cafe-naive-resume-uber-")
    assert unicode_url.isascii()

    non_latin_a = provider.search(query="q1", subtopic="人工知能")
    non_latin_b = provider.search(query="q2", subtopic="機械学習")
    assert non_latin_a.sources[0].url != non_latin_b.sources[0].url
    assert non_latin_a.sources[0].url.isascii()

    similar_a = provider.search(query="qa", subtopic="AI: Testing Overview")
    similar_b = provider.search(query="qb", subtopic="AI Testing Overview")
    similar_c = provider.search(query="qc", subtopic="AI (Testing) Overview")
    urls = {
        similar_a.sources[0].url,
        similar_b.sources[0].url,
        similar_c.sources[0].url,
    }
    assert len(urls) == 3

    repeat = provider.search(query="qa", subtopic="AI: Testing Overview")
    assert repeat.sources[0].url == similar_a.sources[0].url
    assert repeat.sources[1].url == similar_a.sources[1].url


def test_search_config_rejects_placeholder_and_unsupported_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder TAVILY_API_KEY and unknown providers must raise SearchConfigurationError."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "your_tavily_api_key_here")

    config = SearchConfig.from_env()
    assert config.api_key is None
    with pytest.raises(SearchConfigurationError, match="TAVILY_API_KEY"):
        get_search_provider(config)

    bad_provider_cfg = SearchConfig(
        provider="unknown_search",
        mock_mode=False,
        api_key=SecretStr("fake-key"),
    )
    with pytest.raises(SearchConfigurationError, match="Unsupported search provider"):
        get_search_provider(bad_provider_cfg)


def test_tavily_provider_handles_tool_exception_error_dict_and_live_payload() -> None:
    """TavilySearchProvider should normalize Tavily results and classify dict/ToolException errors."""
    from langchain_core.tools import ToolException

    config = SearchConfig(
        provider="tavily",
        mock_mode=False,
        api_key=SecretStr("secret-tavily-token-xyz"),
    )

    class EmptyToolExceptionTool:
        def invoke(self, _args):
            raise ToolException("No search results found for 'rare topic'. Suggestions: broaden.")

    empty_provider = TavilySearchProvider(config, tool=EmptyToolExceptionTool())
    empty_resp = empty_provider.search("rare topic", subtopic="Edge Case")
    assert empty_resp.sources == []
    assert empty_resp.provider == "tavily"

    class ErrorDictRateLimitTool:
        def invoke(self, _args):
            return {"error": RuntimeError("429 Too Many Requests")}

    with pytest.raises(SearchRateLimitError, match="rate limit"):
        TavilySearchProvider(config, tool=ErrorDictRateLimitTool()).search("q", subtopic="Topic")

    class ErrorDictAuthTool:
        def invoke(self, _args):
            return {"error": ValueError("401 Unauthorized for secret-tavily-token-xyz")}

    with pytest.raises(SearchConfigurationError) as exc_info:
        TavilySearchProvider(config, tool=ErrorDictAuthTool()).search("q", subtopic="Topic")
    assert "secret-tavily-token-xyz" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    class ErrorDictGenericTool:
        def invoke(self, _args):
            return {"error": RuntimeError("Upstream gateway error")}

    with pytest.raises(SearchServiceError, match="Upstream gateway error"):
        TavilySearchProvider(config, tool=ErrorDictGenericTool()).search("q", subtopic="Topic")

    class ValidTavilyTool:
        def invoke(self, _args):
            return {
                "query": "ai testing",
                "results": [
                    {
                        "title": "Pytest Guide",
                        "url": "https://docs.pytest.org/en/stable/",
                        "content": "Pytest makes it easy to write small, readable tests.",
                        "published_date": "2026-01-10",
                    }
                ],
            }

    valid_resp = TavilySearchProvider(config, tool=ValidTavilyTool()).search(
        "ai testing",
        subtopic="Software Testing",
    )
    assert len(valid_resp.sources) == 1
    assert valid_resp.sources[0].source_id == "S1"
    assert valid_resp.sources[0].publisher == "docs.pytest.org"
    assert valid_resp.sources[0].published_date == "2026-01-10"


def test_get_search_provider_selects_tavily_in_live_mode_and_wraps_init_errors() -> None:
    """Live mode with an API key should construct TavilySearchProvider offline cleanly."""
    provider = get_search_provider(
        SearchConfig(provider="tavily", mock_mode=False, api_key=SecretStr("fake-tavily-key"))
    )
    assert isinstance(provider, TavilySearchProvider)

    with pytest.raises(SearchConfigurationError, match="Failed to initialize Tavily"):
        TavilySearchProvider(
            SearchConfig(
                provider="tavily",
                mock_mode=False,
                search_depth="invalid_depth",
                api_key=SecretStr("fake-tavily-key"),
            )
        )
