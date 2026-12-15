"""Source metadata validation, sanitization, and normalization utilities."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")


def extract_domain(url: str) -> str:
    """Extract a clean publisher/domain name from an HTTP/HTTPS URL."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid HTTP/HTTPS URL: '{url}'")
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def sanitize_retrieved_text(text: str, max_chars: int = 2000) -> str:
    """Normalize whitespace and strip control characters from untrusted web text."""
    cleaned = _CONTROL_CHARS_RE.sub("", text or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


class SourceMetadata(BaseModel):
    """Validated metadata and retrieved content for a single research source."""

    source_id: str = Field(min_length=2)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    published_date: str | None = Field(default=None)
    retrieved_info: str = Field(min_length=1)
    subtopic: str = Field(min_length=1)

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        """Ensure the URL uses http/https and has a network location."""
        cleaned = value.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Source URL must be a valid http/https URL, got '{value}'")
        return cleaned

    @field_validator("title", "publisher", "subtopic")
    @classmethod
    def sanitize_short_fields(cls, value: str) -> str:
        """Strip control characters and collapse whitespace in short text fields."""
        cleaned = sanitize_retrieved_text(value, max_chars=300)
        if not cleaned:
            raise ValueError("Field cannot be empty after sanitization")
        return cleaned

    @field_validator("retrieved_info")
    @classmethod
    def sanitize_content(cls, value: str) -> str:
        """Sanitize and bound retrieved webpage snippets."""
        cleaned = sanitize_retrieved_text(value, max_chars=2000)
        if not cleaned:
            raise ValueError("retrieved_info cannot be empty")
        return cleaned


def normalize_search_results(
    raw_results: list[dict[str, Any]],
    subtopic: str,
    start_index: int = 1,
) -> list[SourceMetadata]:
    """Convert raw search tool dictionaries into deduplicated, validated SourceMetadata items."""
    sources: list[SourceMetadata] = []
    seen_urls: set[str] = set()
    next_index = start_index

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        raw_url = str(item.get("url", "")).strip()
        if not raw_url or raw_url in seen_urls:
            continue

        raw_content = str(item.get("content") or item.get("snippet") or "").strip()
        if not raw_content:
            continue

        try:
            domain = extract_domain(raw_url)
        except ValueError:
            continue

        raw_title = str(item.get("title") or "").strip() or domain
        raw_publisher = str(item.get("publisher") or "").strip() or domain
        raw_date = item.get("published_date")
        published_date = str(raw_date).strip() if raw_date else None

        try:
            source = SourceMetadata(
                source_id=f"S{next_index}",
                title=raw_title,
                url=raw_url,
                publisher=raw_publisher,
                published_date=published_date,
                retrieved_info=raw_content,
                subtopic=subtopic,
            )
        except ValueError:
            continue

        seen_urls.add(raw_url)
        sources.append(source)
        next_index += 1

    return sources
