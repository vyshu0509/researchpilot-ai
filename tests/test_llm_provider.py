"""Unit tests for the configurable LLM provider."""

import pytest
from pydantic import BaseModel, Field

from services.llm_provider import (
    LLMConfig,
    LLMConfigurationError,
    MockChatModel,
    get_llm,
)


class SampleOutput(BaseModel):
    topic: str = Field(min_length=1)
    notes: list[str] = Field(default_factory=list)


def test_get_llm_returns_mock_model_when_mock_mode_enabled() -> None:
    """Mock mode should return a working MockChatModel without API keys."""
    config = LLMConfig(mock_mode=True, api_key=None)
    llm = get_llm(config)

    assert isinstance(llm, MockChatModel)
    reply = llm.invoke("Summarize AI testing")
    assert "Mock LLM response" in reply.content


def test_mock_structured_output_validates_against_pydantic_schema() -> None:
    """with_structured_output should return a valid Pydantic model instance."""
    llm = MockChatModel()
    structured = llm.with_structured_output(SampleOutput)
    result = structured.invoke([("user", "Research AI testing")])

    assert isinstance(result, SampleOutput)
    assert result.topic


def test_get_llm_raises_clear_error_when_live_mode_missing_api_key() -> None:
    """Live mode without GOOGLE_API_KEY must raise LLMConfigurationError."""
    config = LLMConfig(provider="google_genai", mock_mode=False, api_key=None)

    with pytest.raises(LLMConfigurationError, match="GOOGLE_API_KEY"):
        get_llm(config)


def test_get_llm_raises_for_unsupported_provider() -> None:
    """Unknown provider names should fail explicitly."""
    config = LLMConfig(provider="unknown_provider", mock_mode=False)

    with pytest.raises(LLMConfigurationError, match="Unsupported LLM provider"):
        get_llm(config)


def test_llm_config_from_env_masks_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loaded API keys must be stored as SecretStr and not leaked in repr()."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-test-key")

    config = LLMConfig.from_env()
    assert config.mock_mode is False
    assert "super-secret-test-key" not in repr(config)


def test_get_llm_rejects_placeholder_key_and_supports_gemini_api_key_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder keys must be treated as missing, while GEMINI_API_KEY is accepted."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    config_placeholder = LLMConfig.from_env()
    assert config_placeholder.api_key is None
    with pytest.raises(LLMConfigurationError, match="GOOGLE_API_KEY"):
        get_llm(config_placeholder)

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-fallback-key")
    config_fallback = LLMConfig.from_env()
    llm = get_llm(config_fallback)
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"


def test_live_gemini_client_binds_all_agent_structured_schemas() -> None:
    """Live ChatGoogleGenerativeAI must bind all agent Pydantic schemas offline."""
    from pydantic import SecretStr

    from agents.planner import LLMResearchPlan
    from agents.researcher import LLMResearchFindings
    from graph.state import AnalysisResult, FactCheckResult, FinalReport

    llm = get_llm(LLMConfig(mock_mode=False, api_key=SecretStr("fake-live-key")))
    for schema in (
        LLMResearchPlan,
        LLMResearchFindings,
        AnalysisResult,
        FactCheckResult,
        FinalReport,
    ):
        runnable = llm.with_structured_output(schema)
        assert runnable is not None


def test_get_llm_wraps_client_initialization_errors_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SDK initialization failures must become LLMConfigurationError without key leakage."""
    from pydantic import SecretStr

    def broken_gemini(**_kwargs):
        raise ValueError("Invalid client config for super-secret-key-123")

    monkeypatch.setattr("services.llm_provider.ChatGoogleGenerativeAI", broken_gemini)
    config = LLMConfig(mock_mode=False, api_key=SecretStr("super-secret-key-123"))

    with pytest.raises(LLMConfigurationError) as exc_info:
        get_llm(config)

    message = str(exc_info.value)
    assert "Failed to initialize Gemini client" in message
    assert "super-secret-key-123" not in message
    assert "[REDACTED]" in message
