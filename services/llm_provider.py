"""Configurable LLM provider supporting Mock Mode and Google Gemini."""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar, get_args, get_origin

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, SecretStr

SchemaT = TypeVar("SchemaT", bound=BaseModel)


_PLACEHOLDER_API_KEYS = {
    "your_google_api_key_here",
    "your_gemini_api_key_here",
}


def _clean_api_key(raw_key: str | None) -> SecretStr | None:
    """Return a SecretStr for non-empty, non-placeholder API keys."""
    cleaned = (raw_key or "").strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_API_KEYS:
        return None
    return SecretStr(cleaned)


def _redact_secret(text: str, secret: str) -> str:
    """Ensure secret values are never leaked into exception messages."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


class LLMProviderError(Exception):
    """Base exception for LLM provider errors."""


class LLMConfigurationError(LLMProviderError):
    """Raised when required LLM configuration or API keys are missing or invalid."""


class LLMConfig(BaseModel):
    """Configuration for constructing an LLM client."""

    provider: str = Field(default="google_genai")
    model: str = Field(default="gemini-2.5-flash")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout: int = Field(default=60, ge=5)
    max_retries: int = Field(default=2, ge=0, le=5)
    mock_mode: bool = Field(default=True)
    api_key: SecretStr | None = Field(default=None)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load LLM configuration from environment variables."""
        load_dotenv()
        mock_raw = os.getenv("MOCK_MODE", "true").strip().lower()
        mock_mode = mock_raw in {"1", "true", "yes", "on"}
        raw_key = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        return cls(
            provider=os.getenv("LLM_PROVIDER", "google_genai").strip() or "google_genai",
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            mock_mode=mock_mode,
            api_key=_clean_api_key(raw_key),
        )


def _extract_prompt_text(messages: Any) -> str:
    """Convert string, dict, or LangChain message list into plain text for mock inspection."""
    if isinstance(messages, str):
        return messages
    if isinstance(messages, BaseMessage):
        return str(messages.content)
    if isinstance(messages, list):
        parts: list[str] = []
        for item in messages:
            if isinstance(item, BaseMessage):
                parts.append(str(item.content))
            elif isinstance(item, tuple) and len(item) >= 2:
                parts.append(str(item[1]))
            elif isinstance(item, dict) and "content" in item:
                parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(messages)


def _build_default_model_instance(schema: type[SchemaT]) -> SchemaT:
    """Construct a valid minimal Pydantic instance for a schema when no handler is provided."""
    values: dict[str, Any] = {}
    for field_name, field_info in schema.model_fields.items():
        if not field_info.is_required():
            continue
        annotation = field_info.annotation
        origin = get_origin(annotation)
        if annotation is str:
            values[field_name] = f"Mock {field_name}"
        elif annotation is int:
            values[field_name] = 1
        elif annotation is float:
            values[field_name] = 0.5
        elif annotation is bool:
            values[field_name] = True
        elif origin in (list, set, tuple):
            values[field_name] = []
        elif origin is dict:
            values[field_name] = {}
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            values[field_name] = _build_default_model_instance(annotation)
        else:
            args = get_args(annotation)
            if args and args[0] is str:
                values[field_name] = f"Mock {field_name}"
            else:
                values[field_name] = None
    return schema.model_validate(values)


class MockStructuredModel:
    """Mock runnable returned by MockChatModel.with_structured_output()."""

    def __init__(
        self,
        schema: type[SchemaT],
        responder: Callable[[type[SchemaT], str], SchemaT] | None = None,
    ) -> None:
        self.schema = schema
        self.responder = responder

    def invoke(self, messages: Any, **_: Any) -> SchemaT:
        """Return a deterministic Pydantic instance matching self.schema."""
        prompt_text = _extract_prompt_text(messages)
        if self.responder is not None:
            result = self.responder(self.schema, prompt_text)
            if isinstance(result, self.schema):
                return result
            return self.schema.model_validate(result)
        return _build_default_model_instance(self.schema)


class MockChatModel:
    """Lightweight deterministic LLM client used when MOCK_MODE=true or in tests."""

    def __init__(
        self,
        model: str = "mock-gemini",
        text_responder: Callable[[str], str] | None = None,
        structured_responder: Callable[[type[BaseModel], str], BaseModel] | None = None,
    ) -> None:
        self.model = model
        self.text_responder = text_responder
        self.structured_responder = structured_responder

    def invoke(self, messages: Any, **_: Any) -> AIMessage:
        """Return an AIMessage with deterministic mock text."""
        prompt_text = _extract_prompt_text(messages)
        if self.text_responder is not None:
            return AIMessage(content=self.text_responder(prompt_text))
        preview = prompt_text.strip().splitlines()[-1][:120] if prompt_text.strip() else "empty prompt"
        return AIMessage(content=f"[Mock LLM response for: {preview}]")

    def with_structured_output(self, schema: type[SchemaT]) -> MockStructuredModel:
        """Return a mock runnable that validates outputs against the given Pydantic schema."""
        return MockStructuredModel(schema=schema, responder=self.structured_responder)


def get_llm(config: LLMConfig | None = None) -> ChatGoogleGenerativeAI | MockChatModel:
    """Create the configured LLM client (MockChatModel or real Gemini chat model)."""
    resolved = config or LLMConfig.from_env()

    if resolved.mock_mode:
        return MockChatModel(model=f"mock-{resolved.model}")

    if resolved.provider == "google_genai":
        key_value = resolved.api_key.get_secret_value().strip() if resolved.api_key else ""
        if not key_value or key_value.lower() in _PLACEHOLDER_API_KEYS:
            raise LLMConfigurationError(
                "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in .env or enable MOCK_MODE=true."
            )
        try:
            return ChatGoogleGenerativeAI(
                model=resolved.model,
                google_api_key=key_value,
                temperature=resolved.temperature,
                timeout=resolved.timeout,
                max_retries=resolved.max_retries,
            )
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), key_value)
            raise LLMConfigurationError(
                f"Failed to initialize Gemini client for model '{resolved.model}': {safe_msg}"
            ) from exc

    raise LLMConfigurationError(f"Unsupported LLM provider: '{resolved.provider}'.")
