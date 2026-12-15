"""Minimal Streamlit entry point for Phase 2 setup verification."""

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def is_mock_mode() -> bool:
    """Return True when MOCK_MODE is enabled in environment variables."""
    return os.getenv("MOCK_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    """Render the minimal Phase 2 setup verification dashboard."""
    st.set_page_config(
        page_title="ResearchPilot AI",
        page_icon="🧭",
        layout="wide",
    )
    st.title("ResearchPilot AI")
    st.caption("Multi-Agent Research Assistant — Phase 2 Setup Verification")

    mock_enabled = is_mock_mode()
    llm_provider = os.getenv("LLM_PROVIDER", "google_genai")
    search_provider = os.getenv("SEARCH_PROVIDER", "tavily")
    has_google_key = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    has_tavily_key = bool(os.getenv("TAVILY_API_KEY", "").strip())

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Execution Mode", "Mock Mode" if mock_enabled else "Live API Mode")
    with col2:
        st.metric("LLM Provider", llm_provider)
    with col3:
        st.metric("Search Provider", search_provider)

    st.divider()
    st.subheader("Environment Status")
    st.write(
        {
            "mock_mode": mock_enabled,
            "google_api_key_configured": has_google_key,
            "tavily_api_key_configured": has_tavily_key,
        }
    )
    st.info(
        "Phase 2 setup is running cleanly. Agents, LangGraph orchestration, "
        "and SQLite history will be connected in Phases 3–6."
    )


if __name__ == "__main__":
    main()
