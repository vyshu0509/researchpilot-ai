"""Phase 2 setup verification tests."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_core_dependencies_importable() -> None:
    """Verify all required Phase 2 libraries import without error."""
    import dotenv  # noqa: F401
    import langchain_core  # noqa: F401
    import langchain_google_genai  # noqa: F401
    import langchain_tavily  # noqa: F401
    import langgraph  # noqa: F401
    import pydantic  # noqa: F401
    import streamlit  # noqa: F401


def test_minimal_streamlit_app_renders_in_mock_mode(monkeypatch, tmp_path: Path) -> None:
    """Verify the Streamlit app runs in Mock Mode using an isolated temporary database."""
    temp_db = tmp_path / "setup_test.db"
    root_db = APP_PATH.parent / "researchpilot.db"
    existed_before = root_db.exists()
    mtime_before = root_db.stat().st_mtime_ns if existed_before else None

    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("DATABASE_PATH", str(temp_db))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "ResearchPilot AI"
    assert at.metric[0].value == "Mock Mode"
    assert temp_db.exists()

    if existed_before:
        assert root_db.stat().st_mtime_ns == mtime_before
    else:
        assert not root_db.exists()
