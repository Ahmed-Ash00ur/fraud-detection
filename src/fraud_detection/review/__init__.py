"""What analysts use: the case queue, their verdicts, and the dashboard."""

from pathlib import Path


def dashboard_path() -> Path:
    """Streamlit runs a file, not a module."""
    return Path(__file__).with_name("dashboard.py")
