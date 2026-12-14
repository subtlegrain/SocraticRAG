"""Streamlit rendering of tutor attachments (skipped without the `ui` extra)."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402


def _app() -> None:
    from ui.app import render_attachments

    render_attachments(
        [
            {
                "type": "equation",
                "latex": r"\frac{QK^T}{\sqrt{d_k}}",
                "steps": [{"latex": "QK^T", "explanation": "similarity scores"}],
            },
            {
                "type": "chart",
                "spec": {"data": [{"type": "bar", "x": ["a"], "y": [1]}], "layout": {}},
            },
            {"type": "mermaid", "source": "flowchart LR\n  A --> B"},
        ]
    )


def test_attachments_render_without_errors() -> None:
    at = AppTest.from_function(_app).run(timeout=30)
    assert not at.exception
    assert [e.value.strip("$\n") for e in at.latex] == [r"\frac{QK^T}{\sqrt{d_k}}", "QK^T"]
    assert at.caption[0].value == "similarity scores"
