"""Streamlit dev UI: upload a paper, browse questions, chat with the tutor.

A thin client over the HTTP API (no imports from the backend), so it exercises
exactly what any other frontend would.

Run: `uv run --extra ui streamlit run ui/app.py` (API at `SOCRATICRAG_API`,
default http://localhost:8000).
"""

from __future__ import annotations

import html
import os
import time
from typing import Any

import httpx
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("SOCRATICRAG_API", "http://localhost:8000")
API_KEY = os.environ.get("SOCRATICRAG_API_KEY", "")
LEVELS = ["recall", "understanding", "application", "critique"]


def api(method: str, path: str, **kwargs: Any) -> Any:
    """Call the backend and surface its error message in the UI."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        response = httpx.request(method, f"{API}{path}", timeout=120, headers=headers, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"API unreachable at {API}: {exc}")
        st.stop()
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text) if response.content else ""
        st.error(f"{response.status_code}: {detail}")
        st.stop()
    return response.json() if response.content else None


def usage_panel() -> None:
    """Model calls left today, so a student knows before the quota runs out."""
    usage = api("GET", "/usage")
    if not usage["models"]:
        return
    with st.sidebar.expander("AI usage today", expanded=False):
        for model, m in usage["models"].items():
            left = "unlimited" if m["remaining"] is None else f"{m['remaining']} left"
            line = f"**{model}**: {m['used']} used, {left}"
            if paused := m["paused_for_seconds"]:
                line += f" (paused {paused // 3600}h {paused % 3600 // 60}m)"
            st.markdown(line)
        hours = usage["resets_in_seconds"] // 3600
        st.caption(f"Resets in about {hours} h. Cached answers reused: {usage['cache_hits']}.")


def wait_for_paper(paper: dict[str, Any]) -> None:
    """Show progress until the paper is searchable, then select it."""
    with st.sidebar.status("Reading the paper (text, figures, tables)...") as status:
        while paper["status"] in {"pending", "processing"}:
            time.sleep(1.5)
            paper = api("GET", f"/papers/{paper['id']}")
        if paper["status"] == "failed":
            status.update(label=f"Could not read the paper: {paper['error']}", state="error")
        else:
            # The paper is searchable now; questions keep generating in the background.
            status.update(
                label="Paper ready. You can ask it questions; study questions follow shortly.",
                state="complete",
            )
    st.session_state.paper_id = paper["id"]


def page_viewer(paper_id: str, page: int, chunk_id: str | None = None) -> None:
    """Expandable view of the original page, with the cited passage highlighted."""
    with st.expander(f"View page {page}"):
        query = f"?highlight={chunk_id}" if chunk_id else ""
        if data := fetch_image(f"/papers/{paper_id}/pages/{page}/image{query}"):
            st.image(data, use_container_width=True)


def paper_header(paper: dict[str, Any]) -> None:
    """Title, authors, source link and abstract."""
    st.markdown(f"### {paper['title'] or paper['filename']}")
    meta = ", ".join(paper.get("authors") or [])
    if paper.get("source_url"):
        meta = (
            f"{meta} · [source]({paper['source_url']})"
            if meta
            else f"[source]({paper['source_url']})"
        )
    if meta:
        st.caption(meta)
    if paper.get("abstract"):
        with st.expander("Abstract"):
            st.write(paper["abstract"])


def sidebar() -> str | None:
    """Upload and pick a paper; return the selected paper id."""
    st.sidebar.header("Papers")
    upload = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
    if upload is not None and st.sidebar.button("Ingest"):
        paper = api("POST", "/papers", files={"file": (upload.name, upload.getvalue())})
        wait_for_paper(paper)
    with st.sidebar.form("import", clear_on_submit=True):
        reference = st.text_input(
            "Or import from arXiv / a PDF link",
            placeholder="2106.09685 or https://arxiv.org/abs/... or https://.../paper.pdf",
        )
        if st.form_submit_button("Import") and reference.strip():
            with st.spinner("Downloading..."):
                paper = api("POST", "/papers/import", json={"reference": reference.strip()})
            wait_for_paper(paper)
    usage_panel()
    papers = api("GET", "/papers")
    if not papers:
        st.sidebar.info("No papers yet.")
        return None
    labels = {p["id"]: f"{p['title'] or p['filename']} [{p['status']}]" for p in papers}
    ids = list(labels)
    current = st.session_state.get("paper_id", ids[0])
    return st.sidebar.selectbox(
        "Paper", ids, index=ids.index(current) if current in ids else 0, format_func=labels.get
    )


def questions_panel(paper_id: str) -> None:
    """List questions grouped by level; clicking one starts a tutor session."""
    paper = api("GET", f"/papers/{paper_id}")
    paper_header(paper)
    st.subheader("Questions")
    if paper["status"] != "ready":
        st.caption(f"Paper status: {paper['status']}. {paper.get('error') or ''}")
        return
    questions = api("GET", f"/papers/{paper_id}/questions")
    st.session_state.questions = questions
    if not questions:
        state = paper["questions_status"]
        if state in {"pending", "processing"}:
            st.info("Writing study questions... this usually takes under a minute.")
            if st.button("Refresh"):
                st.rerun()
        else:
            st.warning("Question generation failed (often the daily model quota). Try later.")
    for level in LEVELS:
        group = [q for q in questions if q["level"] == level]
        if not group:
            continue
        with st.expander(level.title(), expanded=level == "recall"):
            for q in group:
                pages = ", ".join(map(str, q["pages"]))
                if st.button(f"{q['text']}  (p. {pages})", key=q["id"]):
                    session = api("POST", "/tutor/sessions", json={"question_id": q["id"]})
                    st.session_state.session_id = session["id"]


def fetch_image(path: str) -> bytes | None:
    """Download an asset from the API."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        response = httpx.get(f"{API}{path}", timeout=30, headers=headers)
    except httpx.HTTPError:
        return None
    return response.content if response.status_code == 200 else None


MERMAID_HTML = """
<pre class="mermaid">{source}</pre>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: true, securityLevel: "strict" }});
</script>
"""


def render_attachments(attachments: list[dict[str, Any]]) -> None:
    """Render figures, charts, KaTeX equations and Mermaid diagrams."""
    for att in attachments:
        kind = att.get("type")
        if kind == "figure" and (data := fetch_image(att["image_url"])):
            st.image(data, caption=f"{att.get('caption', '')} (p. {att.get('page')})")
        elif kind == "chart":
            st.plotly_chart(att["spec"], use_container_width=True)
        elif kind == "equation":
            if att.get("latex"):
                st.latex(att["latex"])
            for step in att.get("steps", []):
                st.latex(step["latex"])
                st.caption(step["explanation"])
        elif kind == "mermaid":
            source = html.escape(att["source"])
            components.html(MERMAID_HTML.format(source=source), height=320, scrolling=True)


def tutor_panel(paper_id: str) -> None:
    """Chat with the tutor in the active session."""
    session_id = st.session_state.get("session_id")
    st.subheader("Tutor")
    if not session_id:
        st.caption("Pick a question to start.")
        return
    session = api("GET", f"/tutor/sessions/{session_id}")
    question = next(
        (q for q in st.session_state.get("questions", []) if q["id"] == session["question_id"]),
        None,
    )
    if question:
        for page in question["pages"][:2]:
            page_viewer(paper_id, page)
    for m in session["messages"]:
        with st.chat_message("assistant" if m["role"] == "tutor" else "user"):
            st.markdown(m["content"])
            render_attachments(m.get("attachments", []))
    cols = st.columns(3)
    cols[0].metric("Phase", session["phase"])
    cols[1].metric("Hints used", session["hint_level"])
    cols[2].metric("Mastered", "yes" if session["mastered"] else "no")
    if session["phase"] == "done":
        st.success("Session complete. Pick another question to keep going.")
        return
    st.caption(
        "Answer in your own words. The tutor checks what you got right and guides you with "
        "hints instead of giving the answer away. Stuck? Ask for a hint; after a hint, "
        "'I'm stuck' gets you a full explanation."
    )
    left, right = st.columns(2)
    reply = None
    if left.button("Give me a hint", use_container_width=True):
        reply = "I'm not sure. Can I have a hint?"
    if right.button("I'm stuck", use_container_width=True):
        reply = "I don't know."
    if text := st.chat_input("Your answer"):
        reply = text
    if reply:
        with st.spinner("The tutor is reading your answer..."):
            api("POST", f"/tutor/sessions/{session_id}/messages", json={"content": reply})
        st.rerun()


def ask_panel(paper_id: str) -> None:
    """Free-form grounded Q&A."""
    st.subheader("Ask the paper")
    question = st.text_input("Question", key="ask")
    if question:
        result = api("POST", f"/papers/{paper_id}/ask", json={"question": question})
        st.write(result["answer"])
        for c in result["citations"]:
            st.caption(
                f"[{c['kind']}] p. {c['page']} - {c['section'] or ''}: {c['snippet'][:160]}..."
            )
            if c.get("image_url") and (data := fetch_image(c["image_url"])):
                st.image(data, width=420)
            if c.get("latex"):
                st.latex(c["latex"])
            page_viewer(paper_id, c["page"], c["chunk_id"])


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="SocraticRAG", layout="wide")
    st.title("SocraticRAG")
    paper_id = sidebar()
    if paper_id is None:
        return
    left, right = st.columns([2, 3])
    with left:
        questions_panel(paper_id)
        ask_panel(paper_id)
    with right:
        tutor_panel(paper_id)


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
