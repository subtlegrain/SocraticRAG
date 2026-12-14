from fastapi.testclient import TestClient

from socraticrag.llm.fake import FakeLLM
from socraticrag.tutor.graph import Evaluation
from socraticrag.tutor.visuals import DiagramOut, table_chart, valid_mermaid
from tests.conftest import upload_sample


def test_chart_only_from_numeric_columns() -> None:
    rows = [["Model", "BLEU", "Notes"], ["Base", "27.3", "small"], ["Big", "28,4", "large"]]
    chart = table_chart(rows, "Table 2")
    assert chart is not None
    (series,) = chart["spec"]["data"]
    assert series["name"] == "BLEU" and series["x"] == ["Base", "Big"]


def test_no_chart_for_symbolic_table() -> None:
    assert (
        table_chart([["Layer", "Cost"], ["Self-attention", "O(n^2 d)"], ["RNN", "O(n d^2)"]])
        is None
    )


def test_mermaid_allow_list_blocks_html_and_links() -> None:
    assert valid_mermaid("flowchart LR\n  Q --> Softmax --> Output")
    assert valid_mermaid("sequenceDiagram\n  A->>B: hi")
    assert not valid_mermaid("flowchart LR\n  A[<img src=x onerror=alert(1)>]")
    assert not valid_mermaid('flowchart LR\n  A-->B\n  click A "https://evil"')
    assert not valid_mermaid("pie title x")


def test_explanation_shows_figure_equation_and_diagram(media_client: TestClient) -> None:
    paper_id = upload_sample(media_client)
    question = media_client.get(f"/papers/{paper_id}/questions").json()[0]
    session = media_client.post("/tutor/sessions", json={"question_id": question["id"]}).json()

    llm: FakeLLM = media_client.app.state.container.llm  # type: ignore[attr-defined]
    llm.push(
        Evaluation(verdict="stuck", feedback=""),
        Evaluation(verdict="stuck", feedback=""),
        DiagramOut(mermaid="flowchart LR\n  Q --> Scores --> Softmax --> Output", title="Flow"),
    )
    url = f"/tutor/sessions/{session['id']}/messages"
    media_client.post(url, json={"content": "no idea"})
    state = media_client.post(url, json={"content": "still no idea"}).json()

    explanation = next(m for m in state["messages"] if m["kind"] == "explanation")
    types = {a["type"] for a in explanation["attachments"]}
    assert "mermaid" in types
    assert types & {"figure", "equation"}, "a relevant paper visual is shown"
    for att in explanation["attachments"]:
        if att["type"] == "figure":
            assert media_client.get(att["image_url"]).status_code == 200


def test_first_hint_has_no_visual_spoiler(media_client: TestClient) -> None:
    paper_id = upload_sample(media_client)
    question = media_client.get(f"/papers/{paper_id}/questions").json()[0]
    session = media_client.post("/tutor/sessions", json={"question_id": question["id"]}).json()
    llm: FakeLLM = media_client.app.state.container.llm  # type: ignore[attr-defined]
    llm.push(Evaluation(verdict="partial", feedback=""))
    state = media_client.post(
        f"/tutor/sessions/{session['id']}/messages", json={"content": "partly"}
    ).json()
    assert state["messages"][-1]["kind"] == "hint_1"
    assert state["messages"][-1]["attachments"] == []
