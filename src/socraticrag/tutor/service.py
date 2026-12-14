"""Tutor sessions: start, send a message, read the transcript.

Wraps the compiled LangGraph with a SQLite checkpointer (state per session
survives restarts) and a per-session lock (two concurrent messages to one
session would otherwise race on the same checkpoint).
"""

from __future__ import annotations

import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

from socraticrag.container import Container
from socraticrag.db import Concept, Paper, PaperStatus, Question, TutorSession
from socraticrag.deps import ConflictError, NotFoundError
from socraticrag.tutor.graph import Message, TutorState, build_tutor_graph


@dataclass(frozen=True)
class SessionView:
    """Public view of a session.

    Attributes:
        id: Session id.
        question_id: Question being tutored.
        phase: `answer`, `mastery` or `done`.
        hint_level: Rungs of the hint ladder used so far.
        mastered: Whether the mastery check was passed.
        misconceptions: Wrong beliefs detected so far.
        messages: Full transcript.
    """

    id: str
    question_id: str
    phase: str
    hint_level: int
    mastered: bool
    misconceptions: list[str]
    messages: list[Message]


class TutorService:
    """Runs tutor turns against persistent session state."""

    def __init__(self, c: Container) -> None:
        """Open the checkpoint database and compile the graph.

        Args:
            c: App services.
        """
        self.c = c
        self._conn = sqlite3.connect(
            c.settings.data_dir / "checkpoints.db", check_same_thread=False
        )
        self._saver = SqliteSaver(self._conn)
        self._graph = build_tutor_graph(c, self._saver)
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)

    @staticmethod
    def _config(session_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": session_id}}

    def start(self, question_id: str) -> SessionView:
        """Create a session for a question and return the tutor's opening.

        Raises:
            NotFoundError: Unknown question.
            ConflictError: The paper is not ready.
        """
        with self.c.db.session() as s:
            q = s.get(Question, question_id)
            if q is None:
                raise NotFoundError(f"Question {question_id} not found")
            paper = s.get(Paper, q.paper_id)
            if paper is None or paper.status != PaperStatus.READY:
                raise ConflictError("Paper is not ready")
            concept = s.get(Concept, q.concept_id) if q.concept_id else None
            row = TutorSession(paper_id=q.paper_id, question_id=q.id)
            s.add(row)
            s.flush()
            initial: TutorState = {
                "paper_id": q.paper_id,
                "question_id": q.id,
                "question": q.text,
                "level": q.level,
                "concept": concept.name if concept else q.text,
                "reference_answer": q.reference_answer,
                "key_points": list(q.key_points),
                "source_chunk_ids": list(q.source_chunk_ids),
                "phase": "start",
                "messages": [],
                "misconceptions": [],
                "mastered": [],
            }
            session_id = row.id
        with self._locks[session_id]:
            self._graph.invoke(initial, self._config(session_id))
        return self._sync(session_id)

    def send(self, session_id: str, content: str) -> SessionView:
        """Process one student message.

        Raises:
            NotFoundError: Unknown session.
        """
        self._require(session_id)
        student = Message(role="student", content=content, kind="answer")
        with self._locks[session_id]:
            self._graph.invoke(
                {"student_input": content, "messages": [student]}, self._config(session_id)
            )
        return self._sync(session_id)

    def get(self, session_id: str) -> SessionView:
        """Return the session transcript and state.

        Raises:
            NotFoundError: Unknown session.
        """
        self._require(session_id)
        return self._view(session_id)

    def _require(self, session_id: str) -> None:
        with self.c.db.session() as s:
            if s.get(TutorSession, session_id) is None:
                raise NotFoundError(f"Session {session_id} not found")

    def _view(self, session_id: str) -> SessionView:
        values: dict[str, Any] = self._graph.get_state(self._config(session_id)).values
        return SessionView(
            id=session_id,
            question_id=values.get("question_id", ""),
            phase=values.get("phase", "start"),
            hint_level=values.get("hint_level", 0),
            mastered=bool(values.get("mastered")),
            misconceptions=list(values.get("misconceptions", [])),
            messages=list(values.get("messages", [])),
        )

    def _sync(self, session_id: str) -> SessionView:
        view = self._view(session_id)
        with self.c.db.session() as s:
            row = s.get(TutorSession, session_id)
            if row is not None:
                row.phase = view.phase
                row.mastered = view.mastered
        return view

    def close(self) -> None:
        """Close the checkpoint connection."""
        self._conn.close()
