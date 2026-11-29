"""Session registry: ids, lookup, and the shared memory budget coordinator."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from .session import Policy, Session


class Budget:
    """Global cap on bytes still held un-acked across all sessions (RAM)."""

    def __init__(self, total_bytes: int) -> None:
        self.total_bytes = total_bytes
        self.high_watermark = 0
        self._blocked: List[str] = []

    def used(self, sessions: Iterable[Session]) -> int:
        return sum(s.resident_bytes for s in sessions)

    def available(self, sessions: Iterable[Session]) -> int:
        avail = self.total_bytes - self.used(sessions)
        self.high_watermark = max(self.high_watermark, self.total_bytes - avail)
        return avail

    def note(self, tag: str) -> None:
        self._blocked.append(tag)


class SessionRegistry:
    def __init__(self, budget_bytes: int, *, clock=None) -> None:
        self.budget = Budget(budget_bytes)
        self.sessions: Dict[str, Session] = {}
        self._order: List[str] = []
        self.clock = clock

    def add(self, session: Session) -> Session:
        self.sessions[session.id] = session
        self._order.append(session.id)
        return session

    def get(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def remove(self, session_id: str) -> None:
        s = self.sessions.pop(session_id, None)
        if s is not None and s.id in self._order:
            self._order.remove(s.id)

    def all(self) -> List[Session]:
        return [self.sessions[i] for i in self._order if i in self.sessions]

    def live(self) -> List[Session]:
        return [s for s in self.all() if not s.done and not s.cancelled]

    def used_bytes(self) -> int:
        return self.budget.used(self.sessions.values())

    def available_bytes(self) -> int:
        return self.budget.available(self.sessions.values())

    def finish_session(self, session: Session) -> None:
        """Tear down a finished session: close spool, drop its un-acked RAM."""
        if session.spool is not None:
            session.spool.close(unlink=True)
            session.spool = None
        session.chunks.clear()
        session.resident_bytes = 0

    def stats(self) -> dict:
        return {
            "sessions": [s.stats() for s in self.all()],
            "budget_bytes": self.budget.total_bytes,
            "used_bytes": self.used_bytes(),
            "high_watermark": self.budget.high_watermark,
        }
