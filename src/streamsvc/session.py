"""Session / reader / retention core — pure, synchronous logic.

Model
-----
Logical output is a sequence of tokens, one per generated step.  A cursor is
the *token index* of the next token a reader wants; its byte offset is derived
from a cumulative-offset table so wire framing and "where did I stop" are both
exact and policy-independent.

The resident region is the contiguous token suffix ``[retained_start, step_index)``
held in RAM (one Chunk per token).  Tokens before ``retained_start`` were
released:

* policy ``stop``: dropped (no disk).  RAM holds the whole un-acked backlog, so
  generation halts once that backlog exceeds ``lag_stop_bytes``.  Resuming is
  instant because the bytes never left RAM; canceling a slow reader frees its
  backlog immediately.  Reopening *old* output is impossible once dropped.
* policy ``spool``: appended to the disk spool (prefix ``[0, retained_start)``),
  while RAM keeps only the trailing ``prefix_window_bytes``.  Generation never
  halts for lag; resuming from the spooled region pays a disk read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from .model import DeterministicStreamModel, Token


class Policy(str, Enum):
    STOP = "stop"
    SPOOL = "spool"


@dataclass(frozen=True)
class Cursor:
    step: int = 0           # index of the next token to read
    byte_offset: int = 0    # logical byte offset of that token (derived, for the wire)

    def to_dict(self) -> dict:
        return {"step": self.step, "byte_offset": self.byte_offset}


@dataclass(frozen=True)
class ReadResult:
    data: bytes
    cursor: Cursor
    eof: bool
    tokens: int
    first_byte_ms: float
    waited_ms: float
    disk_bytes: int
    disk_ms: float
    pending_tokens: int
    pending_bytes: int
    source: str  # "ram" | "disk" | "eof" | "timeout"

    def to_dict(self) -> dict:
        return {
            "cursor": self.cursor.to_dict(),
            "eof": self.eof,
            "bytes": len(self.data),
            "tokens": self.tokens,
            "first_byte_ms": round(self.first_byte_ms, 6),
            "waited_ms": round(self.waited_ms, 6),
            "disk_bytes": self.disk_bytes,
            "disk_ms": round(self.disk_ms, 6),
            "pending_tokens": self.pending_tokens,
            "pending_bytes": self.pending_bytes,
            "source": self.source,
        }


@dataclass
class Chunk:
    step: int
    data: bytes


class CursorLost(Exception):
    """The cursor points into output that was dropped and is not on disk."""


class Session:
    def __init__(
        self,
        model: DeterministicStreamModel,
        policy: Policy,
        *,
        id: str = "",
        lag_stop_bytes: int = 64 * 1024,
        prefix_window_bytes: int = 4 * 1024,
        max_tokens: Optional[int] = None,
        spool_factory: Optional[Callable[[], object]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.id = id
        self.model = model
        self.policy = policy
        self.lag_stop_bytes = lag_stop_bytes
        self.prefix_window_bytes = prefix_window_bytes
        self.max_tokens = max_tokens
        self._spool_factory = spool_factory
        self.clock = clock

        # resident suffix + cumulative byte offsets (cum[i] = offset of token i)
        self.chunks: List[Chunk] = []
        self.cum: List[int] = [0]
        self.resident_bytes = 0
        self.spool = None
        self.spooled_tokens = 0

        # generation
        self.step_index = 0
        self.step_token: Optional[Token] = None
        self.phase = 0
        self.done = False
        self.cancelled = False

        # readers
        self.readers: Dict[int, "Reader"] = {}
        self._next_reader = 0

        # observability
        self.created_at = clock()
        self.last_activity = self.created_at
        self.high_watermark = 0
        self.first_token_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.lag_stop_events = 0
        self.memory_block_events = 0
        self.dropped_tokens = 0

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #
    @property
    def log_end(self) -> int:
        """Logical byte length of everything generated so far."""
        return self.cum[self.step_index]

    @property
    def retained_start(self) -> int:
        """Step index of the oldest token still resident in RAM."""
        return self.chunks[0].step if self.chunks else self.step_index

    @property
    def total_tokens(self) -> int:
        return self.step_index

    def offset_of(self, step: int) -> int:
        return self.cum[step]

    def cursor_at(self, step: int) -> Cursor:
        step = max(0, min(step, self.step_index))
        return Cursor(step=step, byte_offset=self.cum[step])

    # ------------------------------------------------------------------ #
    # generation
    # ------------------------------------------------------------------ #
    def _append_token(self, tok: Token) -> None:
        data = tok.encode()
        self.chunks.append(Chunk(step=self.step_index, data=data))
        self.cum.append(self.cum[-1] + len(data))
        self.resident_bytes += len(data)
        self.high_watermark = max(self.high_watermark, self.resident_bytes)
        if self.first_token_at is None:
            self.first_token_at = self.clock()
        self.trim()
        self._touch()
        self.notify_readers()

    def begin_token(self) -> Token:
        if self.step_token is None:
            self.step_token = self.model.token(self.step_index)
            self.phase = 0
        return self.step_token

    def advance_phase(self) -> bool:
        """Run one compute phase; returns True iff a token became available."""
        tok = self.begin_token()
        self.phase += 1
        if self.phase >= self.model.n_phases:
            self.step_token = None
            self.phase = 0
            self._append_token(tok)
            self.step_index += 1
            return True
        return False

    def abort_token(self) -> None:
        """Drop in-flight token without advancing ``step_index`` (determinism)."""
        self.step_token = None
        self.phase = 0

    def finish(self) -> None:
        if self.done:
            return
        self.done = True
        self.abort_token()
        self.finished_at = self.clock()
        self.trim()
        self.notify_readers()

    def cancel(self) -> None:
        self.cancelled = True
        self.done = True
        self.abort_token()
        self.notify_readers()

    # ------------------------------------------------------------------ #
    # retention
    # ------------------------------------------------------------------ #
    def slowest_reader_step(self) -> int:
        if not self.readers:
            return self.step_index
        return min(r.cursor.step for r in self.readers.values())

    def unacked_bytes(self) -> int:
        return max(0, self.log_end - self.cum[self.slowest_reader_step()])

    def unacked_tokens(self) -> int:
        return max(0, self.step_index - self.slowest_reader_step())

    def behind_bytes(self) -> int:
        return self.unacked_bytes()

    def trim(self) -> None:
        if not self.chunks:
            return
        if self.policy is Policy.STOP:
            keep_from = self.slowest_reader_step()
        else:  # SPOOL: keep only the trailing byte window in RAM
            keep_from = self._step_at_or_after_bytes(self.prefix_window_bytes)
        self._drop_before(keep_from)

    def _step_at_or_after_bytes(self, window: int) -> int:
        """Oldest step whose data fits inside the trailing ``window`` bytes."""
        total = 0
        for c in reversed(self.chunks):
            total += len(c.data)
            if total > window:
                return c.step
        return self.chunks[0].step if self.chunks else self.step_index

    def _drop_before(self, step: int) -> None:
        while self.chunks and self.chunks[0].step < step:
            c = self.chunks[0]
            if self.policy is Policy.SPOOL:
                self._ensure_spool()
                if self.spool is None:  # no backend -> cannot release safely
                    return
                self.spool.write(c.data)
                self.spooled_tokens += 1
            self.chunks.pop(0)
            self.resident_bytes -= len(c.data)
            self.dropped_tokens += 1

    def _ensure_spool(self) -> None:
        if self.spool is None and self._spool_factory is not None:
            self.spool = self._spool_factory()
            opener = getattr(self.spool, "open", None)
            if opener is not None:
                opener()
        if self.spool is not None and getattr(self.spool, "offset", None) is None:
            # establish spool ownership of the prefix [0, first resident step)
            try:
                self.spool.offset = self.cum[self.retained_start]
            except AttributeError:
                pass

    # ------------------------------------------------------------------ #
    # readers
    # ------------------------------------------------------------------ #
    def open_reader(self, cursor: Optional[Cursor] = None, latest: bool = False) -> "Reader":
        if latest:
            cursor = self.cursor_at(self.step_index)
        cursor = cursor or self.cursor_at(0)
        rid = self._next_reader
        self._next_reader += 1
        r = Reader(self, rid, cursor)
        self.readers[rid] = r
        self._touch()
        return r

    def close_reader(self, reader: "Reader") -> None:
        self.readers.pop(reader.id, None)
        reader.closed = True
        self.trim()
        self.notify_readers()

    def reader_advanced(self, reader: "Reader") -> None:
        self._touch()
        self.trim()

    # ------------------------------------------------------------------ #
    # RAM reads
    # ------------------------------------------------------------------ #
    def try_read_ram(
        self,
        cursor: Cursor,
        max_tokens: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> Tuple[bytes, Cursor]:
        step = cursor.step
        if step < self.retained_start or step > self.step_index:
            raise CursorLost(self.id)
        if step == self.step_index:
            return b"", cursor
        idx = step - self.chunks[0].step  # chunks are a contiguous suffix
        buf = bytearray()
        n = 0
        while idx < len(self.chunks):
            if max_tokens is not None and n >= max_tokens:
                break
            c = self.chunks[idx]
            if max_bytes is not None and buf and len(buf) + len(c.data) > max_bytes:
                break
            buf += c.data
            n += 1
            idx += 1
        new_step = step + n
        return bytes(buf), self.cursor_at(new_step)

    # ------------------------------------------------------------------ #
    def notify_readers(self) -> None:
        for r in list(self.readers.values()):
            r.wake()

    def _touch(self) -> None:
        self.last_activity = self.clock()

    def stats(self) -> dict:
        return {
            "id": self.id,
            "policy": self.policy.value,
            "model": self.model.name,
            "tokens_generated": self.step_index,
            "bytes_generated": self.log_end,
            "resident_bytes": self.resident_bytes,
            "resident_tokens": len(self.chunks),
            "retained_start": self.retained_start,
            "high_watermark": self.high_watermark,
            "readers": len(self.readers),
            "unacked_bytes": self.unacked_bytes(),
            "unacked_tokens": self.unacked_tokens(),
            "lag_stop_events": self.lag_stop_events,
            "memory_block_events": self.memory_block_events,
            "dropped_tokens": self.dropped_tokens,
            "spooled_tokens": self.spooled_tokens,
            "done": self.done,
            "cancelled": self.cancelled,
            "spool": self.spool.stats() if self.spool is not None else None,
        }


class Reader:
    def __init__(self, session: Session, id: int, cursor: Cursor) -> None:
        self.session = session
        self.id = id
        self.cursor = cursor
        self.canceled = False
        self.closed = False
        self.bytes_read = 0
        self.tokens_read = 0
        self.reads = 0
        self.disk_bytes = 0
        self._event = None

    def bind_event(self, event) -> None:
        self._event = event

    def wake(self) -> None:
        ev = self._event
        if ev is not None and not ev.is_set() and not self.canceled:
            ev.set()

    @property
    def gone(self) -> bool:
        return self.canceled or self.closed

    def cancel(self) -> None:
        if self.canceled:
            return
        self.canceled = True
        self.session.close_reader(self)

    def to_dict(self) -> dict:
        return {
            "session": self.session.id,
            "reader": self.id,
            "cursor": self.cursor.to_dict(),
            "bytes_read": self.bytes_read,
            "tokens_read": self.tokens_read,
            "reads": self.reads,
            "disk_bytes": self.disk_bytes,
            "pending_tokens": max(0, self.session.step_index - self.cursor.step),
            "pending_bytes": max(0, self.session.log_end - self.cursor.byte_offset),
            "canceled": self.canceled,
            "closed": self.closed,
        }
