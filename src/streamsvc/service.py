"""Async orchestration: generation tasks, reader waiting, reopen, cancel.

The ``Session`` core is pure/synchronous; this layer adds:

* one asyncio generation task per session, stepping the model phase by phase,
* per-reader wakeups (one ``asyncio.Event`` each) so a paused reader never
  blocks another reader of the same request,
* a global memory governor: when total resident (un-acked) RAM reaches the
  budget, generation tasks park until readers advance/cancel and free bytes,
* disk reads for cursors that fell out of the RAM window under ``spool``,
* reattach at the live edge ("reopen the most recent output").
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable, Dict, Optional

from .model import ModelRegistry
from .registry import SessionRegistry
from .session import (
    Cursor,
    CursorLost,
    Policy,
    ReadResult,
    Reader,
    Session,
)


class NotFound(KeyError):
    pass


def _per_token_offsets(offsets: list[int], sizes: list[int]) -> list[int]:
    return offsets


class StreamService:
    def __init__(
        self,
        *,
        budget_bytes: int = 256 * 1024,
        models: Optional[ModelRegistry] = None,
        spool_dir: Optional[str] = None,
        phase_delay: float = 0.0,
        disk_delay_per_kb: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.registry = SessionRegistry(budget_bytes, clock=clock)
        self.models = models or ModelRegistry()
        self.spool_dir = spool_dir
        self.phase_delay = phase_delay
        self.disk_delay_per_kb = disk_delay_per_kb
        self.clock = clock
        self._tasks: Dict[str, asyncio.Task] = {}
        self._progress = asyncio.Event()
        self._spool_factory = None
        if spool_dir is not None:
            from .spool import FileSpool

            counter = {"n": 0}

            def _factory():
                counter["n"] += 1
                return FileSpool(directory=spool_dir, name=f"spool{counter['n']}")

            self._spool_factory = _factory

    # ------------------------------------------------------------------ #
    # session lifecycle
    # ------------------------------------------------------------------ #
    def create_session(
        self,
        model: str,
        *,
        prompt: str = "",
        policy: Policy = Policy.STOP,
        session_id: Optional[str] = None,
        lag_stop_bytes: int = 64 * 1024,
        prefix_window_bytes: int = 4 * 1024,
        max_tokens: int = 65536,
        start: bool = True,
    ) -> Session:
        if session_id is None:
            n = 1
            while f"req-{n:03d}" in self.registry.sessions:
                n += 1
            session_id = f"req-{n:03d}"
        if session_id in self.registry.sessions:
            raise ValueError(f"session {session_id!r} already exists")
        m = self.models.get(model, prompt)
        s = Session(
            m,
            policy,
            id=session_id,
            lag_stop_bytes=lag_stop_bytes,
            prefix_window_bytes=prefix_window_bytes,
            max_tokens=max_tokens,
            spool_factory=self._spool_factory,
            clock=self.clock,
        )
        self.registry.add(s)
        if start:
            self._start(s)
        return s

    def get(self, session_id: str) -> Session:
        s = self.registry.get(session_id)
        if s is None:
            raise NotFound(session_id)
        return s

    def _start(self, session: Session) -> None:
        if session.id not in self._tasks or self._tasks[session.id].done():
            self._tasks[session.id] = asyncio.ensure_future(self._generate_loop(session))

    async def wait_idle(self, timeout: Optional[float] = None) -> None:
        """Wait until every generation task has stopped (done/cancelled/parked)."""
        async def _all():
            while True:
                tasks = [t for t in self._tasks.values() if not t.done()]
                if not tasks:
                    return
                await asyncio.gather(*tasks, return_exceptions=True)

        if timeout is None:
            await _all()
        else:
            await asyncio.wait_for(_all(), timeout=timeout)

    async def _generate_loop(self, session: Session) -> None:
        model = session.model
        try:
            while not session.done and not session.cancelled:
                if session.max_tokens is not None and session.step_index >= session.max_tokens:
                    session.finish()
                    break
                # policy ``stop``: halt generation while readers are far behind
                if session.policy is Policy.STOP and session.unacked_bytes() > session.lag_stop_bytes:
                    session.lag_stop_events += 1
                    await self._park(0.05)
                    continue
                token_bytes = model.token_nbytes(session.step_index)
                if self.registry.available_bytes() < token_bytes:
                    session.memory_block_events += 1
                    await self._park(0.05)
                    continue
                emitted = session.advance_phase()
                if self.phase_delay:
                    await asyncio.sleep(self.phase_delay)
                else:
                    await asyncio.sleep(0)
                if emitted:
                    self._progress.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            session.finish()
            raise
        finally:
            self._progress.set()

    async def _park(self, timeout: float) -> None:
        self._progress.clear()
        try:
            await asyncio.wait_for(self._progress.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    def notify_progress(self) -> None:
        self._progress.set()

    # ------------------------------------------------------------------ #
    # manual (deterministic) pumping
    # ------------------------------------------------------------------ #
    def pump(self, session: Session, max_tokens: int = 1, *, allow_lag_stop: bool = True) -> dict:
        """Advance generation synchronously, honouring the same rules as the
        async loop: the lag stop (``stop`` policy) and the global memory budget.

        Used by experiments that need deterministic interleaving instead of
        wall-clock racing.  ``auto`` sessions are pumped by their task; calling
        this on one is allowed but not required.
        """
        emitted = 0
        reason = "limit"
        while emitted < max_tokens:
            if session.done or session.cancelled:
                reason = "done"
                break
            if session.max_tokens is not None and session.step_index >= session.max_tokens:
                session.finish()
                reason = "done"
                break
            if (allow_lag_stop and session.policy is Policy.STOP
                    and session.unacked_bytes() > session.lag_stop_bytes):
                session.lag_stop_events += 1
                reason = "lag_stop"
                break
            token_bytes = session.model.token_nbytes(session.step_index)
            if self.registry.available_bytes() < token_bytes:
                session.memory_block_events += 1
                reason = "memory"
                break
            while not session.advance_phase():
                if session.done:
                    break
            emitted += 1
            self._progress.set()
        if emitted and session.max_tokens is not None and session.step_index >= session.max_tokens:
            session.finish()
        return {"emitted": emitted, "reason": reason, "step": session.step_index}

    # ------------------------------------------------------------------ #
    # readers
    # ------------------------------------------------------------------ #
    def attach(
        self,
        session: Session,
        *,
        cursor: Optional[Cursor] = None,
        latest: bool = False,
    ) -> Reader:
        r = session.open_reader(cursor, latest=latest)
        r.bind_event(asyncio.Event())
        return r

    def _resolve(self, session: Session, reader_id: int) -> Reader:
        r = session.readers.get(reader_id)
        if r is None or r.gone:
            raise NotFound(f"reader {reader_id} of {session.id}")
        return r

    def _read_spool(self, session: Session, step_from: int, step_to: int) -> tuple[bytes, float]:
        t0 = self.clock()
        spool = session.spool
        if spool is None:
            raise CursorLost(session.id)
        start = session.cum[step_from]
        end = session.cum[step_to]
        data = spool.read(start, end)
        if self.disk_delay_per_kb:
            time.sleep(self.disk_delay_per_kb * (len(data) / 1024.0))
        return data, self.clock() - t0

    async def read(
        self,
        session: Session,
        reader_id: int,
        *,
        max_tokens: Optional[int] = None,
        max_bytes: Optional[int] = None,
        timeout: Optional[float] = 5.0,
    ) -> ReadResult:
        reader = self._resolve(session, reader_id)
        ev = reader._event
        if ev is None:
            ev = reader.bind_event(asyncio.Event())
        t0 = self.clock()

        while True:
            if reader.canceled:
                return self._result(b"", reader, t0, 0, 0, 0, 0.0, "eof")

            cur = reader.cursor
            # 1) cursor sits in the spooled (non-resident) prefix -> disk read
            if cur.step < session.retained_start:
                if session.spool is None:
                    raise CursorLost(session.id)
                disk_to = min(session.spooled_tokens, session.retained_start)
                if max_tokens is not None:
                    disk_to = min(disk_to, cur.step + max_tokens)
                if disk_to > cur.step:
                    data, ms = await asyncio.to_thread(self._read_spool, session, cur.step, disk_to)
                    ntok = disk_to - cur.step
                    new = session.cursor_at(disk_to)
                    reader.cursor = new
                    reader.bytes_read += len(data)
                    reader.tokens_read += ntok
                    reader.reads += 1
                    reader.disk_bytes += len(data)
                    session.reader_advanced(reader)
                    self._progress.set()
                    return ReadResult(data, new, eof=session.done and new.step >= session.step_index,
                                      tokens=ntok,
                                      first_byte_ms=(self.clock() - t0) * 1000,
                                      waited_ms=(self.clock() - t0) * 1000,
                                      disk_bytes=len(data), disk_ms=ms * 1000,
                                      pending_tokens=max(0, session.step_index - new.step),
                                      pending_bytes=max(0, session.log_end - new.byte_offset),
                                      source="disk")
                # Some (or all) of the requested range is not on disk (its
                # window was dropped under a spool with a tight budget, or the
                # policy is ``stop``): the cursor cannot be satisfied.
                if cur.step < session.spooled_tokens:
                    raise CursorLost(session.id)
                # Between spool and RAM there is no gap: fall through.

            # 2) resident data available
            if cur.step < session.step_index:
                data, new = session.try_read_ram(cur, max_tokens=max_tokens, max_bytes=max_bytes)
                if data:
                    ntok = new.step - cur.step
                    reader.cursor = new
                    reader.bytes_read += len(data)
                    reader.tokens_read += ntok
                    reader.reads += 1
                    session.reader_advanced(reader)
                    self._progress.set()
                    return ReadResult(
                        data, new,
                        eof=session.done and new.step >= session.step_index,
                        tokens=ntok,
                        first_byte_ms=(self.clock() - t0) * 1000,
                        waited_ms=(self.clock() - t0) * 1000,
                        disk_bytes=0, disk_ms=0.0,
                        pending_tokens=max(0, session.step_index - new.step),
                        pending_bytes=max(0, session.log_end - new.byte_offset),
                        source="ram")

            # 3) caught up: EOF or wait
            if session.done:
                return self._result(b"", reader, t0, 0, 0, 0, 0.0, "eof", eof=True)
            if timeout is not None and (self.clock() - t0) >= timeout:
                return self._result(b"", reader, t0, 0, 0, 0, 0.0, "timeout")

            ev.clear()
            if reader.cursor.step < session.step_index or reader.canceled:
                continue
            remaining = None if timeout is None else max(0.0, timeout - (self.clock() - t0))
            try:
                await asyncio.wait_for(ev.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return self._result(b"", reader, t0, 0, 0, 0, 0.0, "timeout")
            if reader.cursor.step < session.retained_start and session.spool is not None:
                continue

    def _result(self, data, reader, t0, ntok, disk_bytes, pending_tokens, disk_ms,
                source, eof=False):
        return ReadResult(
            data, reader.cursor, eof=eof, tokens=ntok,
            first_byte_ms=(self.clock() - t0) * 1000,
            waited_ms=(self.clock() - t0) * 1000,
            disk_bytes=disk_bytes, disk_ms=disk_ms,
            pending_tokens=max(0, reader.session.step_index - reader.cursor.step),
            pending_bytes=max(0, reader.session.log_end - reader.cursor.byte_offset),
            source=source)

    def cancel_reader(self, session: Session, reader_id: int) -> dict:
        r = session.readers.get(reader_id)
        if r is None:
            return {"canceled": False, "reason": "not_found"}
        pending_tokens = max(0, session.step_index - r.cursor.step)
        pending_bytes = max(0, session.log_end - r.cursor.byte_offset)
        before = session.resident_bytes
        r.cancel()
        session.notify_readers()
        self._progress.set()
        return {
            "canceled": True,
            "reader": reader_id,
            "pending_tokens": pending_tokens,
            "pending_bytes": pending_bytes,
            "resident_before": before,
            "resident_after": session.resident_bytes,
            "released_bytes": max(0, before - session.resident_bytes),
            "readers_left": len(session.readers),
        }

    def cancel_session(self, session: Session) -> None:
        session.cancel()
        if session.spool is not None:
            session.spool.close(unlink=True)
            session.spool = None
        task = self._tasks.get(session.id)
        if task is not None and not task.done():
            task.cancel()
        self._progress.set()

    # ------------------------------------------------------------------ #
    # observability
    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        return self.registry.stats()

    def reader_stats(self, session: Session) -> list[dict]:
        return [r.to_dict() for r in session.readers.values()]

    async def close(self) -> None:
        for sid, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
        self._tasks.clear()
        for s in self.registry.all():
            if s.spool is not None:
                s.spool.close(unlink=True)
                s.spool = None
