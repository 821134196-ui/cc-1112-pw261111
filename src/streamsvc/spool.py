"""On-disk append log used by the ``spool`` retention policy."""

from __future__ import annotations

import os
import tempfile


class FileSpool:
    """Append-only file holding a session's output that left the RAM window.

    Bytes are addressed by the same logical offset as the session log: spool
    always owns the prefix ``[0, bytes_written)`` of the stream.  This is what
    makes a resumed cursor's byte offset meaningful under either policy.
    """

    def __init__(self, directory: str | None = None, name: str = "spool") -> None:
        self.directory = directory
        self.name = name
        self.bytes_written = 0
        self.offset = 0  # logical byte offset owned by the spool (always 0 here)
        self.writes = 0
        self.reads = 0
        self.path: str | None = None
        self._fp = None
        self.closed = False

    # -- lifecycle -------------------------------------------------------
    def open(self) -> "FileSpool":
        if self._fp is not None or self.closed:
            return self
        fd, path = tempfile.mkstemp(prefix=f"{self.name}-", suffix=".spool",
                                    dir=self.directory)
        os.close(fd)
        self.path = path
        self._fp = open(path, "w+b", buffering=0)
        return self

    @property
    def open_(self) -> bool:
        return self._fp is not None

    # -- io --------------------------------------------------------------
    def write(self, data: bytes) -> int:
        if not data:
            return 0
        if self.closed:
            raise ValueError("spool is closed")
        if self._fp is None:
            self.open()
        assert self._fp is not None
        self._fp.write(data)
        self.bytes_written += len(data)
        self.writes += 1
        return len(data)

    def read(self, start: int, end: int) -> bytes:
        if self._fp is None:
            return b""
        start = max(0, start)
        end = min(end, self.bytes_written)
        if end <= start:
            return b""
        self._fp.flush()
        self._fp.seek(start)
        data = self._fp.read(end - start)
        self.reads += 1
        return data

    def close(self, unlink: bool = True) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
            finally:
                self._fp.close()
                self._fp = None
        self.closed = True
        if unlink and self.path:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
            self.path = None

    # -- stats -----------------------------------------------------------
    def stats(self) -> dict:
        return {
            "bytes_written": self.bytes_written,
            "writes": self.writes,
            "reads": self.reads,
            "on_disk": self.path is not None,
        }
