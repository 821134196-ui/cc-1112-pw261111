"""Local streaming inference delivery.

Core ideas
----------
* One generated log per session, produced step by step by a *deterministic
  test model* (same (seed, prompt) always yields the same token sequence, both
  for the fast path and for resuming a running session).
* Many *readers* per session, each with its own cursor (byte offset + chunk
  index + token position). Readers can stop reading, resume later, or reopen
  the most recent output without disturbing anybody else.
* Memory accounting is global across sessions: bytes still within a session's
  retention window are "unconsumed" and count against ``memory_budget``.
  When the budget is exhausted, the *least recently active* session is
  stopped from generating (backpressure) and its readers are woken up so they
  can drain.
* Two retention / generation policies are compared:
    - ``stop``  : a session whose readers have all fallen behind stops
                  generating after a lag threshold (the newest output stays in
                  RAM; first byte of a resumed reader is immediate).
    - ``spool`` : old output is written to disk once it falls out of a
                  prefix-retention window; the model keeps generating and
                  readers resume from disk (first byte pays a disk read).
"""

from .model import DeterministicStreamModel, Token, ModelRegistry
from .session import Session, Reader, Chunk, ReadResult, Cursor, Policy, CursorLost
from .registry import SessionRegistry, Budget
from .service import StreamService, NotFound
from .spool import FileSpool

__all__ = [
    "DeterministicStreamModel",
    "Token",
    "ModelRegistry",
    "Session",
    "Reader",
    "Chunk",
    "ReadResult",
    "Cursor",
    "Policy",
    "CursorLost",
    "SessionRegistry",
    "Budget",
    "StreamService",
    "NotFound",
    "FileSpool",
]
