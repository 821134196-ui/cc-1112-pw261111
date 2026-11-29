"""Deterministic test model.

The whole service is event-driven and single threaded from the outside, so the
"model" here is a pure function of (seed, prompt, step).  ``step`` is split in
two phases so that a step can be *aborted* part way through (for example when
the shared memory budget is exhausted): the fast prefill path only evaluates
phase A, the slow decode path evaluates phase A and then yields to the event
loop before phase B.  A later ``fast_step()`` from the same ``(seed, step)``
must therefore return exactly the token the interrupted slow step would have
returned.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Dict, Tuple


@dataclass(frozen=True)
class Token:
    step: int
    idx: int
    text: str

    def encode(self) -> bytes:
        """Wire/disk encoding: fixed-width index + UTF-8 chunk, newline framed."""
        return f"{self.step}:{self.idx}:{self.text}\n".encode("utf-8")

    @property
    def nbytes(self) -> int:
        return len(self.encode())


def _mix(*parts: int) -> int:
    h = 0x243F6A8885A308D3
    for p in parts:
        h = (h ^ (p & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 29
        h = h * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    return h


_VOCAB = (
    "the", "a", "token", "stream", "reader", "cursor", "buffer", "window",
    "model", "step", "seed", "log", "chunk", "offset", "memory", "budget",
    "disk", "spool", "resume", "cancel", "pause", "fast", "slow", "phase",
    "deterministic", "hash", "Mix", "yield", "ring", "byte", "frame", "ack",
)


class DeterministicStreamModel:
    """Stateless, reproducible token source.

    Parameters
    ----------
    name, seed:
        identify the model; ``(seed, prompt)`` pins the whole sequence.
    n_phases, phase_cost:
        cost model.  Phase A is cheap prefill; the remaining phases model the
        expensive decode.  ``phase_cost`` is a callable ``(step, phase) -> int``
        giving the (abstract) work units; it is used to turn work into bytes
        so the memory simulation is meaningful.
    """

    def __init__(
        self,
        name: str = "det-test",
        seed: int = 1,
        n_phases: int = 4,
        phase_cost: Callable[[int, int], int] | None = None,
        prompt: str = "",
    ) -> None:
        self.name = name
        self.seed = seed
        self.n_phases = max(1, n_phases)
        self.prompt = prompt
        self._phase_cost = phase_cost or (lambda step, phase: 1)
        self._digest = hashlib.sha256(f"{name}:{seed}:{prompt}".encode()).digest()

    # -- token synthesis -------------------------------------------------
    def _vocab_index(self, step: int) -> int:
        h = _mix(self.seed, step, int.from_bytes(self._digest[:8], "little"))
        return h % len(_VOCAB)

    def token(self, step: int) -> Token:
        """The token produced at ``step`` (0-based). Pure function."""
        h = _mix(self.seed, step, int.from_bytes(self._digest[8:16], "little"))
        v = self._vocab_index(step)
        # widen the vocabulary so a token is ~3-9 bytes on the wire
        suffix = _VOCAB[v]
        if h & 0xFF >= 200:
            suffix = f"{suffix}{h & 0xFFF:03x}"
        return Token(step=step, idx=h & 0xFFFF, text=suffix)

    # -- cost / phases ---------------------------------------------------
    def phase_cost(self, step: int, phase: int) -> int:
        return max(1, int(self._phase_cost(step, phase)))

    def token_nbytes(self, step: int) -> int:
        return self.token(step).nbytes

    def is_last_phase(self, phase: int) -> bool:
        return phase >= self.n_phases - 1

    def step_cost(self, step: int) -> int:
        return sum(self.phase_cost(step, p) for p in range(self.n_phases))


class ModelRegistry:
    """Maps a model name to a deterministically seeded model instance."""

    def __init__(self, n_phases: int = 4, base_seed: int = 0) -> None:
        self._n_phases = n_phases
        self._base_seed = base_seed
        self._cache: Dict[str, DeterministicStreamModel] = {}

    def get(self, name: str, prompt: str = "") -> DeterministicStreamModel:
        key = f"{name}\x00{prompt}"
        m = self._cache.get(key)
        if m is None:
            seed = (_mix(self._base_seed, len(name), len(prompt)) if self._base_seed
                    else _mix(1, len(name) + 7, sum(map(ord, name))))
            m = DeterministicStreamModel(name=name, seed=seed,
                                         n_phases=self._n_phases, prompt=prompt)
            self._cache[key] = m
        return m


def largest_prime_factor(n: int) -> int:
    """Handy deterministic phase-cost shape (cheap A, heavy later phases)."""
    f = 1
    d = 2
    while d * d <= n:
        while n % d == 0:
            f = d
            n //= d
        d += 1
    return max(f, n if n > 1 else 1)


__all__ = ["Token", "DeterministicStreamModel", "ModelRegistry", "largest_prime_factor"]
