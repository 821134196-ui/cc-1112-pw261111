"""Comparison harness: ``stop`` (halt generation) vs ``spool`` (spill to disk).

Deterministic end to end: the model is a pure function of step, generation is
pumped a fixed number of steps, and readers are scheduled by an explicit
script.  Disk service time is simulated explicitly (``disk_delay_per_kb``) so
first-byte numbers are stable across runs.

Scenario 1 - alternating slow readers + cancel a paused one
    Two sessions A and B, each with a fast reader and a slow reader.  While the
    stream is being generated, the slow readers are resumed alternately (A, B,
    A, B, ...), each pulling a small batch.  Every resume is checked for exact
    ordering and for the cursor it reports ("where did I stop").  One slow
    reader is then cancelled while it is still paused behind the live edge; we
    measure how much resident (un-acked) RAM that immediately releases.

Scenario 2 - stop-generation vs spill-to-disk, same request
    One request.  ``stop`` halts generation once the paused reader's backlog
    exceeds ``lag_stop_bytes``; ``spool`` keeps generating and moves the old
    output to disk.  We report, for both:
      * first-packet latency: a fresh reader at the live edge, and a fresh
        reader resuming from the oldest point (disk read under spool),
      * bytes written to disk and bytes read back from disk,
      * peak resident RAM, and RAM released when the paused reader is
        cancelled,
      * that "reopen at the latest output" lands exactly at the live edge.

Run:  python -m streamsvc.experiments [--tokens N] [--budget BYTES] [--json F]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .model import ModelRegistry
from .service import StreamService
from .session import Cursor, Policy


def build_models(n_phases: int = 3) -> ModelRegistry:
    return ModelRegistry(n_phases=n_phases, base_seed=991)


@dataclass
class ResumePoint:
    session: str
    reader: int
    step_before: int
    tokens: int
    cursor_step_after: int
    byte_offset_after: int
    first_byte_ms: float
    source: str
    disk_bytes: int
    ordering_ok: bool


@dataclass
class ScenarioResult:
    name: str
    policy: str
    tokens: int
    budget_bytes: int
    metrics: Dict[str, float] = field(default_factory=dict)
    resumes: List[ResumePoint] = field(default_factory=list)
    cancel: Dict[str, float] = field(default_factory=dict)
    ordering_ok: bool = True
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "policy": self.policy,
            "tokens": self.tokens,
            "budget_bytes": self.budget_bytes,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "resumes": [asdict(r) for r in self.resumes],
            "cancel": {k: round(v, 4) for k, v in self.cancel.items()},
            "ordering_ok": self.ordering_ok,
            "notes": self.notes,
        }


def _median(xs):
    return statistics.median(xs) if xs else 0.0


# --------------------------------------------------------------------------- #
# Scenario 1
# --------------------------------------------------------------------------- #
async def run_lag_scenario(
    policy: Policy,
    *,
    tokens: int = 300,
    budget_bytes: int = 1 << 20,
    slow_batch: int = 21,
    gen_batch: int = 7,
    spool_dir: Optional[str] = None,
    disk_delay_per_kb: float = 0.0,
) -> ScenarioResult:
    svc = StreamService(budget_bytes=budget_bytes, models=build_models(),
                        spool_dir=spool_dir, disk_delay_per_kb=disk_delay_per_kb)
    res = ScenarioResult(name="alternating-slow-readers", policy=policy.value,
                         tokens=tokens, budget_bytes=budget_bytes)

    sess = {
        k: svc.create_session(f"m-{k}", prompt=f"session-{k}", policy=policy,
                              max_tokens=tokens, lag_stop_bytes=1 << 30,
                              prefix_window_bytes=72, start=False)
        for k in ("A", "B")
    }
    slow = {k: svc.attach(s) for k, s in sess.items()}
    fast = {k: svc.attach(s) for k, s in sess.items()}
    expected = {k: b"".join(s.model.token(i).encode() for i in range(tokens))
                for k, s in sess.items()}

    async def drain_fast(k: str) -> None:
        while True:
            r = await svc.read(sess[k], fast[k].id, max_tokens=512, timeout=0)
            if r.source not in ("ram", "disk"):
                return

    # Phase 1: generate the whole response while both slow readers are paused.
    # This deliberately builds an "un-acked" backlog so the two retention
    # policies face the same pressure.  The fast readers keep the *frontier*
    # irrelevant (they are at the edge); the slow readers pin the backlog.
    for k in ("A", "B"):
        svc.pump(sess[k], tokens)
        await drain_fast(k)

    backlog = {k: sess[k].step_index - slow[k].cursor.step for k in ("A", "B")}
    resident_after_gen = {k: sess[k].resident_bytes for k, s in sess.items()}

    # Phase 2: alternate the two slow readers, each pulling a small batch per
    # turn.  Verify exact ordering and the reported cursor every time.
    ordering_ok = True
    rounds = (tokens // slow_batch) + 2
    for turn in range(rounds):
        k = "A" if turn % 2 == 0 else "B"
        r = slow[k]
        before = r.cursor.step
        x = await svc.read(sess[k], r.id, max_tokens=slow_batch, timeout=0)
        if not x.data and x.eof:
            pass
        if x.data:
            sizes = [len(sess[k].model.token(i).encode())
                     for i in range(before + x.tokens)]
            exp = expected[k][sum(sizes[:before]):sum(sizes)]
            ok = x.data == exp and x.cursor.step == before + x.tokens
            ordering_ok = ordering_ok and ok
            res.resumes.append(ResumePoint(
                session=k, reader=r.id, step_before=before, tokens=x.tokens,
                cursor_step_after=x.cursor.step,
                byte_offset_after=x.cursor.byte_offset,
                first_byte_ms=x.first_byte_ms, source=x.source,
                disk_bytes=x.disk_bytes, ordering_ok=ok))
        if all(slow[key].cursor.step >= tokens for key in ("A", "B")):
            break

    # Phase 3: let A catch up (its client is fast now), B stays paused behind.
    while True:
        x = await svc.read(sess["A"], slow["A"].id, max_tokens=512, timeout=0)
        if x.eof or (x.tokens == 0 and not x.data):
            break
        if slow["A"].cursor.step >= tokens:
            break

    # Phase 4: cancel B's *paused* reader.  Under ``stop`` this releases the
    # backlog pinned only for B; under ``spool`` resident RAM is already capped
    # by the retention window, so little/nothing is resident to free.
    sb = slow["B"]
    pending_b = max(0, sess["B"].step_index - sb.cursor.step)
    before_resident = sess["B"].resident_bytes
    info = svc.cancel_reader(sess["B"], sb.id)

    res.cancel = {
        "paused_reader_pending_tokens": float(pending_b),
        "resident_before_cancel": float(before_resident),
        "resident_after_cancel": float(sess["B"].resident_bytes),
        "released_bytes": float(info.get("released_bytes", 0)),
        "readers_left": float(info.get("readers_left", 0)),
        "released_all_when_pending": float(
            sess["B"].resident_bytes == 0 and pending_b > 0),
        "resident_after_generation": float(resident_after_gen["B"]),
        "backlog_after_generation_tokens": float(backlog["B"]),
    }

    # A's slow reader resumes to the very end: full ordering check.
    start_step = slow["A"].cursor.step
    tail = b""
    while True:
        x = await svc.read(sess["A"], slow["A"].id, max_tokens=1000, timeout=0)
        tail += x.data
        if x.eof:
            break
    exp_tail = b"".join(sess["A"].model.token(i).encode()
                        for i in range(start_step, tokens))
    res.ordering_ok = ordering_ok and tail == exp_tail and \
        slow["A"].cursor.step == tokens
    if tail != exp_tail:
        res.notes.append("slow A tail mismatch")

    res.metrics = {
        "resumes": float(len(res.resumes)),
        "resume_first_byte_ms_median": _median([r.first_byte_ms for r in res.resumes]),
        "resume_first_byte_ms_max": max([r.first_byte_ms for r in res.resumes], default=0.0),
        "resume_disk_read_bytes": float(sum(r.disk_bytes for r in res.resumes)),
        "peak_resident_bytes": float(max(s.high_watermark for s in sess.values())),
        "spooled_bytes_total": float(sum(
            (s.spool.bytes_written if s.spool else 0) for s in sess.values())),
        "lag_stop_events": float(sum(s.lag_stop_events for s in sess.values())),
        "resume_cursor_final_A": float(slow["A"].cursor.step),
        "generated_bytes_total": float(sum(s.log_end for s in sess.values())),
    }
    if not res.ordering_ok:
        res.notes.append("ORDER MISMATCH in alternating resumes")
    await svc.close()
    return res


# --------------------------------------------------------------------------- #
# Scenario 2
# --------------------------------------------------------------------------- #
async def _probe_first_byte(svc, s, cursor: Cursor, max_tokens: int) -> tuple[float, str, int]:
    r = svc.attach(s, cursor=cursor)
    try:
        x = await svc.read(s, r.id, max_tokens=max_tokens, timeout=0)
        return x.first_byte_ms, x.source, x.disk_bytes
    finally:
        svc.cancel_reader(s, r.id)


async def run_comparison(
    policy: Policy,
    *,
    tokens: int = 300,
    budget_bytes: int = 1 << 20,
    lag_stop_bytes: int = 512,
    prefix_window_bytes: int = 96,
    spool_dir: Optional[str] = None,
    disk_delay_per_kb: float = 0.05,
    probes: int = 25,
) -> ScenarioResult:
    svc = StreamService(budget_bytes=budget_bytes, models=build_models(),
                        spool_dir=spool_dir, disk_delay_per_kb=disk_delay_per_kb)
    res = ScenarioResult(name="stop-vs-spool", policy=policy.value,
                         tokens=tokens, budget_bytes=budget_bytes)
    s = svc.create_session("C", prompt="comparison", policy=policy, max_tokens=tokens,
                           lag_stop_bytes=lag_stop_bytes,
                           prefix_window_bytes=prefix_window_bytes, start=False)
    live = svc.attach(s)      # reads continuously
    paused = svc.attach(s)    # never reads during generation

    # 1) generate.  ``stop`` will halt once the paused reader's backlog exceeds
    #    lag_stop_bytes; ``spool`` keeps going.
    halted_by_lag = False
    for _ in range(tokens):
        out = svc.pump(s, 1, allow_lag_stop=True)
        if out["reason"] == "lag_stop":
            halted_by_lag = True
            break
        while True:
            r = await svc.read(s, live.id, max_tokens=64, timeout=0)
            if r.source not in ("ram", "disk"):
                break
    tokens_generated = s.step_index
    finished = s.step_index >= tokens
    if not finished:
        s.finish()

    # 2) first-packet latency probes at the live edge (a fresh reattach)
    edge = s.cursor_at(s.step_index)
    edge_samples = []
    edge_source = set()
    for _ in range(probes):
        ms, src, _ = await _probe_first_byte(svc, s, edge, 1)
        edge_samples.append(ms)
        edge_source.add(src)

    # 3) first-packet latency resuming from the oldest retained point
    oldest = s.cursor_at(0)
    old_samples = []
    old_disk = 0
    old_source = set()
    for _ in range(probes):
        ms, src, db = await _probe_first_byte(svc, s, oldest, 4)
        old_samples.append(ms)
        old_source.add(src)
        old_disk += db

    # 4) reopen at the latest output: must land exactly at the live edge.
    re = svc.attach(s, latest=True)
    reopen_ok = re.cursor.step == s.step_index and re.cursor.byte_offset == s.log_end
    reopen_read = await svc.read(s, re.id, max_tokens=1, timeout=0)
    reopen_ok = reopen_ok and reopen_read.tokens == 0 and reopen_read.eof == s.done

    # 5) cancel the paused reader (still behind): how much RAM is freed now?
    pending = max(0, s.step_index - paused.cursor.step)
    before_resident = s.resident_bytes
    info = svc.cancel_reader(s, paused.id)
    after_resident = s.resident_bytes

    res.metrics = {
        "tokens_generated": float(tokens_generated),
        "request_completed": float(finished),
        "halted_by_lag_stop": float(halted_by_lag),
        "edge_first_byte_ms_median": _median(edge_samples),
        "edge_first_byte_ms_p95": sorted(edge_samples)[int(0.95 * (len(edge_samples) - 1))]
        if edge_samples else 0.0,
        "edge_source_disk": float("disk" in edge_source),
        "oldest_first_byte_ms_median": _median(old_samples),
        "oldest_first_byte_ms_max": max(old_samples, default=0.0),
        "oldest_source_disk": float("disk" in old_source),
        "oldest_disk_read_bytes": float(old_disk),
        "spool_bytes_written": float(s.spool.bytes_written if s.spool else 0),
        "peak_resident_bytes": float(s.high_watermark),
        "resident_at_end_bytes": float(s.resident_bytes),
        "generated_bytes": float(s.log_end),
        "reopen_at_latest_ok": float(reopen_ok),
    }
    res.cancel = {
        "paused_pending_tokens": float(pending),
        "resident_before_cancel": float(before_resident),
        "resident_after_cancel": float(after_resident),
        "released_bytes": float(info.get("released_bytes", 0)),
        "released_all_when_pending": float(after_resident == 0 and pending > 0),
    }
    if not reopen_ok:
        res.notes.append("reopen-at-latest did not land on the live edge")
    await svc.close()
    return res


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
_COMPARE_KEYS = [
    ("tokens_generated", "tokens generated"),
    ("request_completed", "request completed"),
    ("halted_by_lag_stop", "halted by lag stop"),
    ("edge_first_byte_ms_median", "first byte @ live edge (ms)"),
    ("edge_first_byte_ms_p95", "first byte @ live edge p95 (ms)"),
    ("oldest_first_byte_ms_median", "first byte resuming oldest (ms)"),
    ("oldest_first_byte_ms_max", "first byte resuming oldest max (ms)"),
    ("oldest_disk_read_bytes", "disk bytes read on resume"),
    ("spool_bytes_written", "disk bytes written"),
    ("peak_resident_bytes", "peak resident RAM (B)"),
    ("generated_bytes", "generated bytes"),
    ("reopen_at_latest_ok", "reopen@latest exact"),
]


def _fmt(v: float) -> str:
    if v == float(int(v)) and abs(v) >= 1:
        return f"{int(v)}"
    return f"{v:.3f}"


def _table(rows: List[ScenarioResult], keys, cancel_keys) -> str:
    names = [r.policy for r in rows]
    width = max(len(label) for _, label in keys + cancel_keys) + 2
    out = ["metric".ljust(width) + "".join(n.rjust(16) for n in names)]
    for k, label in keys:
        out.append(label.ljust(width) + "".join(
            _fmt(r.metrics.get(k, 0.0)).rjust(16) for r in rows))
    out.append("")
    out.append("cancel a paused reader".ljust(width))
    for k, label in cancel_keys:
        out.append(("  " + label).ljust(width) + "".join(
            _fmt(r.cancel.get(k, 0.0)).rjust(16) for r in rows))
    out.append("")
    out.append("ordering_ok".ljust(width) + "".join(
        str(r.ordering_ok).rjust(16) for r in rows))
    return "\n".join(out)


_LAG_KEYS = [
    ("resumes", "slow-reader resumes"),
    ("resume_first_byte_ms_median", "resume first byte median (ms)"),
    ("resume_first_byte_ms_max", "resume first byte max (ms)"),
    ("resume_disk_read_bytes", "disk bytes read on resume"),
    ("peak_resident_bytes", "peak resident RAM (B)"),
    ("spooled_bytes_total", "disk bytes written"),
    ("generated_bytes_total", "generated bytes"),
]
_LAG_CANCEL = [
    ("paused_reader_pending_tokens", "pending tokens"),
    ("resident_before_cancel", "resident before (B)"),
    ("resident_after_cancel", "resident after (B)"),
    ("released_bytes", "released (B)"),
    ("released_all_when_pending", "fully released"),
]
_CMP_CANCEL = [
    ("paused_pending_tokens", "pending tokens"),
    ("resident_before_cancel", "resident before (B)"),
    ("resident_after_cancel", "resident after (B)"),
    ("released_bytes", "released (B)"),
    ("released_all_when_pending", "fully released"),
]


async def _amain(args) -> int:
    tmp = tempfile.mkdtemp(prefix="streamsvc-exp-")
    try:
        dirs = {p.value: os.path.join(tmp, p.value) for p in Policy}
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)
            os.makedirs(os.path.join(d, "lag"), exist_ok=True)
            os.makedirs(os.path.join(d, "cmp"), exist_ok=True)

        lag = [await run_lag_scenario(p, tokens=args.tokens, budget_bytes=args.budget,
                                      spool_dir=os.path.join(dirs[p.value], "lag"))
               for p in (Policy.STOP, Policy.SPOOL)]
        cmp_rows = [await run_comparison(p, tokens=args.tokens, budget_bytes=args.budget,
                                         spool_dir=os.path.join(dirs[p.value], "cmp"))
                    for p in (Policy.STOP, Policy.SPOOL)]

        print("=" * 74)
        print("Scenario 1: two sessions, alternating slow readers, cancel paused")
        print("=" * 74)
        print(_table(lag, _LAG_KEYS, _LAG_CANCEL))
        for r in lag:
            print(f"  [{r.policy}] notes={r.notes or '-'}")
        print()
        print("=" * 74)
        print("Scenario 2: stop-generation vs spill-to-disk (same request)")
        print("=" * 74)
        print(_table(cmp_rows, _COMPARE_KEYS, _CMP_CANCEL))
        for r in cmp_rows:
            print(f"  [{r.policy}] notes={r.notes or '-'}")

        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "args": {"tokens": args.tokens, "budget_bytes": args.budget},
            "lag_alternation": [r.to_dict() for r in lag],
            "comparison": [r.to_dict() for r in cmp_rows],
        }
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            print(f"\nwrote {args.json}")
        return 0 if all(r.ordering_ok for r in lag) and all(
            r.metrics.get("reopen_at_latest_ok", 1) == 1 for r in cmp_rows) else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--budget", type=int, default=1 << 20)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    sys.exit(main())
