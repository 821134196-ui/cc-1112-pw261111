# streamsvc — local multi-reader streaming delivery

A local streaming-inference delivery service for the experiment in
`pointwise-delivery`. One generated response can be followed by **several
readers at once**: one keeps reading, another pauses and resumes later, and a
new client can **reopen the most recent output** without disturbing anyone.
Output is produced step by step by a **deterministic test model** (the same
`(seed, prompt, step)` always yields the same bytes, whether it is generated on
the fast path or re-run after an interrupt). Un-acknowledged output is bounded
by a **global memory budget** shared across sessions.

Run the comparison:

```bash
python -m streamsvc.experiments            # uses src/ on PYTHONPATH
PYTHONPATH=src python -m streamsvc.experiments --json result.json
python -m unittest discover -s tests -v   # 21 tests
```

## Model

* **Cursor** = `(step, byte_offset)`. `step` is the index of the *next* token a
  reader wants; `byte_offset = cum[step]` is derived from a cumulative-offset
  table, so framing and "where did I stop" are exact and policy-independent.
* **Chunks**: one encoded token (`"step:idx:text\n"`) per generated step.
  The *resident* region is the contiguous token suffix
  `[retained_start, step_index)` held in RAM.
* **Un-acked backlog** = bytes after the slowest live reader. It is what has to
  stay available for someone and what drives memory pressure.

## Two retention / generation policies

| | `stop` | `spool` |
|---|---|---|
| slow reader falls behind | generation **halts** once the backlog exceeds `lag_stop_bytes` | generation **keeps going** |
| old output | kept in RAM until every reader passes it | written to a per-session file, RAM keeps only a trailing window |
| resume from old position | instant (bytes never left RAM) — but only back to what is still resident | pays a disk read |
| cancel a paused reader | frees its whole in-RAM backlog immediately | frees only the RAM window (the rest is already on disk) |
| reopen very old output | impossible once dropped (`CursorLost`) | possible from disk |

## What the experiment measures

**Scenario 1 — alternating slow readers + cancel a paused one.** Two sessions
A and B, each with a fast reader and a slow reader. The whole response is
generated while both slow readers are paused (building a real backlog); then the
slow readers are resumed **alternately** (A, B, A, B, …) in small batches.
Every resume is checked for exact byte order and for the cursor it reports.
Then B's still-paused reader is **cancelled** and the immediately released RAM
is measured; A keeps reading to the end (full ordering check).

**Scenario 2 — stop-generation vs. spill-to-disk, same request.** First-packet
latency is measured with explicit disk service time (`disk_delay_per_kb`) so the
numbers are stable:
* a fresh reader at the **live edge**,
* a fresh reader **resuming from the oldest retained point** (disk under
  `spool`),
* **bytes written to disk** and **bytes read back**,
* **peak resident RAM**, and **RAM released** when the paused reader is
  cancelled,
* that **reopen-at-latest** lands exactly on the live edge.

The harness prints a metric table and, with `--json`, a machine-readable dump
including every resume point (step, cursor after, source ram/disk, ordering ok).

## Layout

```
src/streamsvc/
  model.py        deterministic token source (pure function of seed/step/prompt)
  session.py      pure core: generation phases, retention, cursors, readers
  service.py      asyncio loop, waiting reads, global budget, reopen, cancel
  registry.py     session registry + shared memory budget
  spool.py        append-only on-disk log (FileSpool)
  experiments.py  the two comparison scenarios + CLI
tests/
  test_delivery.py  deterministic-interleaving unit tests
  test_async.py     integration tests for the real generation loop
```

Design notes: generation is a coroutine that runs compute phases; a token only
becomes visible to readers when its **last** phase completes, so an interrupted
step (memory budget, lag stop, cancel) leaves `step_index` unchanged and the
next attempt regenerates byte-identical output. Readers wake on an
`asyncio.Event` per reader, so a paused reader never blocks another reader of
the same request.
