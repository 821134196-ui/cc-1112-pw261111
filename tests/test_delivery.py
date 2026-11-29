"""Deterministic-interleaving tests for the streaming delivery service.

Run with:  python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from streamsvc import (  # noqa: E402
    Cursor,
    CursorLost,
    DeterministicStreamModel,
    ModelRegistry,
    Policy,
    Session,
    StreamService,
)


def expected_log(model, n):
    return b"".join(model.token(i).encode() for i in range(n))


class ModelDeterminismTest(unittest.TestCase):
    def test_same_seed_same_tokens(self):
        a = DeterministicStreamModel(name="m", seed=7, prompt="p")
        b = DeterministicStreamModel(name="m", seed=7, prompt="p")
        self.assertEqual([a.token(i) for i in range(50)], [b.token(i) for i in range(50)])

    def test_different_seed_different_tokens(self):
        a = DeterministicStreamModel(name="m", seed=7)
        b = DeterministicStreamModel(name="m", seed=8)
        self.assertNotEqual([a.token(i).text for i in range(20)],
                            [b.token(i).text for i in range(20)])

    def test_abort_regenerates_identical_token(self):
        s = Session(DeterministicStreamModel(seed=3, n_phases=5, prompt="x"),
                    Policy.STOP, id="s", max_tokens=10)
        tok = s.begin_token()
        s.advance_phase()
        s.advance_phase()
        s.abort_token()
        # regenerate from scratch
        tok2 = s.begin_token()
        self.assertEqual(tok, tok2)
        while not s.advance_phase():
            pass
        self.assertEqual(s.chunks[0].data, tok.encode())


class RamReadTest(unittest.TestCase):
    def setUp(self):
        self.svc = StreamService(budget_bytes=1 << 22,
                                  models=ModelRegistry(n_phases=1))

    def tearDown(self):
        import asyncio
        asyncio.run(self.svc.close())

    def _gen(self, s, n):
        for _ in range(n):
            self.svc.pump(s, 1)

    def test_two_readers_get_identical_bytes(self):
        import asyncio
        async def run():
            s = self.svc.create_session("m", prompt="p", policy=Policy.STOP,
                                        max_tokens=30, start=False)
            r1 = self.svc.attach(s)
            r2 = self.svc.attach(s)
            self._gen(s, 30)
            a = await self.svc.read(s, r1.id, max_tokens=100, timeout=0)
            b = await self.svc.read(s, r2.id, max_tokens=100, timeout=0)
            self.assertEqual(a.data, b.data)
            self.assertEqual(a.data, expected_log(s.model, 30))
            self.assertTrue(a.eof and b.eof)
        asyncio.run(run())

    def test_paused_reader_does_not_block_other(self):
        import asyncio
        async def run():
            s = self.svc.create_session("m", prompt="p", policy=Policy.STOP,
                                        lag_stop_bytes=10 ** 9, max_tokens=30,
                                        start=False)
            slow = self.svc.attach(s)
            fast = self.svc.attach(s)
            self._gen(s, 30)
            got = await self.svc.read(s, fast.id, max_tokens=100, timeout=0)
            self.assertEqual(got.tokens, 30)  # slow never read; fast still drains all
            self.assertEqual(slow.cursor.step, 0)
        asyncio.run(run())

    def test_resume_exact_position(self):
        import asyncio
        async def run():
            s = self.svc.create_session("m", prompt="p", policy=Policy.STOP,
                                        lag_stop_bytes=10 ** 9, max_tokens=20,
                                        start=False)
            r = self.svc.attach(s)
            self._gen(s, 20)
            first = await self.svc.read(s, r.id, max_tokens=6, timeout=0)
            self.assertEqual(first.tokens, 6)
            self.assertEqual(first.cursor.step, 6)
            # "pause": no reads; session keeps generating
            rest = await self.svc.read(s, r.id, max_tokens=1000, timeout=0)
            self.assertEqual(first.data + rest.data, expected_log(s.model, 20))
        asyncio.run(run())


class SpoolTest(unittest.TestCase):
    def test_spool_boundary_invariant(self):
        """Under spool, the disk prefix and the RAM suffix partition the
        generated stream with no gap and no overlap."""
        import asyncio
        d = tempfile.mkdtemp()
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1),
                            spool_dir=d)
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.SPOOL,
                                   max_tokens=120, prefix_window_bytes=30, start=False)
            r = svc.attach(s)
            for i in range(120):
                svc.pump(s, 1)
                if i % 3 == 0:
                    await svc.read(s, r.id, max_tokens=5, timeout=0)
                if s.chunks:
                    self.assertEqual(s.spooled_tokens, s.chunks[0].step)
                    self.assertEqual(s.retained_start, s.chunks[0].step)
                    # cumulative offset of first resident token == spool bytes
                    written = s.spool.bytes_written if s.spool is not None else 0
                    self.assertEqual(s.cum[s.retained_start], written)
        asyncio.run(run())
        asyncio.run(svc.close())
        import shutil
        shutil.rmtree(d, ignore_errors=True)

    def test_disk_resume_ordering_and_cursor(self):
        import asyncio
        d = tempfile.mkdtemp()
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1),
                            spool_dir=d)
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.SPOOL,
                                   max_tokens=50, prefix_window_bytes=40, start=False)
            slow = svc.attach(s)
            fast = svc.attach(s)
            for _ in range(4):
                svc.pump(s, 1)
            first = await svc.read(s, slow.id, max_tokens=4, timeout=0)
            self.assertEqual(first.tokens, 4)
            for _ in range(46):
                svc.pump(s, 1)
                while True:
                    fr = await svc.read(s, fast.id, max_tokens=100, timeout=0)
                    if fr.source != "ram":
                        break
            self.assertGreater(s.spooled_tokens, 0)
            # slow resumes: first chunk comes off disk
            buf = first.data
            steps = [first.cursor.step]
            sources = []
            while True:
                x = await svc.read(s, slow.id, max_tokens=7, timeout=0)
                sources.append(x.source)
                buf += x.data
                steps.append(x.cursor.step)
                if x.eof:
                    break
            self.assertIn("disk", sources)
            self.assertEqual(buf, expected_log(s.model, 50))
            self.assertEqual(steps, sorted(steps))
            self.assertEqual(steps[-1], 50)
        asyncio.run(run())
        asyncio.run(svc.close())

    def test_spool_keeps_ram_window_small(self):
        import asyncio
        d = tempfile.mkdtemp()
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1),
                            spool_dir=d)
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.SPOOL,
                                   max_tokens=200, prefix_window_bytes=50, start=False)
            r = svc.attach(s)
            for _ in range(200):
                svc.pump(s, 1)
                if s.step_index % 10 == 0:
                    await svc.read(s, r.id, max_tokens=10, timeout=0)
            self.assertLessEqual(s.resident_bytes, 50 + 40)  # window + one token slop
            self.assertGreater(s.spool.bytes_written, 100)
        asyncio.run(run())
        asyncio.run(svc.close())

    def test_reopen_at_latest(self):
        import asyncio
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                                   max_tokens=30, start=False)
            for _ in range(30):
                svc.pump(s, 1)
            r = svc.attach(s, latest=True)
            self.assertEqual(r.cursor.step, 30)
            x = await svc.read(s, r.id, max_tokens=10, timeout=0)
            self.assertTrue(x.eof)
            self.assertEqual(x.data, b"")
        asyncio.run(run())
        asyncio.run(svc.close())


class LagAndBudgetTest(unittest.TestCase):
    def test_stop_policy_halts_when_readers_far_behind(self):
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                               lag_stop_bytes=40, max_tokens=1000, start=False)
        r = svc.attach(s)  # never reads
        out = svc.pump(s, 100)
        self.assertEqual(out["reason"], "lag_stop")
        self.assertLessEqual(s.unacked_bytes(), 40 + 20)
        self.assertGreater(s.lag_stop_events, 0)
        import asyncio
        asyncio.run(svc.close())

    def test_memory_budget_blocks_generation(self):
        svc = StreamService(budget_bytes=60, models=ModelRegistry(n_phases=1))
        s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                               lag_stop_bytes=10 ** 9, max_tokens=1000, start=False)
        r = svc.attach(s)
        out = svc.pump(s, 100)
        self.assertEqual(out["reason"], "memory")
        self.assertGreater(s.memory_block_events, 0)
        self.assertLessEqual(s.resident_bytes, 60 + 20)
        # draining frees budget and lets generation continue
        import asyncio
        async def run():
            await svc.read(s, r.id, max_tokens=1000, timeout=0)
        asyncio.run(run())
        out2 = svc.pump(s, 5)
        self.assertGreater(out2["emitted"], 0)
        asyncio.run(svc.close())

    def test_budget_exact_high_watermark(self):
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        a = svc.create_session("a", prompt="a", policy=Policy.STOP,
                               lag_stop_bytes=10 ** 9, max_tokens=1000, start=False)
        b = svc.create_session("b", prompt="b", policy=Policy.STOP,
                               lag_stop_bytes=10 ** 9, max_tokens=1000, start=False)
        ra = svc.attach(a)
        rb = svc.attach(b)
        for _ in range(20):
            svc.pump(a, 1)
            svc.pump(b, 1)
        self.assertLessEqual(svc.registry.used_bytes(),
                             svc.registry.budget.total_bytes)
        import asyncio
        asyncio.run(svc.close())


class CancelTest(unittest.TestCase):
    def test_cancel_paused_reader_frees_backlog(self):
        import asyncio
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                                   lag_stop_bytes=10 ** 9, max_tokens=200, start=False)
            slow = svc.attach(s)
            fast = svc.attach(s)
            await svc.read(s, slow.id, max_tokens=3, timeout=0)
            for _ in range(100):
                svc.pump(s, 1)
                await svc.read(s, fast.id, max_tokens=100, timeout=0)
            self.assertGreater(s.resident_bytes, 0)
            info = svc.cancel_reader(s, slow.id)
            self.assertTrue(info["canceled"])
            self.assertGreater(info["pending_tokens"], 0)
            self.assertGreater(info["released_bytes"], 0)
            # fast is at the live edge; no reader needs the backlog any more.
            self.assertEqual(s.resident_bytes, 0)
            self.assertGreaterEqual(s.dropped_tokens, info["pending_tokens"])
            # canceled reader can no longer read
            from streamsvc import NotFound
            with self.assertRaises(NotFound):
                await svc.read(s, slow.id, max_tokens=1, timeout=0)
        asyncio.run(run())
        asyncio.run(svc.close())

    def test_cancel_one_of_two_keeps_other_working(self):
        import asyncio
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                                   lag_stop_bytes=10 ** 9, max_tokens=50, start=False)
            a = svc.attach(s)
            b = svc.attach(s)
            for _ in range(50):
                svc.pump(s, 1)
            svc.cancel_reader(s, a.id)
            x = await svc.read(s, b.id, max_tokens=1000, timeout=0)
            self.assertEqual(x.data, expected_log(s.model, 50))
        asyncio.run(run())
        asyncio.run(svc.close())


class CursorLostTest(unittest.TestCase):
    def test_stop_policy_loses_dropped_prefix(self):
        import asyncio
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1))
        async def run():
            # no readers while generating -> trim drops everything (retained
            # start follows log end); a reader opened at step 0 afterwards can
            # only read from the live edge.
            s = svc.create_session("m", prompt="p", policy=Policy.STOP,
                                   max_tokens=50, start=False)
            for _ in range(50):
                svc.pump(s, 1)
            r = svc.attach(s)  # cursor step 0, which is gone
            with self.assertRaises(CursorLost):
                await svc.read(s, r.id, max_tokens=10, timeout=0)
        asyncio.run(run())
        asyncio.run(svc.close())

    def test_spool_prevents_cursor_loss(self):
        import asyncio
        d = tempfile.mkdtemp()
        svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1),
                            spool_dir=d)
        async def run():
            s = svc.create_session("m", prompt="p", policy=Policy.SPOOL,
                                   max_tokens=50, prefix_window_bytes=20, start=False)
            r = svc.attach(s)
            for _ in range(50):
                svc.pump(s, 1)
            # generation finished, this reader (still attached, still behind)
            # keeps the whole backlog: under spool the bytes survive on disk.
            buf = b""
            sources = set()
            while True:
                x = await svc.read(s, r.id, max_tokens=1000, timeout=0)
                buf += x.data
                sources.add(x.source)
                if x.eof:
                    break
            self.assertEqual(buf, expected_log(s.model, 50))
            self.assertIn("disk", sources)
        asyncio.run(run())
        asyncio.run(svc.close())
        import shutil
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
