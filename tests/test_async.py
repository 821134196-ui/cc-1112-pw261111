"""Integration tests for the async generation loop and waiting reads."""

import asyncio
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from streamsvc import CursorLost, ModelRegistry, Policy, StreamService  # noqa: E402


def expected(model, n):
    return b"".join(model.token(i).encode() for i in range(n))


class AsyncLoopTest(unittest.TestCase):
    def test_read_waits_for_generation_then_eof(self):
        async def run():
            svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=2),
                                phase_delay=0.001)
            s = svc.create_session("m", prompt="auto", policy=Policy.STOP,
                                   max_tokens=40)
            r = svc.attach(s)
            buf = b""
            saw_wait = False
            while True:
                x = await svc.read(s, r.id, max_tokens=5, timeout=2.0)
                if x.source == "timeout":
                    continue
                if x.tokens == 0 and not x.eof:
                    continue
                if x.waited_ms > 1.0:
                    saw_wait = True
                buf += x.data
                if x.eof:
                    break
            self.assertEqual(buf, expected(s.model, 40))
            self.assertTrue(s.done)
            await svc.close()

        asyncio.run(run())

    def test_two_readers_one_paused(self):
        async def run():
            svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=2),
                                phase_delay=0.001)
            s = svc.create_session("m", prompt="auto2", policy=Policy.STOP,
                                   lag_stop_bytes=1 << 30, max_tokens=60)
            fast = svc.attach(s)
            slow = svc.attach(s)

            async def drain(reader):
                out = b""
                while True:
                    x = await svc.read(s, reader.id, max_tokens=8, timeout=2.0)
                    if x.source == "timeout":
                        if s.done:
                            break
                        continue
                    out += x.data
                    if x.eof:
                        break
                return out

            fast_data = await drain(fast)
            self.assertEqual(fast_data, expected(s.model, 60))
            self.assertEqual(slow.cursor.step, 0)  # paused the whole time
            # now the slow reader resumes
            slow_data = await drain(slow)
            self.assertEqual(slow_data, expected(s.model, 60))
            await svc.close()

        asyncio.run(run())

    def test_async_lag_stop_then_resume(self):
        async def run():
            svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=2),
                                phase_delay=0.001)
            s = svc.create_session("m", prompt="lag", policy=Policy.STOP,
                                   lag_stop_bytes=80, max_tokens=200)
            slow = svc.attach(s)
            # let it generate against a paused reader until it parks
            await asyncio.sleep(0.15)
            gen_at_stop = s.step_index
            self.assertGreater(gen_at_stop, 0)
            self.assertLess(gen_at_stop, 200)
            self.assertGreater(s.lag_stop_events, 0)
            # draining resumes generation
            buf = b""
            while True:
                x = await svc.read(s, slow.id, max_tokens=20, timeout=2.0)
                if x.source == "timeout":
                    continue
                buf += x.data
                if x.eof:
                    break
            self.assertEqual(buf, expected(s.model, 200))
            await svc.close()

        asyncio.run(run())

    def test_async_spool_completes_and_reopens(self):
        async def run():
            d = tempfile.mkdtemp()
            svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=2),
                                spool_dir=d, phase_delay=0.001)
            s = svc.create_session("m", prompt="sp", policy=Policy.SPOOL,
                                   max_tokens=80, prefix_window_bytes=40)
            slow = svc.attach(s)
            # keep fast reader at edge so generation is not memory-blocked
            fast = svc.attach(s)
            while not s.done:
                await svc.read(s, fast.id, max_tokens=32, timeout=0.2)
            # slow resumes from the start across disk
            buf = b""
            while True:
                x = await svc.read(s, slow.id, max_tokens=9, timeout=0.2)
                if x.source == "timeout":
                    continue
                buf += x.data
                if x.eof:
                    break
            self.assertEqual(buf, expected(s.model, 80))
            # reopen at latest lands at the edge
            re = svc.attach(s, latest=True)
            self.assertEqual(re.cursor.step, 80)
            await svc.close()

        asyncio.run(run())

    def test_cancel_while_reader_blocked_on_wait(self):
        async def run():
            svc = StreamService(budget_bytes=1 << 22, models=ModelRegistry(n_phases=1),
                                phase_delay=0.002)
            s = svc.create_session("m", prompt="cancel", policy=Policy.STOP,
                                   max_tokens=5)  # finishes fast
            r = svc.attach(s)
            # consume everything
            buf = b""
            while True:
                x = await svc.read(s, r.id, max_tokens=100, timeout=1.0)
                buf += x.data
                if x.eof:
                    break
            self.assertEqual(buf, expected(s.model, 5))
            info = svc.cancel_reader(s, r.id)
            self.assertTrue(info["canceled"])
            from streamsvc import NotFound
            with self.assertRaises(NotFound):
                await svc.read(s, r.id, max_tokens=1, timeout=0.1)
            await svc.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
