"""停机补算的回归（AICloud docs/91C §11）。

钉的几条：
  · 漏的节拍算得对：整节拍、不含已算的那一拍与眼前这一拍，太久以前的不补；
  · 输入补齐了才算；窗里没有样本的拍、那之后才启用的工件都跳过，不硬算；
  · 有跨帧状态的域：先补完再跑实时，按时间先后、每拍只算一遍，半路又断了从断处接着；
  · 没断过的漏拍（忙不过来）不补；停用那段不补；服务重启后从落库的那一拍起补；
  · 补写的消息与 historystore 契约逐字节相同。
"""

import tempfile
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from aiintegration import catchup, scheduler as sched_mod
from aiintegration.bindings import Binding, BindingStore
from aiintegration.catchup import CatchUp, Gap, created_after, missed
from aiintegration.domains import Domain, LoadedDomain
from aiintegration.fetch import Fetcher
from aiintegration.hsclient import _BackfillReq, _BackfillRes, build_vqt
from aiintegration.hsproto import daqcontract_pb2 as daq
from aiintegration.pointmap import PointMap
from aiintegration.quality import Quality
from aiintegration.scheduler import Scheduler
from aiintegration.types import (
    ArtifactBlob, Declaration, Finding, Frame, InferOut, InputSpec, OutputSpec, Sample,
)
from aiintegration.workbench import Workbench

UTC = timezone.utc
T0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
MIN = timedelta(minutes=1)


class _Dom(Domain):
    key, display, version = "press", "压机", "1.0.0"

    def __init__(self, stateful):
        self._stateful = stateful

    def declare(self):
        return Declaration(inputs=(InputSpec(role="x"),),
                           outputs=(OutputSpec(key="n", display="件数", value_type="int"),),
                           stateful=self._stateful)

    def infer(self, frame):
        n = frame.state.get("n", 0) + 1
        f = [Finding("n", n, Quality.OK, frame.t_end)]
        return InferOut(findings=f, state={"n": n, "last": frame.t_end.isoformat()}) if self._stateful else f


class _Hs:
    """假实时库：能断、能记写了什么。"""

    def __init__(self):
        self.down = False
        self.live, self.filled = [], []
        self.features_ = {"history-backfill"}

    def _chk(self):
        if self.down:
            raise RuntimeError("实时库连不上")

    def has_feature(self, n):
        return not self.down and n in self.features_

    def post_vqt(self, items):
        self._chk()
        self.live += [(f.t, f.value) for _, f in items]

    def post_backfill(self, items, reason):
        self._chk()
        have = {t for t, _ in self.live + self.filled}
        new = [(f.t, f.value) for _, f in items if f.t not in have]
        self.filled += new
        return len(new), len(items) - len(new), 0


class _Fetch:
    def __init__(self, hs):
        self.hs, self.empty, self.fail_at, self.n, self.full = hs, set(), None, 5, True

    def fetch(self, b, end, artifacts=None):
        self.hs._chk()
        if self.fail_at == end:
            self.fail_at = None
            raise RuntimeError("半路又断了")
        smp = [] if end in self.empty else [Sample(t=end, value=1.0, quality=Quality.OK, status_code=1)]
        return Frame(domain=b.domain, binding=b.binding, t_start=end - MIN, t_end=end,
                     channels={"x": smp}, artifacts=dict(artifacts or {}))

    def count(self, b, start, end, step):
        self.hs._chk()
        return self.n, self.full


class _Clock:
    """调度里的「现在」。"""

    def __init__(self, t):
        self.t = t

    def __enter__(self):
        clock = self

        class DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.t
        self._p = mock.patch.object(sched_mod, "datetime", DT)
        self._p.start()
        return self

    def __exit__(self, *a):
        self._p.stop()


class Base(unittest.TestCase):
    stateful = False

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.hs, self.b = _Hs(), Binding(domain="press", binding="P1", roles={"x": 11}, interval_sec=60, window_sec=60)
        self.fetch = _Fetch(self.hs)
        self.wb = Workbench(d / "wb.db")
        self.bind = BindingStore(d / "b.db")
        self.points = PointMap(d / "p.db")
        self.addCleanup(self.tmp.cleanup)
        for x in (self.wb, self.bind, self.points):
            self.addCleanup(x.close)
        for p in (mock.patch.object(catchup, "POLL_SEC", 0.0), mock.patch.object(CatchUp, "_loop", lambda s: None)):
            p.start()
            self.addCleanup(p.stop)
        self.s = self.new()

    def new(self):
        dom = _Dom(self.stateful)
        return Scheduler(client=self.hs, fetcher=self.fetch,
                         domains={"press": LoadedDomain(dom, dom.declare(), frozenset(), Path("."))},
                         bindings=self.bind, points=self.points, states=self.wb)

    def tick(self, s, t):
        """调度循环里一拍做的事。"""
        key = (self.b.domain, self.b.binding)
        with _Clock(t) as c:
            self.clock = c
            try:
                gap = s._catch_up(self.b, t)
                s.run_once(self.b, t)
                if gap is not None:
                    s._catchup.submit(self.b, gap)
                s._lapsed.discard(key)
                return True
            except RuntimeError:
                s._lapsed.add(key)
                return False

    def drain(self, s):
        now = time.monotonic()
        for _ in range(60):
            now += 100
            s._catchup.step(now)
            if not s._catchup.pending:
                return
        self.fail("补算没做完")


class TestMath(unittest.TestCase):
    def test_missed(self):
        g = missed(T0, T0 + 5 * MIN, 60)
        self.assertEqual(g.ticks(60), [T0 + i * MIN for i in range(1, 5)])
        self.assertIsNone(missed(T0, T0 + MIN, 60))
        self.assertIsNone(missed(None, T0, 60))
        far = missed(T0 - timedelta(days=30), T0, 60)
        self.assertEqual(far.first, T0 - catchup.MAX_SPAN)
        self.assertEqual(len(far.ticks(60)), catchup.MAX_TICKS)
        self.assertEqual(far.ticks(60)[-1], T0 - MIN)

    def test_created_after(self):
        a = ArtifactBlob(id=1, kind="baseline", name="x", blob=b"1", created_at="2026-12-26 12:03:00")
        self.assertTrue(created_after({"baseline": a}, T0))
        self.assertFalse(created_after({"baseline": a}, T0 + 5 * MIN))

    def test_wire(self):
        """与契约同字节：vqts=1 内嵌 VQTs、reason=2；回包 status=1 内嵌 Status、accepted=2、skipped=3、tooNew=4。"""
        vq = daq.VQTs(VQTs=[build_vqt(7, Finding("n", 3, Quality.OK, T0))]).SerializeToString()
        raw = _BackfillReq(vqts=vq, reason="r").SerializeToString()
        self.assertEqual(raw, b"\x0a" + bytes([len(vq)]) + vq + b"\x12\x01r")
        st = daq.Status(Code=daq.Ok, Message="m").SerializeToString()
        r = _BackfillRes.FromString(b"\x0a" + bytes([len(st)]) + st + b"\x10\x05\x18\x02\x20\x01")
        self.assertEqual((r.accepted, r.skipped, r.tooNew, r.status), (5, 2, 1, st))


class TestCount(unittest.TestCase):
    def test_request_and_sum(self):
        """整点一格、结构点按字段（线上第 4 格）；同一个点只数一次；多段的计数相加。"""
        got, counts = {}, [(0, 3), (0, 4.0)]

        class C:
            _read_channel = staticmethod(lambda: None)

            @staticmethod
            def _unary(ch, method, req, cls, timeout=0):
                got["req"] = req.SerializeToString()
                res = cls()
                for at, n in counts:
                    v = res.VQTs.add().VQTs.add(R8=n)
                    v.TimStampUtc.FromDatetime(T0 + timedelta(seconds=at))
                res.VQTs.add().VQTs.add().NullValue = True
                return res

        b = Binding(domain="d", binding="b", roles={"a": 5, "x": 9, "y": 9}, fields={"x": "RmsX", "y": "RmsY"})
        self.assertEqual(Fetcher(C()).count(b, T0, T0 + MIN, 60), (7, True))
        self.assertEqual(Fetcher(C()).count(b, T0, T0 + MIN, 20), (7, False))      # 三段只有一段有
        counts[:] = [(0, 3), (20, 1), (40, 0)]
        self.assertFalse(Fetcher(C()).count(b, T0, T0 + MIN, 20)[1])               # 回 0 的段是空的
        counts[2] = (40, 2)
        self.assertTrue(Fetcher(C()).count(b, T0, T0 + MIN, 20)[1])
        counts[:] = [(0, 3), (0, 4.0)]
        Fetcher(C()).count(b, T0, T0 + MIN, 60)
        self.assertIn(b"\x12\x02\x08\x05", got["req"])
        self.assertIn(b"\x12\x08\x08\x09\x22\x04RmsX", got["req"])
        self.assertNotIn(b"RmsY", got["req"])


class TestStateless(Base):
    def test_fill_after_outage(self):
        self.assertTrue(self.tick(self.s, T0))
        self.hs.down = True
        for i in range(1, 5):
            self.assertFalse(self.tick(self.s, T0 + i * MIN))
        self.hs.down = False
        self.fetch.empty = {T0 + 2 * MIN}               # 这一拍网关也没有数据
        self.assertTrue(self.tick(self.s, T0 + 5 * MIN))
        self.assertEqual([t for t, _ in self.hs.live], [T0, T0 + 5 * MIN])  # 实时不等补算
        self.drain(self.s)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + i * MIN for i in (1, 3, 4)])

    def test_write_waits_for_reconnect(self):
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.tick(self.s, T0 + 3 * MIN)
        self.hs.down = True
        for i in range(5):
            self.s._catchup.step(time.monotonic() + 100 + i * 100)
        self.assertEqual(self.s._catchup.pending, 1)
        self.hs.down = False
        self.drain(self.s)
        self.assertEqual(len(self.hs.filled), 2)

    def test_busy_is_not_outage(self):
        self.tick(self.s, T0)
        self.tick(self.s, T0 + 5 * MIN)
        self.assertEqual(self.s._catchup.pending, 0)

    def test_old_engine(self):
        self.hs.features_ = set()
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.assertTrue(self.tick(self.s, T0 + 5 * MIN))
        self.assertEqual(self.s._catchup.pending, 0)

    def test_service_restart(self):
        self.tick(self.s, T0)
        s2 = self.new()
        self.tick(s2, T0 + 4 * MIN)
        self.drain(s2)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + i * MIN for i in (1, 2, 3)])

    def test_disabled_span_not_filled(self):
        self.tick(self.s, T0)
        self.s._loop("press", "P1")                     # 绑定表里没有它 = 停用 / 删了：线程退出
        self.assertIsNone(self.wb.get_last_tick("press", "P1"))
        self.s._lapsed.add(("press", "P1"))
        self.tick(self.s, T0 + 5 * MIN)
        self.assertEqual(self.s._catchup.pending, 0)


class TestSettled(Base):
    """空档两头有几条样本、中间是空的：不能当成补齐了（2026-12-31 现场三次停机因此漏补）。"""

    def settle(self, max_wait, upto):
        j = catchup._Job(self.b, Gap(T0, T0 + 9 * MIN), "", born=time.monotonic())
        base = j.born
        for s in range(0, upto, 10):
            with mock.patch.object(catchup.time, "monotonic", lambda: base + s):
                if self.s._catchup._settled(j, max_wait):
                    return s
        return None

    def test_full_is_quick(self):
        self.assertEqual(self.settle(600, 700), 20)

    def test_holes_wait(self):
        self.fetch.full = False
        self.assertEqual(self.settle(600, 700), catchup.EMPTY_WAIT_SEC)

    def test_still_arriving(self):
        self.fetch.full = False
        n = iter(range(1000))
        self.fetch.count = lambda *a: (next(n), False)
        self.assertEqual(self.settle(catchup.HOLD_MAX_WAIT_SEC, 700), catchup.HOLD_MAX_WAIT_SEC)


class TestRecheck(Base):
    def lag(self):
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.fetch.empty = {T0 + 2 * MIN, T0 + 3 * MIN}
        self.tick(self.s, T0 + 5 * MIN)
        self.now = time.monotonic()
        for _ in range(4):
            self.now += 20
            self.s._catchup.step(self.now)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + MIN, T0 + 4 * MIN])

    def test_late_data_filled(self):
        self.lag()
        self.fetch.empty, self.fetch.n = set(), 9
        self.fetch.fail_at = T0 + 3 * MIN               # 补到一半又断：下次仍要把这两拍都补上
        self.drain(self.s)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + i * MIN for i in (1, 4, 2, 3)])
        self.assertEqual(self.wb.list_backfill(), [])

    def test_no_new_data_no_recompute(self):
        self.lag()
        with mock.patch.object(self.s._catchup, "_compute") as c:
            self.drain(self.s)
        c.assert_not_called()


class TestRestart(Base):
    """补算没写完就停了服务：重启后接着做（以前只在内存里，停了就没了）。"""

    def test_stateless(self):
        self.bind.put(self.b)
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.tick(self.s, T0 + 4 * MIN)
        s2 = self.new()
        s2._catchup.restore(self.bind.get)
        self.drain(s2)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + i * MIN for i in (1, 2, 3)])
        self.assertEqual(self.wb.list_backfill(), [])

    def test_interval_changed(self):
        """重启前换了节拍：仍按当时的节拍补，不然对不上漏的那几拍。"""
        self.bind.put(self.b)
        self.s._catchup.submit(self.b, Gap(T0 + MIN, T0 + 3 * MIN))
        self.bind.put(replace(self.b, interval_sec=90, window_sec=90))
        s2 = self.new()
        s2._catchup.restore(self.bind.get)
        self.drain(s2)
        self.assertEqual([t for t, _ in self.hs.filled], [T0 + i * MIN for i in (1, 2, 3)])

    def test_gone_binding_dropped(self):
        self.s._catchup.submit(self.b, Gap(T0, T0 + MIN))
        s2 = self.new()
        s2._catchup.restore(self.bind.get)
        self.assertEqual((s2._catchup.pending, self.wb.list_backfill()), (0, []))

    def test_start_restores(self):
        with mock.patch.object(CatchUp, "restore") as r, mock.patch.object(Scheduler, "sync"):
            self.s.start()
        r.assert_called_once()

    def test_delete_binding_clears(self):
        self.s._catchup.submit(self.b, Gap(T0, T0 + MIN))
        self.wb.clear_domain_state("press", "P1")
        self.assertEqual(self.wb.list_backfill(), [])


class TestStateful(Base):
    stateful = True

    def test_restart_before_write(self):
        """算完、还没写就停服务：重启后写进去，且不重算（状态不多计）。"""
        self.bind.put(self.b)
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.tick(self.s, T0 + 4 * MIN)
        self.assertEqual(self.hs.filled, [])
        s2 = self.new()
        s2._catchup.restore(self.bind.get)
        self.tick(s2, T0 + 5 * MIN)
        self.drain(s2)
        self.assertEqual(self.all(), [(T0 + i * MIN, i + 1) for i in range(6)])
        self.assertEqual(self.wb.list_backfill(), [])

    def test_saved_before_marked(self):
        """先存结论、再记这一拍算过。"""
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        seen = []
        put = self.wb.put_backfill
        with mock.patch.object(self.wb, "put_backfill", lambda *a: (seen.append(("存", a[3])), put(*a))[1]), \
                mock.patch.object(self.s, "_mark_tick", lambda b, t: seen.append(("记", t))):
            self.tick(self.s, T0 + 3 * MIN)
        self.assertEqual(seen[:4], [("存", T0 + MIN), ("记", T0 + MIN), ("存", T0 + 2 * MIN), ("记", T0 + 2 * MIN)])

    def all(self):
        return sorted(self.hs.live + self.hs.filled)

    def test_in_order_once(self):
        self.tick(self.s, T0)
        self.hs.down = True
        for i in range(1, 10):
            self.tick(self.s, T0 + i * MIN)
        self.hs.down = False
        self.assertTrue(self.tick(self.s, T0 + 10 * MIN))
        self.drain(self.s)
        self.assertEqual(self.all(), [(T0 + i * MIN, i + 1) for i in range(11)])

    def test_break_in_the_middle(self):
        self.tick(self.s, T0)
        self.s._lapsed.add(("press", "P1"))
        self.fetch.fail_at = T0 + 3 * MIN
        self.assertFalse(self.tick(self.s, T0 + 6 * MIN))
        self.assertEqual(self.s._last_tick[("press", "P1")], T0 + 2 * MIN)
        self.assertTrue(self.tick(self.s, T0 + 7 * MIN))
        self.drain(self.s)
        self.assertEqual(self.all(), [(T0 + i * MIN, i + 1) for i in range(8)])

    def test_post_failed_not_counted_twice(self):
        self.tick(self.s, T0)
        self.s._catchup.supported()
        with mock.patch.object(self.hs, "post_vqt", side_effect=RuntimeError("写的时候断了")):
            self.assertFalse(self.tick(self.s, T0 + MIN))
        self.assertTrue(self.tick(self.s, T0 + 2 * MIN))
        self.drain(self.s)
        self.assertEqual(self.all(), [(T0 + i * MIN, i + 1) for i in range(3)])


if __name__ == "__main__":
    unittest.main()
