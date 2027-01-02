"""按计划停采（质量码 9011）：报「不在采集时段」，不当故障、不当断流、不拿旧值算（AICloud 2027-01-01）。"""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiintegration.bindings import Binding, BindingStore
from aiintegration.domains import Domain, LoadedDomain
from aiintegration.fetch import vqt_to_sample
from aiintegration.hsclient import build_vqt
from aiintegration.hsproto import daqcontract_pb2 as daq
from aiintegration.offschedule import OffSchedule
from aiintegration.pointmap import PointMap
from aiintegration.quality import STATUS_QUALITY_OFF_SCHEDULE, Quality
from aiintegration.scheduler import Scheduler
from aiintegration.types import Declaration, Finding, Frame, InferOut, InputSpec, OutputSpec
from aiintegration.workbench import Workbench

T0 = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
SEC = timedelta(seconds=1)
OFF, GOOD, BROKEN = 9011, 5000, -1002


def smp(sec, code, value=1.0):
    v = daq.VQT(NullValue=True) if value is None else daq.VQT(R8=value)
    v.TimStampUtc.FromDatetime(T0 + sec * SEC)
    v.Quality.Code = code
    return vqt_to_sample(v)


class TestCheck(unittest.TestCase):
    B = Binding(domain="d", binding="b", roles={"x": 1, "y": 2}, interval_sec=60, window_sec=60)

    def frame(self, k, **ch):
        return Frame(domain="d", binding="b", t_start=T0 + (k - 1) * 60 * SEC, t_end=T0 + k * 60 * SEC, channels=ch)

    def test_sequence(self):
        """跨边界那一拍照常算；之后只剩 9011、全空都是停采；恢复即止。"""
        o = OffSchedule()
        got = [o.check(self.B, f) for f in (
            self.frame(1, x=[smp(10, GOOD), smp(30, OFF)], y=[smp(10, GOOD), smp(30, OFF)]),
            self.frame(2, x=[], y=[]),
            self.frame(3, x=[smp(150, GOOD)], y=[]),
            self.frame(4, x=[], y=[]),
        )]
        self.assertEqual(got, [False, True, False, False])      # 第 4 拍：x 已恢复又断了 ⇒ 是断流

    def test_only_mark(self):
        """窗里只剩 9011（标记时刻是进入停采那一刻时常见）：不报输入坏值。"""
        self.assertTrue(OffSchedule().check(self.B, self.frame(1, x=[smp(1, OFF)], y=[smp(1, OFF)])))

    def test_outage_mark_during_off(self):
        """停采期间实时库重启：9011 后头多一条中断标记，仍是停采。"""
        o = OffSchedule()
        ch = [smp(1, OFF), smp(1, -1007, None)]
        self.assertTrue(o.check(self.B, self.frame(1, x=ch, y=ch)))
        only = [smp(70, -1007, None)]
        self.assertTrue(o.check(self.B, self.frame(2, x=only, y=only)))
        self.assertTrue(o.check(self.B, self.frame(3, x=[], y=[])))

    def test_one_broken_is_not_off(self):
        o = OffSchedule()
        self.assertFalse(o.check(self.B, self.frame(1, x=[smp(1, OFF)], y=[smp(1, BROKEN)])))
        self.assertFalse(o.check(self.B, self.frame(2, x=[], y=[])))

    def test_never_seen_ignored(self):
        self.assertTrue(OffSchedule().check(self.B, self.frame(1, x=[smp(1, OFF)], y=[])))
        self.assertFalse(OffSchedule().check(self.B, self.frame(1, x=[], y=[])))

    def test_old_tick(self):
        """补算以前的拍：那时候还没停采，不能拿现在的状态说它。"""
        o = OffSchedule()
        o.check(self.B, self.frame(5, x=[smp(250, OFF)], y=[smp(250, OFF)]))
        self.assertFalse(o.check(self.B, self.frame(2, x=[], y=[])))
        self.assertTrue(o.check(self.B, self.frame(6, x=[], y=[])))
        o.check(self.B, self.frame(2, x=[smp(70, GOOD)], y=[smp(70, GOOD)]))       # 更早的样本不改现在的状态
        self.assertTrue(o.check(self.B, self.frame(6, x=[], y=[])))


class _Dom(Domain):
    key, display, version = "vib", "振动", "1.0.0"
    ran = 0

    def declare(self):
        return Declaration(inputs=(InputSpec(role="x"),), outputs=(OutputSpec(key="v", display="值", value_type="float"),),
                           stateful=True)

    def infer(self, frame):
        self.ran += 1
        q = Quality.OK if any(s.quality.is_good() for s in frame.channels["x"]) else Quality.NO_INPUT
        return InferOut([Finding("v", 1.0 if q is Quality.OK else None, q, frame.t_end)], {"n": frame.state.get("n", 0) + 1})


class _Hs:
    def __init__(self):
        self.got = []

    def post_vqt(self, items):
        self.got += [(f.t, f.value, f.quality) for _, f in items]

    def has_feature(self, _n):
        return False


class _Fetch:
    def __init__(self):
        self.pts = []

    def fetch(self, b, end, artifacts=None):
        beg = end - 60 * SEC
        return Frame(domain=b.domain, binding=b.binding, t_start=beg, t_end=end,
                     channels={"x": [s for s in self.pts if beg <= s.t <= end]})


class TestScheduler(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.wb, self.bind, self.points = Workbench(d / "w.db"), BindingStore(d / "b.db"), PointMap(d / "p.db")
        for x in (self.wb, self.bind, self.points):
            self.addCleanup(x.close)
        self.hs, self.fetch, self.dom = _Hs(), _Fetch(), _Dom()
        self.b = Binding(domain="vib", binding="V1", roles={"x": 7}, interval_sec=60, window_sec=60)

    def new(self):
        return Scheduler(client=self.hs, fetcher=self.fetch,
                         domains={"vib": LoadedDomain(self.dom, self.dom.declare(), frozenset(), Path("."))},
                         bindings=self.bind, points=self.points, states=self.wb)

    def test_writes_off_without_infer(self):
        self.fetch.pts = [smp(10, GOOD), smp(30, OFF)]
        s = self.new()
        for k in (1, 2, 3):
            s.run_once(self.b, T0 + k * 60 * SEC)
        self.assertEqual([(v, q) for _, v, q in self.hs.got],
                         [(1.0, Quality.OK), (None, Quality.OFF_SCHEDULE), (None, Quality.OFF_SCHEDULE)])
        self.assertEqual(self.dom.ran, 1)                                    # 停采那几拍不推理
        self.assertEqual(self.wb.get_domain_state("vib", "V1").state, {"n": 1})      # 也不动状态
        s = self.new()                                                       # 停采期间重启：仍认得
        s.run_once(self.b, T0 + 240 * SEC)
        self.assertIs(self.hs.got[-1][2], Quality.OFF_SCHEDULE)
        self.fetch.pts.append(smp(290, GOOD))
        s.run_once(self.b, T0 + 300 * SEC)
        self.assertIs(self.hs.got[-1][2], Quality.OK)

    def test_missed_tick_in_off_period(self):
        """补算到停采那段：报「不在采集时段」，不是跳过；真没数据的仍跳过。"""
        s, dom = self.new(), None
        dom = s._domains["vib"]
        self.assertIsNone(s._compute(self.b, dom, T0, missed=True)[0])
        self.fetch.pts = [smp(10, OFF)]
        s._compute(self.b, dom, T0 + 60 * SEC, missed=True)
        items, _ = s._compute(self.b, dom, T0 + 180 * SEC, missed=True)
        self.assertEqual([f.quality for _, f in items], [Quality.OFF_SCHEDULE])


class TestCode(unittest.TestCase):
    def test_dictionary(self):
        q = Quality.OFF_SCHEDULE
        self.assertEqual((q.value, q.to_status_code(), q.display(), q.is_fault()),
                         ("off_schedule", STATUS_QUALITY_OFF_SCHEDULE, "不在采集时段", False))
        self.assertIs(Quality.from_status_code(STATUS_QUALITY_OFF_SCHEDULE), Quality.INPUT_BAD)     # 不参与计算
        v = build_vqt(3, Finding("v", None, q, T0))
        self.assertEqual((v.Quality.Code, v.WhichOneof("Value")), (9011, "NullValue"))


if __name__ == "__main__":
    unittest.main()
