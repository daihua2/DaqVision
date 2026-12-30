"""调度三处空转 / 倒回的回归（hs 2026-12-30 查 AISERVER 现场，`hs-20261230113922-03ec`）。

  · 平台每 10 分钟自动改一轮节拍 / 窗长，每改一条就整份重推 1340 个点 —— 内容没变就不该推；
  · 节拍改大，按新节拍取整会退到算过的时刻之前，拿更早的窗再算一遍、结论时刻倒回；
  · 单次调用超时被当成「断而复连」整份重推：实时库越忙越推（46 次超时引出 119 次重推）。
"""

import dataclasses
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aiintegration import scheduler as sched_mod
from aiintegration.bindings import Binding, BindingStore
from aiintegration.domains import Domain, LoadedDomain
from aiintegration.pointmap import PointMap
from aiintegration.scheduler import Scheduler
from aiintegration.types import ROLE_STATUS, STATUS_LEVELS, STOP_LITERAL, Declaration, InputSpec, OutputSpec
from aiintegration.workbench import Workbench


class _Dom(Domain):
    key, display, version = "vib", "振动", "1.0.0"

    def declare(self):
        return Declaration(
            inputs=(InputSpec(role="x"),),
            outputs=(OutputSpec(key="status", display="检测状态", value_type="string",
                                role=ROLE_STATUS, choices=STATUS_LEVELS,
                                stop_behavior=STOP_LITERAL),
                     OutputSpec(key="rms", display="有效值", value_type="float", unit="mm/s")))

    def infer(self, frame):
        return []


class _Client:
    def __init__(self, inst="A"):
        self.inst, self.pushed, self.fail_push = inst, [], False

    def instance_id(self):
        return self.inst

    def push_snapshot(self, rows, timeout=60.0, *, extras=None):
        if self.fail_push:
            raise RuntimeError("推送超时")
        self.pushed.append(rows)
        return len(rows)

    def log_degraded(self, what, exc):
        pass


class _Rounds:
    """替掉 `_stop`：跑几圈就停、不真睡；每圈开始前可以动一下现场。"""

    def __init__(self, *steps):
        self.steps, self.i = steps, 0

    def is_set(self):
        if self.i >= len(self.steps):
            return True
        step = self.steps[self.i]
        self.i += 1
        if step is not None:
            step()
        return False

    def wait(self, timeout=None):
        return False

    def set(self):
        self.steps = ()


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.points, self.bind, self.wb = PointMap(d / "p.db"), BindingStore(d / "b.db"), Workbench(d / "w.db")
        for x in (self.points, self.bind, self.wb):
            self.addCleanup(x.close)
        self.client = _Client()
        self.b = Binding("vib", "dev1", {"x": 101}, interval_sec=170, window_sec=340, display_name="1号泵")
        self.bind.put(self.b)
        self.s = self.new()

    def new(self, registration=None):
        dom = _Dom()
        s = Scheduler(client=self.client, fetcher=None,
                      domains={"vib": LoadedDomain(dom, dom.declare(), frozenset(), Path("."))},
                      bindings=self.bind, points=self.points, states=self.wb, registration=registration)
        s._loop = lambda *a: None           # `sync` 起的线程不真跑；要跑循环的用例直接调 `Scheduler._loop`
        return s

    def edit(self, **kw):
        self.b = dataclasses.replace(self.b, **kw)
        self.bind.put(self.b)


class TestPushOnlyWhenChanged(Base):
    def test_timing_change_does_not_push(self):
        self.s.sync()
        for i, w in ((310, 610), (60, 60), (400, 790)):
            self.edit(interval_sec=i, window_sec=w)
            self.s.sync()
        self.assertEqual(len(self.client.pushed), 1)

    def test_content_change_pushes(self):
        """进快照的都算内容：显示名、报警去抖、新绑定、停用的点退出。"""
        self.s.sync()
        self.edit(display_name="2号泵")
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 2)
        self.edit(status_on_delay_sec=30)
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 3)
        self.bind.put(Binding("vib", "dev2", {"x": 102}))
        self.s.sync()
        self.assertEqual([len(p) for p in self.client.pushed], [2, 2, 2, 4])
        self.bind.delete("vib", "dev2")
        self.points.retire("vib", "dev2")
        self.s.sync()
        self.assertEqual(len(self.client.pushed[-1]), 2)

    def test_startup_pushes_once(self):
        self.s.ensure_points()              # service 启动那次
        self.s.sync()                       # 紧接着的 start()
        self.assertEqual(len(self.client.pushed), 1)

    def test_unchanged_still_pushes_to_new_instance(self):
        """一条启用的绑定都没有时没有调度线程，换了实例只能靠这条路补。"""
        self.s.sync()
        self.client.inst = "B"
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 2)
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 2)

    def test_unchanged_still_pushes_when_due(self):
        self.s.sync()
        self.s._last_snapshot_mono -= sched_mod.RESNAPSHOT_INTERVAL_KNOWN_PEER_SEC + 1
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 2)

    def test_failed_push_is_retried(self):
        self.s.sync()
        self.edit(display_name="2号泵")
        self.client.fail_push = True
        with self.assertRaises(RuntimeError):
            self.s.sync()
        self.assertTrue(self.s._need_resnapshot)        # 调度线程下一轮会重推
        self.edit(display_name="1号泵")                 # 改回上次推成的内容也要推：对端手上是什么不知道
        self.client.fail_push = False
        self.s.sync()
        self.assertEqual(len(self.client.pushed), 2)

    def test_unregistered_points_keep_pushing(self):
        reg = SimpleNamespace(view=SimpleNamespace(unregistered=frozenset({1})), refresh=lambda rows: None)
        s = self.new(reg)
        s.sync()
        s.sync()
        self.assertEqual(len(self.client.pushed), 2)
        reg.view.unregistered = frozenset()
        s.sync()
        self.assertEqual(len(self.client.pushed), 2)


class TestTimeoutIsNotReconnect(Base):
    def run_loop(self, *steps, fail=1):
        calls = []

        def run_once(b, tick):
            calls.append(tick)
            if len(calls) <= fail:
                raise RuntimeError("DEADLINE_EXCEEDED")
        self.s.run_once = run_once
        self.s._stop = _Rounds(*steps)
        Scheduler._loop(self.s, "vib", "dev1")
        return calls

    def test_same_instance_no_push(self):
        self.s.sync()
        self.assertGreater(len(self.run_loop(None, None, None, None, fail=3)), 3)
        self.assertEqual(len(self.client.pushed), 1)

    def test_new_instance_after_failure_pushes(self):
        self.s.sync()
        self.run_loop(None, lambda: setattr(self.client, "inst", "B"), None)
        self.assertEqual(len(self.client.pushed), 2)

    def test_old_engine_still_pushes(self):
        self.client.inst = ""
        self.s.sync()
        self.run_loop(None, None, None)
        self.assertEqual(len(self.client.pushed), 2)

    def test_failed_push_retried_by_loop(self):
        self.s.sync()
        self.s._last_snapshot_mono -= sched_mod.RESNAPSHOT_INTERVAL_KNOWN_PEER_SEC + 1
        self.client.fail_push = True
        self.run_loop(None, lambda: setattr(self.client, "fail_push", False), None, fail=0)
        self.assertEqual(len(self.client.pushed), 2)


class TestTickNeverGoesBack(Base):
    """时刻取自现场 11:29:12 那次（东八区）：170 秒节拍已算到 11:26:30，改 310 秒后取整得 11:24:50。"""

    LAST = datetime(2026, 12, 30, 3, 26, 30, tzinfo=timezone.utc)
    NOW = datetime(2026, 12, 30, 3, 29, 15, tzinfo=timezone.utc)

    def loop_at(self, s, *nows):
        clock = {"t": nows[0]}

        class DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock["t"]
        ran = []

        def run_once(b, tick):
            ran.append(tick)
            s._mark_tick(b, tick)
        s.run_once = run_once
        s._stop = _Rounds(*[lambda t=t: clock.update(t=t) for t in nows])
        with mock.patch.object(sched_mod, "datetime", DT):
            Scheduler._loop(s, "vib", "dev1")
        return ran

    def setUp(self):
        super().setUp()
        self.s.sync()

    def test_longer_interval_waits_for_next_tick(self):
        self.assertEqual(self.loop_at(self.s, self.LAST), [self.LAST])
        self.edit(interval_sec=310)
        nxt = datetime(2026, 12, 30, 3, 30, 0, tzinfo=timezone.utc)
        self.assertEqual(self.loop_at(self.s, self.NOW, nxt), [nxt])

    def test_shorter_interval_runs_at_once(self):
        self.loop_at(self.s, self.LAST)
        self.edit(interval_sec=60)
        self.assertEqual(self.loop_at(self.s, self.NOW), [self.NOW.replace(second=0)])

    def test_restart_does_not_repeat(self):
        """服务重启（内存里没有、库里有）：算过的那拍不重算，节拍改大也不倒退。"""
        self.loop_at(self.s, self.LAST)
        self.assertEqual(self.loop_at(self.new(), self.LAST + timedelta(seconds=9)), [])
        self.edit(interval_sec=310)
        self.assertEqual(self.loop_at(self.new(), self.NOW), [])

    def test_clock_set_back_does_not_stall(self):
        """系统时钟拨回：不能一直停到追上来。"""
        self.loop_at(self.s, self.LAST)
        back = self.LAST - timedelta(days=3)
        self.assertEqual(len(self.loop_at(self.s, back)), 1)


if __name__ == "__main__":
    unittest.main()
