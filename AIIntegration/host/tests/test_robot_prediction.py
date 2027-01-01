"""机器人故障预测模型（AICloud docs/31B）：先学平时什么样，再看差多少。

数据由下面的 `Robot` 现造：一小时忙、一小时半忙、一小时闲、半小时停机抱闸，循环。零第三方依赖。
"""

import json
import math
import random
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiintegration.domains import discover
from aiintegration.quality import Quality
from aiintegration.runner import run_domain
from aiintegration.types import ArtifactBlob, Dataset, Frame, LabeledFrame, ProgressSink, Sample

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
ROOM = [45.0, 48.0, 47.0, 40.0, 42.0, 38.0]
PLAN = ((3600, 1.0), (3600, 0.5), (3600, 0.2), (1800, 0.0))   # (秒, 忙的程度)
SPAN = sum(p[0] for p in PLAN)


class MemStates:
    def __init__(self):
        self.d = {}

    def get_domain_state(self, dom, binding):
        raw = self.d.get(binding)
        return types.SimpleNamespace(state=json.loads(raw)) if raw else None

    def put_domain_state(self, dom, binding, state):
        self.d[binding] = json.dumps(state, allow_nan=False)


class Robot:
    """逐帧现造：每 40 秒一件，前 24×忙 秒在动，其余停在固定位置；温度按 45 分钟时间常数跟着忙闲走。"""

    def __init__(self, seed=1, step=5.0):
        self.rnd, self.step, self.s, self.heat = random.Random(seed), step, 0.0, 0.5
        self.off, self.was, self.sent = [0.0] * 6, True, {}

    def frame(self, sec=60, *, hot=(0,) * 6, room=0.0, scatter=(0,) * 6, slip=(0,) * 6, kelvin=False, drop=(), park=False, sparse=False):
        a, ch = self.s, {}
        for _ in range(int(sec / self.step)):
            t, k = T0 + timedelta(seconds=self.s), self.s % SPAN
            for dur, busy in PLAN:
                if k < dur:
                    break
                k -= dur
            busy = 0.0 if park else busy
            self.heat += (busy - self.heat) * (1 - math.exp(-self.step / 2700))
            moving = busy > 0 and (self.s % 40) < 24 * busy
            if self.was and not moving:             # 每停一次差一点点，停住以后不动
                self.off = [self.rnd.gauss(0, 0.003 + x) for x in scatter]
            self.was = moving
            for i in range(6):
                v = {"speed": self.rnd.uniform(20, 60) if moving else 0.0, "brake": 0.0 if busy == 0 else 1.0,
                     "pos": self.rnd.uniform(0, 30) if moving else 90.0 + self.off[i] + self.rnd.gauss(0, 0.0004) - (slip[i] * k / 1800 if busy == 0 else 0),
                     "temp": ROOM[i] + 15 * self.heat + hot[i] + room + self.rnd.gauss(0, 0.2) + (273.15 if kelvin else 0)}
                for q, x in v.items():
                    if sparse and q == "brake" and x == self.sent.get(i) and self.s % 180:
                        continue                # 只在变化时存，另外 3 分钟一条
                    if q == "brake":
                        self.sent[i] = x
                    if q not in drop:
                        ch.setdefault(f"a{i + 1}_{q}", []).append(Sample(t=t, value=x, quality=Quality.OK))
            self.s += self.step
        return Frame(domain="robot_prediction", binding="b", t_start=T0 + timedelta(seconds=a), t_end=T0 + timedelta(seconds=self.s), channels=ch)


class RobotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = {d.key: d for d in discover(DOMAINS_DIR)[0]}["robot_prediction"]
        cls.art = cls.train(Robot(seed=9), 24)

    @classmethod
    def train(cls, robot, hours, **kw):
        items = tuple(LabeledFrame(frame=robot.frame(**kw), label="正常", sample_id=1) for _ in range(int(hours * 60)))
        a = cls.loaded.instance.train(Dataset(domain="robot_prediction", binding="b", name="n", items=items), ProgressSink())
        return ArtifactBlob(id=7, kind=a.kind, name="基线", blob=a.blob, algo=a.algo, meta=a.meta)

    def go(self, hours, *, robot=None, states=None, art=None, params=None, **kw):
        """跑几小时，回 (每拍的结论, 最后各项的值, 明细)。"""
        import dataclasses
        robot, states, seen, last = robot or Robot(), states or MemStates(), [], {}
        for _ in range(int(hours * 60)):
            f = dataclasses.replace(robot.frame(**kw), artifacts={"baseline": art or self.art}, params=params or {})
            res = run_domain(self.loaded, f, states=states)
            self.assertFalse(res.error or res.state_error, res.error or res.state_error)
            got = {x.key: x for x in res.findings}
            last.update(got)
            seen.append(got["status"].value if "status" in got else None)
        return seen, last, json.loads(last["detail"].value) if "detail" in last and last["detail"].value else {}

    def test_normal_never_alarms(self):
        seen, last, d = self.go(24)
        self.assertFalse({"attention", "warning"} & set(seen))
        self.assertIn("normal", seen)
        self.assertEqual(last["verdict"].value, "正常")
        self.assertEqual(last["axis"].value, "无")
        self.assertTrue(all(c["h"] == 0 and c["p"] == 0 and c["b"] == 0 for c in d["axes"].values()), d)
        self.assertTrue(all(set(c["tiers"]) == {"low", "mid", "high"} for c in d["axes"].values()), d)

    def test_one_hot_axis(self):
        _s, last, d = self.go(6, hot=(0, 0, 8.5, 0, 0, 0))
        self.assertEqual((last["status"].value, last["verdict"].value, last["axis"].value), ("attention", "A3 温度偏高", "A3"))
        self.assertAlmostEqual(last["temp_dev_a3"].value, 8.5, delta=1.0)
        self.assertLess(abs(last["temp_dev_a2"].value), 1.0)
        lo, hi, now = d["axes"]["A3"]["tiers"]["high"]
        self.assertGreater(now, hi)
        _s, last, _ = self.go(6, hot=(0, 0, 14, 0, 0, 0))
        self.assertEqual(last["status"].value, "warning")

    def test_whole_robot_warmer_is_not_an_axis_fault(self):
        seen, last, _ = self.go(8, room=9.0)
        self.assertFalse({"attention", "warning"} & set(seen))
        # 停在停机时段时说明写的是停机，故看忙的那一小时
        _s, last, _ = self.go(4, room=9.0)
        self.assertRegex(last["evidence"].value, "一起比平时高 (9|10) ℃")
        # 车间热 + 一轴真坏：仍只指那一轴
        _s, last, _ = self.go(4, room=9.0, hot=(0, 8, 0, 0, 0, 0))
        self.assertEqual(last["verdict"].value, "A2 温度偏高")

    def test_no_flapping_on_the_line(self):
        robot, states = Robot(), MemStates()
        self.go(4, robot=robot, states=states, hot=(0, 0, 7, 0, 0, 0))
        seen, last, _ = self.go(8, robot=robot, states=states, hot=(0, 0, 5.6, 0, 0, 0))
        self.assertEqual({s for s in seen if s}, {"attention"})
        # 修好了：每档都要再到一次、降下来才撤
        seen, last, _ = self.go(8, robot=robot, states=states, hot=(0, 0, 1, 0, 0, 0))
        self.assertEqual((seen[0], last["status"].value), ("attention", "normal"))

    def test_quiet_night_is_not_recovery(self):
        """忙的时候偏热、闲的时候不热：报了以后，闲着的那几小时不撤。"""
        robot, states = Robot(), MemStates()
        self.go(4, robot=robot, states=states, hot=(0, 0, 10, 0, 0, 0))
        robot.s = SPAN * 3 + 7200                      # 接着只干轻活
        seen, _l, _ = self.go(0.9, robot=robot, states=states)
        self.assertEqual(set(seen), {"attention"})

    def test_position_spread(self):
        _s, last, _ = self.go(5, scatter=(0, 0, 0, 0, 0.06, 0))
        self.assertEqual((last["status"].value, last["verdict"].value), ("attention", "A5 停位变散"))
        self.assertNotIn("间隙", last["evidence"].value)

    def test_brake_slip_reported_while_stopped(self):
        robot = Robot()
        robot.s = SPAN - 1800 - 60
        seen, last, d = self.go(0.4, robot=robot, slip=(0, 0.5, 0, 0, 0, 0))
        self.assertEqual((last["status"].value, last["verdict"].value), ("warning", "A2 制动后位移"))
        self.assertEqual(d["axes"]["A3"]["b"], 0)

    def test_brake_stored_on_change_only(self):
        """制动器只在变化时存：抱着闸的那几拍没有制动数据，也不能当成松着闸停在那里。"""
        robot = Robot()
        robot.s = SPAN - 1800 - 60
        _s, last, d = self.go(0.4, robot=robot, slip=(0, 0.5, 0, 0, 0, 0), sparse=True)
        self.assertEqual((last["status"].value, last["verdict"].value), ("warning", "A2 制动后位移"))
        self.assertEqual((d["axes"]["A2"].get("p", 0), d["axes"]["A3"]["b"]), (0, 0))

    def test_stopped(self):
        seen, last, d = self.go(0.75, park=True)
        self.assertEqual(seen[-1], "stopped")
        self.assertIsNone(last["temp_dev"].value)
        self.assertEqual(d["axes"]["A1"]["b"], 0)

    def test_off_overnight_is_not_idle(self):
        """停采 10 小时再恢复，机器人先停着：不能说「约 10 小时没有动」；真停满半小时照样判停机。"""
        robot, states = Robot(), MemStates()
        self.go(1, robot=robot, states=states)
        robot.s += 36000
        seen, last, _ = self.go(0.75, robot=robot, states=states, park=True)
        self.assertNotIn("stopped", seen[:25])
        self.assertEqual(seen[-1], "stopped")
        self.assertIn("约 0.", json.loads(last["evidence"].value)["说明"])

    def test_kelvin_and_missing_roles(self):
        _s, last, d = self.go(5, kelvin=True)
        self.assertEqual(last["status"].value, "normal")
        self.assertLess(d["axes"]["A1"]["temp"], 100)
        # 没有制动器、温度：只剩定位能判，其余不写，不报错
        _s, last, d = self.go(5, drop=("brake",))
        self.assertNotIn("b", d["axes"]["A1"])
        _s, last, d = self.go(5, drop=("temp",))
        self.assertEqual(last["status"].quality, Quality.INSUFFICIENT_SAMPLES)
        self.assertIn("没有电机温度", last["evidence"].value)

    def test_service_due(self):
        _s, _l, d = self.go(48, params={"service_travel": "100,100,100,100,100,100", "service_used": "0,60,0,0,0,0"})
        self.assertRegex(d["axes"]["A1"]["due"], r"^2027-\d\d$")
        self.assertLess(d["axes"]["A2"]["due"], d["axes"]["A1"]["due"])
        _s, _l, d = self.go(3)
        self.assertNotIn("due", d["axes"]["A1"])
        _s, last, _ = self.go(0.1, params={"service_travel": "600,600"})
        self.assertEqual(last["status"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("6 个", last["evidence"].value)

    def test_not_ready(self):
        f = Robot().frame()
        got = {x.key: x for x in run_domain(self.loaded, f, states=MemStates()).findings}
        self.assertEqual(got["status"].quality, Quality.MODEL_NOT_LOADED)
        _s, last, _ = self.go(1)
        self.assertEqual(last["status"].quality, Quality.INSUFFICIENT_SAMPLES)
        # 每分钟一拍：运动量还差半小时，再加同一档里满 10 拍
        self.assertIn("约 40 分钟后给结论", last["evidence"].value)
        self.assertIn("约 2.0 小时后给结论", self.go(1 / 60)[1]["evidence"].value)   # 头一拍按通常 3 分钟一拍估
        seen, _last, _ = self.go(2)
        first = next(i for i, x in enumerate(seen) if x is not None)
        self.assertAlmostEqual(first, 100, delta=10)
        empty = Frame(domain="robot_prediction", binding="b", t_start=T0, t_end=T0 + timedelta(minutes=1), channels={})
        got = {x.key: x for x in run_domain(self.loaded, empty, states=MemStates()).findings}
        self.assertEqual(got["status"].quality, Quality.NO_INPUT)

    def test_train_refuses_bad_ranges(self):
        with self.assertRaisesRegex(ValueError, "更长的正常生产时段"):
            self.train(Robot(), 1)
        with self.assertRaisesRegex(ValueError, "学不出平时的温度"):
            self.train(Robot(), 5, drop=("temp",))
        self.assertIn("A3", self.art.meta["summary"])

    def test_state_stays_small(self):
        states = MemStates()
        self.go(24, states=states)
        self.assertLess(len(states.d["b"]), 32 * 1024)


if __name__ == "__main__":
    unittest.main()
