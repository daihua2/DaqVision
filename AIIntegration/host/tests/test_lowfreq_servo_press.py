"""伺服、压装的低频算法与低频 / 高频自动选择（AICloud docs/31A §6）。

数据照北自所 OP1040：约 2 秒一轮，伺服每台只有扭矩、温度，压机只有实时 / 最终 位移与力。
只要 numpy / onnxruntime（装载这两个域要），不要 onnx：高频模型自己的用例在各自的文件里。
"""

import importlib.util
import json
import random
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiintegration import lowfreq as lf
from aiintegration.quality import Quality
from aiintegration.runner import run_domain
from aiintegration.types import ArtifactBlob, Dataset, Frame, LabeledFrame, ProgressSink, Sample

HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("numpy", "onnxruntime"))
DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


class MemStates:
    """跨帧状态放内存；存取都过一遍 JSON，与工作台库一样。"""

    def __init__(self):
        self.d = {}

    def get_domain_state(self, dom, binding):
        import types
        raw = self.d.get(binding)
        return types.SimpleNamespace(state=json.loads(raw)) if raw else None

    def put_domain_state(self, dom, binding, state):
        self.d[binding] = json.dumps(state, allow_nan=False)


def frames(series, *, sec=60, params=None, arts=None, binding="b"):
    """{角色: [(秒, 值)]} → 连续不重叠的帧。"""
    end = max(p[-1][0] for p in series.values() if p)
    idx = {r: 0 for r in series}
    for k in range(int(end // sec) + 1):
        a, b, ch = k * sec, (k + 1) * sec, {}
        for r, pts in series.items():
            i = j = idx[r]
            while j < len(pts) and pts[j][0] < b:
                j += 1
            ch[r] = [Sample(t=T0 + timedelta(seconds=s), value=v, quality=Quality.OK) for s, v in pts[i:j]]
            idx[r] = j
        yield Frame(domain="d", binding=binding, t_start=T0 + timedelta(seconds=a), t_end=T0 + timedelta(seconds=b),
                    channels=ch, params=dict(params or {}), artifacts=dict(arts or {}))


@unittest.skipUnless(HAVE_DEPS, "缺 numpy / onnxruntime")
class Base(unittest.TestCase):
    KEY = ""

    @classmethod
    def setUpClass(cls):
        if not cls.KEY:
            raise unittest.SkipTest("基类")
        from aiintegration.domains import discover
        cls.loaded = {d.key: d for d in discover(DOMAINS_DIR)[0]}[cls.KEY]

    def train(self, series, sec=60, algo=""):
        items = tuple(LabeledFrame(frame=f, label="正常", sample_id=1) for f in frames(series, sec=sec))
        art = self.loaded.instance.train(Dataset(domain=self.KEY, binding="b", name="n", items=items, algo=algo), ProgressSink())
        return ArtifactBlob(id=7, kind=art.kind, name="基线", blob=art.blob, algo=art.algo)

    def run_all(self, series, *, art=None, states=None, sec=60, params=None):
        states = states or MemStates()
        outs = []
        for f in frames(series, sec=sec, params=params, arts={"baseline": art} if art else None):
            res = run_domain(self.loaded, f, states=states)
            self.assertFalse(res.error, res.error)
            self.assertFalse(res.state_error, res.state_error)
            outs.append(res.findings)
        return outs

    @staticmethod
    def last(outs):
        got = {}
        for fs in outs:
            for f in fs:
                got[f.key] = f
        return got


def servo(hours, *, seed=1, step=2.0, torque=1.0, temp=0.0, ambient=0.0, peer_torque=1.0, idle=False, start=0.0):
    """每 90 秒一个节拍：40 秒动作、其余保持扭矩。温度有日内起伏。"""
    import math
    rnd = random.Random(seed)
    out = {r: [] for r in ("torque", "motor_temp", "peer_torque", "peer_motor_temp")}
    for i in range(int(hours * 3600 / step)):
        s = start + i * step
        move = (s % 90) < 40 and not idle
        load = 12 + 3 * math.sin(s / 7) + rnd.gauss(0, .4) if move else 2.0
        day = 1.0 * math.sin(s / 86400 * 2 * math.pi)
        out["torque"].append((s, load * (torque if move else 1)))
        out["peer_torque"].append((s, load * (peer_torque if move else 1) * 1.1))
        out["motor_temp"].append((s, 45 + day + ambient + temp + rnd.gauss(0, .2)))
        out["peer_motor_temp"].append((s, 43 + day + ambient + rnd.gauss(0, .2)))
    return out


def pick(series, *roles):
    return {r: series[r] for r in roles}


class TestServoLow(Base):
    KEY = "servo_prediction"
    TWO = ("torque", "motor_temp")

    def test_正常不误报(self):
        art = self.train(pick(servo(8), *self.TWO))
        for seed in range(5):
            outs = self.run_all(pick(servo(3, seed=100 + seed), *self.TWO), art=art)
            bad = [f.value for fs in outs for f in fs if f.key == "status" and f.quality is Quality.OK and f.value != "normal"]
            self.assertEqual(bad, [], seed)
        got = self.last(outs)
        self.assertEqual((got["verdict"].value, got["mode"].value), ("正常", "low"))
        self.assertAlmostEqual(got["sample_interval"].value, 2.0)
        self.assertNotIn("probability", got)

    def test_扭矩变大变小_温度升高都认得出(self):
        art = self.train(pick(servo(8), *self.TWO))
        for kw, word, level in (({"torque": 1.3}, "扭矩偏大", "warning"), ({"torque": 1.15}, "扭矩偏大", "attention"),
                                ({"torque": .7}, "扭矩偏小", "warning"), ({"temp": 12}, "温度偏高", "attention")):
            got = self.last(self.run_all(pick(servo(2, seed=9, **kw), *self.TWO), art=art))
            self.assertEqual((got["verdict"].value, got["status"].value), (word, level), kw)

    def test_有对照伺服_环境变热不报_单台变热报警告(self):
        art = self.train(servo(8))
        got = self.last(self.run_all(servo(2, seed=9, ambient=15), art=art))
        self.assertEqual(got["status"].value, "normal")
        self.assertIn("温差没变", got["evidence"].value)
        got = self.last(self.run_all(servo(2, seed=9, temp=12), art=art))
        self.assertEqual((got["verdict"].value, got["status"].value), ("温度偏高", "warning"))

    def test_对照伺服自己升温_这台报正常并指向对照那台(self):
        art = self.train(servo(8))
        for ambient in (0, 26):     # 26：车间也升温，这台自己的温度超过平时
            got = self.last(self.run_all(servo(2, seed=9, ambient=ambient, temp=-14), art=art))
            self.assertEqual((got["verdict"].value, got["status"].value), ("正常", "normal"))
            self.assertIn("对照那台升温", got["evidence"].value)
            self.assertNotIn("温差没变", got["evidence"].value)

    def test_垂直轴_保持扭矩大_动作段阻力变大也认得出(self):
        """停着有 22 的保持扭矩、动作只占一成多：光看 90 分位只变 2% 左右，要靠动作扭矩。"""
        def axis(hours, extra):
            rnd = random.Random(5)
            out = {"torque": [], "motor_temp": []}
            for i in range(int(hours * 1800)):
                s = i * 2.0
                move = 9 * extra * (1 if s % 60 < 6 else -1 if 18 <= s % 60 < 24 else 0)
                out["torque"].append((s, 22 + move + rnd.gauss(0, .35)))
                out["motor_temp"].append((s, 45 + rnd.gauss(0, .15)))
            return out
        art = self.train(axis(4, 1.0))
        got = self.last(self.run_all(axis(1, 1.0), art=art))
        self.assertEqual((got["status"].value, got["verdict"].value), ("normal", "正常"))
        got = self.last(self.run_all(axis(1, 1.6), art=art))
        self.assertEqual((got["status"].value, got["verdict"].value), ("warning", "扭矩偏大"))
        self.assertGreater(got["torque_dev"].value, 25)

    def test_有对照伺服_两台扭矩一起变降一档(self):
        art = self.train(servo(8))
        got = self.last(self.run_all(servo(2, seed=9, torque=1.3, peer_torque=1.3), art=art))
        self.assertEqual(got["status"].value, "attention")
        got = self.last(self.run_all(servo(2, seed=9, torque=1.3), art=art))
        self.assertEqual(got["status"].value, "warning")

    def test_长时间不动判停机_数值不写(self):
        art = self.train(pick(servo(8), *self.TWO))
        st = MemStates()
        run = pick(servo(1), *self.TWO)
        idle = pick(servo(1, idle=True, start=3600), *self.TWO)
        outs = self.run_all({r: run[r] + idle[r] for r in run}, art=art, states=st)
        self.assertEqual({f.key for f in outs[-1]}, {"status", "evidence", "mode", "sample_interval"})
        self.assertEqual(self.last(outs)["status"].value, "stopped")

    def test_停采一夜再恢复_那段不算没动静(self):
        """停采 10 小时，恢复后设备先停着：不能说「扭矩约 10 小时没有变化」；真停满了照样判停机。"""
        art = self.train(pick(servo(8), *self.TWO))
        run = pick(servo(1), *self.TWO)
        back = 11 * 3600
        idle = pick(servo(1, idle=True, start=back), *self.TWO)
        outs = self.run_all({r: run[r] + idle[r] for r in run}, art=art)
        st = [next(f for f in fs if f.key == "status").value for fs in outs[back // 60:]]
        self.assertNotIn("stopped", st[:28])
        self.assertEqual(st[-1], "stopped")
        said = json.loads(self.last(outs)["evidence"].value)["说明"]
        self.assertIn("约 1.0 小时", said)

    def test_没基线_间隔变太多_都说清不判(self):
        got = self.last(self.run_all(pick(servo(.2), *self.TWO)))
        self.assertIs(got["status"].quality, Quality.MODEL_NOT_LOADED)
        self.assertIn("采基线", got["evidence"].value)
        art = self.train(pick(servo(8), *self.TWO))
        got = self.last(self.run_all(pick(servo(1, step=10), *self.TWO), art=art))
        self.assertIs(got["status"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("重采基线", got["evidence"].value)

    def test_停机段与太短的段采不了基线(self):
        with self.assertRaisesRegex(ValueError, "没变化"):
            self.train(pick(servo(3, idle=True), *self.TWO))
        with self.assertRaisesRegex(ValueError, "至少要 60"):
            self.train(pick(servo(.5), *self.TWO))
        with self.assertRaisesRegex(ValueError, "不认识的训练算法"):
            self.train(pick(servo(8), *self.TWO), algo="classifier")

    def test_五分钟一条也能用(self):
        art = self.train(pick(servo(24 * 6, step=300), *self.TWO), sec=600)
        got = self.last(self.run_all(pick(servo(24, seed=5, step=300, torque=1.6), *self.TWO), art=art, sec=600))
        self.assertIn("扭矩偏大", got["verdict"].value)

    def test_按天趋势满五天才说(self):
        art = self.train(pick(servo(8), *self.TWO))
        st = MemStates()
        a = {r: [] for r in self.TWO}
        for d in range(7):
            s = pick(servo(1, seed=d, torque=1 + .02 * d, start=d * 86400), *self.TWO)
            for r in a:
                a[r] += s[r]
        outs = [fs for fs in self.run_all(a, art=art, states=st)]
        trends = [f.value for fs in outs for f in fs if f.key == "trend"]
        self.assertIn("不满 5 天", trends[0])
        self.assertRegex(trends[-1], r"扭矩每天约升 [12]\.\d%")

    def test_要哪类工件看绑了哪几路(self):
        roles9 = tuple(i.role for i in self.loaded.declaration.inputs if not i.role.startswith("peer_"))
        need = self.loaded.required_artifacts
        self.assertEqual(need({}, self.TWO), ("baseline",))
        self.assertEqual(need({}, roles9), ("model",))
        self.assertEqual(need({"sampling_mode": "low"}, roles9), ("baseline",))
        self.assertEqual(need({"sampling_mode": "high"}, self.TWO), ("model",))

    def test_参数非法不猜(self):
        got = self.last(self.run_all(pick(servo(.05), *self.TWO), params={"sampling_mode": "fast"}))
        self.assertIs(got["status"].quality, Quality.CONFIG_INCOMPLETE)


def presses(n, *, seed=1, every=45.0, step=2.0, force=1.0, depth=0.0, products=((50.0, 8000.0),), reset=False, start=0.0, only=None):
    """每 every 秒压一次；最终值保持到下一次。`only`：只有这些序号的压装带 force / depth 偏差。"""
    rnd = random.Random(seed)
    done = []
    for i in range(n):
        d0, f0 = products[(i // 20) % len(products)]
        hit = only is None or i in only
        done.append((start + (i + 1) * every, d0 + rnd.gauss(0, .05) + (depth if hit else 0), f0 * (1 + rnd.gauss(0, .01)) * (force if hit else 1)))
    out = {r: [] for r in ("position", "force", "final_position", "final_force")}
    cur, k = (49.9, 7990.0), 0
    for i in range(int((n + 1) * every / step)):
        s = start + i * step
        while k < len(done) and done[k][0] <= s:
            cur, k = done[k][1:], k + 1
        val = (0.0, 0.0) if reset and k < len(done) and done[k][0] - s < 6 else cur
        out["position"].append((s, 5.0 + rnd.random()))
        out["force"].append((s, 10.0 + rnd.random()))
        out["final_position"].append((s, val[0]))
        out["final_force"].append((s, val[1]))
    return out


class TestPressLow(Base):
    KEY = "press_prediction"

    def test_次数数得准_清零不算(self):
        for reset in (False, True):
            for every in (45.0, 11.0):
                for step in (2.0, 0.1):
                    s = presses(80, every=every, step=step, reset=reset)
                    art = self.train(presses(80))
                    got = self.last(self.run_all(s, art=art))
                    self.assertEqual(got["press_count"].value, 80, (reset, every, step))

    def test_正常不误报(self):
        art = self.train(presses(200))
        for seed in range(5):
            outs = self.run_all(presses(200, seed=50 + seed), art=art)
            bad = [f.value for fs in outs for f in fs if f.key == "status" and f.quality is Quality.OK and f.value != "normal"]
            self.assertEqual(bad, [], seed)
        self.assertEqual(self.last(outs)["verdict"].value, "正常压装")

    def test_各种偏离的说法与级别(self):
        art = self.train(presses(200))
        for kw, word in (({"force": 1.2, "depth": -2}, "疑似卡滞"), ({"depth": -2}, "疑似压装不到位"),
                         ({"force": .8}, "疑似配合间隙偏大"), ({"force": 1.2}, "压装力偏大"),
                         ({"depth": 2}, "位移偏大"), ({"force": 2, "depth": -30}, "没见过的型号或异常")):
            got = self.last(self.run_all(presses(30, seed=7, **kw), art=art))
            self.assertEqual((got["verdict"].value, got["status"].value), (word, "warning"), kw)

    def test_偶尔一次只报注意_之后恢复(self):
        art = self.train(presses(200))
        outs = self.run_all(presses(30, seed=7, force=1.2, only={14}), art=art)
        seq = [f.value for fs in outs for f in fs if f.key == "status" and f.quality is Quality.OK]
        self.assertEqual(set(seq), {"normal", "attention"})
        self.assertEqual(seq[-1], "normal")
        verdicts = [f for fs in outs for f in fs if f.key == "verdict" and f.quality is Quality.OK]
        self.assertEqual(len(verdicts), 30)
        self.assertEqual([i for i, f in enumerate(verdicts) if f.value != "正常压装"], [14])
        self.assertEqual(len({f.t for f in verdicts}), 30)

    def test_两种型号自动分组(self):
        two = ((50.0, 8000.0), (35.0, 5000.0))
        art = self.train(presses(200, products=two))
        self.assertEqual(len(json.loads(art.blob)["groups"]), 2)
        self.assertEqual(len(json.loads(self.train(presses(400)).blob)["groups"]), 1)
        outs = self.run_all(presses(100, seed=3, products=two), art=art)
        self.assertEqual({f.value for fs in outs for f in fs if f.key == "status" and f.quality is Quality.OK}, {"normal"})

    def test_基线里混了一段异常_采完要提醒人(self):
        """一段力偏小的压装会自成一组：说明里点名，好让人换一段重采。"""
        def summary(series):
            items = tuple(LabeledFrame(frame=f, label="正常", sample_id=1) for f in frames(series))
            return self.loaded.instance.train(Dataset(domain=self.KEY, binding="b", name="n", items=items, algo=""), ProgressSink()).meta["summary"]
        two = ((50.0, 8000.0), (40.0, 6000.0))
        clean = summary(presses(400, products=two))
        self.assertIn("2 个型号组", clean)
        self.assertNotIn("★", clean)
        dirty = summary(presses(400, products=two, force=.75, only=range(100, 112)))
        self.assertIn("3 个型号组", dirty)
        self.assertRegex(dirty, r"★第 \d 组次数很少")

    def test_整批慢慢偏了报注意(self):
        art = self.train(presses(200))
        got = self.last(self.run_all(presses(40, seed=3, force=1.028), art=art))
        self.assertIn("最终力整体偏大", got["trend"].value)
        self.assertEqual(got["status"].value, "attention")

    def test_两小时没压判停机(self):
        art = self.train(presses(200))
        s = presses(20)
        end = s["force"][-1][0]
        for r, pts in s.items():
            pts += [(end + 2 * (i + 1), pts[-1][1]) for i in range(int(2.2 * 1800))]
        outs = self.run_all(s, art=art)
        self.assertEqual(self.last(outs)["status"].value, "stopped")

    def test_停采一夜再恢复_那段不算没压(self):
        art = self.train(presses(200))
        s = presses(20)
        back = s["force"][-1][0] + 10 * 3600
        for r, pts in s.items():
            pts += [(back + 2 * i, pts[-1][1]) for i in range(int(2.2 * 1800))]
        outs = self.run_all(s, art=art)
        st = [next(f for f in fs if f.key == "status").value for fs in outs[int(back // 60) + 1:]]
        self.assertNotIn("stopped", st[:110])
        self.assertEqual(st[-1], "stopped")

    def test_没接最终值_没基线_次数不够_都说清(self):
        s = presses(5)
        got = self.last(self.run_all({r: s[r] for r in ("position", "force")}))
        self.assertIs(got["status"].quality, Quality.CONFIG_INCOMPLETE)
        got = self.last(self.run_all(s))
        self.assertIs(got["status"].quality, Quality.MODEL_NOT_LOADED)
        with self.assertRaisesRegex(ValueError, "至少要 50"):
            self.train(presses(20))


class TestModeChoice(unittest.TestCase):
    def pick(self, seq, *, setting="auto", bound=True, rate=10.0):
        st, got = None, []
        for iv in seq:
            m, st = lf.choose_mode(setting, st, high_bound=bound, interval=iv, rate_hz=rate)
            got.append(m)
        return got

    def test_连续三拍才切换_抖一下不换(self):
        self.assertEqual(self.pick([.1, .1, 2, .1, 2, 2, .1]), ["high"] * 7)
        self.assertEqual(self.pick([.1, 2, 2, 2, 2]), ["high", "high", "high", "low", "low"])
        self.assertEqual(self.pick([2, .1, .1, .1]), ["low", "low", "low", "high"])

    def test_断数据不换_路数不齐只用低频_手选照手选(self):
        self.assertEqual(self.pick([2, None, None, None, None]), ["low"] * 5)
        self.assertEqual(self.pick([.1, .1], bound=False), ["low", "low"])
        self.assertEqual(self.pick([.1], setting="low"), ["low"])
        self.assertEqual(self.pick([2], setting="high"), ["high"])

    def test_比模型快一倍也不喂模型(self):
        self.assertEqual(self.pick([.05]), ["low"])


if __name__ == "__main__":
    unittest.main()
