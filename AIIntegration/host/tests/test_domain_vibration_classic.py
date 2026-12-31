"""振动故障预测模型（低频）（`vibration`）经典算法部分的回归（`algorithms=classic`）。原 `vibration_iso` 的用例，合并后照跑。

★用**真的装载器**（`discover`）从真的 `domains/` 目录装，不在用例里手搓一个类。

钉的东西按重要性排：
1. **不猜缺省**：参数缺一项，对应那几条落 `CONFIG_INCOMPLETE`，其余照出；
2. **机组类别只有第 1、2 组**，「不适用」不出分级；参数键与取值逐字照平台台账（`C-64 §2.3`）；
3. **ISO 边界判在正确的一侧**；
4. **坏值不当成 0**；
5. **T 取窗口末尾**，窗长改大也不倒回；峰值在窗内的位置写进判据摘要；
6. **检测状态**：A/B 正常、C 警告、D 危险、停机；分级给不出时同落坏码（`C-65 §2`）；
7. 低速设备（工业机器与泵）照常按速度出分级，但警示标准要求另看位移、可能判轻；方向性只作提示；一条绑定只管一个传感器的三轴（`C-64 §2.1`）。
"""

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiintegration.domains import discover
from aiintegration.quality import Quality
from aiintegration.runner import run_domain
from aiintegration.types import Frame, Sample

#: 只启用经典时不写的那一半（与 `vibration.BASELINE_KEYS` 同），加上未启用的故障分类（`CLASSIFY_KEYS`）。
BASELINE_KEYS = ("vel_z_max", "acc_z_max", "disp_z_max", "freq_z_max",
                 "ratio_drift", "temp_rise", "anomaly_score",
                 "fault_class", "fault_vote")

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"
T0 = datetime(2026, 9, 17, 8, 0, 0, tzinfo=timezone.utc)

FULL_PARAMS = {
    "algorithms": "classic",
    "ratedPowerKw": "50",          # ⇒ 第 2 组（GB/T 6075.3 §4.2）
    "supportClass": "rigid",      # ⇒ 边界 1.4 / 2.8 / 4.5
    "vel_is_rms": "true",
    "axialAxis": "z",
    "ratedSpeedRpm": "1480",
}
JUDGMENT_PARAMS = {"ratedPowerKw", "supportClass", "vel_is_rms", "axialAxis"}


def _load():
    loaded, failed = discover(DOMAINS_DIR)
    mine = [(str(p), repr(e)) for p, e in failed if p.name == "vibration_prediction.py"]
    assert not mine, f"经典算法振动诊断装载失败：{mine}"
    by_key = {d.key: d for d in loaded}
    assert "vibration_prediction" in by_key, f"没装上，只装到 {sorted(by_key)}"
    return by_key["vibration_prediction"]


def _samples(*values, start=T0):
    out = []
    for i, v in enumerate(values):
        q = Quality.OK
        if isinstance(v, tuple):
            v, q = v
        out.append(Sample(t=start + timedelta(seconds=i), value=v, quality=q,
                          status_code=1 if q is Quality.OK else -1000))
    return out


def _frame(channels, params=None):
    return Frame(domain="vibration_prediction", binding="dev1",
                 t_start=T0 - timedelta(seconds=1), t_end=T0 + timedelta(seconds=60),
                 channels=channels, params=dict(FULL_PARAMS if params is None else params))


def _by_key(findings):
    return {f.key: f for f in findings}


class TestDeclaration(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def test_判据类参数一律没有缺省(self):
        """★机器分组、支承方式、泵类别在声明上不必填（泵与工业机器各需一半），
        但**都没有缺省**；必填性由推理时按所走判据检查（见 TestParamsMissing）。"""
        specs = {p.key: p for p in self.d.declaration.params}
        for key in JUDGMENT_PARAMS | {"pumpCategory", "ratedPowerKw"}:
            self.assertIn(key, specs)
            self.assertEqual(specs[key].default, "", f"{key} 不该有缺省")
        self.assertTrue(specs["vel_is_rms"].required)
        self.assertTrue(specs["axialAxis"].required)

    def test_机器分组不再声明(self):
        """C-103 作废；C-108 平台全环境已不再下发 ⇒ 1.4.1 删声明，再带的 PutBinding 按未声明整条拒存（C-64 §3）。"""
        self.assertNotIn("machineGroup", {p.key for p in self.d.declaration.params})

    def test_轴中心高_设备层数值毫米可选(self):
        spec = {p.key: p for p in self.d.declaration.params}["shaftHeightMm"]
        self.assertEqual((spec.level, spec.value_type, spec.unit, spec.required, spec.default),
                         ("machine", "float", "mm", False, ""))
        self.assertIn("ISO 496", spec.description)

    def test_机器分组结论_取值与停机不写(self):
        specs = {o.key: o for o in self.d.declaration.outputs}
        spec = specs["machine_group"]
        self.assertEqual(spec.choices, ("group1", "group2", "none"))
        self.assertEqual(len(spec.choice_displays), 3)
        self.assertEqual(spec.stop_behavior, "not_written")
        self.assertFalse(spec.headline, "分组是判级的前提，不是结论本身（C-104 §2）")
        spec = specs["machine_group_basis"]
        self.assertEqual(spec.choices, ("shaftHeight", "ratedPower", "pump", "noStandard"))
        self.assertEqual(len(spec.choice_displays), 4)
        self.assertEqual(spec.stop_behavior, "not_written")

    def test_泵类别第1第2类与不适用_取值照平台台账(self):
        spec = {p.key: p for p in self.d.declaration.params}["pumpCategory"]
        self.assertEqual(spec.choices, ("category1", "category2", "notApplicable"))
        self.assertIn("GB/T 6075.7", spec.display)

    def test_参数归属(self):
        levels = {p.key: p.level for p in self.d.declaration.params}
        for k in ("shaftHeightMm", "supportClass", "pumpCategory", "ratedPowerKw", "ratedSpeedRpm"):
            self.assertEqual(levels[k], "machine", k)
        self.assertEqual(levels["axialAxis"], "sensor", "轴向由振动传感器给（C-64 §2.3）")
        self.assertEqual(levels["vel_is_rms"], "position")

    def test_每个输入项都有显示名(self):
        for i in self.d.declaration.inputs:
            self.assertTrue(i.display, f"{i.role} 缺显示名")

    def test_只有X轴必选(self):
        req = [i.role for i in self.d.declaration.inputs if i.required]
        self.assertEqual(req, ["x_vel"])


class TestIsoClassification(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def _zone(self, vel, params=None):
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(vel)}, params)))
        return out["iso_zone"], out["iso_zone_code"], out["iso_margin"]

    def test_边界值本身归上一档(self):
        for vel, zone in ((1.4, "A"), (1.4001, "B"), (2.8, "B"), (2.8001, "C"),
                          (4.5, "C"), (4.5001, "D")):
            self.assertEqual(self._zone(vel)[0].value, zone, vel)

    def test_区码与区名同步(self):
        for vel, zone, code in ((1.0, "A", 1), (2.0, "B", 2), (3.0, "C", 3), (9.0, "D", 4)):
            z, c, _ = self._zone(vel)
            self.assertEqual((z.value, c.value), (zone, code))

    def test_余量在D区为负(self):
        self.assertAlmostEqual(self._zone(6.5)[2].value, 4.5 - 6.5, places=6)

    def test_第1组柔性限值(self):
        # 第 1 组柔性 ⇒ 3.5/7.1/11.0，7.0 落 B
        z, _c, _m = self._zone(7.0, {**FULL_PARAMS, "ratedPowerKw": "500",
                                     "supportClass": "flexible"})
        self.assertEqual(z.value, "B")

    def test_所填机器分组一律不看(self):
        """C-103，用户 2026-10-14 定「就当没这个参数」：填什么（含旧取值、不适用）都不影响判级，也不提它。"""
        base = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)})))
        for g in ("group1", "group2", "notApplicable", "1", "group3"):
            out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)}, {**FULL_PARAMS, "machineGroup": g})))
            self.assertEqual((out["iso_zone"].value, out["machine_group"].value), ("C", "group2"), g)
            self.assertEqual(out["evidence"].value, base["evidence"].value, g)
        f = _frame({"x_vel": _samples(3.0)}, {**FULL_PARAMS, "ratedPowerKw": "", "machineGroup": "group2"})
        out = _by_key(self.d.instance.infer(f))
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, "只填了分组、没有功率 ⇒ 定不了")
        self.assertIs(out["machine_group"].quality, Quality.CONFIG_INCOMPLETE)

    def test_旧键名不认(self):
        params = {"algorithms": "classic", "iso_group": "2", "mount_type": "rigid", "vel_is_rms": "true",
                  "axial_axis": "z"}
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)}, params)))
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIs(out["direction_hint"].quality, Quality.CONFIG_INCOMPLETE)

    def test_缺功率则不出分级并说明(self):
        f = _frame({"x_vel": _samples(3.0)}, {**FULL_PARAMS, "ratedPowerKw": ""})
        out = _by_key(self.d.instance.infer(f))
        for k in ("iso_zone", "iso_zone_code", "iso_margin", "machine_group", "machine_group_basis"):
            self.assertIs(out[k].quality, Quality.CONFIG_INCOMPLETE, k)
            self.assertIsNone(out[k].value)
        self.assertIs(out["vel_max"].quality, Quality.OK, "数值照给")
        self.assertIn("额定功率未传", out["evidence"].value)

    def test_判据摘要写明国标(self):
        ev = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)})))["evidence"].value
        self.assertIn("GB/T 6075.3-2011（按额定 50 kW 定为第 2 组 / 刚性支承）", ev)
        self.assertNotIn("ISO 20816", ev, "判级依据已改用国标")


class TestStatus(unittest.TestCase):
    """`C-65 §2`：检测状态五档词表。★A、B 都是正常（国标 B 区即「可长期运行」）。"""

    def setUp(self):
        self.d = _load()

    def _status(self, vel, params=None):
        return _by_key(self.d.instance.infer(_frame({"x_vel": _samples(vel)}, params)))["status"]

    def test_烈度区对档位(self):
        for vel, want in ((1.0, "normal"), (2.0, "normal"), (3.0, "warning"), (9.0, "danger")):
            s = self._status(vel)
            self.assertIs(s.quality, Quality.OK, vel)
            self.assertEqual(s.value, want, vel)

    def test_分级给不出时状态同落配置不全_不报正常(self):
        s = self._status(1.0, {**FULL_PARAMS, "vel_is_rms": "false"})
        self.assertIs(s.quality, Quality.CONFIG_INCOMPLETE)
        self.assertIsNone(s.value)

    def test_停机写停机(self):
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(0.1)},
                                                   {**FULL_PARAMS, "stop_threshold": "0.3"})))
        self.assertEqual(out["status"].value, "stopped")

    def test_没数据时状态也落锚点(self):
        s = _by_key(self.d.instance.infer(_frame({"x_vel": []})))["status"]
        self.assertIs(s.quality, Quality.NO_INPUT)


class TestPump(unittest.TestCase):
    """GB/T 6075.7-2015：按泵类别与额定功率（200 kW 分档）取限值，不看支承；低速另看位移（我方测不到，警示）。"""

    PUMP = {"algorithms": "classic", "pumpCategory": "category2", "ratedPowerKw": "90", "vel_is_rms": "true", "axialAxis": "z"}

    def setUp(self):
        self.d = _load()

    def _out(self, vel, **over):
        return _by_key(self.d.instance.infer(_frame({"x_vel": _samples(vel)}, {**self.PUMP, **over})))

    def test_第2类小功率限值(self):
        # 第Ⅱ类 ≤200 kW ⇒ 3.2 / 5.1 / 8.5
        for vel, zone in ((3.2, "A"), (3.3, "B"), (5.1, "B"), (5.2, "C"), (8.5, "C"), (8.6, "D")):
            self.assertEqual(self._out(vel)["iso_zone"].value, zone, vel)

    def test_功率按200kW分档且200归小档(self):
        self.assertEqual(self._out(3.3, ratedPowerKw="200")["iso_zone"].value, "B")
        # >200 kW ⇒ 4.2 / 6.1 / 9.5，3.3 落 A
        self.assertEqual(self._out(3.3, ratedPowerKw="201")["iso_zone"].value, "A")

    def test_四档限值逐格(self):
        # 每档取 A/B、B/C、C/D 三个边界各自「刚过线」的值，四张子表任一格写错都会红
        table = {("category1", "90"): (2.5, 4.0, 6.6), ("category1", "300"): (3.5, 5.0, 7.6),
                 ("category2", "90"): (3.2, 5.1, 8.5), ("category2", "300"): (4.2, 6.1, 9.5)}
        for (cat, kw), bounds in table.items():
            for b, (at, over) in zip(bounds, (("A", "B"), ("B", "C"), ("C", "D"))):
                self.assertEqual(self._out(b, pumpCategory=cat, ratedPowerKw=kw)["iso_zone"].value,
                                 at, (cat, kw, b))
                self.assertEqual(self._out(round(b + 0.05, 2), pumpCategory=cat,
                                           ratedPowerKw=kw)["iso_zone"].value, over, (cat, kw, b))

    def test_泵不看支承方式(self):
        a = self._out(5.0, supportClass="rigid")["iso_zone"].value
        b = self._out(5.0, supportClass="flexible")["iso_zone"].value
        self.assertEqual(a, b)

    def test_低速泵照常分级但警示可能判轻(self):
        # 用户 2026-10-12 定：GB/T 6075.7 §3.1 要求 <600 r/min 另测峰峰值位移，我方测不到 ⇒ 照出但警示（原「泵不加低速注释」作废）
        out = self._out(3.0, ratedSpeedRpm="300")
        ev = out["evidence"].value
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertIn("GB/T 6075.7-2015（第Ⅱ类", ev)
        self.assertIn("低速泵", ev)
        self.assertIn("可能判轻", ev)
        self.assertNotIn("可能判轻", self._out(3.0, ratedSpeedRpm="1480")["evidence"].value)

    def test_泵1kW及以下无适用标准_按附录C下端判(self):
        # 无 6075.7 可依；用户 2026-10-13 定：自定门槛未填的按 GB/T 41850.1 附录 C 下端 0.71 / 1.8 / 4.5
        out = self._out(3.0, ratedPowerKw="1")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertEqual(out["iso_zone"].value, "C")
        self.assertIn("⚠无适用的现场判级标准", out["evidence"].value)
        self.assertIn("GB/T 41850.1-2024 附录 C", out["evidence"].value)
        self.assertNotIn("GB/T 6075.7-2015（第", out["evidence"].value)
        self.assertAlmostEqual(out["vel_max"].value, 3.0)
        out = self._out(3.0, ratedPowerKw="1.1")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertNotIn("41850.1", out["evidence"].value, ">1 kW 按 6075.7")

    def test_泵缺额定功率不出分级(self):
        out = self._out(3.0, ratedPowerKw="")
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("额定功率", out["evidence"].value)

    def test_泵填了机器分组也不看_照泵判(self):
        # 机器分组已作废（C-103）⇒ 原「泵类别与机器分组都填是矛盾」不复存在
        out = self._out(3.0, machineGroup="group2", supportClass="rigid")
        self.assertEqual((out["iso_zone"].value, out["machine_group"].value), ("A", "none"))
        self.assertNotIn("自相矛盾", out["evidence"].value)

    def test_泵类别选不适用时按工业机器判(self):
        params = {**FULL_PARAMS, "pumpCategory": "notApplicable"}
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)}, params)))
        self.assertEqual(out["iso_zone"].value, "C")
        self.assertIn("GB/T 6075.3-2011", out["evidence"].value)


class TestLowSpeed(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def _ev(self, rpm):
        params = {**FULL_PARAMS, "ratedSpeedRpm": rpm}
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(2.0)}, params)))
        return out

    def test_低速设备照常分级但警示可能判轻(self):
        out = self._ev("450")
        self.assertIs(out["iso_zone"].quality, Quality.OK, "照常出分级")
        self.assertIn("可能判轻", out["evidence"].value)

    def test_非低速不加注(self):
        self.assertNotIn("可能判轻", self._ev("1480")["evidence"].value)

    def test_600整不算低速(self):
        self.assertNotIn("可能判轻", self._ev("600")["evidence"].value)

    def test_转速不在国标范围不出分级(self):
        # GB/T 6075.3 第 1 章：120~15 000 r/min
        for rpm in ("100", "16000"):
            out = self._ev(rpm)
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, rpm)
            self.assertIn("⚠无适用的现场判级标准", out["evidence"].value, rpm)
        for rpm in ("120", "15000"):
            self.assertIs(self._ev(rpm)["iso_zone"].quality, Quality.OK, rpm)

    def test_未填额定转速如实说明(self):
        self.assertIn("额定转速未填", self._ev("")["evidence"].value)


class TestScopeAndRadial(unittest.TestCase):
    """用户 2026-10-12 定：按标准判级；不在标准范围的不出烈度区、只给数值并警示；判区只取径向（GB/T 6075.3 §5.2.4）。"""

    def setUp(self):
        self.d = _load()

    def _out(self, channels, **over):
        return _by_key(self.d.instance.infer(_frame(channels, {**FULL_PARAMS, **over})))

    def test_功率15kW及以下与超50MW无适用标准(self):
        out = self._out({"x_vel": _samples(2.0)}, ratedPowerKw="50001")
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIsNone(out["iso_zone"].value)
        self.assertIn("⚠无适用的现场判级标准", out["evidence"].value)
        self.assertAlmostEqual(out["vel_max"].value, 2.0)
        # ≤15 kW：仍无 6075.3 可依，但自定门槛未填时按 GB/T 41850.1 附录 C 下端判（用户 2026-10-13 定）
        for kw in ("15", "5"):
            out = self._out({"x_vel": _samples(2.0)}, ratedPowerKw=kw)
            self.assertIs(out["iso_zone"].quality, Quality.OK, kw)
            self.assertEqual(out["iso_zone"].value, "C", kw)
            self.assertIn("⚠无适用的现场判级标准", out["evidence"].value, kw)
            self.assertIn("GB/T 41850.1-2024 附录 C", out["evidence"].value, kw)
            self.assertAlmostEqual(out["vel_max"].value, 2.0)
        for kw in ("15.1", "300", "50000"):
            self.assertIs(self._out({"x_vel": _samples(2.0)}, ratedPowerKw=kw)["iso_zone"].quality,
                          Quality.OK, kw)

    def test_平台所填不适用不采用_按功率推分组照判(self):
        out = self._out({"x_vel": _samples(2.0)}, machineGroup="notApplicable", ratedPowerKw="200")
        self.assertEqual(out["iso_zone"].value, "B")
        self.assertNotIn("已不采用", out["evidence"].value, "机器分组整个作废，所填不再提（C-103）")


    def test_轴向最大时只按径向判区(self):
        # 第 2 组刚性 1.4/2.8/4.5：径向 x=2.0 ⇒ B；轴向 z=5.0 若参与就是 D
        out = self._out({"x_vel": _samples(2.0), "z_vel": _samples(5.0)})
        self.assertEqual(out["iso_zone"].value, "B")
        self.assertAlmostEqual(out["iso_margin"].value, 0.8)
        self.assertAlmostEqual(out["vel_max"].value, 5.0, msg="速度最大值照旧是三轴最大")
        self.assertEqual(out["dominant_axis"].value, "z")
        self.assertIn("不参与判区", out["evidence"].value)

    def test_径向两轴取大(self):
        out = self._out({"x_vel": _samples(1.0), "y_vel": _samples(3.0), "z_vel": _samples(0.5)})
        self.assertEqual(out["iso_zone"].value, "C")

    def test_只有轴向读数不出分级(self):
        out = self._out({"z_vel": _samples(2.0)})
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("只认径向", out["evidence"].value)

    def test_轴向未指明按三轴最大判并警示(self):
        out = self._out({"x_vel": _samples(2.0), "z_vel": _samples(5.0)}, axialAxis="")
        self.assertEqual(out["iso_zone"].value, "D")
        self.assertIn("轴向未指明", out["evidence"].value)


class TestApplicabilityByUs(unittest.TestCase):
    """用户 2026-10-12 定「不适用应由你判定」：平台只传事实（设备类别与型式、联接设备、泵安装环境、功率、转速、支承、
    泵类别），适用与否、分组都由本模块按 GB/T 6075.3 / 6075.7 判。类别与型式照 ISO 14224（用户 10-13 定，C-94）。"""

    BASE = {"algorithms": "classic", "vel_is_rms": "true", "axialAxis": "z", "supportClass": "rigid",
            "ratedSpeedRpm": "1480"}

    def setUp(self):
        self.d = _load()

    def _out(self, vel=3.0, **over):
        return _by_key(self.d.instance.infer(_frame({"x_vel": _samples(vel)}, {**self.BASE, **over})))

    def _no_std(self, out, word):
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIsNone(out["iso_zone"].value)
        self.assertIn("⚠无适用的现场判级标准", out["evidence"].value)
        self.assertIn(word, out["evidence"].value)
        self.assertIs(out["vel_max"].quality, Quality.OK, "数值照给")

    def test_分组由功率推出(self):
        # 3.0 mm/s：第 1 组刚性 2.3/4.5/7.1 ⇒ B；第 2 组刚性 1.4/2.8/4.5 ⇒ C
        self.assertEqual(self._out(ratedPowerKw="400", equipmentClass="EM")["iso_zone"].value, "B")
        self.assertEqual(self._out(ratedPowerKw="300", equipmentClass="EM")["iso_zone"].value, "C")
        self.assertIn("按额定 400 kW 定为第 1 组", self._out(ratedPowerKw="400", equipmentClass="EM")["evidence"].value)

    def test_电机按轴中心高分组_与功率不一致以轴中心高为准并警示(self):
        # GB/T 6075.3 §4.2：电机 H≥315 mm 第 1 组，160≤H<315 mm 第 2 组（C-103）；3.0 mm/s 第 1 组 B、第 2 组 C
        for cls, kw, h, zone, group in (("EM", "200", "315", "B", "group1"), ("EM", "400", "314.9", "C", "group2"),
                                        ("EM", "200", "160", "C", "group2"), ("EG", "200", "400", "B", "group1")):
            out = self._out(ratedPowerKw=kw, equipmentClass=cls, shaftHeightMm=h)
            self.assertEqual((out["iso_zone"].value, out["machine_group"].value), (zone, group), (cls, kw, h))
            self.assertEqual(out["machine_group_basis"].value, "shaftHeight", (cls, kw, h))
            ev = out["evidence"].value
            self.assertIn(f"按轴中心高 {float(h):g} mm 定为第 {group[-1]} 组", ev)
            self.assertEqual("以轴中心高为准" in ev, (kw, h) != ("200", "160"), (cls, kw, h))
            self.assertNotIn("轴中心高未传", ev)

    def test_电机缺轴中心高或小于160_按功率并提示(self):
        for h, word in (("", "轴中心高未传（shaftHeightMm=未填）"), ("abc", "轴中心高取值非法"),
                        ("0", "轴中心高取值非法"), ("132", "轴中心高 132 mm <160 mm")):
            out = self._out(ratedPowerKw="400", equipmentClass="EM", shaftHeightMm=h)
            self.assertEqual((out["iso_zone"].value, out["machine_group"].value), ("B", "group1"), h)
            self.assertEqual(out["machine_group_basis"].value, "ratedPower", h)
            self.assertIn(word, out["evidence"].value, h)
            self.assertIn("按额定 400 kW 定为第 1 组", out["evidence"].value, h)

    def test_电机只有轴中心高_照判并提示未核功率(self):
        out = self._out(equipmentClass="EM", shaftHeightMm="355")
        self.assertEqual((out["iso_zone"].value, out["machine_group"].value), ("B", "group1"))
        self.assertIn("额定功率未传（ratedPowerKw），未核", out["evidence"].value)
        out = self._out(equipmentClass="EM")
        for k in ("iso_zone", "machine_group"):
            self.assertIs(out[k].quality, Quality.CONFIG_INCOMPLETE, k)
        self.assertIn("额定功率未传（ratedPowerKw），轴中心高未传", out["evidence"].value)

    def test_非电机不看轴中心高(self):
        for over in ({"equipmentClass": "CO", "equipmentType": "CE"}, {}):
            out = self._out(ratedPowerKw="200", shaftHeightMm="400", **over)
            self.assertEqual((out["iso_zone"].value, out["machine_group"].value), ("C", "group2"), over)
            self.assertNotIn("轴中心高", out["evidence"].value, over)

    def test_机器分组结论_泵与无标准不分组(self):
        def grp(out):
            return out["machine_group"].value, out["machine_group_basis"].value
        self.assertEqual(grp(self._out(ratedPowerKw="200", equipmentClass="PU", pumpCategory="category1",
                                       pumpEnvironment="dryMounted")), ("none", "pump"))
        out = self._out(ratedPowerKw="200", equipmentClass="CO", equipmentType="RE")
        self.assertIs(out["machine_group_basis"].quality, Quality.OK)
        self.assertEqual(grp(out), ("none", "noStandard"), "无适用标准")
        out = self._out(ratedPowerKw="5", equipmentClass="EM", shaftHeightMm="400")
        self.assertEqual((out["iso_zone"].quality, *grp(out)), (Quality.OK, "none", "noStandard"),
                         "≤15 kW 按附录 C 判，不是 GB/T 6075.3 的组")
        out = self._out(ratedPowerKw="200", supportClass="")
        for k in ("machine_group", "machine_group_basis"):
            self.assertIs(out[k].quality, Quality.CONFIG_INCOMPLETE, "判据立不起来就不给")

    def test_不在国标范围的类别与型式不出分级(self):
        # AI-99 §4：按 ISO 14224 类别 + 型式判（C-94 照收）
        for over, word in (({"equipmentClass": "CE", "equipmentType": "DE"}, "GB/T 6075.6"),
                           ({"equipmentClass": "CO", "equipmentType": "RE"}, "GB/T 41850.8"),
                           ({"equipmentClass": "CO", "equipmentType": "SC"}, "明文排除"),
                           ({"equipmentClass": "PU", "equipmentType": "RE"}, "GB/T 6075.6"),
                           ({"equipmentClass": "PU", "equipmentType": "RO"}, "回转容积泵"),
                           ({"equipmentClass": "EG", "equipmentType": "MD"}, "GB/T 2820.9"),
                           ({"equipmentClass": "CF"}, "GB/T 10895"),
                           ({"equipmentClass": "TE", "equipmentType": "CE"}, "透平膨胀机"),
                           ({"equipmentClass": "LE"}, "液体膨胀机"), ({"equipmentClass": "MI"}, "搅拌机"),
                           ({"equipmentClass": "hydroUnit"}, "GB/T 6075.5"),
                           ({"equipmentClass": "windTurbine"}, "ISO 10816-21"),
                           ({"equipmentClass": "other"}, "不是 ISO 14224 的类别")):
            self._no_std(self._out(ratedPowerKw="200", **over), word)

    def test_回转容积式压缩机与风机不出分级(self):
        # 用户 10-14 定扩展型式 rotaryPD（AI-109）：平台按 GB/T 14885 分得出刮板式 / 液环压缩机、螺杆式风机，ISO 型式表没有
        self._no_std(self._out(ratedPowerKw="200", equipmentClass="CO", equipmentType="rotaryPD"), "GB/T 7777")
        self._no_std(self._out(ratedPowerKw="200", equipmentClass="BL", equipmentType="rotaryPD"), "回转容积式风机")
        out = self._out(ratedPowerKw="200", equipmentClass="CO")
        self.assertIn("回转容积式", out["evidence"].value, "压缩机型式未传时提示里要有回转容积式")

    def test_叶轮式风机不带型式_不提示型式未传(self):
        out = self._out(ratedPowerKw="200", equipmentClass="BL")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertNotIn("设备型式未传", out["evidence"].value)

    def test_同类别其他型式照判(self):
        for over in ({"equipmentClass": "CO", "equipmentType": "AX"}, {"equipmentClass": "EG", "equipmentType": "SD"},
                     {"equipmentClass": "GT", "equipmentType": "HD"}, {"equipmentClass": "ST", "equipmentType": "MS"}):
            self.assertIs(self._out(ratedPowerKw="200", **over)["iso_zone"].quality, Quality.OK, over)

    def test_型式未传_同类别有不在范围的型式要警示(self):
        out = self._out(ratedPowerKw="200", equipmentClass="CO")
        self.assertIs(out["iso_zone"].quality, Quality.OK, "照判")
        self.assertIn("未核是否为往复、螺杆、回转容积式（刮板、液环等）型", out["evidence"].value)
        self.assertNotIn("设备型式未传", self._out(ratedPowerKw="200", equipmentClass="EM")["evidence"].value,
                         "电动机两种型式都在范围内，不必警示")

    def test_与往复式机器联接的不出分级(self):
        # GB/T 6075.3 第 1 章「machines coupled to reciprocating machines」；C-94 §2.1 多台以逗号连接
        for over in ({"drivenClass": "CO", "drivenType": "RE"}, {"drivenClass": "PU,CO", "drivenType": "CE,RE"},
                     {"driverClass": "CE", "driverType": "DE"}, {"driverClass": "CE"}):
            self._no_std(self._out(ratedPowerKw="200", equipmentClass="EM", **over), "与往复式机器联接")
        ok = self._out(ratedPowerKw="200", equipmentClass="EM", drivenClass="PU,CO", drivenType="CE,")
        self.assertIs(ok["iso_zone"].quality, Quality.OK, "型式留空位的那台没标往复，照判")
        self.assertNotIn("联接设备", ok["evidence"].value)

    def test_伺服电动机判级同电动机_并警示变工况(self):
        # C-98 §3：servoMotor 单独成类，判级与 EM 同；GB/T 6075.3 表 A.1 注 1 瞬态不适用 ⇒ 警示
        out = self._out(ratedPowerKw="400", equipmentClass="servoMotor", equipmentType="AC")
        self.assertEqual(out["iso_zone"].value, "B", "按功率定第 1 组，同 EM")
        self.assertIn("变工况下的分级只作参考", out["evidence"].value)
        out = self._out(ratedPowerKw="200", equipmentClass="servoMotor", shaftHeightMm="315")
        self.assertEqual(out["iso_zone"].value, "B", "同电动机按轴中心高分组")
        self.assertNotIn("变工况", self._out(ratedPowerKw="400", equipmentClass="EM")["evidence"].value)
        out = self._out(ratedPowerKw="200", equipmentClass="servoMotor", equipmentType="AX")
        self.assertIn("取值不认", out["evidence"].value, "型式只有 AC / DC")
        out = self._out(ratedPowerKw="200", equipmentClass="servoMotor", drivenClass="PU")
        self.assertIn("未核是否一体式电机泵", out["evidence"].value)

    def test_电机拖泵_注明未核一体式与潜水电泵(self):
        # C-95 选甲：一体式电机泵、潜水电泵整台建成一台 PU；平台不强制，拆成机组的电机照判并注明
        out = self._out(ratedPowerKw="200", equipmentClass="EM", drivenClass="BL,PU", drivenType=",CE")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertIn("未核是否一体式电机泵 / 潜水电泵", out["evidence"].value)
        for over in ({"drivenClass": "BL"}, {"equipmentClass": "ST", "drivenClass": "PU"}):
            out = self._out(ratedPowerKw="200", **{"equipmentClass": "EM", **over})
            self.assertNotIn("一体式电机泵", out["evidence"].value, over)

    def test_联接设备未传或个数不符_照判并警示(self):
        out = self._out(ratedPowerKw="200", equipmentClass="EM")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertIn("未核是否与往复式机器联接", out["evidence"].value)
        out = self._out(ratedPowerKw="200", equipmentClass="EM", drivenClass="PU,CO", drivenType="RE")
        self.assertIs(out["iso_zone"].quality, Quality.OK, "个数不符不猜对应关系，按未传")
        self.assertIn("个数不符", out["evidence"].value)

    def test_泵_潜水泵与发动机驱动的不出分级(self):
        pump = {"ratedPowerKw": "90", "equipmentClass": "PU", "equipmentType": "CE", "pumpCategory": "category2"}
        self._no_std(self._out(**pump, pumpEnvironment="submerged"), "潜水泵")
        self._no_std(self._out(**pump, driverClass="CE", driverType="GE"), "往复式发动机驱动")
        out = self._out(**pump, pumpEnvironment="dryMounted", driverClass="EM", driverType="AC")
        self.assertEqual(out["iso_zone"].value, "A")
        self.assertNotIn("安装环境未传", out["evidence"].value)
        self.assertNotIn("联接设备未传", out["evidence"].value)
        self.assertIn("未核是否固体输送 / 渣浆泵", out["evidence"].value, "ISO 14224 无此项，始终注明（AI-100 §3.2）")

    def test_泵_安装环境与型式未传照判并警示(self):
        out = self._out(ratedPowerKw="90", equipmentClass="PU", pumpCategory="category2")
        self.assertEqual(out["iso_zone"].value, "A")
        for word in ("未核是否潜水泵", "未核是否为往复、回转型", "未核是否由往复式发动机驱动"):
            self.assertIn(word, out["evidence"].value)

    def test_泵只看驱动机(self):
        # 6075.7 排除的是「reciprocating engine driven pumps」；被驱动机一侧与泵无关
        pump = {"ratedPowerKw": "90", "equipmentClass": "PU", "pumpCategory": "category2"}
        self.assertEqual(self._out(**pump, drivenClass="CE", driverClass="EM")["iso_zone"].value, "A")
        # 只排除「发动机」驱动（CE）；GB/T 6075.3 那条「与往复式机器联接」不套到泵上
        self.assertEqual(self._out(**pump, driverClass="CO", driverType="RE")["iso_zone"].value, "A")

    def test_燃机超3MW另依6075点4(self):
        self._no_std(self._out(ratedPowerKw="5000", equipmentClass="GT"), "GB/T 6075.4")
        self.assertIs(self._out(ratedPowerKw="2000", equipmentClass="GT")["iso_zone"].quality, Quality.OK)

    def test_300kW及以下柔性支承风机应依ISO14694(self):
        self._no_std(self._out(ratedPowerKw="200", equipmentClass="BL", supportClass="flexible"), "ISO 14694")
        self.assertIs(self._out(ratedPowerKw="200", equipmentClass="BL")["iso_zone"].quality, Quality.OK,
                      "刚性支承的风机 GB/T 6075.3 照判")
        self.assertIs(self._out(ratedPowerKw="400", equipmentClass="BL", supportClass="flexible")["iso_zone"].quality,
                      Quality.OK, ">300 kW 的风机 GB/T 6075.3 照判")

    def test_设备类别未传照判并警示(self):
        out = self._out(ratedPowerKw="200")
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertIn("设备类别未传", out["evidence"].value)
        self.assertNotIn("设备类别未传", self._out(ratedPowerKw="200", equipmentClass="EM")["evidence"].value)

    def test_不认的类别按无适用标准_写明代码(self):
        # AI-99 §6.1：电气、机械大类的设备挂了振动诊断，按无适用标准处理
        self._no_std(self._out(ratedPowerKw="200", equipmentClass="FC"), "FC")

    def test_型式取值不认不猜(self):
        for over in ({"equipmentClass": "GT", "equipmentType": "LT"},   # C-93 原写的 LT，ISO 14224 无此型式
                     {"equipmentClass": "BL", "equipmentType": "CE"}):  # BL 无型式表
            out = self._out(ratedPowerKw="200", **over)
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, over)
            self.assertIn("取值不认", out["evidence"].value, over)
            self.assertNotIn("⚠无适用的现场判级标准", out["evidence"].value, "是填错，不是无标准")
        out = self._out(ratedPowerKw="200", equipmentType="CE")
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("没有设备类别", out["evidence"].value)

    def test_类型为泵须有泵类别_类别与类型冲突是矛盾(self):
        out = self._out(ratedPowerKw="90", equipmentClass="PU")
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("泵类别", out["evidence"].value)
        self.assertEqual(self._out(ratedPowerKw="90", equipmentClass="PU", pumpCategory="category2")["iso_zone"].value,
                         "A", "第Ⅱ类 ≤200 kW：3.0 < 3.2")
        out = self._out(ratedPowerKw="90", equipmentClass="EM", pumpCategory="category2")
        self.assertIn("自相矛盾", out["evidence"].value)

    def test_缺功率也缺分组则不出分级(self):
        out = self._out(equipmentClass="EM")
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("额定功率未传", out["evidence"].value)

    def test_设备类别等声明在台账层级且无缺省(self):
        specs = {p.key: p for p in self.d.declaration.params}
        self.assertNotIn("machineType", specs, "C-94：machineType 作废")
        for key in ("equipmentClass", "equipmentType", "driverClass", "driverType", "drivenClass", "drivenType",
                    "pumpEnvironment"):
            self.assertEqual(specs[key].level, "machine", key)
            self.assertEqual(specs[key].default, "", key)
            self.assertFalse(specs[key].required, key)
        self.assertEqual(specs["equipmentClass"].value_type, "string", "不认的代码也照收（AI-99 §6.1），不能声明成 enum")
        self.assertEqual(specs["pumpEnvironment"].choices, ("submerged", "dryMounted"))


class TestParamsMissing(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def test_口径不是有效值就不给分级(self):
        for bad, why in (("false", "手册明写为峰值"), ("", "未填"), ("TRUE-ish", "取值不认")):
            f = _frame({"x_vel": _samples(3.0)}, {**FULL_PARAMS, "vel_is_rms": bad})
            out = _by_key(self.d.instance.infer(f))
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, bad)
            self.assertIn(why, out["evidence"].value, bad)
            self.assertAlmostEqual(out["vel_max"].value, 3.0)

    def test_手册未注明口径按惯例视为有效值(self):
        # 用户 2026-10-12 定：速度是 RMS、位移是峰峰值为惯例 —— 「是」这一项必须把「手册未注明」包进来，
        # 否则填表的人会因手册没写而选「否」，整条诊断就不出烈度分级。
        spec = {p.key: p for p in self.d.declaration.params}["vel_is_rms"]
        yes = dict(zip(spec.choices, spec.choice_displays))["true"]
        self.assertIn("手册未注明", yes)
        self.assertIn("惯例", spec.description)

    def test_工业机器缺额定功率或支承方式不出分级(self):
        for missing in ("ratedPowerKw", "supportClass"):
            params = {k: v for k, v in FULL_PARAMS.items() if k != missing}
            out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0)}, params)))
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, missing)
            self.assertIsNone(out["iso_zone"].value)

    def test_缺轴向只影响方向性两条ISO照出(self):
        params = {k: v for k, v in FULL_PARAMS.items() if k != "axialAxis"}
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(3.0), "z_vel": _samples(0.5)}, params)))
        self.assertIs(out["direction_hint"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIs(out["iso_zone"].quality, Quality.OK)
        self.assertEqual(out["iso_zone"].value, "C")
        self.assertEqual(out["status"].value, "warning")


class TestBadInput(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def test_坏值不参与判定而不是当成0(self):
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples(2.0, (9.9, Quality.INPUT_BAD))})))
        self.assertAlmostEqual(out["vel_max"].value, 2.0)
        self.assertEqual(out["iso_zone"].value, "B")

    def test_全是坏值与没有数据给不同的码(self):
        out = _by_key(self.d.instance.infer(_frame({"x_vel": _samples((1.0, Quality.INPUT_BAD))})))
        self.assertIs(out["vel_max"].quality, Quality.INPUT_BAD)
        out2 = _by_key(self.d.instance.infer(_frame({"x_vel": []})))
        self.assertIs(out2["vel_max"].quality, Quality.NO_INPUT)

    def test_一条都算不出来时每个输出都有锚点(self):
        declared = {o.key for o in self.d.declaration.outputs} - set(BASELINE_KEYS)
        out = _by_key(self.d.instance.infer(_frame({"x_vel": []})))
        self.assertEqual(set(out), declared)

    def test_每条结论的T都取窗口末尾(self):
        chans = {"x_vel": _samples(1.0, 1.5, 3.9, 1.2), "z_vel": _samples(0.2, 0.3, 0.4, 0.3)}
        for algos in ("classic", "baseline", "both"):
            for stop in ("", "10"):          # 10 ⇒ 判停机，走另一条出口
                with self.subTest(algos=algos, stop=stop):
                    f = _frame(chans, dict(FULL_PARAMS, algorithms=algos, stop_threshold=stop))
                    out = self.d.instance.infer(f)
                    self.assertEqual({x.t for x in out}, {f.t_end})

    def test_峰值位置写进判据摘要且只说相对时长(self):
        for stop in ("", "10"):
            with self.subTest(stop=stop):
                f = _frame({"x_vel": _samples(1.0, 1.5, 3.9, 1.2)}, dict(FULL_PARAMS, stop_threshold=stop))
                text = _by_key(self.d.instance.infer(f))["evidence"].value
                self.assertIn("窗口结束前 58 秒", text)
                self.assertNotIn(str(T0.year), text, "夹了绝对时刻，前端换不了时区")

    def test_窗长改大或前一拍是坏值时结论时刻都不倒回(self):
        """12-31 现场两例：gid 3066 窗长改大后包进更早的高值；gid 3110 前一拍无样本、落坏值在窗口末尾。"""
        early, late = T0, T0 + timedelta(seconds=150)
        src = [Sample(t=early, value=3.9, quality=Quality.OK, status_code=1),
               Sample(t=late, value=1.0, quality=Quality.OK, status_code=1)]

        def at(end, window):
            start = end - timedelta(seconds=window)
            f = Frame(domain="vibration_prediction", binding="dev1", t_start=start, t_end=end,
                      channels={"x_vel": [s for s in src if start <= s.t <= end]}, params=dict(FULL_PARAMS))
            return _by_key(self.d.instance.infer(f))["status"]

        good = at(T0 + timedelta(seconds=180), 60)
        bad = at(T0 + timedelta(seconds=240), 60)
        wide = at(T0 + timedelta(seconds=300), 300)
        self.assertEqual([x.quality for x in (good, bad, wide)], [Quality.OK, Quality.NO_INPUT, Quality.OK])
        self.assertLess(good.t, bad.t)
        self.assertLess(bad.t, wide.t)

    def test_走骨架校验路径结论齐全(self):
        f = _frame({"x_vel": _samples(1.0, 3.9), "z_vel": _samples(0.2, 0.3)})
        res = run_domain(self.d, f)
        self.assertTrue(res.ok)
        self.assertEqual(len(res.findings), len(self.d.declaration.outputs) - len(BASELINE_KEYS))


class TestDirectionHint(unittest.TestCase):
    def setUp(self):
        self.d = _load()

    def _hint(self, x, y, z):
        f = _frame({"x_vel": _samples(x), "y_vel": _samples(y), "z_vel": _samples(z)})
        out = _by_key(self.d.instance.infer(f))
        return out["direction_hint"].value, out["axial_ratio"].value

    def test_轴向占比高提示不对中(self):
        hint, ratio = self._hint(2.0, 1.8, 1.5)
        self.assertIn("不对中", hint)
        self.assertIn("提示", hint)
        self.assertAlmostEqual(ratio, 1.5 / 2.0)

    def test_径向主导提示不平衡(self):
        self.assertIn("不平衡", self._hint(4.0, 3.6, 0.5)[0])

    def test_三轴均衡提示松动(self):
        self.assertIn("松动", self._hint(2.0, 1.9, 1.95)[0])

    def test_径向为零不造比值(self):
        hint, ratio = self._hint(0.0, 0.0, 1.0)
        self.assertEqual(ratio, 0.0)
        self.assertIn("无意义", hint)

    def test_轴向轴没有可信样本(self):
        f = _frame({"x_vel": _samples(2.0), "z_vel": _samples((1.0, Quality.INPUT_BAD))})
        out = _by_key(self.d.instance.infer(f))
        self.assertIs(out["direction_hint"].quality, Quality.INPUT_BAD)
        self.assertEqual(out["iso_zone"].value, "B", "烈度分级照出")

    def test_只有轴向轴没有径向可比(self):
        out = _by_key(self.d.instance.infer(_frame({"x_vel": [], "z_vel": _samples(1.0)})))
        self.assertIs(out["direction_hint"].quality, Quality.INSUFFICIENT_SAMPLES)

    def test_输出显示名为提示(self):
        spec = {o.key: o for o in self.d.declaration.outputs}["direction_hint"]
        self.assertIn("提示", spec.display)


class TestStopState(unittest.TestCase):
    """定案 1.6：停机门槛。停机时文字点写「停机」，数值点这一拍不写；不填不判。"""

    def setUp(self):
        self.d = _load()

    def _infer(self, thr, **vals):
        params = dict(FULL_PARAMS, stop_threshold=thr)
        return _by_key(self.d.instance.infer(_frame({k: _samples(v) for k, v in vals.items()}, params)))

    def test_低于门槛判停机_文字点写停机_数值点不写(self):
        out = self._infer("0.3", x_vel=0.1, y_vel=0.2, z_vel=0.05)
        self.assertEqual(out["run_state"].value, "停机")
        self.assertEqual(out["status"].value, "stopped")
        self.assertEqual(out["iso_zone"].value, "停机")
        self.assertEqual(out["iso_zone_code"].value, 0)
        self.assertEqual(out["direction_hint"].value, "停机")
        for k in ("run_state", "status", "iso_zone", "iso_zone_code", "direction_hint",
                  "vel_max", "evidence"):
            self.assertIs(out[k].quality, Quality.OK, k)
        self.assertNotIn("iso_margin", out)
        self.assertNotIn("axial_ratio", out)
        self.assertIn("停机", out["evidence"].value)

    def test_停机时速度实测值照出(self):
        out = self._infer("0.3", x_vel=0.1, y_vel=0.2)
        self.assertEqual(out["vel_max"].value, 0.2)
        self.assertEqual(out["dominant_axis"].value, "y")

    def test_等于门槛算运行(self):
        out = self._infer("0.3", x_vel=0.3, z_vel=0.1)
        self.assertEqual(out["run_state"].value, "运行")
        self.assertEqual(out["iso_zone"].value, "A")
        self.assertIn("iso_margin", out)

    def test_任一通道过门槛即运行(self):
        out = self._infer("0.3", x_vel=0.1, y_vel=2.0, z_vel=0.1)
        self.assertEqual(out["run_state"].value, "运行")
        self.assertEqual(out["iso_zone"].value, "B")

    def test_不填门槛不判且照常出全部结论(self):
        out = self._infer("", x_vel=0.01, z_vel=0.01)
        self.assertEqual(out["run_state"].value, "未判")
        self.assertIs(out["run_state"].quality, Quality.OK)
        self.assertEqual(set(out), {o.key for o in self.d.declaration.outputs} - set(BASELINE_KEYS))

    def test_门槛非法只让运行状态落配置不全(self):
        for bad in ("abc", "0", "-1", "nan", "inf"):
            out = self._infer(bad, x_vel=0.01, z_vel=0.01)
            self.assertIs(out["run_state"].quality, Quality.CONFIG_INCOMPLETE, bad)
            self.assertIsNone(out["run_state"].value)
            self.assertEqual(out["iso_zone"].value, "A", bad)
            self.assertEqual(out["status"].value, "normal", bad)

    def test_门槛可选且没有缺省(self):
        spec = {p.key: p for p in self.d.declaration.params}["stop_threshold"]
        self.assertFalse(spec.required)
        self.assertEqual(spec.default, "")
        self.assertEqual(spec.level, "position")

    def test_走骨架校验停机结论全部收下(self):
        params = dict(FULL_PARAMS, stop_threshold="0.3")
        res = run_domain(self.d, _frame({"x_vel": _samples(0.1)}, params))
        self.assertTrue(res.ok)
        self.assertEqual(res.error, "")
        self.assertEqual({f.key for f in res.findings},
                         {"vel_max", "dominant_axis", "run_state", "status", "iso_zone",
                          "iso_zone_code", "direction_hint", "evidence"})


if __name__ == "__main__":
    unittest.main()


class TestCustomLimits(unittest.TestCase):
    """用户 2026-10-12 定「除了有国际标准的，阈值应该能配置」：无适用标准时用自定预警 / 报警 / 危险线，有国标不采用。"""

    # 2 kW 伺服电机：不在 GB/T 6075.3 范围（≤15 kW）
    SERVO = {"algorithms": "classic", "vel_is_rms": "true", "axialAxis": "z", "supportClass": "rigid",
             "equipmentClass": "EM", "ratedPowerKw": "2", "ratedSpeedRpm": "3000"}
    LIMITS = {"limitAttention": "2.0", "limitWarning": "3.5", "limitDanger": "5.0"}

    def setUp(self):
        self.d = _load()

    def _out(self, vel, params):
        return _by_key(self.d.instance.infer(_frame({"x_vel": _samples(vel)}, params)))

    def test_无标准时按自定门槛判_四段对正常注意警告危险(self):
        for vel, zone, status in ((2.0, "A", "normal"), (3.0, "B", "attention"),
                                  (4.0, "C", "warning"), (5.1, "D", "danger")):
            out = self._out(vel, {**self.SERVO, **self.LIMITS})
            self.assertEqual(out["iso_zone"].value, zone, vel)
            self.assertIs(out["iso_zone"].quality, Quality.OK, vel)
            self.assertEqual(out["status"].value, status, vel)
        ev = self._out(3.0, {**self.SERVO, **self.LIMITS})["evidence"].value
        self.assertIn("依用户自定门槛", ev)
        self.assertIn("非标准", ev)
        self.assertIn("⚠无适用的现场判级标准", ev, "仍要说清为什么没有标准")

    def test_有国标时自定门槛不采用(self):
        params = {**self.SERVO, **self.LIMITS, "ratedPowerKw": "200"}   # 第 2 组刚性 1.4/2.8/4.5
        out = self._out(3.0, params)
        self.assertEqual(out["iso_zone"].value, "C", "按国标，不按自定（自定下是 B）")
        self.assertEqual(out["status"].value, "warning")
        self.assertIn("自定门槛不采用", out["evidence"].value)

    def test_自定门槛不全或不递增不采用(self):
        for bad in ({"limitAttention": "2.0", "limitWarning": "3.5"},
                    {"limitAttention": "3.5", "limitWarning": "2.0", "limitDanger": "5.0"},
                    {"limitAttention": "x", "limitWarning": "3.5", "limitDanger": "5.0"}):
            out = self._out(3.0, {**self.SERVO, **bad})
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, bad)
            self.assertIn("三条都填且递增", out["evidence"].value, bad)

    def test_另有专门标准而未实现的_无自定门槛提示可以填(self):
        # 往复式机器另依 GB/T 6075.6：表 C.1 注 1 只许用于「没有特定标准」的机器，不套附录 C 缺省
        for extra in ({"equipmentClass": "CE"}, {"equipmentClass": "BL", "supportClass": "flexible"},
                      {"equipmentClass": "BL"}, {"equipmentClass": "CO", "equipmentType": "SC"},
                      {"equipmentClass": "EG", "equipmentType": "MD"}, {"equipmentClass": "CF"},
                      {"equipmentClass": "windTurbine"},
                      {"equipmentClass": "CO", "equipmentType": "rotaryPD"},   # 另依 GB/T 7777
                      {"equipmentClass": "BL", "equipmentType": "rotaryPD"},   # 未核清有无专门标准，保守不套
                      {"drivenClass": "CO", "drivenType": "RE"},     # 与往复式机器联接：GB/T 6075.6
                      {"equipmentClass": "FC"}):                     # 不认的类别：附录 C 是机器振动的区界
            out = self._out(3.0, {**self.SERVO, **extra})
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, extra)
            self.assertIn("可在诊断上填自定预警线", out["evidence"].value, extra)
            self.assertNotIn("41850.1", out["evidence"].value, extra)

    def test_小型伺服电动机按附录C缺省_工业机器人不套(self):
        # C-98 §3：servoMotor ≤15 kW 三条自定线都空 ⇒ 同 EM 按附录 C 下端；industrialRobot 本模块不认 ⇒ 无标准、不套
        out = self._out(1.5, {**self.SERVO, "equipmentClass": "servoMotor", "equipmentType": "AC"})
        self.assertEqual(out["iso_zone"].value, "B")
        self.assertIn("41850.1", out["evidence"].value)
        self.assertIn("变工况", out["evidence"].value)
        for cls in ("industrialRobot", "pressFitPress"):
            out = self._out(1.5, {**self.SERVO, "equipmentClass": cls})
            self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE, cls)
            self.assertNotIn("41850.1", out["evidence"].value, cls)

    def test_确无专门标准的类别_小型的按附录C缺省(self):
        for extra in ({"equipmentClass": "TE", "equipmentType": "AX"}, {"equipmentClass": "MI"},
                      {"equipmentClass": "other"}, {"equipmentClass": "PU", "equipmentType": "RO"}):
            out = self._out(1.5, {**self.SERVO, **extra})
            self.assertEqual(out["iso_zone"].value, "B", extra)
            self.assertIn("41850.1", out["evidence"].value, extra)

    def test_无标准无自定门槛_小型机器按附录C下端判_B区为正常(self):
        # 用户 2026-10-13 定：≤15 kW 且无专门标准，按 GB/T 41850.1 表 C.1 下端 0.71 / 1.8 / 4.5
        for vel, zone, status in ((0.71, "A", "normal"), (1.5, "B", "normal"),
                                  (3.0, "C", "warning"), (4.6, "D", "danger")):
            out = self._out(vel, self.SERVO)
            self.assertEqual(out["iso_zone"].value, zone, vel)
            self.assertIs(out["iso_zone"].quality, Quality.OK, vel)
            self.assertEqual(out["status"].value, status, vel)
        ev = self._out(1.5, self.SERVO)["evidence"].value
        self.assertIn("GB/T 41850.1-2024 附录 C 表 C.1", ev)
        self.assertIn("非专门标准", ev)
        self.assertIn("⚠无适用的现场判级标准", ev, "仍要说清为什么没有专门标准")
        self.assertNotIn("依用户自定门槛", ev)

    def test_附录C缺省只到15kW_泵只到1kW(self):
        self.assertIs(self._out(1.5, {**self.SERVO, "ratedPowerKw": "15"})["iso_zone"].quality, Quality.OK)
        pump = {**self.SERVO, "equipmentClass": "PU", "pumpCategory": "category1", "ratedPowerKw": "0.75"}
        out = self._out(1.5, pump)
        self.assertEqual(out["iso_zone"].value, "B")
        self.assertIn("41850.1", out["evidence"].value)
        # 15 kW 以上、转速超出 6075.3 范围：无标准但不是小型机器，表 C.1 没给取哪一端 ⇒ 不缺省
        out = self._out(1.5, {**self.SERVO, "ratedPowerKw": "30", "ratedSpeedRpm": "60"})
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertNotIn("41850.1", out["evidence"].value)

    def test_附录C缺省_设备类型未传要警示(self):
        params = {k: v for k, v in self.SERVO.items() if k != "equipmentClass"}
        out = self._out(1.5, params)
        self.assertEqual(out["iso_zone"].value, "B")
        self.assertIn("未能核对是否另有专门标准", out["evidence"].value)

    def test_自定门槛优先于附录C缺省(self):
        out = self._out(3.0, {**self.SERVO, **self.LIMITS})
        self.assertEqual(out["iso_zone"].value, "B", "按自定 2.0/3.5/5.0，不按附录 C（附录 C 下是 C）")
        self.assertEqual(out["status"].value, "attention")

    def test_自定门槛填错不退回附录C缺省(self):
        out = self._out(1.5, {**self.SERVO, "limitAttention": "2.0", "limitWarning": "3.5"})
        self.assertIs(out["iso_zone"].quality, Quality.CONFIG_INCOMPLETE)
        self.assertIn("三条都填且递增", out["evidence"].value)
        self.assertNotIn("41850.1", out["evidence"].value)

    def test_附录C缺省值与说明出处(self):
        import sys   # noqa: PLC0415
        v = sys.modules[type(self.d.instance).__module__]
        self.assertEqual(v.ANNEX_C_LOWER, (0.71, 1.8, 4.5))
        desc = {p.key: p for p in self.d.declaration.params}["limitAttention"].description
        for s in ("GB/T 41850.1-2024", "ISO 20816-1:2016", "表 C.1", "0.71 / 1.8 / 4.5",
                  "注 1", "注 2", "功率不大于 15 kW", "资料性", "B 区为正常"):
            self.assertIn(s, desc, s)

    def test_自定门槛声明随诊断填且无缺省(self):
        specs = {p.key: p for p in self.d.declaration.params}
        for k in ("limitAttention", "limitWarning", "limitDanger"):
            self.assertEqual(specs[k].level, "position", k)
            self.assertEqual(specs[k].default, "", k)
            self.assertFalse(specs[k].required, k)
