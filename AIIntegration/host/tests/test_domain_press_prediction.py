"""press_prediction「压装机故障预测模型」的回归（需要 numpy / onnxruntime / onnx；AICloud docs/31A §5）。

钉的重点：
  ① 照原项目推理：均匀取窗 → 每窗 softmax → 平均 → 只留在用类别再 softmax（不判漏装、零件破裂）；
  ② 导入时 channels / classes / active_classes / windows / normalization 缺一件就拒；
  ③ 三路取同样多的点、不足一窗不补数、一路坏 / 缺一路 / 疏密不对都不算；
  ④ 检测状态：正常压装 → 正常，其余在用类别 → 警告；给不出结论时同落坏码。
"""

import importlib.util
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("numpy", "onnxruntime", "onnx"))

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"
UTC = timezone.utc
T_END = datetime(2026, 12, 23, 10, 0, 0, tzinfo=UTC)
ROLES = ("position", "velocity", "force")
CLASSES = ("正常压装", "漏装", "压装不到位", "卡滞", "配合间隙异常", "零件破裂")
ACTIVE = ("正常压装", "卡滞", "压装不到位", "配合间隙异常")
RATE = 50
WIN = 100  # 测试模型窗口 2 秒，免得样本太多


def build_model(*, channels=ROLES, classes=CLASSES, active=ACTIVE, rate_hz=RATE, window_len=WIN, windows=12,
                omit=(), normalization="builtin", scaler=None, weights=None, n_out=None):
    """造一个压装形 ONNX：logits = 三路时间均值 × W（3 × 类数）。缺省 W：position → 正常压装、velocity → 卡滞、force → 压装不到位，
    另把 position 也加给「漏装」（不在用）——「漏装」分最高时结论仍只能在在用类别里。"""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    k = n_out if n_out is not None else len(classes)
    if weights is None:
        weights = np.zeros((len(channels), k), dtype=np.float32)
        idx = {c: i for i, c in enumerate(classes)}
        if k == len(classes):
            weights[0, idx["正常压装"]] = 1.0
            weights[1, idx["卡滞"]] = 1.0
            weights[2, idx["压装不到位"]] = 1.0
            weights[0, idx["漏装"]] = 2.0
    nodes = [helper.make_node("ReduceMean", inputs=["x"], outputs=["m"], axes=[1], keepdims=0),
             helper.make_node("MatMul", inputs=["m", "w"], outputs=["logits"])]
    graph = helper.make_graph(nodes, "fake_press", initializer=[numpy_helper.from_array(np.asarray(weights, dtype=np.float32), name="w")],
                              inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, window_len, len(channels)])],
                              outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, k])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    meta = [("channels", ",".join(channels)), ("classes", ",".join(classes)), ("active_classes", ",".join(active)),
            ("rate_hz", str(rate_hz)), ("windows", str(windows)), ("normalization", normalization), ("algo", "cnn_lstm")]
    if scaler:
        meta += [("scaler_mean", ",".join(map(str, scaler[0]))), ("scaler_std", ",".join(map(str, scaler[1])))]
    for key, val in meta:
        if key in omit:
            continue
        p = model.metadata_props.add()
        p.key, p.value = key, val
    return model.SerializeToString()


@unittest.skipUnless(HAVE_DEPS, "缺 numpy/onnxruntime/onnx —— 压装域用例只在带 onnx 的环境里跑")
class PressBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiintegration.domains import discover
        loaded, failed = discover(DOMAINS_DIR)
        bad = [(p, e) for p, e in failed if p.name == "press_prediction.py"]
        assert not bad, f"压装域装载失败：{bad}"
        cls.loaded = {d.key: d for d in loaded}["press_prediction"]

    def setUp(self):
        self.dom = type(self.loaded.instance)()

    def art(self, blob=None, aid=1):
        from aiintegration.types import ArtifactBlob
        return ArtifactBlob(id=aid, kind="model", name="合成压装模型", algo="cnn_lstm", blob=blob if blob is not None else build_model())

    def frame(self, *, values=None, n=WIN * 3, artifact="default", drop=(), bad=(), rate=RATE, short=None):
        from aiintegration.quality import Quality
        from aiintegration.types import ArtifactBlob, Frame, Sample
        vals = dict(values or {})
        step = timedelta(seconds=1.0 / rate)
        channels = {}
        for role in ROLES:
            if role in drop:
                continue
            m = short[1] if short and short[0] == role else n
            channels[role] = [Sample(t=T_END - step * (m - 1 - i), value=float(vals.get(role, 0.0)),
                                     quality=Quality.INPUT_BAD if (role in bad and i == m - 1) else Quality.OK) for i in range(m)]
        arts = {}
        if artifact == "default":
            arts["model"] = self.art()
        elif isinstance(artifact, ArtifactBlob):
            arts["model"] = artifact
        return Frame(domain="press_prediction", binding="press1", t_start=T_END - timedelta(seconds=60), t_end=T_END,
                     channels=channels, artifacts=arts, params={"sampling_mode": "high"})

    def out(self, frame):
        return {f.key: f for f in self.dom.infer(frame).findings}


class TestDeclareAndValidate(PressBase):
    def test_实时位移与力必填_检测状态与主要结论(self):
        from aiintegration.types import ROLE_STATUS
        d = self.dom.declare()
        self.assertEqual([i.role for i in d.inputs], list(ROLES) + ["final_position", "final_force"])
        self.assertEqual([i.role for i in d.inputs if i.required], ["position", "force"])
        outs = {o.key: o for o in d.outputs}
        self.assertEqual(outs["status"].role, ROLE_STATUS)
        self.assertEqual([k for k, o in outs.items() if o.headline], ["verdict", "probability", "score"])
        self.assertIn("不判漏装、零件破裂", outs["verdict"].description)
        self.assertEqual(self.dom.capabilities(), {"infer", "artifact", "train"})

    def test_合规模型收下并记下事实(self):
        err, facts = self.dom.validate_artifact("model", build_model())
        self.assertEqual(err, "")
        self.assertEqual(facts["active_classes"], ",".join(ACTIVE))
        self.assertEqual(facts["windows"], "12")
        self.assertEqual(facts["window_len"], str(WIN))

    def test_缺任一件就拒(self):
        for key, word in (("channels", "channels"), ("classes", "classes"), ("active_classes", "active_classes"),
                          ("rate_hz", "rate_hz"), ("windows", "windows"), ("normalization", "normalization")):
            err, _ = self.dom.validate_artifact("model", build_model(omit=(key,)))
            self.assertIn(word, err, key)

    def test_在用类别不是子集或没有正常就拒(self):
        err, _ = self.dom.validate_artifact("model", build_model(active=("正常压装", "不存在的类")))
        self.assertIn("子集", err)
        err, _ = self.dom.validate_artifact("model", build_model(active=("卡滞", "压装不到位")))
        self.assertIn("正常压装", err)

    def test_输出条数与classes对不上在推理时落COMPUTE_ERROR(self):
        from aiintegration.quality import Quality
        import numpy as np
        blob = build_model(n_out=4, weights=np.zeros((3, 4), dtype=np.float32))
        got = self.out(self.frame(artifact=self.art(blob, aid=9)))
        self.assertIs(got["verdict"].quality, Quality.COMPUTE_ERROR)


class TestInfer(PressBase):
    def test_正常出结论_检测状态正常(self):
        from aiintegration.quality import Quality
        from aiintegration.types import STATUS_NORMAL
        # position 大：「漏装」分最高（不在用），在用里「正常压装」最高
        got = self.out(self.frame(values={"position": 3.0}))
        self.assertEqual(got["verdict"].value, "正常压装")
        self.assertIs(got["verdict"].quality, Quality.OK)
        self.assertEqual(got["status"].value, STATUS_NORMAL)
        self.assertEqual(got["verdict"].t, T_END)
        ev = json.loads(got["evidence"].value)
        self.assertIn("漏装", ev["说明"])
        self.assertNotIn("漏装 ", ev["各类概率"])

    def test_其余在用类别判警告(self):
        from aiintegration.types import STATUS_WARNING
        got = self.out(self.frame(values={"velocity": 3.0}))
        self.assertEqual(got["verdict"].value, "卡滞")
        self.assertEqual(got["status"].value, STATUS_WARNING)
        got = self.out(self.frame(values={"force": 3.0}))
        self.assertEqual(got["verdict"].value, "压装不到位")

    def test_照原项目对平均概率再softmax(self):
        # 三路全 0 ⇒ 6 类 logits 全 0 ⇒ 每类 1/6 ⇒ 留 4 类再 softmax ⇒ 各 0.25
        got = self.out(self.frame())
        self.assertAlmostEqual(got["probability"].value, 0.25, places=4)

    def test_均匀取12窗(self):
        got = self.out(self.frame(n=WIN * 3))
        self.assertIn("均匀取 12 窗", json.loads(got["evidence"].value)["取数"])
        got = self.out(self.frame(n=WIN + 4))  # 只够 5 个起点
        self.assertIn("均匀取 5 窗", json.loads(got["evidence"].value)["取数"])

    def test_不足一窗不补数(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(n=WIN - 1))
        self.assertIs(got["verdict"].quality, Quality.INSUFFICIENT_SAMPLES)
        self.assertIs(got["status"].quality, Quality.INSUFFICIENT_SAMPLES)
        self.assertIn("不补数", got["evidence"].value)

    def test_三路取同样多的点(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(short=("force", WIN * 2)))
        self.assertIs(got["verdict"].quality, Quality.OK)
        self.assertIn(f"{WIN * 2} 点", json.loads(got["evidence"].value)["取数"])

    def test_缺一路_一路坏_都不算(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(drop=("force",)))
        self.assertIs(got["verdict"].quality, Quality.INSUFFICIENT_SAMPLES)
        self.assertIn("压装力", got["evidence"].value)
        got = self.out(self.frame(bad=("velocity",)))
        self.assertIs(got["verdict"].quality, Quality.INSUFFICIENT_SAMPLES)

    def test_一路都没有落NO_INPUT(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(drop=ROLES))
        self.assertIs(got["verdict"].quality, Quality.NO_INPUT)
        # 判据摘要也落 NO_INPUT（骨架不许没数时出 OK 结论，否则会被改写并清空原因），原因照样带着
        self.assertIs(got["evidence"].quality, Quality.NO_INPUT)
        self.assertIn("一路都没有", got["evidence"].value)

    def test_疏密对不上就不算(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(rate=25))  # 实际 25 Hz，模型说 50 Hz
        self.assertIs(got["verdict"].quality, Quality.INSUFFICIENT_SAMPLES)
        self.assertIn("疏密对不上", got["evidence"].value)

    def test_没工件落MODEL_NOT_LOADED且检测状态不报正常(self):
        from aiintegration.quality import Quality
        got = self.out(self.frame(artifact=None))
        for k in ("status", "verdict", "probability"):
            self.assertIs(got[k].quality, Quality.MODEL_NOT_LOADED, k)
            self.assertIsNone(got[k].value)

    def test_zscore推理前先归一化(self):
        # velocity 原值 3 本该判卡滞；scaler 把 velocity 减 10 ⇒ 变负，position 0 ⇒ 正常压装分最高
        blob = build_model(normalization="zscore", scaler=([0.0, 10.0, 0.0], [1.0, 1.0, 1.0]))
        got = self.out(self.frame(values={"velocity": 3.0}, artifact=self.art(blob, aid=5)))
        self.assertEqual(got["verdict"].value, "正常压装")
        self.assertEqual(json.loads(got["evidence"].value)["归一化"], "zscore")


if __name__ == "__main__":
    unittest.main()
