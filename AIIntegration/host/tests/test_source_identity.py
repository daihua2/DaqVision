"""自报身份（hs op 7，`SOURCE_IDENTITY`）的回归 —— 全部**离线**（只验消息构造与闸门，不连网）。

钉的是模块头「三道闸」与开关的写法：
  · 开关只认 on / off，缺省**关**；别的写法拒绝启动，不猜（`C-50 §4` 的上线顺序靠它）；
  · 开关关着 ⇒ 不发、**也不探能力位**；能力位没有 ⇒ 不发（老引擎收到 op 7 会静默忽略）；
  · kind / name 空一律拒绝构造：空 kind 在读侧与网关的 IDENTITY 逐位相同；
  · 身份帧在**快照之前**（不属于快照事务），且永不出现 op=IDENTITY(5)；
  · attrs 用 AICloud `C-1` 的键名，**不编 commit**（版本串里没有提交号）。
"""

import os
import socket
import unittest
from unittest import mock

from aiintegration.config import Config, ConfigError, parse_switch
from aiintegration.hsclient import (
    FEATURE_SOURCE_IDENTITY, SOURCE_KIND, HsClient, HsConfig, SourceIdentityInfo,
    build_snapshot_frames, build_source_identity_frame,
)
from aiintegration.hsproto import historystore_pb2 as hs
from aiintegration.pointmap import PointRow
from aiintegration.service import source_identity_info

INFO = SourceIdentityInfo(name="AI 集成服务(测试机)", des="描述", attrs=(("hostName", "测试机"),))


def row(local_id=1000):
    return PointRow("vib", "dev1", "health_score", local_id, "AI.vib.dev1.health_score", "分", "float")


class TestSwitch(unittest.TestCase):
    def test_只认on与off且不分大小写(self):
        self.assertTrue(parse_switch("on", what="X"))
        self.assertTrue(parse_switch(" ON ", what="X"))
        self.assertFalse(parse_switch("off", what="X"))
        self.assertFalse(parse_switch("Off", what="X"))

    def test_别的写法拒绝而不是猜(self):
        for v in ("yes", "1", "true", "enable", "", "0"):
            with self.subTest(v=v), self.assertRaises(ConfigError) as cm:
                parse_switch(v, what="AII_SOURCE_IDENTITY")
            self.assertIn("AII_SOURCE_IDENTITY", str(cm.exception))

    def test_缺省关_名称带主机名(self):
        env = {k: v for k, v in os.environ.items() if k not in ("AII_SOURCE_IDENTITY", "AII_SOURCE_NAME")}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env()
        self.assertFalse(cfg.source_identity)
        self.assertEqual(cfg.source_name, f"AI 集成服务({socket.gethostname()})")

    def test_写错开关服务不起(self):
        with mock.patch.dict(os.environ, {"AII_SOURCE_IDENTITY": "yes"}):
            with self.assertRaises(ConfigError):
                Config.from_env()


class TestFrame(unittest.TestCase):
    def test_op7且kind是约定常量(self):
        f = build_source_identity_frame(INFO)
        self.assertEqual(f.op, hs.EntityConfigPush.SOURCE_IDENTITY)
        self.assertEqual(f.source.kind, SOURCE_KIND)
        self.assertEqual(SOURCE_KIND, "ai-service")      # 改它就是改对外约定(AI-61 §4),要发函
        self.assertEqual(f.source.name, INFO.name)
        self.assertEqual(dict(f.source.attrs), {"hostName": "测试机"})

    def test_空kind拒绝构造(self):
        with self.assertRaises(ValueError):
            build_source_identity_frame(INFO, kind="  ")

    def test_空名称拒绝构造(self):
        with self.assertRaises(ValueError):
            build_source_identity_frame(SourceIdentityInfo(name=" "))


class TestSnapshotWithIdentity(unittest.TestCase):
    def test_身份帧在快照开头之前(self):
        ops = [x.op for x in build_snapshot_frames([row()], identity=INFO)]
        self.assertEqual(ops[:2], [hs.EntityConfigPush.SOURCE_IDENTITY, hs.EntityConfigPush.SNAPSHOT_BEGIN])
        self.assertEqual(ops[-1], hs.EntityConfigPush.SNAPSHOT_END)

    def test_不给身份就没有这一帧(self):
        ops = [x.op for x in build_snapshot_frames([row()])]
        self.assertEqual(ops[0], hs.EntityConfigPush.SNAPSHOT_BEGIN)
        self.assertNotIn(hs.EntityConfigPush.SOURCE_IDENTITY, ops)

    def test_永不发网关的IDENTITY帧(self):
        for ident in (None, INFO):
            ops = [x.op for x in build_snapshot_frames([row()], identity=ident)]
            self.assertNotIn(hs.EntityConfigPush.IDENTITY, ops)


class TestGates(unittest.TestCase):
    """三道闸的 ① ②(③ 在构造帧时,见 TestFrame)。不连网:把探能力位换成替身。"""

    def client(self, identity):
        return HsClient(HsConfig(read_addr="127.0.0.1:1", source_identity=identity))

    def test_开关关着不发也不探能力位(self):
        c = self.client(None)
        with mock.patch.object(c, "has_feature", side_effect=AssertionError("关着不该探")):
            self.assertIsNone(c.source_identity_to_send())

    def test_对端没有能力位不发并出声(self):
        c = self.client(INFO)
        with mock.patch.object(c, "has_feature", return_value=False) as hf, \
                self.assertLogs("aiintegration.hsclient", level="WARNING") as logs:
            self.assertIsNone(c.source_identity_to_send())
        hf.assert_called_once_with(FEATURE_SOURCE_IDENTITY)
        self.assertTrue(any("1.9.515" in m for m in logs.output))

    def test_开关开且有能力位才发(self):
        c = self.client(INFO)
        with mock.patch.object(c, "has_feature", return_value=True):
            self.assertIs(c.source_identity_to_send(), INFO)
            ops = [x.op for x in c.snapshot_frames([row()])]
        self.assertEqual(ops[0], hs.EntityConfigPush.SOURCE_IDENTITY)


class TestServiceInfo(unittest.TestCase):
    def cfg(self, on):
        c = mock.Mock(spec=Config)
        c.source_identity = on
        c.source_name = "AI 集成服务(测试机)"
        return c

    def test_开关关着回None(self):
        self.assertIsNone(source_identity_info(self.cfg(False), domain_count=3))

    def test_内容照约定且不编commit(self):
        info = source_identity_info(self.cfg(True), domain_count=3)
        self.assertEqual(info.name, "AI 集成服务(测试机)")
        self.assertIn("3 个域", info.des)
        keys = dict(info.attrs)
        self.assertEqual(set(keys), {"hostName", "version", "app"})
        self.assertNotIn("commit", keys)
        self.assertEqual(keys["app"], "AIIntegration")


if __name__ == "__main__":
    unittest.main()
