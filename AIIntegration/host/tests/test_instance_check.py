"""读写两口是不是同一台实时库（AICloud `C-205 §3.1`）与 `GetInfo` / `/health` 的 irtdb 几格（契约 1.21，`§3.2`）。

由来：平台接多台实时库实例，各实例点号会重号。读口配到 A、写口配到 B 时，输入取自 A、结论写进 B，
两边**都不报错**，平台还会按结论点所在的实例认错归属。⇒ 两口各 Ping 一次比 `instanceId`，不同就停。

钉这几条：
  · 两边都报得出且不同 ⇒ 取数、写结论都不做（闸在取通道那一步），原话进 problem；
  · 任一边没有 `ping-instance-id` 能力位（老引擎）⇒ 不判，照旧运行；
  · Ping 不通 ⇒ 不判（真正的调用自会失败、走退避），只把原话记下；
  · Ping 本身不过闸 —— 错配时探活与能力位照样答得上；
  · 结果有缓存，`force` 才现场重核；错配消失后恢复。

★`HsClient` 用真的，只把两条原始通道与 `_unary` 换成假的：闸、缓存、比对都是真代码在跑。
"""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from aiintegration.hsproto import daqcontract_pb2 as daq
from aiintegration.hsproto import historystore_pb2 as hs
from aiintegration.quality import Quality
from aiintegration.types import Finding

READ, WRITE = "127.0.0.1:5400", "10.0.0.2:5410"
FEAT = "ping-instance-id"


class FakeHs:
    """两条通道各自一台"实时库"：Ping 按通道回各自的 instanceId 与能力位，其它调用记下来。"""

    def __init__(self, read=("inst-A", [FEAT]), write=("inst-A", [FEAT])):
        self.peers = {"R": read, "W": write}
        self.down: set[str] = set()
        self.pings = {"R": 0, "W": 0}
        self.calls: list[tuple[str, str]] = []

    def unary(self, ch, method, req, resp_cls, timeout=15.0):
        if method == "Ping":
            self.pings[ch] += 1
            if ch in self.down:
                raise RuntimeError("连不上")
            iid, feats = self.peers[ch]
            return hs.PingRes(instanceId=iid, features=list(feats))
        self.calls.append((ch, method))
        if method == "PostVQT":
            return daq.Status(Code=1)
        if method == "QueryHistory":
            return hs.VQTArrayRes()
        raise AssertionError(f"没料到的调用 {method}")


def _client(fake: FakeHs, *, write=True):
    from aiintegration.hsclient import HsClient, HsConfig
    cfg = (HsConfig(read_addr=READ, write_addr=WRITE, ca_file="ca", cert_file="c", key_file="k")
           if write else HsConfig(read_addr=READ, write_addr=""))
    c = HsClient(cfg)
    c._open_read = lambda: "R"
    c._open_write = lambda: "W"
    c._unary = fake.unary
    return c


def _finding():
    return Finding(key="status", value="正常", quality=Quality.OK, t=datetime(2026, 12, 10, tzinfo=timezone.utc))


class TestInstanceCheck(unittest.TestCase):

    def test_同一台_放行且报出读口实例(self):
        f = FakeHs()
        c = _client(f)
        chk = c.instance_check()
        self.assertFalse(chk.mismatch)
        self.assertEqual(chk.problem, "")
        self.assertEqual(chk.read_instance, "inst-A")
        c.post_vqt([(1, _finding())])
        self.assertIn(("W", "PostVQT"), f.calls)

    def test_不是同一台_不写结论也不取数_原话点名两口(self):
        from aiintegration.hsclient import InstanceMismatch
        f = FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT]))
        c = _client(f)
        with self.assertLogs("aiintegration.hsclient", level="WARNING") as logs:
            chk = c.instance_check()
        self.assertTrue(chk.mismatch)
        for needle in (READ, WRITE, "不是同一台实时库", "inst-A", "inst-B"):
            self.assertIn(needle, chk.problem)
        self.assertTrue(any("不是同一台实时库" in m for m in logs.output))
        with self.assertRaises(InstanceMismatch):
            c.post_vqt([(1, _finding())])
        with self.assertRaises(InstanceMismatch):
            c._read_channel()
        self.assertEqual(f.calls, [], "错配时一笔都不该发出去")

    def test_错配时探活与能力位照样答得上(self):
        f = FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT]))
        c = _client(f)
        self.assertTrue(c.instance_check().mismatch)
        self.assertEqual(c.instance_id(), "inst-B")
        self.assertIn(FEAT, c.features())

    def test_任一边老引擎_不判照旧运行(self):
        """没有能力位的那一边回的 instanceId 不作数 —— 哪怕它碰巧有值、且与另一边不同。"""
        for read, write in ((("inst-A", []), ("inst-B", [FEAT])),
                            (("inst-A", [FEAT]), ("inst-B", [])),
                            (("", []), ("", []))):
            with self.subTest(read=read, write=write):
                f = FakeHs(read=read, write=write)
                c = _client(f)
                chk = c.instance_check()
                self.assertFalse(chk.mismatch)
                self.assertEqual(chk.problem, "")
                c.post_vqt([(1, _finding())])
                self.assertIn(("W", "PostVQT"), f.calls)

    def test_读口老引擎时不报实例标识(self):
        c = _client(FakeHs(read=("inst-A", []), write=("inst-A", [FEAT])))
        self.assertEqual(c.instance_check().read_instance, "", "没有能力位就别报 —— 平台会拿它认归属")

    def test_Ping不通_不判只记原话(self):
        for side, addr in (("R", READ), ("W", WRITE)):
            with self.subTest(side=side):
                f = FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT]))
                f.down.add(side)
                c = _client(f)
                chk = c.instance_check()
                self.assertFalse(chk.mismatch, "问不到 ≠ 错配")
                self.assertIn(addr, chk.problem)
                self.assertIn("Ping 不通", chk.problem)

    def test_缓存_期内不重Ping_force现场重核并恢复(self):
        f = FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT]))
        c = _client(f)
        self.assertTrue(c.instance_check().mismatch)
        n = dict(f.pings)
        c.instance_check()
        c.instance_check()
        self.assertEqual(f.pings, n, "有效期内不该再 Ping")
        f.peers["W"] = ("inst-A", [FEAT])          # 写口改回同一台
        with self.assertLogs("aiintegration.hsclient", level="WARNING") as logs:
            chk = c.instance_check(force=True)
        self.assertFalse(chk.mismatch)
        self.assertTrue(any("恢复" in m for m in logs.output))
        c.post_vqt([(1, _finding())])
        self.assertIn(("W", "PostVQT"), f.calls)

    def test_只读运行_只核读口(self):
        f = FakeHs()
        c = _client(f, write=False)
        chk = c.instance_check()
        self.assertEqual(chk.read_instance, "inst-A")
        self.assertFalse(chk.mismatch)
        self.assertEqual(f.pings["W"], 0)
        self.assertEqual(c.write_addr, "")
        self.assertEqual(c.read_addr, READ)


class TestSchedulerStops(unittest.TestCase):
    """调度：错配那一拍不取数、不写结论、不落锚点；日志说"停算"，不说"实时库不可用"。"""

    def test_错配那一拍什么都不发(self):
        from aiintegration.bindings import Binding
        from aiintegration.fetch import Fetcher
        from aiintegration.hsclient import InstanceMismatch
        from aiintegration.scheduler import Scheduler

        f = FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT]))
        c = _client(f)
        dom = type("D", (), {"declaration": type("Decl", (), {"inputs": (), "outputs": ()})()})()
        s = Scheduler(client=c, fetcher=Fetcher(c), domains={"vib": dom},
                      bindings=None, points=None)
        b = Binding(domain="vib", binding="dev1", roles={"x_vel": 101},
                    interval_sec=60, window_sec=60, enabled=True)
        with self.assertRaises(InstanceMismatch):
            s.run_once(b, datetime(2026, 12, 10, tzinfo=timezone.utc))
        self.assertEqual(f.calls, [])

    def test_降级日志说停算(self):
        from aiintegration.hsclient import InstanceMismatch
        c = _client(FakeHs())
        with self.assertLogs("aiintegration.hsclient", level="WARNING") as logs:
            c.log_degraded("调度 vib/dev1", InstanceMismatch("读口 … 和写口 … 不是同一台实时库"))
        self.assertTrue(any("停算" in m for m in logs.output))
        self.assertFalse(any("实时库不可用" in m for m in logs.output),
                         "两口都通、只是连到两台库上 —— 说成不可用，现场会去查网络")


class TestInfoAndHealth(unittest.TestCase):
    """`GetInfo` 的 irtdb_*（契约 1.21）与 `/health` 的 irtdb 取的是同一份核对。"""

    def _svc(self, c):
        from aiintegration.api import ApiService
        from aiintegration.logstore import LogStore
        return ApiService(guid="11111111-2222-3333-4444-555555555555", version="0.1.0",
                          logstore=LogStore(capacity=10), domains={}, bindings=None, hs_client=c)

    def test_GetInfo_同一台(self):
        from aiintegration.apiproto import aiintegration_pb2 as pb
        r = self._svc(_client(FakeHs())).GetInfo(pb.InfoRequest(), None)
        self.assertEqual(r.proto_version, "1.21")
        self.assertEqual((r.irtdb_read_addr, r.irtdb_write_addr, r.irtdb_instance_id, r.irtdb_problem),
                         (READ, WRITE, "inst-A", ""))

    def test_GetInfo_错配给原话(self):
        from aiintegration.apiproto import aiintegration_pb2 as pb
        c = _client(FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT])))
        with self.assertLogs("aiintegration.hsclient", level="WARNING"):
            r = self._svc(c).GetInfo(pb.InfoRequest(), None)
        self.assertEqual(r.irtdb_instance_id, "inst-A")
        self.assertIn("不是同一台实时库", r.irtdb_problem)

    def test_GetInfo_只读时写口为空(self):
        from aiintegration.apiproto import aiintegration_pb2 as pb
        r = self._svc(_client(FakeHs(), write=False)).GetInfo(pb.InfoRequest(), None)
        self.assertEqual(r.irtdb_write_addr, "")
        self.assertEqual(r.irtdb_instance_id, "inst-A")

    def test_GetInfo_没接实时库_四格都空(self):
        from aiintegration.apiproto import aiintegration_pb2 as pb
        r = self._svc(None).GetInfo(pb.InfoRequest(), None)
        self.assertEqual((r.irtdb_read_addr, r.irtdb_write_addr, r.irtdb_instance_id, r.irtdb_problem),
                         ("", "", "", ""))

    def test_health_irtdb一格(self):
        from aiintegration.httpapi import _irtdb_state
        c = _client(FakeHs(read=("inst-A", [FEAT]), write=("inst-B", [FEAT])))
        with self.assertLogs("aiintegration.hsclient", level="WARNING"):
            st = _irtdb_state({"hs_client": c})
        self.assertEqual((st["readAddr"], st["writeAddr"], st["instanceId"]), (READ, WRITE, "inst-A"))
        self.assertIn("不是同一台实时库", st["problem"])
        self.assertIsNone(_irtdb_state({"hs_client": None}))


if __name__ == "__main__":
    unittest.main()
