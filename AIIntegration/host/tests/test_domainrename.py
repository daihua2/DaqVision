"""模块改标识：存量就地改过来，**结论点号一个都不变**；改过的再改是空操作；两边都有数据就拒，不合并。"""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiintegration.bindings import Binding, BindingStore
from aiintegration.domainrename import DomainRenameError, rename_stores
from aiintegration.domains import discover
from aiintegration.pointmap import PointMap, default_point_name
from aiintegration.workbench import Workbench

T = datetime(2026, 12, 26, tzinfo=timezone.utc)
DOMAINS = Path(__file__).resolve().parents[2] / "domains"


class TestDomainRename(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        d = Path(self._tmp.name)
        self.points, self.bindings, self.wb = PointMap(d / "p.db"), BindingStore(d / "b.db"), Workbench(d / "w.db")
        self.stores = (self.points, self.bindings, self.wb)

    def tearDown(self):
        for s in self.stores:
            s.close()
        self._tmp.cleanup()

    def ensure(self, domain, binding="dev1", key="status"):
        return self.points.ensure(domain, binding, key, name=default_point_name(domain, binding, key),
                                  unit="", value_type="string")

    def names(self):
        return {r["name"] for r in self.points._conn.execute("SELECT name FROM points")}

    def test_点号和上级号不变_点名换前缀(self):
        old = self.ensure("press_health")
        self.ensure("press_health", "dev2")
        self.points.retire("press_health", "dev2")
        other = self.ensure("press_health_x")  # 前缀相近的别的模块不受影响
        rename_stores(self.stores, [("press_health", "press_prediction")])
        self.assertEqual(self.names(), {"AI.press_prediction.dev1.status", "AI.press_prediction.dev2.status",
                                        "AI.press_health_x.dev1.status"})
        new = self.ensure("press_prediction")
        self.assertEqual((new.local_id, new.binding_entity_id, new.domain_entity_id),
                         (old.local_id, old.binding_entity_id, old.domain_entity_id))
        self.assertEqual(self.ensure("press_health_x").local_id, other.local_id)

    def test_绑定与工作台一起改(self):
        self.bindings.put(Binding("vibration", "dev1", {"x": 1}))
        ds = self.wb.put_dataset(domain="vibration", name="集")
        self.wb.put_annotation(domain="vibration", binding="dev1", t_from=T, t_to=T + timedelta(minutes=5), label="正常")
        rename_stores(self.stores, [("vibration", "vibration_prediction")])
        self.assertIsNone(self.bindings.get("vibration", "dev1"))
        self.assertEqual(self.bindings.get("vibration_prediction", "dev1").roles, {"x": 1})
        for t in ("datasets", "annotations"):
            self.assertEqual([r[0] for r in self.wb._conn.execute(f"SELECT DISTINCT domain FROM {t}")],
                             ["vibration_prediction"], (t, ds))

    def test_再改一次是空操作(self):
        self.ensure("vfd_health")
        pairs = [("vfd_health", "vfd_prediction")]
        rename_stores(self.stores, pairs)
        self.assertEqual([s.rename_domain(*pairs[0]) for s in self.stores], [0, 0, 0])

    def test_两个名字下都有数据就拒且一行不动(self):
        self.ensure("vfd_health")
        self.ensure("vfd_prediction")
        with self.assertRaises(DomainRenameError):
            self.points.rename_domain("vfd_health", "vfd_prediction")
        self.assertEqual(self.names(), {"AI.vfd_health.dev1.status", "AI.vfd_prediction.dev1.status"})

    def test_在用模块的旧标识不与任何现用标识相同(self):
        loaded, _ = discover(DOMAINS)
        keys = [d.key for d in loaded]
        former = [k for d in loaded for k in d.instance.former_keys]
        self.assertFalse(set(keys) & set(former))
        self.assertEqual(len(former), len(set(former)))
        self.assertIn("vibration", former)


if __name__ == "__main__":
    unittest.main()
