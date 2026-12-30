"""绑定 —— 把域声明的**输入角色**对到**实际测点**上。

模块只说"我要一路叫 `x_acc` 的加速度"；**哪个设备的哪个点**是运维配的，不是模块写死的。
这一层就是那张对照表。

★角色对到的是 **globalId**：骨架从 hs 取数走的是**明文回环全量连接**，那条连接上一律用
  globalId（见 `hsclient` 模块头「两个 id 空间」）。写结论走另一条受限连接、用 localId，
  两者**不是同一个号，也不该互相换算着用**。

★**不做单位换算**。`InputSpec.unit` 只是绑定时给人核对的提示 ——
  换算错了比不换算更危险：不换算是"图形不对，一眼看得出"，换错了是"数值看着合理但全错"。

★**按字段绑定**（契约 1.11，定义文档 §10.3）：角色可以对到**结构值点的某个字段**上 ——
  `roles[角色]` 仍是那个点的 globalId，`fields[角色]` 是字段名。不在 `fields` 里 = 整点标量（原语义）。
  字段对不对（存在、数值标量、单位与物理量相符、同记录组同点）由 `structbind` 在存之前核，这一层只管形状。

★**按字段号绑定**（契约 1.20，`D-319`、`C-122`）：`field_numbers[角色]` 是字段号（= 实时库 `StructField.number`）。
  字段可以原地改名而号不变 ⇒ **有号以号为准**，`fields` 里的名字只作显示。
  1.20 之前存下的绑定只有名、没有号 ⇒ 照旧按名取（`field_roles` 两者都算）。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path

from . import dataorigin
from .domainrename import rename_in

logger = logging.getLogger(__name__)

#: 缺省节拍与窗口。标量域（如 v5 的 13 点）一分钟一帧足够；域可以在绑定里覆盖。
DEFAULT_INTERVAL_SEC = 60.0
DEFAULT_WINDOW_SEC = 60.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bindings (
    domain       TEXT NOT NULL,
    binding      TEXT NOT NULL,
    roles_json   TEXT NOT NULL,
    params_json  TEXT NOT NULL DEFAULT '{}',
    -- 这组点接的是仿真信号还是现场工况（契约 1.6）。老库由 _migrate 补列。
    data_origin  TEXT NOT NULL DEFAULT '',
    -- 角色 → 结构值点的字段名（契约 1.11）。老库由 _migrate 补列。
    fields_json  TEXT NOT NULL DEFAULT '{}',
    -- 角色 → 结构字段号（契约 1.20）。老库由 _migrate 补列。
    field_numbers_json TEXT NOT NULL DEFAULT '{}',
    -- 显示名、检测状态去抖时长（契约 1.15）。老库由 _migrate 补列。
    display_name        TEXT NOT NULL DEFAULT '',
    status_on_delay_sec INTEGER NOT NULL DEFAULT 0,
    interval_sec REAL NOT NULL,
    window_sec   REAL NOT NULL,
    enabled      INTEGER NOT NULL DEFAULT 1,
    updated_at   TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (domain, binding)
);
"""


@dataclass(frozen=True, slots=True)
class Binding:
    domain: str
    binding: str
    """被诊断对象的标识。骨架不解释它 —— 对人有意义就行（设备号/测点号/工位号）。"""

    roles: dict[str, int]
    """`InputSpec.role` → **globalId**。"""

    params: dict[str, str] = field(default_factory=dict)
    """被诊断对象的**台账参数**（`ParamSpec.key` → 取值字符串）。

    ★**骨架只搬运不解释**（照 hs 的 `GatewayIdentity.attrs`）：键名与取值由域自述，
      骨架不枚举、不校验语义 —— 否则"新增一个域只写一个 .py"当场不成立。
      校验归模块；**模块读不到就落坏质量码，不许替它猜**。
    """

    data_origin: str = ""
    """这组点接的是**仿真信号还是现场工况**（契约 1.6，AICloud `C-36 §4`）。

    `simulated` / `field` / 空（未声明）。取值与取最严规则见 `dataorigin` 模块头。

    ★**空 ≠ 现场**。它决定的是"这个绑定训出来的结论能不能用来说现场设备的话"，
      所以不知道的时候必须说不知道 —— 猜一个 `field` 会让仿真数据训出的模型
      在界面上看着像现场基线，而**从数值上看不出来**。
    """

    interval_sec: float = DEFAULT_INTERVAL_SEC
    window_sec: float = DEFAULT_WINDOW_SEC
    enabled: bool = True

    fields: dict[str, str] = field(default_factory=dict)
    """角色 → 结构值点的**字段名**（契约 1.11）。不在表里的角色 = 整点标量。"""

    display_name: str = ""
    """可读显示名（契约 1.15，`H-282 §5`）。**可改、不进三元组** —— 推实时库时只进 `Paras.Des`，
    点名仍是稳定键（实时库按点名精确查点，名字一改查询方就断）。空 = 不带说明。"""

    status_on_delay_sec: int = 0
    """检测状态报警的去抖时长（秒，契约 1.15，`C-67 §3.1`）。**0 = 不去抖**，不给缺省。"""

    field_numbers: dict[str, int] = field(default_factory=dict)
    """角色 → 结构**字段号**（契约 1.20）。有号以号为准；`fields` 里的名字只作显示。"""

    @property
    def field_roles(self) -> list[str]:
        """按字段绑定的角色（有名或有号），按出现先后。不在这里的角色 = 整点标量。"""
        return list(dict.fromkeys([*self.fields, *self.field_numbers]))

    def missing_required(self, required_roles: list[str]) -> list[str]:
        """声明里必填、而绑定里没给的那些角色。"""
        return [r for r in required_roles if r not in self.roles]


class BindingStore:
    """绑定表。与 `PointMap` 同库同规矩：sqlite3（标准库）、WAL、不图快牺牲一致性。"""

    def __init__(self, db_path: Path) -> None:
        self._path = Path(db_path)
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """老库补列。

        ★`CREATE TABLE IF NOT EXISTS` 对**已存在**的表一个字都不改 —— 新加的列不会自己长出来，
          而读的时候才炸（`no such column`），且是在现场、在半夜。这里显式补。
        """
        have = {r["name"] for r in self._conn.execute("PRAGMA table_info(bindings)")}
        if "params_json" not in have:
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}'")
            logger.info("绑定表已补列 params_json（老库升级）")
        if "data_origin" not in have:
            # ★补成空（未声明），**不猜 field** —— 空 ≠ 现场（契约 1.6 §1）。
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN data_origin TEXT NOT NULL DEFAULT ''")
            logger.info("绑定表已补列 data_origin（老库升级；老绑定一律未声明，不当现场）")
        if "fields_json" not in have:
            # 老绑定一律整点标量 —— 那正是它们存下时的意思。
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN fields_json TEXT NOT NULL DEFAULT '{}'")
            logger.info("绑定表已补列 fields_json（老库升级；老绑定一律整点标量）")
        if "field_numbers_json" not in have:
            # 补空 = 没有号、照旧按名取 —— 那正是 1.20 之前它们存下时的意思。
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN field_numbers_json TEXT NOT NULL DEFAULT '{}'")
            logger.info("绑定表已补列 field_numbers_json（老库升级；老的按字段绑定照旧按名取）")
        if "display_name" not in have:
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
            logger.info("绑定表已补列 display_name（老库升级；老绑定一律无显示名）")
        if "status_on_delay_sec" not in have:
            # 补 0 = 不去抖：1.15 之前根本没有报警，0 就是它们一直以来的样子，不是替谁选了时长。
            self._conn.execute(
                "ALTER TABLE bindings ADD COLUMN status_on_delay_sec INTEGER NOT NULL DEFAULT 0")
            logger.info("绑定表已补列 status_on_delay_sec（老库升级；老绑定一律不去抖）")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def rename_domain(self, old: str, new: str) -> int:
        """模块改了标识：本库存量改到新标识下（见 `domainrename`）。返回改了几行。"""
        with self._lock, self._conn:
            return rename_in(self._conn, old, new)

    def put(self, b: Binding, *, allow_no_roles: bool = False) -> None:
        """存绑定。

        `allow_no_roles`：该域**根本没有测点类输入**（纯图片、事件驱动）时由调用方置真。
        ★这一层不知道域的声明，所以由知道的那层（api）决定 —— 不在这里放宽成"空也行"，
          否则测点域少绑一个角色都没人拦。
        """
        if not b.roles and not allow_no_roles:
            # 一个角色都没绑的绑定不是"待完善"，是"取不到任何数据" —— 存下来只会让
            # 调度器每个周期空转一次并报一次坏值。宁可现在就拒。
            raise ValueError(f"绑定 {b.domain}/{b.binding} 一个角色都没有")
        for role, gid in b.roles.items():
            if not isinstance(gid, int) or gid <= 0:
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的角色 {role} 指向非法 globalId {gid!r}"
                    "（0 = hs 尚未分配映射；**绝不能拿 0 去查**，那会静默查到别人的点）"
                )
        for role, fname in b.fields.items():
            if role not in b.roles:
                # 有字段没有点 = 不知道去哪个点上取这个字段。
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的角色 {role} 指定了字段 {fname!r}，却没绑点")
            if not isinstance(fname, str) or not fname:
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的角色 {role} 字段名为空"
                    "（整点标量请不要放进 fields，空串不等于「不按字段」）")
        for role, num in b.field_numbers.items():
            if role not in b.roles:
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的角色 {role} 指定了字段号 {num!r}，却没绑点")
            if isinstance(num, bool) or not isinstance(num, int) or num <= 0:
                # 0 = proto3 缺省、即「没填」；当成号存下，取数时就会去找一个不存在的字段。
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的角色 {role} 字段号 {num!r} 非法（须为正整数）")
        delay = b.status_on_delay_sec
        if isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay <= 0xFFFFFFFF:
            # 上界是实时库 `OnDelaySec` 的 uint32；负数或越界传过去会被截成别的数，且不报错。
            raise ValueError(
                f"绑定 {b.domain}/{b.binding} 的去抖时长 {delay!r} 非法（须为 0~4294967295 的整数秒）")
        if not isinstance(b.display_name, str):
            raise ValueError(f"绑定 {b.domain}/{b.binding} 的显示名须为字符串")
        for k, v in b.params.items():
            # 只管形状（键非空、值是字符串），**语义一律不碰** —— 那是域的事。
            if not k or not isinstance(k, str):
                raise ValueError(f"绑定 {b.domain}/{b.binding} 的台账参数键非法 {k!r}")
            if not isinstance(v, str):
                raise ValueError(
                    f"绑定 {b.domain}/{b.binding} 的台账参数 {k} 取值必须是字符串，"
                    f"收到 {type(v).__name__}（契约里 params 是 map<string,string>）")
        with self._lock:
            self._conn.execute(
                "INSERT INTO bindings(domain,binding,roles_json,params_json,data_origin,"
                "interval_sec,window_sec,enabled,fields_json,display_name,status_on_delay_sec,"
                "field_numbers_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(domain,binding) DO UPDATE SET "
                "roles_json=excluded.roles_json, params_json=excluded.params_json, "
                "fields_json=excluded.fields_json, field_numbers_json=excluded.field_numbers_json, "
                "data_origin=excluded.data_origin, interval_sec=excluded.interval_sec, "
                "window_sec=excluded.window_sec, enabled=excluded.enabled, "
                "display_name=excluded.display_name, "
                "status_on_delay_sec=excluded.status_on_delay_sec, "
                "updated_at=datetime('now')",
                (b.domain, b.binding, json.dumps(b.roles, ensure_ascii=False),
                 json.dumps(b.params, ensure_ascii=False), dataorigin.normalize(b.data_origin),
                 float(b.interval_sec), float(b.window_sec), 1 if b.enabled else 0,
                 json.dumps(b.fields, ensure_ascii=False), b.display_name.strip(),
                 b.status_on_delay_sec, json.dumps(b.field_numbers)),
            )
            self._conn.commit()

    def get(self, domain: str, binding: str) -> Binding | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bindings WHERE domain=? AND binding=?",
                (domain, binding)).fetchone()
        return None if row is None else _to_binding(row)

    def list(self, domain: str | None = None, *, only_enabled: bool = False) -> list[Binding]:
        sql = "SELECT * FROM bindings"
        args: list = []
        where = []
        if domain:
            where.append("domain=?")
            args.append(domain)
        if only_enabled:
            where.append("enabled=1")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY domain, binding"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [_to_binding(r) for r in rows]

    def delete(self, domain: str, binding: str) -> bool:
        """删绑定 —— **只停止取数与推理，不删已经写进实时库的结论点**。

        ★两件事分开：绑定是"要不要继续算"，结论点是"算过的历史"。
          删绑定顺手删点，就把历史一起抹了，而那是用户唯一能回看的东西。
          点的去留另有出口（且要走确认），不在这里顺带做。
        """
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM bindings WHERE domain=? AND binding=?", (domain, binding))
            self._conn.commit()
        return cur.rowcount > 0


def _to_binding(row: sqlite3.Row) -> Binding:
    return Binding(
        domain=row["domain"],
        binding=row["binding"],
        roles={k: int(v) for k, v in json.loads(row["roles_json"]).items()},
        params={k: str(v) for k, v in json.loads(row["params_json"] or "{}").items()},
        data_origin=row["data_origin"] or "",
        interval_sec=float(row["interval_sec"]),
        window_sec=float(row["window_sec"]),
        enabled=bool(row["enabled"]),
        fields={k: str(v) for k, v in json.loads(row["fields_json"] or "{}").items()},
        display_name=row["display_name"] or "",
        status_on_delay_sec=int(row["status_on_delay_sec"] or 0),
        field_numbers={k: int(v) for k, v in json.loads(row["field_numbers_json"] or "{}").items()},
    )
