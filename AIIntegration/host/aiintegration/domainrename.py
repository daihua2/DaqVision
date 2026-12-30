"""模块改标识时，把本机已存的数据就地改过来。

模块标识（`Domain.key`）是点表、绑定、工作台三个库的主键之一。模块换了标识而库里还是旧的，
结果是绑定找不到模块、结论点重新分号 —— 老点变孤儿，历史从此接不上。

做法：模块用 `former_keys` 声明自己以前叫什么，服务启动时（调度开始之前）把旧标识的行改成新标识。
**localId 一个都不动**，只改标识与点名前缀，所以实时库里还是同一批点。改过的再启动不会再改。
工件文件不搬：`artifacts.path` 存的是相对路径，仍指着原来那个目录。
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Iterable

logger = logging.getLogger(__name__)


class DomainRenameError(RuntimeError):
    """新旧两个标识下都有数据，合并会丢一边 —— 由人处理，不替人选。"""


def rename_in(conn: sqlite3.Connection, old: str, new: str) -> int:
    """把这个库里**所有带 `domain` 列的表**中的 `old` 改成 `new`，返回改了几行。不提交，由调用方提交或回滚。

    ★按表结构找、不列表名：以后新加的表自动算进来，不会漏。
    """
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    tables = [t for t in tables
              if any(c[1] == "domain" for c in conn.execute(f'PRAGMA table_info("{t}")'))]

    def count(table: str, key: str) -> int:
        return int(conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE domain=?', (key,)).fetchone()[0])

    moving = [t for t in tables if count(t, old)]
    clash = [t for t in moving if count(t, new)]
    if clash:
        raise DomainRenameError(
            f"模块 {old} 已改名为 {new}，但表 {'、'.join(clash)} 里两个名字下都有数据，不能自动合并，请人工处理")
    return sum(conn.execute(f'UPDATE "{t}" SET domain=? WHERE domain=?', (new, old)).rowcount
               for t in moving)


def rename_stores(stores: Iterable, pairs: Iterable[tuple[str, str]]) -> None:
    """对每个库逐对改名。每个库各自一个事务；中途断了，下次启动接着改没改完的库。"""
    stores = list(stores)
    for old, new in pairs:
        n = sum(s.rename_domain(old, new) for s in stores)
        if n:
            logger.warning("模块 %s 已改名为 %s：本机存量 %d 行已改过来，结论点号不变", old, new, n)
