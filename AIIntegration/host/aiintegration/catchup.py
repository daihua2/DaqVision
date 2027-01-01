"""停机补算 —— 实时库（或本服务）停过，漏掉的节拍在恢复后按历史补算（AICloud docs/91C §11）。

由来：调度只跑「当前这一拍」。实时库一停，那段的节拍整拍跳过（不落锚点），恢复后从眼前接着跑，
中间那段结论永远是空的 —— 可输入并没丢：网关自己缓存着，恢复后会补传进来。

怎么补：

  · **先等输入补齐**：隔一会儿数一次空档里的样本，连着几次不再增加、且按窗分段每段都有才算（网关是陆续补传的）；
    有段是空的就多等一阵 —— ★不能只看「有没有样本」：空档两头常有几条，中间一条都没有（2026-12-31 现场因此漏补）；
  · **没有跨帧状态的域**：实时照跑，补算放到单独一个线程里做；
  · **有跨帧状态的域**（`stateful`）：先停着这条绑定的实时，按时间先后把漏的节拍依次算完、再接着跑。
    ★不能倒过来：状态是往后累加的，乱序或算两遍都会多计（压机件数、按天统计）；
  · **那一拍的窗里一个样本都没有就跳过**，不拿空帧硬算；没有跨帧状态的过后再看两次，样本多了就把跳过的补上
    （有跨帧状态的回不了头：状态已经往后走了）；
  · **没写完的存在工作台库里**，本服务重启后接着做；
  · **那一拍之后才启用的工件不拿来补它**：新基线算旧数据，出来的是另一件事；
  · **只补空档**：写走 `PostHistoryBackfill`，已有值的时刻实时库自己跳过，也不进报警。

实时库没有这个能力位（`history-backfill`）就不补，行为同以前。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Callable

from .bindings import Binding
from .quality import Quality
from .types import Finding

logger = logging.getLogger(__name__)

FEATURE = "history-backfill"

#: 最多往回补多久、最多补几拍（多出来的只补最近的）。
MAX_SPAN = timedelta(days=7)
MAX_TICKS = 5000
#: 多久数一次样本；连着几次没增加算补齐；有段是空的时至少等多久；最多等多久。
POLL_SEC = 10.0
STABLE_POLLS = 2
EMPTY_WAIT_SEC = 120.0
MAX_WAIT_SEC = 600.0
#: 判补齐时最多把空档分成几段。
MAX_PARTS = 200
#: 有跨帧状态的域停着实时最多等多久。★要小于实时库判来源失联的 300 秒。
HOLD_MAX_WAIT_SEC = 240.0
#: 恢复后第一个实时结论写进去之后过多久再补写：实时库只收不晚于该点最新样本的。
WRITE_AFTER_SEC = 5.0
#: 晚于最新样本、暂时收不了的隔多久再写。
LATE_RETRY_SEC = (30.0, 120.0, 600.0, 3600.0)
#: 没有样本而跳过的拍，写完后隔多久再看一次（只有样本比当时多了才重算）。
RECHECK_SEC = (600.0, 3600.0)
#: 停着补算时最多追几轮（算得比节拍还慢的绑定追不上眼前，剩下的不补）。
MAX_ROUNDS = 20
#: 实时库又断了的隔多久再来。
RETRY_SEC = 30.0
#: 一批补写多少条。
WRITE_BATCH = 2000

Items = list[tuple[int, Finding]]


@dataclass(slots=True)
class Gap:
    """一条绑定漏掉的节拍：`first`～`last`（含两端），都是整节拍。"""

    first: datetime
    last: datetime

    def ticks(self, interval_sec: float) -> list[datetime]:
        n = int(round((self.last - self.first).total_seconds() / interval_sec)) + 1
        return [self.first + timedelta(seconds=interval_sec * i) for i in range(max(0, n - MAX_TICKS), n)]


def missed(last: datetime | None, tick: datetime, interval_sec: float) -> Gap | None:
    """上次算到 `last`、现在轮到 `tick`，中间漏了哪些；没漏回 None。"""
    if last is None:
        return None
    step = timedelta(seconds=interval_sec)
    first = max(last + step, tick - MAX_SPAN)
    # 起点挪过之后仍要落在整节拍上
    first = tick - step * int((tick - first).total_seconds() // interval_sec)
    return Gap(first, tick - step) if first < tick else None


def created_after(artifacts: dict, tick: datetime) -> bool:
    """用到的工件里有没有这一拍之后才做出来的（停机期间重采了基线、换了模型）。"""
    for a in artifacts.values():
        try:
            t = datetime.fromisoformat(a.created_at)
        except (AttributeError, TypeError, ValueError):
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)      # sqlite 的 datetime('now') 是 UTC
        if t > tick:
            return True
    return False


@dataclass(slots=True)
class _Job:
    b: Binding
    gap: Gap
    reason: str
    items: "Items | None" = None        # None = 还没算
    due: float = 0.0
    born: float = 0.0
    count: int = -1
    stable: int = 0
    tries: int = 0
    rows: list[int] = field(default_factory=list)           # 库里对应的行，做完删掉
    skipped: list[datetime] = field(default_factory=list)   # 没有样本而跳过的拍
    rechecks: int = 0


def _dump(items: "Items") -> list:
    return [[lid, f.key, f.value, f.quality.value, round(f.t.timestamp() * 1e6)] for lid, f in items]


def _load(rows: list) -> "Items":
    return [(lid, Finding(key, value, Quality(q), datetime.fromtimestamp(us / 1e6, tz=timezone.utc)))
            for lid, key, value, q, us in rows]


class CatchUp:
    """补算的执行者。`compute(绑定, 节拍)` 由调度给：算一拍、回要写的结论；该跳过时回 None。"""

    def __init__(self, *, client, fetcher, compute: Callable[[Binding, datetime], "Items | None"],
                 stop: threading.Event, store=None) -> None:
        self._client = client
        self._fetcher = fetcher
        self._compute = compute
        self._stop = stop
        self._store = store
        self._lock = threading.Lock()
        self._jobs: list[_Job] = []
        self._thread: threading.Thread | None = None
        #: 最近一次问到的答案（写失败那一刻实时库多半已经断了，问不到）。
        self.known_supported = False

    def supported(self) -> bool:
        self.known_supported = self._client.has_feature(FEATURE)
        return self.known_supported

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ── 有跨帧状态：在绑定自己的线程里、实时之前 ──────────────────────────
    def run_held(self, b: Binding, gap: Gap, now_tick: Callable[[], datetime],
                 done: Callable[[datetime], None]) -> None:
        """等输入补齐、依次算到眼前。每算完一拍调一次 `done(节拍)`。

        ★半路取数失败就抛（调用方退避后重来）：算过的拍已经记在 `done` 里，重来从断的那一拍接着算，不会多计。
        """
        job = _Job(b, gap, "", born=time.monotonic())
        while not self._settled(job, HOLD_MAX_WAIT_SEC):
            if self._stop.wait(POLL_SEC):
                return
        items: Items = []
        rows: list[int] = []

        def one(tick: datetime, got: "Items | None") -> None:
            # ★先存结论、再记「这一拍算过」：倒过来，中间停了服务，这一拍就再也不会补。
            if got:
                rows.extend(self._keep(b, Gap(tick, tick), got))
            done(tick)

        cur: Gap | None = gap
        try:
            for _ in range(MAX_ROUNDS):
                if cur is None or self._stop.is_set():
                    return
                self._replay(b, cur, cur.ticks(b.interval_sec), items, one)
                cur = missed(cur.last, now_tick(), b.interval_sec)      # 等和算的这一会儿又到了几拍
        finally:
            self._write_later(b, items, gap, rows)

    # ── 后台 ──────────────────────────────────────────────────────────────
    def submit(self, b: Binding, gap: Gap) -> None:
        """无跨帧状态的：后台等输入补齐再算、再写。"""
        self._add(_Job(b, gap, "停机补算", born=time.monotonic(), rows=self._keep(b, gap, None)))

    def write_later(self, b: Binding, items: Items, gap: Gap) -> None:
        """算好了、等实时库收得下再写。"""
        if items:
            self._write_later(b, items, gap, self._keep(b, gap, items))

    def _write_later(self, b: Binding, items: Items, gap: Gap, rows: list[int]) -> None:
        if items:
            self._add(_Job(b, gap, "停机补算", items=items, due=time.monotonic() + WRITE_AFTER_SEC,
                           born=time.monotonic(), rows=rows))

    # ── 存库 ──────────────────────────────────────────────────────────────
    def _keep(self, b: Binding, gap: Gap, items: "Items | None") -> list[int]:
        """存一笔。存不下只影响重启之后，不挡补算。"""
        if self._store is None:
            return []
        try:
            return [self._store.put_backfill(b.domain, b.binding, gap.first, gap.last, b.interval_sec,
                                             None if items is None else _dump(items))]
        except Exception as exc:  # noqa: BLE001
            logger.warning("停机补算没存下（重启后这段不补）：%s/%s：%s", b.domain, b.binding, exc)
            return []

    def _forget(self, rows: list[int]) -> None:
        if self._store is not None and rows:
            try:
                self._store.drop_backfill(rows)
            except Exception as exc:  # noqa: BLE001 —— 留着也只是重启后再写一遍，已有的实时库会跳过
                logger.warning("停机补算的记录没删掉：%s", exc)

    def restore(self, binding_of: "Callable[[str, str], Binding | None]") -> None:
        """服务刚起来：上次没写完的接着做。绑定已删 / 停用的丢掉。"""
        if self._store is None:
            return
        try:
            saved = self._store.list_backfill()
        except Exception as exc:  # noqa: BLE001 —— 读不出来不该挡住启动
            logger.warning("上次没写完的停机补算读不出来：%s", exc)
            return
        ready: dict[tuple[str, str], _Job] = {}
        now, n = time.monotonic(), 0
        for rid, domain, name, first, last, interval, rows in saved:
            b = binding_of(domain, name)
            if b is None or not b.enabled:
                self._forget([rid])
                continue
            n += 1
            if rows is None:
                # 节拍仍按当时的：换了节拍就对不上漏掉的那几拍了
                self._add(_Job(replace(b, interval_sec=interval), Gap(first, last), "停机补算", born=now, rows=[rid]))
                continue
            j = ready.get((domain, name))
            if j is None:
                j = ready[(domain, name)] = _Job(b, Gap(first, last), "停机补算", items=[],
                                                 due=now + WRITE_AFTER_SEC, born=now)
            j.items += _load(rows)
            j.rows.append(rid)
            j.gap = Gap(min(j.gap.first, first), max(j.gap.last, last))
        for j in ready.values():
            self._add(j)
        if n:
            logger.info("上次没写完的停机补算接着做：%d 笔", n)

    def _add(self, job: _Job) -> None:
        with self._lock:
            self._jobs.append(job)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="catchup", daemon=True)
                self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self.step(time.monotonic())

    def step(self, now: float) -> None:
        """把到点的各笔往前推一步。"""
        with self._lock:
            due = [j for j in self._jobs if j.due <= now]
        for j in due:
            if self._stop.is_set():
                return
            try:
                finished = self._advance(j, now)
            except Exception as exc:  # noqa: BLE001 —— 实时库又断了：等它回来，补算不成不影响实时
                j.due, j.stable = now + RETRY_SEC, 0
                finished = now - j.born > MAX_SPAN.total_seconds()
                logger.info("停机补算先放一放（%.0f 秒后再来）：%s/%s：%s", RETRY_SEC, j.b.domain, j.b.binding, exc)
            if finished:
                with self._lock:
                    self._jobs.remove(j)
                self._forget(j.rows)

    def _advance(self, j: _Job, now: float) -> bool:
        if j.items is None:
            if j.rechecks:
                n, _ = self._count(j)
                if n <= j.count:
                    return self._recheck_later(j, now)
                ticks = j.skipped
            elif not self._settled(j, MAX_WAIT_SEC):
                j.due = now + POLL_SEC
                return False
            else:
                n = j.count
                ticks = j.gap.ticks(j.b.interval_sec)
            items: Items = []
            skipped: list[datetime] = []
            self._replay(j.b, j.gap, ticks, items, lambda t, got: skipped.append(t) if got is None else None)
            if self._stop.is_set():
                return False                    # 半路停服务：库里那笔留着，重启后重算
            j.items, j.skipped, j.count = items, skipped, n      # 都算完才认下这个数：半路断了下次还要重算
        return self._write(j, now) and self._recheck_later(j, now)

    def _recheck_later(self, j: _Job, now: float) -> bool:
        """写完了：还有没样本而跳过的拍，就过会儿再看；看够次数回 True（做完了）。"""
        if not j.skipped or j.rechecks >= len(RECHECK_SEC):
            return True
        j.items, j.tries, j.due = None, 0, now + RECHECK_SEC[j.rechecks]
        j.rechecks += 1
        return False

    # ── 步骤 ──────────────────────────────────────────────────────────────
    def _settled(self, j: _Job, max_wait: float) -> bool:
        """数一次空档里的输入样本；补齐了（连着几次没增加，且没有空段或已等够）回 True。"""
        n, full = self._count(j)
        j.stable = j.stable + 1 if n == j.count else 0
        j.count = n
        waited = time.monotonic() - j.born
        return waited >= max_wait or j.stable >= STABLE_POLLS and (full or waited >= EMPTY_WAIT_SEC)

    def _count(self, j: _Job) -> tuple[int, bool]:
        """(样本总数, 是不是每段都有)。一段至少一窗长：采得慢的点本来就不是每拍都有。"""
        start = j.gap.first - timedelta(seconds=j.b.interval_sec)
        step = max(j.b.interval_sec, j.b.window_sec, (j.gap.last - start).total_seconds() / MAX_PARTS)
        return self._fetcher.count(j.b, start, j.gap.last, step)

    def _replay(self, b: Binding, gap: Gap, ticks: list[datetime], out: Items,
                done: "Callable[[datetime, Items | None], None]") -> None:
        ran = skipped = 0
        for tick in ticks:
            if self._stop.is_set():
                return
            items = self._compute(b, tick)
            done(tick, items)
            if items is None:
                skipped += 1
            else:
                ran += 1
                out.extend(items)
        logger.info("停机补算：%s/%s 的 %s～%s，算了 %d 拍，没有数据或工件是后来的跳过 %d 拍", b.domain, b.binding,
                    gap.first.isoformat(), gap.last.isoformat(), ran, skipped)

    def _write(self, j: _Job, now: float) -> bool:
        acc = skip = late = 0
        why = f"AI {j.reason} {j.b.domain}/{j.b.binding} {j.gap.first.isoformat()}~{j.gap.last.isoformat()}"
        for i in range(0, len(j.items), WRITE_BATCH):
            a, s, t = self._client.post_backfill(j.items[i:i + WRITE_BATCH], why)
            acc, skip, late = acc + a, skip + s, late + t
        if j.items:
            logger.info("停机补算写入：%s/%s 补进 %d 条、已有 %d 条、暂时收不了 %d 条",
                        j.b.domain, j.b.binding, acc, skip, late)
        if not late:
            return True
        if j.tries >= len(LATE_RETRY_SEC):
            logger.warning("停机补算没写全（不再试）：%s/%s：%d 条晚于该点最新样本", j.b.domain, j.b.binding, late)
            return True
        j.due = now + LATE_RETRY_SEC[j.tries]      # 已写进去的再写会被实时库跳过，整批重发不会重复
        j.tries += 1
        return False
