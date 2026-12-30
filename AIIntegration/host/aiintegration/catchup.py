"""停机补算 —— 实时库（或本服务）停过，漏掉的节拍在恢复后按历史补算（AICloud docs/91C §11）。

由来：调度只跑「当前这一拍」。实时库一停，那段的节拍整拍跳过（不落锚点），恢复后从眼前接着跑，
中间那段结论永远是空的 —— 可输入并没丢：网关自己缓存着，恢复后会补传进来。

怎么补：

  · **先等输入补齐**：隔一会儿数一次空档里的样本，连着几次不再增加才算（网关是陆续补传的）；
  · **没有跨帧状态的域**：实时照跑，补算放到单独一个线程里做；
  · **有跨帧状态的域**（`stateful`）：先停着这条绑定的实时，按时间先后把漏的节拍依次算完、再接着跑。
    ★不能倒过来：状态是往后累加的，乱序或算两遍都会多计（压机件数、按天统计）；
  · **那一拍的窗里一个样本都没有就跳过**，不拿空帧硬算；
  · **那一拍之后才启用的工件不拿来补它**：新基线算旧数据，出来的是另一件事；
  · **只补空档**：写走 `PostHistoryBackfill`，已有值的时刻实时库自己跳过，也不进报警。

实时库没有这个能力位（`history-backfill`）就不补，行为同以前。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from .bindings import Binding
from .types import Finding

logger = logging.getLogger(__name__)

FEATURE = "history-backfill"

#: 最多往回补多久、最多补几拍（多出来的只补最近的）。
MAX_SPAN = timedelta(days=7)
MAX_TICKS = 5000
#: 多久数一次样本；连着几次没增加算补齐；一个样本都没有时至少等多久；最多等多久。
POLL_SEC = 10.0
STABLE_POLLS = 2
EMPTY_WAIT_SEC = 120.0
MAX_WAIT_SEC = 600.0
#: 有跨帧状态的域停着实时最多等多久。★要小于实时库判来源失联的 300 秒。
HOLD_MAX_WAIT_SEC = 240.0
#: 恢复后第一个实时结论写进去之后过多久再补写：实时库只收不晚于该点最新样本的。
WRITE_AFTER_SEC = 5.0
#: 晚于最新样本、暂时收不了的隔多久再写。
LATE_RETRY_SEC = (30.0, 120.0, 600.0, 3600.0)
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


class CatchUp:
    """补算的执行者。`compute(绑定, 节拍)` 由调度给：算一拍、回要写的结论；该跳过时回 None。"""

    def __init__(self, *, client, fetcher, compute: Callable[[Binding, datetime], "Items | None"],
                 stop: threading.Event) -> None:
        self._client = client
        self._fetcher = fetcher
        self._compute = compute
        self._stop = stop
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
        cur: Gap | None = gap
        try:
            for _ in range(MAX_ROUNDS):
                if cur is None or self._stop.is_set():
                    return
                self._replay(b, cur, items, done)
                cur = missed(cur.last, now_tick(), b.interval_sec)      # 等和算的这一会儿又到了几拍
        finally:
            self.write_later(b, items, gap)

    # ── 后台 ──────────────────────────────────────────────────────────────
    def submit(self, b: Binding, gap: Gap) -> None:
        """无跨帧状态的：后台等输入补齐再算、再写。"""
        self._add(_Job(b, gap, "停机补算", born=time.monotonic()))

    def write_later(self, b: Binding, items: Items, gap: Gap) -> None:
        """算好了、等实时库收得下再写。"""
        if items:
            self._add(_Job(b, gap, "停机补算", items=items, due=time.monotonic() + WRITE_AFTER_SEC,
                           born=time.monotonic()))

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

    def _advance(self, j: _Job, now: float) -> bool:
        if j.items is None:
            if not self._settled(j, MAX_WAIT_SEC):
                j.due = now + POLL_SEC
                return False
            items: Items = []
            self._replay(j.b, j.gap, items, None)
            j.items = items
        return self._write(j, now)

    # ── 步骤 ──────────────────────────────────────────────────────────────
    def _settled(self, j: _Job, max_wait: float) -> bool:
        """数一次空档里的输入样本；补齐了（连着几次没增加）回 True。"""
        n = self._fetcher.count(j.b, j.gap.first - timedelta(seconds=j.b.interval_sec), j.gap.last)
        j.stable = j.stable + 1 if n == j.count else 0
        j.count = n
        waited = time.monotonic() - j.born
        return waited >= max_wait or j.stable >= STABLE_POLLS and (n > 0 or waited >= EMPTY_WAIT_SEC)

    def _replay(self, b: Binding, gap: Gap, out: Items, done: Callable[[datetime], None] | None) -> None:
        ran = skipped = 0
        for tick in gap.ticks(b.interval_sec):
            if self._stop.is_set():
                return
            items = self._compute(b, tick)
            if done is not None:
                done(tick)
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
