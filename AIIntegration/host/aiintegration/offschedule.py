"""输入点是不是**按计划停采** —— 认网关写的质量码 9011「不在采集时段」。

网关进入停采时只写一条 9011，之后到恢复前**没有新样本**。所以停采期间的窗口是空的，
单看一窗分不出「停采」和「断流」，要记住每个点最近一次看到的是不是 9011。

★不往实时库里回查：停采可能是一夜、一个周末，跨一天找最后一条就要几秒到超时（2027-01-01 现场实测），
  放进每一拍会拖垮实时库。代价：停采之后才新建的绑定、点上从没见过 9011 的，仍报「无输入」。
★不认 9011 的时刻与前一个好值差多少（AICloud：可能是上一个好值之后 1 毫秒，也可能是进入停采的那一刻）。
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime

from .bindings import Binding
from .fetch import is_mark
from .quality import STATUS_QUALITY_OFF_SCHEDULE
from .types import Frame

logger = logging.getLogger(__name__)


class OffSchedule:
    """记住每个输入点最近一次的状态；变了才落库（重启后仍认得出正在停采）。"""

    def __init__(self, store=None) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._last: dict[int, tuple[datetime, bool]] = {}
        if store is not None:
            try:
                self._last = dict(store.get_point_off())
            except Exception as exc:  # noqa: BLE001 —— 读不出来只是退回「无输入」，不该挡住启动
                logger.warning("停采记录读不出来（停采中的点先按无输入报）：%s", exc)

    def check(self, b: Binding, frame: Frame) -> bool:
        """记下这一帧看到的，并答：这一拍是不是**因为停采**才没有可信输入。

        各路都没有可信样本、且最近一次看到的都是 9011 才算；有一路是断流（或别的坏码）就不算 —— 那一路仍要查。
        从没见过数据的那几路不参与判断。
        """
        if frame.blobs or not frame.channels:
            return False
        states: list[bool] = []
        trusted = False
        for role, samples in frame.channels.items():
            gid = b.roles.get(role)
            if gid is None:
                continue
            # 中断标记不算数：停采期间实时库重启，它会落在 9011 后头，不能因此认成恢复了
            last = next((s for s in reversed(samples) if not is_mark(s)), None)
            if last is not None:
                off = last.status_code == STATUS_QUALITY_OFF_SCHEDULE
                self._see(gid, last.t, off)
                states.append(off)
                trusted = trusted or any(s.quality.is_good() for s in samples)
            else:
                with self._lock:
                    got = self._last.get(gid)
                if got is not None:
                    # 记着的比这一帧还新（在补算以前的拍）：那时候的事答不了，按不是停采算
                    states.append(got[1] and got[0] <= frame.t_end)
        return not trusted and bool(states) and all(states)

    def _see(self, gid: int, t: datetime, off: bool) -> None:
        with self._lock:
            old = self._last.get(gid)
            if old is not None and t < old[0]:
                return
            self._last[gid] = (t, off)
        if self._store is not None and (old is None or old[1] != off):
            try:
                self._store.put_point_off(gid, t, off)
            except Exception as exc:  # noqa: BLE001 —— 记不下只影响重启之后
                logger.warning("点 %d 的停采状态没记下：%s", gid, exc)
