"""调度 —— 按节拍把闭环转起来：取数 → 推理 → 结论回流。

一个绑定一个节拍。**节拍对齐到整点边界**，且取的是**上一个已完结的节拍**，
不是 `now()`：

    now = 12:00:07，interval=60s  ⇒  本轮处理的窗口右端是 **12:00:00**，不是 12:00:07。

  ★为什么：数据是采上来再写进库的，`now()` 那一刻窗口右端**必然还没到齐**。
    按 `now()` 取会稳定地少最后几笔，而且**看起来像"数据稀疏"**，查不出原因。
    对齐之后，同一个绑定每轮的窗口首尾相接、不重不漏，历史可复算。

失败的处置分两种，**不混为一谈**：

  · **hs 不可用**（连不上/超时）—— 这一轮**整个跳过**，退避后重试。
    此时**不落锚点**：我方连"取没取到数"都不知道，落锚点等于替上游断言"这段没数据"。
    漏掉的节拍恢复后按历史补算（`catchup`）。
  · **模块算不出来** —— 由 `runner` 代落坏值锚点（见那边模块头）。**照常回流**。
"""

from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timedelta, timezone

from . import catchup
from .bindings import Binding, BindingStore
from .domains import LoadedDomain
from .fetch import Fetcher
from .hsclient import HsClient, SnapshotExtras, build_status_alarm
from .pointmap import PointMap, PointRow, default_point_name
from .offschedule import OffSchedule
from .quality import Quality
from .runner import RunResult, anchor_all, has_any_sample, run_domain
from .types import ROLE_STATUS, Finding

logger = logging.getLogger(__name__)

#: 无条件重推全量快照的周期（秒）。
#  ★为什么是「定期无条件」而不是「检测到重连再推」—— AICloud C-32 的实测结论：
#    实时库重启后**写入照样成功**（通道透明重连；引擎按 localId 收得下 VQT，
#    哪怕它手上已经没有这些点的实体配置）⇒ 调度循环**从不抛异常** ⇒
#    挂在异常支路上的「要重推」标志**永不置位**，于是点定义一直不回来。
#    本方 AI-32 那一版就修在这个错信号上，C-31 的受控验收把它证伪了。
#  ★而现有契约里**拿不到引擎实例身份**：`PingRes` 只有 token / listenAddrs；
#    `/health` 的 idSpaceEpoch 是**持久化**的（INSERT OR IGNORE），重启不变。
#    ⇒ 没有精确判据可用，只能定期推。
#  ★全量快照幂等、本例只有 12 行 ⇒ 定期重推代价可忽略；
#    而「永不触发」的代价是点定义一直缺着，且**值照写、健康口照绿**，没人会去查。
#  ★这是**过渡**：正解是引擎报实例身份（本方作为 historystore owner 会给 PingRes 加一格），
#    届时改成「实例变了就推」，这个周期可以拉长或去掉。
#  ★2026-09-15 已到那一步：AISERVER 实时库升到 1.9.445，`PingRes.instanceId` 真有了，
#    「对端换了实例」现场 5 秒内触发（AICloud C-34 §1/§2，最终验收通过）。
#    ⇒ 本值退为**老引擎（报不出实例身份）时的兜底**；对端报得出时用下面那个长周期。
RESNAPSHOT_INTERVAL_SEC = 300.0

#: 对端**报得出实例身份**时的重推周期（秒）。
#  ★为什么还留着周期、不干脆关掉：C-27/C-32 这条线的失败形态是**静默的** —— 点定义丢了而
#    **值照样写得进、健康口照样绿**，没人会去查。精确判据只覆盖"引擎换了实例"这一种成因；
#    成因未知的那类没有判据可挂（C-34 §3 记的点表整表替换点数对不上就还没查清）。
#    留一格兜底，代价是一天 24 次幂等重推；撤掉它，代价是下次静默丢定义再没人发现。
#  ★为什么从 300 拉到 3600：historystore H-240 §4.1 实测，我方这个每 5 分钟一次的全量重推
#    **占了实时库这个服务几乎全部的 WARNING**（24 小时 291 条，该服务共约 300 条），
#    并建议有了实例编号之后改成"实例变了才推"；AICloud C-34 §4.1 转来请我方定。
#    ⇒ 291/天 → 约 24/天，兜底不撤。
RESNAPSHOT_INTERVAL_KNOWN_PEER_SEC = 3600.0

#: hs 不可用时的退避上限（秒）。与 `hsclient.RETRY_INTERVAL_SEC` 同量级 ——
#: 退避不是为了少打扰对端，是为了不让日志被刷爆；降级态 WARN 仍每周期都打。
MAX_BACKOFF_SEC = 60.0

#: 按字段绑定（结构值点）的绑定，取数窗右端至少离节拍这么远（`H-263`，定义文档 §11.2）。
#: ★写入洪流停后约 3 秒内，最近一块在提交队列里、查询路径看不见它 ⇒ 窗口取到节拍上，
#:   右端那几秒会"少一块"，看着像丢样。**不丢数据**，只是取早了。
#: 只用于在线节拍：回溯判别与训练取的是早已落盘的历史片段，不平移。
STRUCT_RIGHT_MARGIN_SEC = 5.0

#: 实时库判来源失联的静默时长（秒，`H-282 §2.3`）：配置流没连着（我方推完即关）、且这么久没收到任何 VQT
#: ⇒ 给本来源**每个点**落一笔「服务退出」坏值，挂了报警的检测状态点各报一条 BAD。
#: ⇒ 约束：来源下至少一条绑定的写入间隔要小于它，否则每个周期误判一次失联。
HS_OUTAGE_SEC = 300.0


def aligned_tick(now: datetime, interval_sec: float) -> datetime:
    """`now` 之前最近的一个整节拍边界（含相等）。

    以 UTC 纪元为基准取整，故**不同进程、不同重启，边界恒相同** ——
    重启后不会跟自己错开半拍，历史窗口首尾仍然接得上。
    """
    if interval_sec <= 0:
        raise ValueError(f"节拍必须为正: {interval_sec}")
    epoch = now.timestamp()
    return datetime.fromtimestamp(
        math.floor(epoch / interval_sec) * interval_sec, tz=timezone.utc)


class Scheduler:
    """把域、绑定、取数、回流串起来。**单进程持有 hs 连接**（见 `hsclient` 模块头）。"""

    def __init__(self, *, client: HsClient, fetcher: Fetcher,
                 domains: dict[str, LoadedDomain], bindings: BindingStore,
                 points: PointMap, artifacts=None, states=None, registration=None) -> None:
        self._client = client
        # 推完快照核对结论点登记上没有（`registration` 乙）。没接 = 不核对（无写路径时就没接）。
        self._registration = registration
        self._fetcher = fetcher
        self._domains = domains
        self._bindings = bindings
        self._points = points
        # 当前启用工件的提供者（`ActiveArtifacts`）。没接 = 模块永远拿不到工件，
        # 于是靠模型/基线的那些结论一律落 MODEL_NOT_LOADED —— 那是**如实**的降级，不是缺陷。
        self._artifacts = artifacts
        # 跨帧状态的存放处（`Workbench`）。没接 = 声明了 stateful 的域每拍都拿到空状态，
        # 于是永远从头攒 —— 那是**降级**，不是缺陷，但它该被看见，所以装载时吵一句。
        self._states = states
        self._warned_stateless: set[str] = set()
        self._stop = threading.Event()
        self._threads: dict[tuple[str, str], threading.Thread] = {}
        self._last_tick: dict[tuple[str, str], datetime] = {}
        # 停机补算：漏掉的节拍恢复后补上（`catchup` 模块头）。
        #: 断过（写 / 取失败，或本服务刚起来）的绑定。★只有断过的才补：算得比节拍慢的绑定平时就会漏拍，
        #   那是忙不过来，再补只会更忙。
        self._lapsed: set[tuple[str, str]] = set()
        self._catchup = catchup.CatchUp(client=client, fetcher=fetcher, compute=self._compute_missed,
                                        stop=self._stop, store=states)
        self._off = OffSchedule(states)
        self._sync_lock = threading.Lock()
        # ★「写路径断而复连 ⇒ 必须重推全量快照」的标志（AICloud C-27）。
        #   由来：实时库 1.9.437→1.9.438 升级重启后，12 个结论点的**点定义**从实体流里没了
        #   （平台镜像 2130→2118、按来源 guid 过滤 12→0），而**值照样写得进**、`/health` 照样 ready。
        #   引擎重启 = 这一侧的快照要重新提交；而本类此前只在**服务启动**与**绑定变更**时推快照，
        #   调度线程的异常支路只退避重试 —— 于是没有任何路径会再推一次点定义，**不会自愈**。
        #   ★这条规矩是我方自己写下的（`hsclient` 模块头 ③：SNAPSHOT_BEGIN…END 之间断流 =
        #   半份快照被丢弃，**重连必须重推全量**），却没在这里兑现。网关侧（ProtocolGate
        #   entitystream.go）每次建立订阅都重走一遍全量，所以它那两段点重启后原数回来了。
        #   ★可重入：`_republish_snapshot` 拿着它调 `ensure_points`。「读点表 → 推 → 记下推了什么」
        #   必须在同一把锁里，否则先读的旧表可能后推上去，把新加的点删掉。
        self._resnap_lock = threading.RLock()
        self._need_resnapshot = False
        #: 上次见到的对端**实例身份**（`PingRes.instanceId`，实时库 1.9.441 起）。
        #  ★这才是精确判据：引擎重启即换实例 ⇒ 我方的快照失效 ⇒ 必须重推。
        #    空串 = 对端是老引擎（没有这一格）⇒ 退回下面那个周期兜底，**不当成"变了"**。
        self._peer_instance: str | None = None
        #: 最近一次**成功推送**全量快照的单调时刻；None = 从没推过。
        #  ★不叫"已被当前引擎实例接受" —— 那是本方 AI-32 版里说过而做不到的话：
        #    推送成功只证明"推的那一刻对端收了"，证明不了"现在这个实例手上还有"。
        #    C-32 实测：点定义已丢的两分钟里，那一格一直报 accepted，**在说假话**。
        self._last_snapshot_mono: float | None = None
        #: 最近一次**成功推送**的内容（点行、说明与报警）。None = 没推过。
        self._pushed: tuple[list[PointRow], SnapshotExtras] | None = None

    # ── 点表 ──────────────────────────────────────────────────────────────
    def ensure_points(self, *, only_if_changed: bool = False) -> int:
        """为所有（启用的）绑定 × 该域声明的输出，确保结论点存在，然后**推一份全量快照**。

        `only_if_changed`：内容（点、名称、说明、报警）与上次推成的一样就不推。给绑定变更那条路用 ——
        平台每 10 分钟自动改一轮节拍 / 窗长，那两格不进快照，照推就是一轮几遍 1340 个点的空转（hs 12-30 实测）。

        ★快照必须全量：`SNAPSHOT_END` 是原子提交，本轮未出现的旧实体一律删除。
          所以这里推的是 `PointMap.all()`，不是"这次新增的那些"。
        """
        with self._resnap_lock:
            for b in self._bindings.list(only_enabled=True):
                loaded = self._domains.get(b.domain)
                if loaded is None:
                    logger.warning("绑定 %s/%s 指向未装载的域，已跳过", b.domain, b.binding)
                    continue
                for o in loaded.declaration.outputs:
                    self._points.ensure(
                        b.domain, b.binding, o.key,
                        name=default_point_name(b.domain, b.binding, o.key),
                        unit=o.unit, value_type=o.value_type)
            rows = self._points.all()
            extras = self._snapshot_extras()
            if only_if_changed and self._pushed == (rows, extras) and not self._has_unregistered():
                return len(rows)
            self._need_resnapshot = False       # ★推之前清：推的这一会儿里别的线程又置上的，不能被抹掉
            try:
                self._client.push_snapshot(rows, extras=extras)
            except Exception:
                # ★没推成：对端可能只收到半份（丢弃），也可能收全了只是回执没到 —— 两种分不出来，下一轮必须重推。
                self._need_resnapshot = True
                raise
            self._pushed = (rows, extras)
            self._last_snapshot_mono = time.monotonic()
            if self._registration is not None:
                # ★推成了也不等于登记上了：授权满额时被拒的点照样算进 accepted（`H-294 §1`）。
                self._registration.refresh(rows)
            return len(rows)

    def _has_unregistered(self) -> bool:
        """上次核对有结论点没登记上（授权满额）⇒ 内容没变也要推：扩容后改一下绑定就该登记上，不必等兜底周期。"""
        return self._registration is not None and bool(self._registration.view.unregistered)

    def _snapshot_extras(self) -> SnapshotExtras:
        """说明与报警配置（契约 1.15）。按**绑定表里现有的**绑定算，启用与否都算 ——
        停用只是暂停计算，不该让报警条件随启停卸了又装；**删了**的绑定没有这些（不再诊断，报警条件随之卸载）。

        ★检测状态点的报警由骨架按词表统一生成（`AI-74 §5.2`），域不写报警 —— 域不知道实时库的存在。
        """
        binding_des: dict[tuple[str, str], str] = {}
        point_des: dict[int, str] = {}
        alarms = {}
        intervals = []
        for b in self._bindings.list():
            name = b.display_name.strip()
            if name:
                binding_des[(b.domain, b.binding)] = name
            loaded = self._domains.get(b.domain)
            if loaded is None:
                continue
            for o in loaded.declaration.outputs:
                lid = self._points.local_id_of(b.domain, b.binding, o.key)
                if lid is None:
                    continue
                if name:
                    # 每个结论点都带（`C-68 §3.3`）：实时库点表、报警描述等平台以外的入口看到的是点自己的 Des。
                    point_des[lid] = f"{name}·{o.display}"
                if o.role != ROLE_STATUS:
                    continue
                alarm = build_status_alarm(o.choices, b.status_on_delay_sec)
                if alarm is not None:
                    alarms[lid] = alarm
                    if b.enabled:
                        intervals.append(b.interval_sec)
        if intervals and min(intervals) >= HS_OUTAGE_SEC:
            # ★不拒、只吵：间隔是按设备定的，拦下来不对；但后果（每周期每个状态点一条 BAD）要让现场看见。
            logger.warning("所有带检测状态报警的绑定写入间隔都 ≥ %.0f 秒（最短 %.0f 秒）—— 实时库会判我方失联、"
                           "给每个检测状态点各报一条 BAD（H-282 §2.3）。请至少把一条绑定的间隔调到 %.0f 秒以内",
                           HS_OUTAGE_SEC, min(intervals), HS_OUTAGE_SEC)
        return SnapshotExtras(binding_des=binding_des, point_des=point_des, alarms=alarms)

    def _warn_stateless_once(self) -> None:
        """声明了 `stateful` 的域，却没接状态存放处 —— 吵一句，每个域只吵一次。

        ★为什么非吵不可：没接的表现是**每拍都拿到空状态**，于是跟踪永远编不出同一个目标、
          趋势永远从头攒。而这些结论**看上去完全正常**（有值、质量 OK），
          没人会想到去查"状态到底存没存" —— 与"写路径未就绪"要每次启动都吵是同一条。
        """
        if self._states is not None:
            return
        for key, dom in self._domains.items():
            if getattr(dom.declaration, "stateful", False) and key not in self._warned_stateless:
                self._warned_stateless.add(key)
                logger.warning(
                    "域 %s 声明了 stateful（要跨帧状态），但调度没接工作台库 —— "
                    "**它每拍都会拿到空状态**（跟踪接不上、趋势从头攒），结论却看着正常。", key)

    # ── 一拍 ──────────────────────────────────────────────────────────────
    def run_once(self, b: Binding, tick: datetime) -> list[Finding]:
        """处理一个绑定的一拍。返回本拍回流的结论（供自检/测试）。"""
        loaded = self._domains.get(b.domain)
        if loaded is None:
            logger.warning("绑定 %s/%s 指向未装载的域，跳过", b.domain, b.binding)
            return []

        missing = b.missing_required(
            [i.role for i in loaded.declaration.inputs if i.required and i.kind == "point"])
        if missing:
            # 必填角色没绑 —— 这不是"取不到数"，是**配置不全**，要吵，而且每拍都吵。
            logger.warning("绑定 %s/%s 缺必填角色 %s，本拍不推理", b.domain, b.binding, missing)
            return []

        items, findings = self._compute(b, loaded, tick)
        try:
            if items:
                self._client.post_vqt(items)
        except Exception:
            if getattr(loaded.declaration, "stateful", False) and self._states is not None \
                    and self._catchup.known_supported:
                # ★状态已经算进这一拍了，重来就会多计：结论留着等实时库回来再写，节拍照样往前走。
                self._catchup.write_later(b, items, catchup.Gap(tick, tick))
                self._mark_tick(b, tick)
            raise
        self._mark_tick(b, tick)
        return findings

    def _compute(self, b: Binding, loaded: LoadedDomain, tick: datetime, *,
                 missed: bool = False) -> tuple[list[tuple[int, Finding]] | None, list[Finding]]:
        """算一拍，回（要写的结论，全部结论）。`missed` = 补算漏掉的节拍：该跳过时第一项回 None。"""
        # ★推理路径**带上当前启用的工件**；训练路径不带（拿旧模型当输入 = 模型喂自己）。
        arts = self._artifacts.for_binding(b.domain, b.binding) if self._artifacts else {}
        if missed and catchup.created_after(arts, tick):
            return None, []
        end = tick - timedelta(seconds=STRUCT_RIGHT_MARGIN_SEC) if b.field_roles else tick
        frame = self._fetcher.fetch(b, end, artifacts=arts)    # hs 不可用会抛，调用方按退避处置
        off = self._off.check(b, frame)
        if missed and not off and not has_any_sample(frame):
            return None, []
        # ★按计划停采：不推理（模块只会说成断流或坏值），也不动跨帧状态。
        result = (RunResult(anchor_all(loaded, frame, Quality.OFF_SCHEDULE), True) if off
                  else run_domain(loaded, frame, states=self._states))

        items: list[tuple[int, Finding]] = []
        for f in result.findings:
            lid = self._points.local_id_of(b.domain, b.binding, f.key)
            if lid is None:
                # 点还没建（新加的输出）—— 补建并记下，下一次 ensure_points 会把它带进快照。
                spec = next(o for o in loaded.declaration.outputs if o.key == f.key)
                lid = self._points.ensure(
                    b.domain, b.binding, f.key,
                    name=default_point_name(b.domain, b.binding, f.key),
                    unit=spec.unit, value_type=spec.value_type).local_id
                logger.info("为新结论 %s/%s/%s 补建了点 localId=%d",
                            b.domain, b.binding, f.key, lid)
            items.append((lid, f))
        return items, result.findings

    # ── 停机补算（`catchup`）──────────────────────────────────────────────
    def _compute_missed(self, b: Binding, tick: datetime) -> list[tuple[int, Finding]] | None:
        loaded = self._domains.get(b.domain)
        return None if loaded is None else self._compute(b, loaded, tick, missed=True)[0]

    def _catch_up(self, b: Binding, tick: datetime) -> catchup.Gap | None:
        """跑这一拍之前：漏了节拍就补。有跨帧状态的当场补完；没有的回空档，等这一拍写成了再交后台。"""
        key = (b.domain, b.binding)
        loaded = self._domains.get(b.domain)
        if loaded is None:
            return None
        last = self._last_done(key)
        if key not in self._lapsed:
            return None
        gap = catchup.missed(last, tick, b.interval_sec)
        if gap is None or not self._catchup.supported():
            return None
        if b.missing_required([i.role for i in loaded.declaration.inputs if i.required and i.kind == "point"]):
            return None
        if not getattr(loaded.declaration, "stateful", False) or self._states is None:
            return gap
        self._catchup.run_held(b, gap, lambda: aligned_tick(datetime.now(timezone.utc), b.interval_sec),
                               lambda t: self._mark_tick(b, t))
        return None

    def _last_done(self, key: tuple[str, str]) -> datetime | None:
        """算到哪一拍了。本服务刚起来就从库里取（自己停过的那段也补）。"""
        if key not in self._last_tick and self._states is not None:
            t = self._states.get_last_tick(*key)
            if t is not None:
                self._last_tick[key] = t
                self._lapsed.add(key)
        return self._last_tick.get(key)

    def _is_new_tick(self, b: Binding, tick: datetime, now: datetime) -> bool:
        """这一拍该不该算：**晚于**算过的最后一拍才算。

        ★不能只判「与上次不同」：节拍改大（170 → 310 秒）时按新节拍取整会退到算过的时刻之前，
          于是拿更早的窗再算一遍、结论时刻倒回，有跨帧状态的还会多计（hs 12-30 实测）。
        ★服务重启也按这条：同一拍已经算过就等下一拍，不重算。
        ★例外：上次那拍比现在还晚一个节拍以上 = 系统时钟被往回拨过。这时照算，
          否则这条绑定要一直停到时钟追上来，而且没有任何报错。
        """
        last = self._last_done((b.domain, b.binding))
        return last is None or tick > last or last - now > timedelta(seconds=b.interval_sec)

    def _mark_tick(self, b: Binding, tick: datetime) -> None:
        """记下算到哪一拍（落库：服务重启后还知道从哪儿起补）。"""
        self._last_tick[(b.domain, b.binding)] = tick
        if self._states is not None:
            try:
                self._states.put_last_tick(b.domain, b.binding, tick)
            except Exception as exc:  # noqa: BLE001 —— 记不下只影响重启后的补算，不该毁掉这一拍
                logger.warning("%s/%s 算到哪一拍没记下（重启后那段不补）：%s", b.domain, b.binding, exc)

    # ── 循环 ──────────────────────────────────────────────────────────────
    def _loop(self, domain: str, binding: str) -> None:
        backoff = 0.0
        while not self._stop.is_set():
            b = self._bindings.get(domain, binding)
            if b is None or not b.enabled:
                # 绑定被删/停用 —— 本线程退出。**不删已经写进去的结论点**（见 BindingStore.delete）。
                logger.info("绑定 %s/%s 已停用，调度线程退出", domain, binding)
                self._last_tick.pop((domain, binding), None)    # 停用那段不算漏，再启用时不补
                if self._states is not None:
                    self._states.clear_last_tick(domain, binding)
                return
            try:
                # ★重推全量快照要排在这一拍之前(AICloud C-27):顺序反了的话,
                #   那一拍的值会落在"引擎还不认识这个点"的窗口里。
                # ★三个触发:① 上次没推成,或断过而对端报不出实例身份;② 对端换了实例;③ 到周期。
                #   不能只靠①:实时库重启时写入根本不会失败(C-32 实测)。
                if self._need_resnapshot or self._peer_changed() or self._resnapshot_due():
                    self._republish_snapshot()
                now = datetime.now(timezone.utc)
                tick = aligned_tick(now, b.interval_sec)
                if self._is_new_tick(b, tick, now):
                    gap = self._catch_up(b, tick)
                    # 有跨帧状态的补算要停一会儿：补完再看现在轮到哪一拍（补到的是它的前一拍）
                    tick = max(tick, aligned_tick(datetime.now(timezone.utc), b.interval_sec))
                    self.run_once(b, tick)
                    if gap is not None:
                        self._catchup.submit(b, gap)
                    self._lapsed.discard((domain, binding))
                backoff = 0.0
            except Exception as exc:  # noqa: BLE001
                # ★hs 不可用这一支:**整拍跳过、不落锚点** —— 我方连取没取到数都不知道,
                #   落锚点等于替上游断言"这段没数据"。
                # ★断过之后对端可能已经是**另一个引擎实例**,手上没有我方这份快照。报得出实例身份的,
                #   下一轮 `_peer_changed` 会比出来,没换就不推 —— 单次调用超时不等于换了实例:
                #   12-30 实时库所在盘被压满,46 次超时引出 119 次整份重推,越忙越推。
                #   报不出(老引擎 / 还没问到过)的分不清,宁可多推一次,不可少推。
                #   推送本身失败的由 `ensure_points` 自己记下要重推。
                if not self._peer_instance:
                    self._need_resnapshot = True
                self._lapsed.add((domain, binding))
                self._client.log_degraded(f"调度 {domain}/{binding}", exc)
                backoff = min(MAX_BACKOFF_SEC, backoff * 2 if backoff else 5.0)
            self._stop.wait(backoff if backoff else min(b.interval_sec / 4, 5.0))

    def _republish_snapshot(self) -> None:
        """断而复连后重推一次全量快照。**多个调度线程只推一次**。

        ★失败不吞:让它抛给调用方的退避支路 —— 那说明连接还没真好,下一轮再试,
          标志留着。吞掉的话会把"没推成"记成"已推过",而这正是 C-27 那类
          「失败长得像一切正常」的做法。
        """
        with self._resnap_lock:
            if not (self._need_resnapshot or self._peer_changed() or self._resnapshot_due()):
                return                      # 别的线程刚推过
            why = ("断而复连" if self._need_resnapshot
                   else "对端换了实例" if self._peer_changed() else "到周期")
            n = self.ensure_points()        # 抛出 ⇒ 标志又置上,外层退避后重来
            try:                                # 推成了才认下新实例身份
                # ★**空串也要认下**，不能 `or 旧值` 兜回去：那样引擎一旦从新版**回退**到老版
                #   （有 id → 空串），旧 id 会一直留着，`_peer_changed` 从此**每拍都判变、每拍都推**。
                #   认下空串则推一次就稳住，并由 `_resnapshot_interval_sec` 退回 300 秒兜底。
                #   探活抛异常那一支才留旧值 —— 那是"问不到"，不是"变了"。
                self._peer_instance = self._client.instance_id()
            except Exception:                   # noqa: BLE001
                pass
            logger.info("%s:已重推全量结论点快照(%d 个点)—— 引擎重启会丢掉未重推的点定义,"
                        "而值照样写得进、健康口照样绿(AICloud C-27/C-32)", why, n)

    def _peer_changed(self) -> bool:
        """对端是不是换实例了（引擎重启）。★这是**精确判据**，周期那条只是兜底。

        ★**空串不特判**（老引擎没有这一格）：直接记住并比较，三种情形都对 ——
          · 老引擎恒空：`"" == ""` ⇒ 不变，靠周期兜底；
          · **老引擎升级成新引擎**：`"" → "inst-A"` ⇒ **判变、立刻重推** ——
            升级必然重启，快照确实失效，这一推是该推的；
          · 新引擎重启：`"A" → "B"` ⇒ 判变。
          ★先前这里特判了空串（`if not cur: return False`），**变异验证发现它没有作用**，
            而且它会让上面第二种情形错过一次该推的重推。去掉。
        ★探活失败回 False：那一支由调用方的退避与 `_need_resnapshot` 管，
          不在这里把"问不到"当成"变了"。
        """
        try:
            cur = self._client.instance_id()
        except Exception:                       # noqa: BLE001 —— 连不上，交给退避支路
            return False
        if self._peer_instance is None:
            self._peer_instance = cur           # 第一次见到，不算"变了"（启动已推过）
            return False
        return cur != self._peer_instance

    def _resnapshot_due(self) -> bool:
        """到周期没有。从没推过 ⇒ 到期（启动路径会先推一次，这里是兜底）。"""
        if self._last_snapshot_mono is None:
            return True
        return (time.monotonic() - self._last_snapshot_mono) >= self._resnapshot_interval_sec()

    def _resnapshot_interval_sec(self) -> float:
        """这一刻的周期取哪个 —— **看对端报不报实例身份**，不看我方版本号。

        ★判据是"最近一次问到的 `instanceId` 非空"：非空 ⇒ 精确判据可用，周期只是兜底（1 小时）；
          空串（老引擎）或还没问到过 ⇒ 精确判据不可用，**退回 300 秒，和升级前一模一样**。
        ★所以引擎**回退**到老版本也是对的：`_republish_snapshot` 会认下空串身份，
          下一拍这里自动退回 300 秒，不需要谁去改配置、也不需要重启本服务。
        """
        if self._peer_instance:
            return RESNAPSHOT_INTERVAL_KNOWN_PEER_SEC
        return RESNAPSHOT_INTERVAL_SEC

    @property
    def resnapshot_interval_sec(self) -> float:
        """当前生效的兜底周期（秒）。供 `/health` 用 —— 那一格若写死 300 就会说假话。"""
        return self._resnapshot_interval_sec()

    @property
    def peer_instance_known(self) -> bool:
        """对端最近一次报得出实例身份没有。False = 老引擎或还没问到 ⇒ 精确判据不可用。"""
        return bool(self._peer_instance)

    @property
    def snapshot_age_sec(self) -> float | None:
        """距最近一次**成功推送**多少秒；None = 从没推过。供 `/health` 用。

        ★它回答的是"多久以前推过一次",**不是**"当前这个引擎实例手上有没有" ——
          后者本方现在答不了（契约里拿不到实例身份），所以**不装作答得了**。
          C-32 那一格报 `accepted` 而点定义已丢，就是装作答得了的后果。
        """
        if self._last_snapshot_mono is None:
            return None
        return time.monotonic() - self._last_snapshot_mono

    # ── 与绑定表同步 ──────────────────────────────────────────────────────
    def sync(self) -> int:
        """建点 + 推快照（内容变了才推）+ 为**还没有线程**的启用绑定起线程。返回在跑的绑定数。

        ★启动时调一次，**每次绑定变更后也要调** —— 否则运行期新加的绑定既不会建点、
          也不会有线程跑它，界面上看着配好了、实际一拍都不走。
          （这正是整机自检里"推送快照：0 个"暴露出来的那个缺口。）

        幂等：重复调只会补齐缺的，不会重复建点（`PointMap.ensure` 恒回同一个 localId）、
        也不会起第二个线程。
        """
        with self._sync_lock:
            if self._stop.is_set():
                return 0
            self.ensure_points(only_if_changed=True)
            if self._need_resnapshot or self._peer_changed() or self._resnapshot_due():
                # 内容没变也得推的那几种。平时由调度线程兜，但一条启用的绑定都没有时没有线程。
                self._republish_snapshot()
            self._warn_stateless_once()
            for b in self._bindings.list(only_enabled=True):
                key = (b.domain, b.binding)
                dom = self._domains.get(b.domain)
                if dom is not None and not any(i.kind == "point" for i in dom.declaration.inputs):
                    # ★纯图片域（事件驱动）**不起轮询线程**：它的数据是现场送来的，不是去取的。
                    #   起了的样子是每拍拿空帧推理、落一串"没数据"。点照建（上面 ensure_points 已含）。
                    continue
                t = self._threads.get(key)
                if t is not None and t.is_alive():
                    continue
                th = threading.Thread(target=self._loop, args=key,
                                      name=f"sched-{b.domain}-{b.binding}", daemon=True)
                th.start()
                self._threads[key] = th
            alive = sum(1 for t in self._threads.values() if t.is_alive())
            logger.info("调度已同步：在跑 %d 个绑定", alive)
            return alive

    def start(self) -> None:
        self._catchup.restore(self._bindings.get)
        self.sync()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for t in list(self._threads.values()):
            t.join(timeout=timeout)
        self._threads.clear()
