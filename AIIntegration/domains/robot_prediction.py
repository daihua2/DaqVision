"""机器人故障预测模型 —— 先学这台六轴机器人平时什么样，再看今天和平时差多少。

> 方案见 AICloud docs/31B（2026-12-29 用户定）。只用库卡 iiQKA.DeviceConnector 预装免费版 OPC UA 读得到的量：
> 每轴的位置、速度、电机温度、制动器是否释放。没有转矩、电流、负载率、跟随误差，本模块不要、也不假装有。

## 1 一台机器人一条诊断，四项判断

| 项 | 怎么判 | 要不要基线 |
| --- | --- | --- |
| 热状态 | 同样的运动量下，电机温度比平时高多少 | 要 |
| 定位状态 | 同一个停位，最近几次停得比平时散多少 | 要（动作重复才有） |
| 制动状态 | 制动器合上以后位置还在单方向移动 | 不要 |
| 维护周期 | 累计行程按近期用量推到保养行程的日期 | 不要；要填保养行程 |

## 2 热状态

1. **运动量** = 这一轴转速绝对值的指数平均（时间常数 45 分钟）：电机温度跟着最近一两个小时的活走，不跟着这一刻走。
2. **平时的温度曲线**：基线里按运动量从小到大等分几组，每组取温度中位数，中间线性插值。报告里再合成 低 / 中 / 高 三档给人看。
3. **扣掉整机共同升温**：六轴偏差的中位数 = 车间冷热、换季、柜内环境，各轴都减去它。一轴坏影响不了中位数；六轴一起热不算哪根轴坏，另写一句提示。
4. **分档记温差**：低 / 中 / 高 三档各记各的（在这一档里约一个半小时的平均），取最大的那档比限值：注意 6 ℃、警告 12 ℃
   （★经验值，有现场数据后再校）。夜里活少、发热也少，不等于好了：要等同样忙的时候也降下来才撤。没有国标限值，不出「危险」。

## 3 定位状态

速度为 0 且制动器释放时的位置，归到基线里的某个常停位置；最近 40 次停留（每次停留只取一个值）的离散度与基线比。
★变大只说「停位变散」：位置一般取自电机侧编码器，看不见减速机输出端的间隙，不许说成间隙变大。

## 4 制动状态

从制动器合上后第一拍的位置算起，移动超过 0.05° 注意、0.2° 警告；记住最近一次制动的结果，直到下一次制动。

## 5 纪律

- 不说哪个零件坏了、不给剩余寿命；到限值的日期由页面用各轴温差的历史推算。
- 缺哪一轴、哪一项的数据，就如实写「没有数据」，不影响其它轴。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from math import ceil, exp

from aiintegration import lowfreq as lf
from aiintegration.domains import Domain
from aiintegration.quality import Quality
from aiintegration.types import (
    ROLE_STATUS, STATUS_ATTENTION, STATUS_NORMAL, STATUS_STOPPED, STATUS_WARNING, STOP_LITERAL, STOP_NOT_WRITTEN, STOP_WRITTEN,
    Dataset, Declaration, Finding, Frame, InferOut, InputSpec, OutputSpec, ParamSpec, ProgressSink, TrainedArtifact,
)

REQUIRES = ()

AXES = (1, 2, 3, 4, 5, 6)
BASELINE_FORMAT = "robot-lowfreq-1"
NORMAL_LABEL = "正常"

# ── 热状态 ──
LOAD_TAU = 2700.0          # 秒，运动量的时间常数
WARMUP = 2 * LOAD_TAU      # 运动量攒这么久才可信
GAP_SEC = 1800.0           # 断数超过这么久，运动量从头攒
BINS = 8                   # 平时的温度曲线最多分几组
MIN_BIN = 20               # 一组至少几拍
TIER_TAU = 5400.0          # 秒，每档温差的平均时长（只算在这一档里的时间）
TIER_KEEP = 3 * 86400.0    # 一档这么久没再到过，就不拿它说事
MIN_TIER = 10              # 一档至少几拍
STEP = 180.0               # 秒，通常多久算一拍（头一拍还不知道间隔，估等待时间用）
TEMP_LINE, TEMP_WARN = 6.0, 12.0   # ℃
HOLD_BACK = 1.0            # 已经报了的，要低过限值这么多才撤，免得在限值上来回跳
COMMON_NOTE = 5.0          # 六轴一起偏热到这么多度，提示一句
KELVIN_ABOVE = 200.0       # 库卡有的版本电机温度给开尔文
# ── 定位状态 ──
STILL = 0.05               # °/s，算停住
STOP_GAP = 0.5             # °，相邻两个停位至少隔这么远
MAX_STOPS = 6
MIN_VISITS = 40            # 基线里一个停位至少停过几次
RECENT_VISITS = 40
SPREAD_FLOOR = 0.004       # °
SPREAD_BOUNDS = ((4.0, 0.03), (8.0, 0.08))  # (是平时的几倍, 离散度 °) 两个都到才算
# ── 制动状态 ──
SLIP_LINE, SLIP_WARN = 0.05, 0.2   # °
# ── 维护周期 ──
USE_TAU = 14 * 86400.0     # 日均行程看最近约两周
MIN_USE = 86400.0
TURNS = 1e4 * 360           # 万转 → 度
IDLE_SEC = 1800.0          # 六轴都没动多久算停机

_LEVELS = (STATUS_NORMAL, STATUS_ATTENTION, STATUS_WARNING)
_CN = timezone(timedelta(hours=8))

QUANTITIES = (
    # (角色后缀, 名称, 单位, 必填, 说明)
    ("pos", "位置", "°", True, "ParameterSet.ActualPosition"),
    ("speed", "速度", "°/s", True, "ParameterSet.ActualSpeed；算运动量、判停没停"),
    ("temp", "电机温度", "℃", False, "Motor_1.ParameterSet.MotorTemperature；没有就不判热状态"),
    ("brake", "制动器已释放", "", False, "Motor_1.ParameterSet.BrakeReleased：1 = 释放、0 = 合上；没有就不判制动状态"),
)


class RobotHealth(Domain):
    key = "robot_prediction"
    display = "机器人故障预测模型"
    version = "1.0.1"

    def capabilities(self) -> set[str]:
        return {"infer", "artifact", "train"}

    def required_artifacts(self, params: dict[str, str], roles: tuple[str, ...] = ()) -> tuple[str, ...]:
        return ("baseline",)

    def declare(self) -> Declaration:
        out = lambda key, display, **kw: OutputSpec(key=key, display=display, **{"value_type": "string", "stop_behavior": STOP_NOT_WRITTEN, **kw})
        return Declaration(
            requires_artifacts=("baseline",),
            stateful=True,
            inputs=tuple(InputSpec(role=f"a{i}_{q}", unit=unit, required=need and i == 1, display=f"A{i} {name}", description=desc)
                         for i in AXES for q, name, unit, need, desc in QUANTITIES),
            params=tuple(
                ParamSpec(key=k, display=name, value_type="string", required=False, level="position", description=desc)
                for k, name, desc in (
                    ("service_travel", "各轴保养行程", "A1～A6 每根轴累计转多少万转保养一次，逗号隔开 6 个数，按厂家保养手册填；不填就不推算维护日期"),
                    ("service_used", "各轴已用行程", "启用诊断那一刻，A1～A6 从上次保养起已经转了多少万转，逗号隔开 6 个数；不填按 0 算"),
                )),
            outputs=(
                out("status", "检测状态", role=ROLE_STATUS, stop_behavior=STOP_LITERAL,
                    description="四项里最重的一档。没有限值标准，不出「危险」；六轴半小时没动 → 停机；给不出结论时落坏质量码，不报正常",
                    choices=(*_LEVELS, STATUS_STOPPED), choice_displays=("正常", "注意", "警告", "停机")),
                out("verdict", "结论", headline=True, description="正常，或哪根轴怎么了：温度偏高 / 停位变散 / 制动后位移"),
                out("axis", "预警部位", headline=True, description="最该先看的那根轴；正常时写「无」"),
                out("temp_dev", "最大温差", value_type="float", unit="℃", headline=True, description="六轴里与平时的温差最大的那个"),
                *(out(f"temp_dev_a{i}", f"A{i} 温差", value_type="float", unit="℃",
                      description=f"A{i} 电机温度比同样运动强度下的平时高（正）或低（负）几度，取偏得最多的那一档，已扣掉六轴一起升降的部分") for i in AXES),
                out("detail", "各轴明细", stop_behavior=STOP_WRITTEN, description="JSON：各轴四项的状态与数值，给诊断报告用"),
                out("evidence", "判据摘要", stop_behavior=STOP_WRITTEN, description="用了哪份基线、取了多少数、为什么没给"),
            ),
        )

    # ── 在线 ──────────────────────────────────────────────────────────────
    def infer(self, frame: Frame) -> InferOut:
        t = frame.t_end
        try:
            service = _service(frame.params)
        except ValueError as exc:
            return InferOut(_none(t, Quality.CONFIG_INCOMPLETE, str(exc)))
        series = {r: lf.good_values(v) for r, v in frame.channels.items()}
        if not any(series.values()):
            some = any(len(v) for v in frame.channels.values())
            return InferOut(_none(t, Quality.INPUT_BAD if some else Quality.NO_INPUT,
                                  "有数据但质量全不可信" if some else "一路都没有数据 —— 检查采集通道通不通"))
        art = frame.artifacts.get("baseline")
        if art is None:
            return InferOut(_none(t, Quality.MODEL_NOT_LOADED, "还没有启用基线 —— 请选一段正常生产的时段采基线，时段里最好忙、闲都有"))
        try:
            base = _parse_baseline(art.blob)
        except Exception as exc:  # noqa: BLE001
            return InferOut(_none(t, Quality.MODEL_NOT_LOADED, f"启用的基线用不了：{exc}"))

        last_t = max(p[-1][0] for p in series.values() if p)
        state = json.loads(json.dumps(frame.state)) if frame.state else {}
        if last_t <= state.get("t", 0):
            return InferOut([])                      # 同一批数据不算第二遍
        if state.get("baseline") != art.id:          # 换了基线：运动量、行程接着用，比较的结果从头攒
            state["baseline"] = art.id
            for a in state.get("axes", {}).values():
                for k in ("tier", "visits", "heat"):
                    a.pop(k, None)
        _hold_brake(state, series)
        feats = {i: _features(series, i) for i in AXES}
        step = min(last_t - state["t"], GAP_SEC) if "t" in state else STEP
        dt = _advance(state, feats, last_t, (t - frame.t_start).total_seconds())
        ft = datetime.fromtimestamp(last_t, timezone.utc)

        common, notes = _heat(state, feats, base, dt)
        cells = {i: _cell(state["axes"].get(str(i)), feats[i], base.get(str(i)), service, i, ft) for i in AXES}
        warm = any("dev" in c for c in cells.values())
        worst = max(cells, key=lambda i: (cells[i]["lv"], cells[i].get("dev", -99.0)))
        level = cells[worst]["lv"]
        detail = json.dumps({"axes": {f"A{i}": c for i, c in cells.items()}, "common": common, "load": _load_name(state, base)}, ensure_ascii=False, separators=(",", ":"))
        ev = {"基线": f"#{art.id}，{base['frames']} 个时段", "基线时段": f"{base['from']} 至 {base['to']}", "说明": "；".join(notes) or "与平时比，六轴共同升降的部分已扣掉"}
        fact = [Finding(key="detail", value=detail, quality=Quality.OK, t=ft)]

        if level == 0 and last_t - state["moved"] >= IDLE_SEC:
            ev["说明"] = f"六轴约 {(last_t - state['moved']) / 3600:.1f} 小时没有动，按停机处理"
            return InferOut([Finding(key="status", value=STATUS_STOPPED, quality=Quality.OK, t=ft), *fact,
                             Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False), quality=Quality.OK, t=ft)], state)
        if level == 0 and not warm:
            return InferOut(_none(ft, Quality.INSUFFICIENT_SAMPLES,
                                  "没有电机温度，或基线里没有" if not any(f["temp"] is not None for f in feats.values())
                                  else f"正在攒数据，约{_left(state, step)}后给结论"), state)
        words = [f"A{i} {w}" for i in sorted(cells, key=lambda i: -cells[i]["lv"]) for w in cells[i]["words"]]
        out = [Finding(key="status", value=_LEVELS[level], quality=Quality.OK, t=ft),
               Finding(key="verdict", value="、".join(words) or "正常", quality=Quality.OK, t=ft),
               Finding(key="axis", value=f"A{worst}" if level else "无", quality=Quality.OK, t=ft), *fact,
               Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False), quality=Quality.OK, t=ft)]
        devs = {i: c["dev"] for i, c in cells.items() if "dev" in c}
        out += [Finding(key=f"temp_dev_a{i}", value=v, quality=Quality.OK, t=ft) for i, v in devs.items()]
        if devs:
            out.append(Finding(key="temp_dev", value=max(devs.values()), quality=Quality.OK, t=ft))
        return InferOut(out, state)

    # ── 采基线 ────────────────────────────────────────────────────────────
    def train(self, dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
        if (dataset.algo or "").strip().lower() not in ("", "baseline"):
            raise ValueError(f"不认识的训练算法 {dataset.algo!r}：本模块只会采基线")
        frames = [i.frame for i in sorted((i for i in dataset.items if i.label == NORMAL_LABEL), key=lambda i: i.frame.t_start)]
        state: dict = {}
        heat, visits, used = {i: [] for i in AXES}, {i: [] for i in AXES}, 0
        for n, frame in enumerate(frames):
            series = {r: lf.good_values(v) for r, v in frame.channels.items()}
            if not any(series.values()):
                continue
            _hold_brake(state, series)
            feats = {i: _features(series, i) for i in AXES}
            last_t = max(p[-1][0] for p in series.values() if p)
            if last_t <= state.get("t", 0):
                continue
            _advance(state, feats, last_t, (frame.t_end - frame.t_start).total_seconds())
            used += 1
            for i in AXES:
                a = state["axes"].get(str(i))
                if a and a["age"] >= WARMUP and feats[i]["temp"] is not None:
                    heat[i].append((a["load"], feats[i]["temp"]))
                visits[i] += feats[i]["stops"]
            if n % 200 == 0:
                report.report(0.8 * n / len(frames), f"{n} / {len(frames)}")
        if not used:
            raise ValueError(f"所选时段里取不到够用的数据（训练集 {len(dataset)} 帧，标签 {dataset.label_counts()}）")
        model: dict = {"format": BASELINE_FORMAT, "frames": used, "from": _day(frames[0].t_start), "to": _day(frames[-1].t_end)}
        said = []
        for i in AXES:
            axis: dict = {}
            curve = _curve(heat[i])
            if curve:
                axis["curve"] = curve
                axis["tiers"] = _tiers(heat[i])
                said.append(f"A{i} {curve[0][1]:.0f}～{curve[-1][1]:.0f} ℃")
            stops = _stops(visits[i])
            if stops:
                axis["stops"] = stops
            model[str(i)] = axis
        if not said:
            raise ValueError(f"所选时段学不出平时的温度：要有电机温度，且连续数据超过 {WARMUP / 3600:.1f} 小时再加半小时 —— 请选更长的正常生产时段")
        spans = [max(l for l, _ in h) - min(l for l, _ in h) for h in heat.values() if h]
        if max(spans) <= 0:
            raise ValueError("所选时段里六轴一直没动，像是停机 —— 请选正常生产的时段")
        report.report(0.95, "统计完成")
        n_stops = sum(len(model[str(i)].get("stops", ())) for i in AXES)
        return TrainedArtifact(blob=json.dumps(model, ensure_ascii=False, indent=1).encode("utf-8"), algo="平时的样子（温度曲线、常停位置）",
                               kind="baseline", suffix=".json", feature_count=len(said),
                               meta={"format": BASELINE_FORMAT, "frames": str(used),
                                     "summary": "平时温度：" + "，".join(said) + (f"；常停位置 {n_stops} 个" if n_stops else "；没有重复的停位，不判定位状态")})


# ── 一拍的特征 ────────────────────────────────────────────────────────────
def _hold_brake(state: dict, series) -> None:
    """制动器多半只在变化时才存一条：每条转速的时刻都补上当时的制动状态（沿用上一次的值，跨拍记在 state 里）。

    不补的话，抱着闸却没有制动数据的那几拍会被当成松着闸停在那里，下滑就多报一句「停位变散」。断数半小时以上，记着的值作废。
    """
    held = state.setdefault("held", {})
    first = min((p[0][0] for p in series.values() if p), default=0)
    if first - state.get("t", first) > GAP_SEC:
        held.clear()
    for i in AXES:
        brake, k = series.get(f"a{i}_brake") or [], str(i)
        full, now, n = dict(brake), held.get(k), 0
        for t, _v in series.get(f"a{i}_speed") or []:
            while n < len(brake) and brake[n][0] <= t:
                now, n = brake[n][1], n + 1
            if now is not None:
                full.setdefault(t, now)
        if brake:
            held[k] = brake[-1][1]
        if full:
            series[f"a{i}_brake"] = sorted(full.items())


def _features(series, i: int) -> dict:
    """一根轴这一拍：转速（绝对值平均）、温度、制动后的位置、每次停留的位置。没有的为 None / 空。"""
    pos, speed, temp, brake = (series.get(f"a{i}_{q}") or [] for q, *_ in QUANTITIES)
    temps = [v for _t, v in temp]
    med = lf.median(temps) if temps else None
    if med is not None and med > KELVIN_ABOVE:
        med -= 273.15
    at = dict(pos)
    held = dict(brake)
    stops: list[float] = []
    run: list[float] = []
    for t, v in speed:                           # 一次停留只留一个值：停得久不等于停得多
        still = abs(v) <= STILL and t in at and held.get(t, 1.0) >= 0.5
        if still and (not run or abs(at[t] - run[-1]) <= STOP_GAP):
            run.append(at[t])
            continue
        if run:
            stops.append(lf.median(run))
        run = [at[t]] if still else []
    if run:
        stops.append(lf.median(run))
    return {"speed": sum(abs(v) for _t, v in speed) / len(speed) if speed else None, "temp": med, "stops": stops,
            "on": [at[t] for t, v in brake if v < 0.5 and t in at], "off": any(v >= 0.5 for _t, v in brake)}


def _advance(state: dict, feats, last_t: float, window: float) -> float:
    """推进各轴的运动量、行程与六轴最后一次动的时刻，回这一拍的时长（秒）。"""
    prev = state.get("t")
    gap = last_t - prev if prev else window
    dt = min(gap, GAP_SEC)
    axes = state.setdefault("axes", {})
    state.setdefault("moved", last_t)
    if prev and gap > GAP_SEC:
        state["moved"] += gap       # 断数（停采、断线）那段没人看着，不算「没有动」
    for i, f in feats.items():
        if f["speed"] is None:
            continue
        a = axes.setdefault(str(i), {"age": 0.0, "load": f["speed"], "sum": 0.0, "use": 0.0, "used_for": 0.0})
        if gap > GAP_SEC:
            a["age"], a["load"] = 0.0, f["speed"]
        # 刚开始时取平均、够久以后变成指数平均：不让头一拍的大小拖上几个小时
        a["age"] += dt
        a["load"] += (f["speed"] - a["load"]) * max(1 - exp(-dt / LOAD_TAU), min(1.0, dt / a["age"]))
        a["sum"] += f["speed"] * dt
        a["used_for"] += dt
        a["use"] += (f["speed"] - a["use"]) * max(1 - exp(-dt / USE_TAU), min(1.0, dt / a["used_for"]))
        if f["speed"] > STILL:
            state["moved"] = last_t
    state["t"] = last_t
    return dt


# ── 热状态 ────────────────────────────────────────────────────────────────
def _heat(state: dict, feats, base: dict, dt: float) -> tuple[float, list[str]]:
    """各轴与平时的温差：减掉六轴共同的部分，并进当前这一档。回 (共同部分, 提示)。"""
    raw = {}
    for i, f in feats.items():
        a, curve = state["axes"].get(str(i)), base.get(str(i), {}).get("curve")
        if a and curve and f["temp"] is not None and a["age"] >= WARMUP:
            raw[i] = f["temp"] - _interp(curve, a["load"])
    if not raw:
        return 0.0, []
    # 不到 4 根轴有温度时，中位数会被坏的那根带偏，不扣
    common = lf.median(raw.values()) if len(raw) >= 4 else 0.0
    for i, v in raw.items():
        a = state["axes"][str(i)]
        tier = _tier_of(base[str(i)]["tiers"], a["load"])
        if tier:
            old, n, _t = a.setdefault("tier", {}).get(tier, (0.0, 0, 0))
            a["tier"][tier] = [round(old + (v - common - old) * max(1 - exp(-dt / TIER_TAU), 1 / (n + 1)), 3), min(n + 1, 999), state["t"]]
    notes = [f"六轴一起比平时高 {common:.0f} ℃：先看车间温度、节拍与负载，不算哪根轴的问题"] if common >= COMMON_NOTE else []
    return round(common, 1), notes


def _left(state: dict, step: float) -> str:
    """还要攒多久：运动量攒够以后，还要在同一档里满 MIN_TIER 拍。按攒得最多的那根轴算，往上取整到 10 分钟"""
    axes = state.get("axes", {}).values()
    beats = max((n for a in axes for _v, n, _t in a.get("tier", {}).values()), default=0)
    sec = max(WARMUP - max((a["age"] for a in axes), default=0.0), 0.0) + max(MIN_TIER - beats, 1) * step
    return f" {sec / 3600:.1f} 小时" if sec > 3600 else f" {max(10, ceil(sec / 600) * 10)} 分钟"


def _curve(rows: list[tuple[float, float]]) -> list[list[float]]:
    """(运动量, 温度) → 平时的温度曲线 [[运动量, 温度]…]，按运动量从小到大等分。"""
    n = min(BINS, len(rows) // MIN_BIN)
    if n < 1:
        return []
    s = sorted(rows)
    out: list[list[float]] = []
    for k in range(n):
        part = s[len(s) * k // n:len(s) * (k + 1) // n]
        x, y = lf.median(p[0] for p in part), lf.median(p[1] for p in part)
        if not out or x > out[-1][0]:
            out.append([round(x, 4), round(y, 2)])
    return out


def _interp(curve, x: float) -> float:
    """两头之外取端点，不外推。"""
    if x <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return curve[-1][1]


def _tiers(rows) -> dict:
    """低 / 中 / 高 三档：运动量范围三等分，每档平时温度的 10%～90%。没到过的档不写。"""
    lo, hi = min(r[0] for r in rows), max(r[0] for r in rows)
    out = {}
    for k, name in enumerate(("low", "mid", "high")):
        a, b = lo + (hi - lo) * k / 3, lo + (hi - lo) * (k + 1) / 3
        ts = sorted(t for x, t in rows if a <= x and (x < b or k == 2))
        if len(ts) >= MIN_BIN:
            out[name] = {"from": round(a, 4), "to": round(b, 4), "t": [round(lf.quantile(ts, q), 1) for q in (0.1, 0.5, 0.9)]}
    return out


def _tier_of(tiers: dict, load: float) -> str:
    """现在的运动量落在哪一档；比基线最闲还闲、比最忙还忙的归到两头。"""
    if not tiers:
        return ""
    return min(tiers, key=lambda k: max(tiers[k]["from"] - load, load - tiers[k]["to"], 0.0))


def _load_name(state: dict, base: dict) -> str:
    names = [_tier_of(base.get(k, {}).get("tiers", {}), a["load"]) for k, a in state["axes"].items()]
    names = [n for n in names if n]
    return max(set(names), key=names.count) if names else ""


# ── 定位状态 ──────────────────────────────────────────────────────────────
def _spread(vals) -> float:
    return lf.center_scale(vals, 0.0)[1]


def _stops(vals: list[float]) -> list[list[float]]:
    """全部停留 → 常停的几个位置 [[位置, 平时的离散度]…]，按停的次数取前几个。"""
    groups: list[list[float]] = []
    for v in sorted(vals):
        if groups and v - groups[-1][-1] <= STOP_GAP:
            groups[-1].append(v)
        else:
            groups.append([v])
    top = sorted((g for g in groups if len(g) >= MIN_VISITS), key=len, reverse=True)[:MAX_STOPS]
    return [[round(lf.median(g), 4), round(max(_spread(g), SPREAD_FLOOR), 5)] for g in top]


def _position(a: dict, f: dict, stops) -> tuple[int, float | None]:
    """把这一拍的停留归到常停位置，回 (档, 是平时的几倍)；次数不够回 (0, None)。"""
    box = a.setdefault("visits", {})
    for v in f["stops"]:
        k = min(range(len(stops)), key=lambda j: abs(stops[j][0] - v))
        if abs(stops[k][0] - v) <= 2 * STOP_GAP:
            box[str(k)] = [*box.get(str(k), []), round(v, 4)][-RECENT_VISITS:]
    level, worst = 0, None
    for k, vals in box.items():
        if len(vals) < RECENT_VISITS // 2 or int(k) >= len(stops):
            continue
        s = _spread(vals)
        ratio = s / stops[int(k)][1]
        worst = max(worst or 0.0, ratio)
        level = max(level, sum(ratio >= r and s >= d for r, d in SPREAD_BOUNDS))
    return level, worst


# ── 制动状态 ──────────────────────────────────────────────────────────────
def _brake(a: dict, f: dict) -> float | None:
    """制动器合上以后最多移动了多少度；还没见过制动回 None。"""
    if f["on"]:
        b = a.get("brake")
        if b is None or f["off"] or not b["on"]:      # 新的一次制动，从这一拍最后的位置算起（前面可能还在停下来）
            a["brake"] = {"at": f["on"][-1], "on": True, "slip": 0.0}
        else:
            b["slip"] = round(max(b["slip"], abs(lf.median(f["on"]) - b["at"])), 4)
    elif f["off"] and a.get("brake"):
        a["brake"]["on"] = False
    return a["brake"]["slip"] if a.get("brake") else None


# ── 合成一根轴 ────────────────────────────────────────────────────────────
def _cell(a: dict | None, f: dict, base: dict | None, service, i: int, now: datetime) -> dict:
    """一根轴四项的状态：h 热、p 定位、b 制动、m 维护，各 0 正常 / 1 注意 / 2 警告；没有数据的项不写。"""
    out: dict = {"lv": 0, "words": []}
    if a is None:
        return out
    base = base or {}
    tiers = {k: v for k, (v, n, t) in a.get("tier", {}).items() if n >= MIN_TIER and now.timestamp() - t <= TIER_KEEP and k in base.get("tiers", {})}
    if tiers:
        dev = max(tiers.values())
        was = a.get("heat", 0)
        a["heat"] = sum(dev >= line - (HOLD_BACK if was > k else 0.0) for k, line in enumerate((TEMP_LINE, TEMP_WARN)))
        out["dev"], out["h"] = round(dev, 1), a["heat"]
        if f["temp"] is not None:
            out["temp"] = round(f["temp"], 1)
        # 每档 [平时低, 平时高, 现在]：现在 = 平时的中间值 + 温差，与「与平时温差」同一个口径
        out["tiers"] = {k: [v["t"][0], v["t"][2], round(v["t"][1] + tiers[k], 1)] for k, v in base["tiers"].items() if k in tiers}
        if a["heat"]:
            out["words"].append("温度偏高")
    if base.get("stops"):
        lv, ratio = _position(a, f, base["stops"])
        if ratio is not None:
            out["p"] = lv
            if lv:
                out["words"].append("停位变散")
    slip = _brake(a, f)
    if slip is not None:
        out["b"] = sum(slip >= x for x in (SLIP_LINE, SLIP_WARN))
        if out["b"]:
            out["words"].append("制动后位移")
    if service and a["used_for"] >= MIN_USE and a["use"] > 0:
        limit, used = service[i - 1]
        left = (limit - used) * TURNS - a["sum"]
        days = min(left / (a["use"] * 86400), 3650.0)
        out["m"], out["due"] = int(left <= 0), (now + timedelta(days=max(days, 0.0))).astimezone(_CN).strftime("%Y-%m")
        if out["m"]:
            out["words"].append("到保养行程")
    out["lv"] = max(out.get(k, 0) for k in "hpbm")
    return out


def _service(params) -> list[tuple[float, float]] | None:
    """两个保养参数 → [(保养行程, 已用)…]；没填保养行程回 None。填错了抛 ValueError，不猜。"""
    def six(key: str, name: str):
        raw = (params.get(key) or "").replace("，", ",").strip()
        if not raw:
            return None
        try:
            vals = [float(x) for x in raw.split(",")]
        except ValueError:
            raise ValueError(f"「{name}」要填 6 个数、用逗号隔开，现在是 {raw!r}") from None
        if len(vals) != 6 or min(vals) < 0:
            raise ValueError(f"「{name}」要填 6 个不小于 0 的数，现在是 {raw!r}")
        return vals
    limit, used = six("service_travel", "各轴保养行程"), six("service_used", "各轴已用行程")
    return list(zip(limit, used or [0.0] * 6)) if limit else None


def _day(t: datetime) -> str:
    return t.astimezone(_CN).strftime("%Y-%m-%d")


def _parse_baseline(blob: bytes) -> dict:
    m = json.loads(blob.decode("utf-8"))
    if not isinstance(m, dict) or m.get("format") != BASELINE_FORMAT:
        raise ValueError(f"基线格式不是 {BASELINE_FORMAT}")
    if not any(isinstance(m.get(str(i)), dict) and m[str(i)].get("curve") for i in AXES) or not (m.get("from") and m.get("to")):
        raise ValueError("基线内容不全")
    return m


def _none(t, quality: Quality, why: str) -> list[Finding]:
    """给不出结论：主要几条与判据摘要落同一个码，摘要写原因（坏质量也带值，同 servo_prediction）。"""
    return [Finding(key=k, value=None, quality=quality, t=t) for k in ("status", "verdict", "axis", "temp_dev")] + [
        Finding(key="evidence", value=why, quality=quality, t=t)]
