"""低频算法共用件：测采样间隔、低频 / 高频自动选择、基线统计、按天趋势（AICloud docs/31A §6）。

`servo_prediction`、`press_prediction` 都要用，而域之间互不 import，所以放在骨架包里。
★只用标准库；只做算术，不认识任何一个域的角色名、结论名。
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from .types import ParamSpec, Sample

MODE_AUTO, MODE_LOW, MODE_HIGH = "auto", "low", "high"
MODE_TEXT = {MODE_LOW: "低频算法", MODE_HIGH: "高频模型"}
P_MODE = "sampling_mode"

#: 连续几拍都测得该换才换。★网络抖一下、补传一批数据都会让某一拍的间隔失真，一拍就换会来回跳。
SWITCH_TICKS = 3
#: 实测采样率与模型采样率的相对容差，超出就不喂高频模型（与两个域的 SPAN_TOLERANCE 同值）。
RATE_TOLERANCE = 0.25
#: 四分位距 → 标准差
IQR_TO_SIGMA = 1.349
#: 按天趋势：最多留几天、至少几天才说走向
TREND_KEEP_DAYS, TREND_MIN_DAYS = 30, 5
DAY_SEC = 86400


def mode_param() -> ParamSpec:
    """「算法选择」参数，两个域同一份声明。"""
    return ParamSpec(
        key=P_MODE, display="算法选择", value_type="enum",
        choices=(MODE_AUTO, MODE_LOW, MODE_HIGH), choice_displays=("自动", "低频算法", "高频模型"),
        default=MODE_AUTO, has_default=True, required=False, level="position",
        description="自动：按输入测点的实际采集间隔、以及高频模型要的几路齐不齐来选，连续几拍一致才切换。"
                    "低频算法与这台设备自己的正常数据（基线）比；高频模型要先导入模型工件")


def setting_of(params: Mapping[str, str]) -> str | None:
    """参数取值；留空按自动，不认识的回 None（由域落「配置不全」，不猜）。"""
    raw = (params.get(P_MODE, "") or MODE_AUTO).strip().lower()
    return raw if raw in (MODE_AUTO, MODE_LOW, MODE_HIGH) else None


def good_values(samples: Iterable[Sample]) -> list[tuple[float, float]]:
    """好质量的数值样本 → 按时刻排好的 [(纪元秒, 值)]。布尔、文字、NaN 不算。"""
    out = [(s.t.timestamp(), float(s.value)) for s in samples
           if s.quality.is_good() and isinstance(s.value, (int, float))
           and not isinstance(s.value, bool) and math.isfinite(s.value)]
    out.sort(key=lambda p: p[0])
    return out


def add_blind(state: dict, last_t: float, longest: float) -> None:
    """断数（停采、断线）满 `longest` 秒的那几段累计进 `state["blind"]`，算「多久没动静」时扣掉。

    ★不扣的话，停采一夜再恢复，头几拍会说「扭矩约 10 小时没有变化，按停机处理」—— 那段其实没人看着。
    ★只扣长的：短的单靠自己撑不到停机门槛，而不变的值本来就存得稀。有了动静由调用方清掉。
    """
    gap = last_t - state.get("seen", last_t)
    state["seen"] = last_t
    if gap >= longest:
        state["blind"] = state.get("blind", 0.0) + gap


def sample_interval(series: Iterable[Sequence[tuple[float, float]]]) -> float | None:
    """这一帧的采集间隔（秒）：各路相邻样本间隔的中位数，取**最快**的一路。样本不够测不出时回 None。

    ★取最快而不是最慢：实时库对不变的值会少存，温度这类慢量看着比实际采得稀。
    """
    best = None
    for pts in series:
        ts = sorted({p[0] for p in pts})
        if len(ts) < 2:
            continue
        gap = quantile(sorted(b - a for a, b in zip(ts, ts[1:])), 0.5)
        if gap > 0 and (best is None or gap < best):
            best = gap
    return best


def interval_at_least(interval: float | None, series: Iterable[Sequence], window_sec: float) -> float | None:
    """选算法用的间隔：测得出就用测得的；一窗里只有一条，说明至少隔一窗那么久；一条都没有回 None。"""
    return interval if interval is not None else (window_sec if any(len(p) for p in series) else None)


def rate_matches(interval: float, rate_hz: float) -> bool:
    return abs(interval * rate_hz - 1.0) <= RATE_TOLERANCE


def choose_mode(setting: str, prev: Mapping | None, *, high_bound: bool,
                interval: float | None, rate_hz: float) -> tuple[str, dict]:
    """选这一拍用哪套算法，回 (模式, 新的切换状态)。

    `high_bound`：高频模型要的几路是不是都绑了点 —— 没绑全，采得再快也喂不了，直接走低频。
    `interval`：实测间隔；None（这一拍没数据或太少）⇒ 沿用上一拍，不因为断一会儿就换算法。
    """
    if setting in (MODE_LOW, MODE_HIGH):
        return setting, {"mode": setting, "n": 0}
    if not high_bound:
        return MODE_LOW, {"mode": MODE_LOW, "n": 0}
    cur = (prev or {}).get("mode")
    cur = cur if cur in (MODE_LOW, MODE_HIGH) else None
    if interval is None:
        return cur or MODE_HIGH, ({"mode": cur, "n": int((prev or {}).get("n") or 0)} if cur else {})
    want = MODE_HIGH if rate_matches(interval, rate_hz) else MODE_LOW
    if cur is None or want == cur:
        return want, {"mode": want, "n": 0}
    n = int((prev or {}).get("n") or 0) + 1
    return (want, {"mode": want, "n": 0}) if n >= SWITCH_TICKS else (cur, {"mode": cur, "n": n})


def interval_text(interval: float | None) -> str:
    if interval is None:
        return "测不出（这一拍样本太少）"
    if interval < 1:
        return f"约每秒 {1 / interval:.3g} 次"
    return f"约 {interval:.3g} 秒一次" if interval < 120 else f"约 {interval / 60:.3g} 分钟一次"


# ── 统计 ──────────────────────────────────────────────────────────────────
def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """线性插值分位数（与 numpy 缺省口径一致）。"""
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def median(vals: Iterable[float]) -> float:
    return quantile(sorted(vals), 0.5)


def center_scale(vals: Iterable[float], floor: float) -> tuple[float, float]:
    """(中位数, 离散度)。离散度 = 四分位距折成标准差，不小于 `floor`：
    正常段特别平稳时离散度趋近 0，不设下限的话一点点变化就是几十倍偏离。"""
    s = sorted(vals)
    return quantile(s, 0.5), max((quantile(s, 0.75) - quantile(s, 0.25)) / IQR_TO_SIGMA, floor)


# ── 按天趋势 ──────────────────────────────────────────────────────────────
def push_day(days: Sequence[Sequence[float]] | None, t: float, value: float) -> list[list[float]]:
    """把一个值并进当天的均值，回新的 [[天序号, 均值, 个数]…]，只留最近 30 天。"""
    out = [list(d) for d in (days or [])]
    day = int(t // DAY_SEC)
    if out and out[-1][0] == day:
        _d, mean, n = out[-1]
        out[-1] = [day, mean + (value - mean) / (n + 1), n + 1]
    elif not out or day > out[-1][0]:
        out.append([day, value, 1])
    return out[-TREND_KEEP_DAYS:]


def slope_per_day(days: Sequence[Sequence[float]]) -> float | None:
    """每天变化多少（Theil–Sen：两两斜率的中位数，个别异常天带不偏）。天数不够回 None。

    ★只说走向，不外推「还能用几天」：没有这类设备从正常到坏的真实数据，外推的天数没有依据。
    """
    if len(days) < TREND_MIN_DAYS:
        return None
    return median((b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(days) for b in days[i + 1:])
