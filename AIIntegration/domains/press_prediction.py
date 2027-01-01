"""压装机故障预测模型 —— 高频：位移 / 速度 / 力 三路 50 Hz 判压装故障；低频：逐次压装的最终力、最终位移与平时比。

> 高频模型见 AICloud docs/31A §3.4、§5（瑞腾压装模型迁移）；低频与自动选择见 §6（2026-12-26 用户定）。

---

## 0.0 两套算法，自动选

| 算法 | 什么时候用 | 要什么 |
| --- | --- | --- |
| 高频模型（§0.1～0.5，原样保留） | 位移、速度、力都绑了，实测采样率对得上模型（50 Hz） | 模型工件 |
| 低频算法（§0.6） | 其余情况：现场经 4G 约 2 秒一轮，PLC 给实时位移 / 力与最终位移 / 力，没有速度 | 这台自己的基线 |

参数 `sampling_mode`：自动 / 只用低频 / 只用高频。自动时连续 3 拍测得该换才换（`aiintegration.lowfreq.choose_mode`）。
★光采得快不够：没有速度就喂不了高频模型，仍走低频。用了哪套、实测间隔多少，每拍写在结论里。

## 0.1 做什么

取一段（绑定的窗长，演示配 60 秒）位移、速度、力三路 50 Hz 样本，**照原项目推理**（`ai_diagnosis/v4/backend/press_diagnosis/infer.py`
`predict_rows(…, 'cnn_lstm')`）给出结论：

1. 在这段里**均匀取 W 个窗口**（W = 模型元数据 `windows`，原项目 12），每窗长 = 模型输入的时间维（原项目 500 点 = 10 秒）；
2. 每窗过模型得 6 类 logits → softmax → W 窗取平均；
3. **只留在用的类别**（模型元数据 `active_classes`，原项目 `ACTIVE_LABELS`：正常压装 / 卡滞 / 压装不到位 / 配合间隙异常），
   对这几个平均概率**再做一次 softmax** 得结论与概率。
   ★第 3 步是原项目的写法（对概率再 softmax 会把差距压扁），照搬是为了与原项目同一段数据出同一个结论 ——
     改了就不是「迁移原模型」了。界面须注明本模型**不判漏装、零件破裂**（原项目那两类不在用）。

| 结论 | 说明 |
| --- | --- |
| 检测状态 | 正常压装 → 正常；卡滞 / 压装不到位 / 配合间隙异常 → 警告（这批压装件质量有问题、要查，不到立即停机）。原项目没有分级，不按概率另分档 |
| 结论 | 在用类别之一 |
| 概率 | 第 3 步后该结论的概率 |
| 判据摘要 | 工件、取了多少点几个窗、各类概率 |

## 0.2 ★为什么是三路标量、不是一个结构值

AIIntegration 原定案（`doc/结构值点定案.md` P3、暂存的 `press_fit` 模块）把一次压装做成**一个结构值**、按位移重采样。
迁移时查实（2026-12-23）：

- 原模型本身**按时间切窗**（50 Hz × 10 秒、一段均匀 12 窗），不按位移；按位移重采样喂进去就不是原模型了；
- 平台网关的 MQTT 采集通道只收标量数值，结构值（数组字段）现在进不来；
- 10 Hz 的伺服已经证明亚秒标量点能按原始样本取窗（`servo_prediction`，AICloud docs/31A §5）。

⇒ 三路 50 Hz 标量点、按时间取窗，与原模型的输入一一对应。

## 0.3 ★本域不内置模型

原权重由平台导出 ONNX（`devproject/scripts/ruiteng-onnx/export_press.py`，scaler 烘进图，与原入口逐段对照），作为外部工件导入。
没启用工件 ⇒ 整组落 `MODEL_NOT_LOADED`，不拿默认模型顶。

## 0.4 ★模型必须自述的几件（缺一件就拒）

`channels`（三路的**顺序**）、`rate_hz`、`classes`（模型输出的**下标次序**）、`active_classes`（在用的、须是 classes 的子集）、
`windows`（一段取几窗）、`normalization`（`builtin` 或 `zscore` + `scaler_mean` / `scaler_std`）。
这几件运行期都不报错、只会给出像样的错结论，所以只能在导入时挡。

## 0.5 纪律

- 不补数、不插值、不重采样：一段不足一窗就说不够；三路取同样多的点（各取末尾 N 个，N = 三路里最少的）。
- 一路坏就不算；疏密对不上 50 Hz（跨度差 25% 以上）就不算，不拉伸时间轴。

## 0.6 低频算法

1. **认出每一次压装**：最终位移或最终力变了，就是压完一次（PLC 压完才更新这两个值并保持到下次）。
   PLC 若在开压时把两个值清零，清零本身不算一次。★没有压装计数：两次压装比采集间隔还近，会合成一次；两次结果完全相同，会漏一次。
2. **与平时比**：没有工艺合格范围，用基线（一段正常生产里的各次压装）的中位数与离散度，看这一次偏离多少倍。
   ⇒ 只能说「与平时不一样」，**不能说「不合格」**。
3. **型号混做**：没有型号信号，采基线时按结果自动分组（两组隔得远、每组够多次才分），在线与最近的一组比；哪组都对不上就说「没见过的型号或异常」。
4. **检测状态**：最近一次异常 → 注意；最近 10 次里 3 次及以上异常 → 警告；同一组最近 20 次整体偏了 → 注意。没有标准依据，不出「危险」。
   两小时没压 → 停机。
5. 逐次结论（结论、偏离倍数、力偏差、位移偏差）只在有新的一次时写，时刻是那次压装的时刻；检测状态每拍写。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

REQUIRES = ("numpy", "onnxruntime")

import numpy as np
import onnxruntime as ort

from aiintegration import lowfreq as lf
from aiintegration.domains import Domain
from aiintegration.quality import Quality
from aiintegration.types import (
    ROLE_STATUS, STATUS_ATTENTION, STATUS_NORMAL, STATUS_STOPPED, STATUS_WARNING, STOP_LITERAL, STOP_NOT_WRITTEN,
    Dataset, Declaration, Finding, Frame, InferOut, InputSpec, OutputSpec, ProgressSink, TrainedArtifact,
)

#: 三路。★顺序即原项目 SIGNAL_COLUMNS（position_mm, velocity_mm_s, force_N）；模型元数据 channels 必须是这三个的一个排列。
CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("position", "压入深度（位移）", "mm"),
    ("velocity", "压装速度", "mm/s"),
    ("force", "压装力", "N"),
)
CHANNEL_ROLES = tuple(c[0] for c in CHANNELS)
CLASS_NORMAL = "正常压装"
#: 原项目 label_mapping_press.json 的 6 类（模型输出可以是它们的任意排列，由元数据 classes 说）
KNOWN_CLASSES = ("正常压装", "漏装", "压装不到位", "卡滞", "配合间隙异常", "零件破裂")
#: 一段的跨度与「点数 / 采样率」的相对容差
SPAN_TOLERANCE = 0.25

# ── 低频算法（§0.6）──────────────────────────────────────────────────────
#: 高频模型的标称采样率；启用了工件时以工件自述为准。
NOMINAL_RATE_HZ = 50.0
FINAL_DEPTH, FINAL_FORCE = "final_position", "final_force"
SETTLE_SEC = 1.0           # 两个最终值前后脚到，隔这么久没再变才算压完（与 1.5 个采集间隔取大）
RESET_EPS = 1e-3           # 两个最终值都小于它 = PLC 清零，不算一次压装
MIN_BASELINE_PRESSES = 50  # 基线至少几次压装
MIN_GROUP = 10             # 一个型号组至少几次
GROUP_GAP = 6.0            # 两组之间的空当至少是组内离散度的几倍
GROUP_GAP_REL = 0.02       # …且至少是数值的 2%
MINOR_GROUP = 0.1          # 不到总次数这个比例的型号组，采基线时提醒人核对
SCALE_FLOOR = 0.005        # 离散度下限：中位数的 0.5%
PRESS_Z = 4.0              # 单次偏离几倍算异常（★经验值：正常波动几乎到不了，有现场数据后再校）
UNKNOWN_REL = 0.3          # 力与位移都差三成以上，按没见过的型号处理
DRIFT_Z, DRIFT_N, DRIFT_MIN = 2.0, 20, 10  # 整批偏移：同组最近 20 次（至少 10 次）的中位数偏几倍
RECENT_N, RECENT_BAD = 10, 3
KEEP_PRESSES = 60
IDLE_SEC = 7200.0
BASELINE_FORMAT = "press-lowfreq-1"
NORMAL_LABEL = "正常"
UNKNOWN_VERDICT = "没见过的型号或异常"


def status_of(label: str) -> str:
    """结论 → 检测状态（§0.1）。"""
    return STATUS_NORMAL if label == CLASS_NORMAL else STATUS_WARNING


class _PressOnnx:
    """已校验的压装模型。构造即校验 —— 校验不过就抛。★与 servo_prediction / vfd_prediction 的同类各写各的（域之间互不 import）。"""

    def __init__(self, model_bytes: bytes) -> None:
        self.sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
        ins = self.sess.get_inputs()
        if len(ins) != 1:
            raise ValueError(f"模型有 {len(ins)} 个输入，本域只会喂一个时序张量")
        self.input_name = ins[0].name
        shape = list(ins[0].shape)
        if len(shape) != 3:
            raise ValueError(f"输入形状 {shape} 不是三维 (batch, …, …)")
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.channels = _split(meta.get("channels", ""))
        if not self.channels:
            raise ValueError("模型元数据缺 `channels` —— 必须写明三路的顺序（顺序喂错不报错，只给自信的错结论）")
        _check_set(self.channels, CHANNEL_ROLES, "channels", "路")
        self.classes = _split(meta.get("classes", ""))
        if not self.classes:
            raise ValueError("模型元数据缺 `classes` —— 必须写明模型输出的类别次序")
        unknown = [c for c in self.classes if c not in KNOWN_CLASSES]
        if unknown or len(set(self.classes)) != len(self.classes):
            raise ValueError(f"`classes` 有不认得或重复的类别：{self.classes}；本域认的是 {list(KNOWN_CLASSES)}")
        self.active = _split(meta.get("active_classes", ""))
        if not self.active:
            raise ValueError("模型元数据缺 `active_classes` —— 原项目只报在用的几类（不判漏装、零件破裂），必须写明是哪几类")
        if any(c not in self.classes for c in self.active) or len(set(self.active)) != len(self.active):
            raise ValueError(f"`active_classes` 必须是 classes 的子集且不重复：{self.active}")
        if CLASS_NORMAL not in self.active:
            raise ValueError(f"`active_classes` 里没有「{CLASS_NORMAL}」—— 判不出正常的模型不能用")
        try:
            self.rate_hz = float(str(meta.get("rate_hz", "")).strip())
        except ValueError:
            raise ValueError(f"模型元数据缺 `rate_hz` 或不是数：{meta.get('rate_hz')!r}") from None
        if not self.rate_hz > 0:
            raise ValueError(f"`rate_hz` 必须为正，收到 {self.rate_hz}")
        try:
            self.windows = int(str(meta.get("windows", "")).strip())
        except ValueError:
            raise ValueError(f"模型元数据缺 `windows`（一段取几窗）或不是整数：{meta.get('windows')!r}") from None
        if not self.windows >= 1:
            raise ValueError(f"`windows` 至少 1，收到 {self.windows}")
        norm = str(meta.get("normalization", "")).strip().lower()
        if norm not in ("builtin", "zscore"):
            raise ValueError("模型元数据缺 `normalization`（应为 `builtin` 或 `zscore`）—— 原项目 scaler 在模型外，"
                             f"三路量纲差三个数量级，漏做归一化不报错、只给像样的错概率；收到 {norm!r}")
        self.normalization = norm
        self.mean = self.std = None
        if norm == "zscore":
            self.mean = _nums(meta.get("scaler_mean", ""), len(self.channels), "scaler_mean")
            self.std = _nums(meta.get("scaler_std", ""), len(self.channels), "scaler_std")
            if not np.all(self.std > 0):
                raise ValueError("`scaler_std` 里有非正数 —— 除下去会得到 inf/nan")
        n = len(self.channels)
        c1, c2 = _dim_eq(shape[1], n), _dim_eq(shape[2], n)
        if c1 and c2:
            raise ValueError(f"输入形状 {shape} 两维都等于 {n}，分不清哪一维是通道")
        if not (c1 or c2):
            raise ValueError(f"输入形状 {shape} 没有哪一维等于通道数 {n}")
        self.channels_first = c1
        t_dim = shape[2] if c1 else shape[1]
        if not isinstance(t_dim, int) or t_dim <= 0:
            raise ValueError(f"时间维是 {t_dim!r}（动态）—— 本域要模型把窗口长度固定下来")
        self.window_len = int(t_dim)
        outs = self.sess.get_outputs()
        if len(outs) != 1:
            raise ValueError(f"模型有 {len(outs)} 个输出，本域只认一个分类输出")
        self.output_name = outs[0].name

    def predict(self, mat: "np.ndarray") -> dict:
        """`mat` 是 (N, 3)，列序 = self.channels，N ≥ window_len。照原项目：均匀取窗 → 每窗 softmax → 平均 → 留在用类别再 softmax。"""
        if self.normalization == "zscore":
            mat = (mat - self.mean) / self.std
        n = len(mat)
        starts = np.linspace(0, n - self.window_len, num=min(self.windows, n - self.window_len + 1), dtype=int)
        probs = []
        for s in starts:
            w = mat[int(s): int(s) + self.window_len]
            x = w.T if self.channels_first else w
            raw = self.sess.run([self.output_name], {self.input_name: np.ascontiguousarray(x[None, ...], dtype=np.float32)})[0]
            vec = np.asarray(raw).reshape(-1).astype(np.float64)
            if vec.size != len(self.classes):
                raise ValueError(f"模型输出 {vec.size} 个数，而 `classes` 说有 {len(self.classes)} 类")
            probs.append(_softmax(vec))
        mean = np.mean(probs, axis=0)
        p = _softmax(mean[[self.classes.index(c) for c in self.active]])
        i = int(np.argmax(p))
        return {"label": self.active[i], "prob": float(p[i]), "probs": dict(zip(self.active, (float(v) for v in p))), "windows": len(starts)}


def _split(s: str) -> list[str]:
    return [p.strip() for p in str(s or "").replace("，", ",").split(",") if p.strip()]


def _check_set(got: list[str], want: tuple[str, ...], what: str, unit: str) -> None:
    unknown = [c for c in got if c not in want]
    if unknown:
        raise ValueError(f"`{what}` 里有本域不认得的项 {unknown}；本域的是 {list(want)}")
    if len(set(got)) != len(got):
        raise ValueError(f"`{what}` 有重复：{got}")
    if len(got) != len(want):
        raise ValueError(f"`{what}` 只有 {len(got)} {unit}，缺 {[c for c in want if c not in got]}")


def _nums(raw: str, n: int, what: str) -> "np.ndarray":
    parts = _split(raw)
    if not parts:
        raise ValueError(f"`normalization=zscore` 却没给 `{what}`")
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"`{what}` 里有不是数的项：{raw!r}") from None
    if len(vals) != n:
        raise ValueError(f"`{what}` 有 {len(vals)} 个数，应为 {n} 个（每路一个）")
    arr = np.asarray(vals, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"`{what}` 里有 NaN/Inf")
    return arr


def _dim_eq(dim, n: int) -> bool:
    return isinstance(dim, int) and dim == n


def _softmax(v: "np.ndarray") -> "np.ndarray":
    z = np.exp(v - float(np.max(v)))
    return z / float(z.sum())


def _name_of(role: str) -> str:
    for r, name, _u in CHANNELS:
        if r == role:
            return name
    return role


class PressHealth(Domain):
    key = "press_prediction"
    former_keys = ("press_health",)  # 2026-12-26 改名；存量数据由服务启动时就地改过来（domainrename）
    display = "压装机故障预测模型"
    #: 2.0.0（2026-12-26，docs/31A §6）：加低频算法与自动选择；高频模型那条路不变
    version = "2.0.1"
    _CODED = ("status", "verdict", "probability")

    def __init__(self) -> None:
        self._models: dict[int, _PressOnnx] = {}

    def capabilities(self) -> set[str]:
        # `train` = 低频算法采基线；高频模型只能外部导入（原项目训练代码不在本机）
        return {"infer", "artifact", "train"}

    def required_artifacts(self, params: dict[str, str], roles: tuple[str, ...] = ()) -> tuple[str, ...]:
        """自动时按绑了哪几路算：位移、速度、力齐的用高频模型，否则用基线。参数非法时两样都回。"""
        setting = lf.setting_of(params)
        if setting is None:
            return ("model", "baseline")
        high = setting == lf.MODE_HIGH or (setting == lf.MODE_AUTO and set(CHANNEL_ROLES) <= set(roles))
        return ("model",) if high else ("baseline",)

    def declare(self) -> Declaration:
        return Declaration(
            requires_artifacts=("model", "baseline"),
            # 跨帧：认压装要知道上一次的最终值；最近各次、按天趋势、切换计数
            stateful=True,
            inputs=tuple(InputSpec(role=role, unit=unit, required=(role != "velocity"), display=name,
                                   description=f"{name}（实时值）" + ("；只有高频模型要" if role == "velocity" else ""))
                         for role, name, unit in CHANNELS) + (
                InputSpec(role=FINAL_DEPTH, unit="mm", required=False, group="final", group_display="每次压装的结果",
                          display="最终位移", description="压完一次后的位移，保持到下一次；低频算法要"),
                InputSpec(role=FINAL_FORCE, unit="N", required=False, group="final", group_display="每次压装的结果",
                          display="最终力", description="压完一次后的力，保持到下一次；低频算法要"),
            ),
            params=(lf.mode_param(),),
            outputs=(
                OutputSpec(key="status", display="检测状态", value_type="string", role=ROLE_STATUS, stop_behavior=STOP_LITERAL,
                           description="高频模型：正常压装 → 正常，其余 → 警告。低频算法：最近一次异常或整批偏移 → 注意，最近 10 次有 3 次异常 → 警告，"
                                       "两小时没压 → 停机。没有合格范围作依据，不出「危险」；给不出结论时落坏质量码，不报正常",
                           choices=(STATUS_NORMAL, STATUS_ATTENTION, STATUS_WARNING, STATUS_STOPPED),
                           choice_displays=("正常", "注意", "警告", "停机")),
                OutputSpec(key="verdict", display="结论", value_type="string", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description="高频模型：正常压装 / 卡滞 / 压装不到位 / 配合间隙异常。低频算法：逐次写，正常压装，或疑似卡滞、疑似压装不到位、疑似配合间隙偏大等。"
                                       "★两套都不判漏装、零件破裂"),
                OutputSpec(key="probability", display="概率", value_type="float", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description="只有高频模型写：该结论的概率 0~1（照原项目：12 窗平均后只留在用类别再归一）。★是模型的自评，不是可靠度"),
                OutputSpec(key="score", display="偏离倍数", value_type="float", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description=f"只有低频算法写：这一次的力、位移偏离平时多少倍正常波动，取大的；{PRESS_Z:g} 以下属正常波动"),
                OutputSpec(key="force_dev", display="最终力偏差", value_type="float", unit="%", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：这一次的最终力比平时大（正）或小（负）百分之几"),
                OutputSpec(key="depth_dev", display="最终位移偏差", value_type="float", unit="mm", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：这一次的最终位移比平时深（正）或浅（负）多少"),
                OutputSpec(key="press_count", display="压装次数", value_type="int", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：启用这条基线以来认出的压装次数。PLC 没给计数，是按最终值变化数的，可能少数"),
                OutputSpec(key="trend", display="趋势", value_type="string", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：最近 20 次有没有整批偏移、按天看力的走向"),
                OutputSpec(key="mode", display="所用算法", value_type="string",
                           description="这一拍用的是哪套算法", choices=(lf.MODE_LOW, lf.MODE_HIGH),
                           choice_displays=(lf.MODE_TEXT[lf.MODE_LOW], lf.MODE_TEXT[lf.MODE_HIGH])),
                OutputSpec(key="sample_interval", display="实测采集间隔", value_type="float", unit="s",
                           description="这一拍输入测点相邻两条数据隔多久（取最快的一路）"),
                OutputSpec(key="evidence", display="判据摘要", value_type="string",
                           description="用了哪个工件、取了多少点几个窗、各类概率；没给结论时写原因"),
            ),
        )

    def validate_artifact(self, kind: str, blob: bytes) -> tuple[str, dict[str, str]]:
        if kind != "model":
            return f"本域只接受 kind=model 的工件，收到 {kind!r}", {}
        try:
            m = _PressOnnx(bytes(blob))
        except Exception as exc:  # noqa: BLE001
            return f"不是可用的压装 ONNX 模型：{type(exc).__name__}: {exc}", {}
        meta = m.sess.get_modelmeta().custom_metadata_map or {}
        facts = {k: str(meta[k])[:300] for k in ("description", "version", "license", "date", "algo") if k in meta}
        facts.update(channels=",".join(m.channels), classes=",".join(m.classes), active_classes=",".join(m.active),
                     rate_hz=f"{m.rate_hz:g}", windows=str(m.windows), window_len=str(m.window_len),
                     normalization=m.normalization, layout="(batch, 通道, 时间)" if m.channels_first else "(batch, 时间, 通道)")
        return "", facts

    def infer(self, frame: Frame) -> InferOut:
        t = frame.t_end
        setting = lf.setting_of(frame.params)
        if setting is None:
            return InferOut(self._none(t, Quality.CONFIG_INCOMPLETE,
                                       f"算法选择 {lf.P_MODE}={frame.params.get(lf.P_MODE)!r} 不认识 —— 须为 auto / low / high，不猜"))
        series = {r: lf.good_values(v) for r, v in frame.channels.items()}
        interval = lf.sample_interval(series.values())
        mode, switch = lf.choose_mode(setting, frame.state.get("switch"), rate_hz=self._rate(frame),
                                      interval=lf.interval_at_least(interval, series.values(), (t - frame.t_start).total_seconds()),
                                      high_bound=set(CHANNEL_ROLES) <= set(frame.channels))
        if mode == lf.MODE_HIGH:
            out, state = self._high(frame), dict(frame.state)
        else:
            out, state = self._low(frame, series, interval)
        state["switch"] = switch
        if interval is not None:
            out += [Finding(key="mode", value=mode, quality=Quality.OK, t=t),
                    Finding(key="sample_interval", value=round(interval, 3), quality=Quality.OK, t=t)]
        return InferOut(out, state if state != frame.state else None)

    def _rate(self, frame: Frame) -> float:
        """高频模型要的采样率：有可用工件以它自述为准。工件坏了在这里不报 —— 走到高频那条路时会如实落码。"""
        art = frame.artifacts.get("model")
        if art is None:
            return NOMINAL_RATE_HZ
        try:
            return self._model_of(art).rate_hz
        except Exception:  # noqa: BLE001 —— 见上
            return NOMINAL_RATE_HZ

    # ── 低频算法（§0.6）────────────────────────────────────────────────────
    def _low(self, frame: Frame, series, interval: float | None) -> tuple[list[Finding], dict]:
        t, state = frame.t_end, dict(frame.state)
        if FINAL_DEPTH not in frame.channels or FINAL_FORCE not in frame.channels:
            return self._none_low(t, Quality.CONFIG_INCOMPLETE,
                                  f"用低频算法（实测{lf.interval_text(interval)}），要接「最终位移」「最终力」两个点"), state
        if not series[FINAL_DEPTH] and not series[FINAL_FORCE]:
            if any(len(v) for v in frame.channels.values()):
                return self._none_low(t, Quality.INPUT_BAD, "最终位移、最终力这一段没有可信的数据"), state
            return self._none_low(t, Quality.NO_INPUT, "一路都没有数据 —— 检查采集通道通不通"), state

        # 认压装不等基线：没采基线时也把最近各次攒着，启用基线后马上能比
        last_t = max(p[-1][0] for p in (series[FINAL_DEPTH], series[FINAL_FORCE]) if p)
        track, fresh = _find_presses(state.get("track"), series, interval, frame.t_end.timestamp())
        state["track"] = track
        state["presses"] = (list(state.get("presses", [])) + fresh)[-KEEP_PRESSES:]
        art = frame.artifacts.get("baseline")
        if art is None:
            return self._none_low(t, Quality.MODEL_NOT_LOADED,
                                  f"用低频算法（实测{lf.interval_text(interval)}），还没有启用基线 —— 请选一段正常生产的时段采基线"), state
        try:
            groups = _parse_baseline(art.blob)["groups"]
        except Exception as exc:  # noqa: BLE001
            return self._none_low(t, Quality.MODEL_NOT_LOADED, f"启用的基线用不了：{exc}"), state
        lf.add_blind(state, last_t, IDLE_SEC)
        if state.get("baseline") != art.id:
            state.update(baseline=art.id, count=0, days=[], since=last_t)
            state.pop("blind", None)
        state["count"] = int(state.get("count", 0)) + len(fresh)

        ft = datetime.fromtimestamp(last_t, timezone.utc)
        presses = state["presses"]
        if fresh:
            state.pop("blind", None)
        idle = last_t - (presses[-1][0] if presses else state.get("since", last_t)) - state.get("blind", 0.0)
        if idle >= max(IDLE_SEC, 3 * (frame.t_end - frame.t_start).total_seconds()):
            return [Finding(key="status", value=STATUS_STOPPED, quality=Quality.OK, t=ft),
                    Finding(key="evidence", value=json.dumps({"说明": f"约 {idle / 3600:.1f} 小时没有新的压装，按停机处理"}, ensure_ascii=False),
                            quality=Quality.OK, t=ft)], state
        if not presses:
            return self._none_low(t, Quality.INSUFFICIENT_SAMPLES, "还没有等到一次新的压装"), state

        judged = [_judge(p, groups) for p in presses]
        out: list[Finding] = []
        for (pt, _d, _f), j in list(zip(presses, judged))[len(presses) - len(fresh):]:
            # 上一拍末尾压完、这一拍才确认的，时刻落在本帧之前一点点：按本帧起点写（骨架只收帧内时刻）
            at = max(datetime.fromtimestamp(pt, timezone.utc), frame.t_start)
            state["days"] = lf.push_day(state.get("days"), pt, j["force_dev"])
            out += [Finding(key="verdict", value=j["verdict"], quality=Quality.OK, t=at),
                    Finding(key="score", value=round(j["score"], 2), quality=Quality.OK, t=at),
                    Finding(key="force_dev", value=round(j["force_dev"], 2), quality=Quality.OK, t=at),
                    Finding(key="depth_dev", value=round(j["depth_dev"], 4), quality=Quality.OK, t=at)]
        last = judged[-1]
        bad = sum(j["verdict"] != CLASS_NORMAL for j in judged[-RECENT_N:])
        drift = _drift(judged)
        level = (STATUS_WARNING if bad >= RECENT_BAD
                 else STATUS_ATTENTION if last["verdict"] != CLASS_NORMAL or drift else STATUS_NORMAL)
        slope = lf.slope_per_day(state.get("days") or [])
        trend = "；".join(x for x in (drift, "" if slope is None else "力按天看稳定" if abs(slope) < 0.5
                                     else f"力每天约{'升' if slope > 0 else '降'} {abs(slope):.1f}%") if x) or "没有整批偏移"
        ev = {"算法": f"低频算法，实测{lf.interval_text(interval)}", "基线": f"#{art.id}，{len(groups)} 个型号组",
              "最近一次": f"最终力 {presses[-1][2]:.5g} N（平时 {last['group']['force'][0]:.5g}），"
                          f"最终位移 {presses[-1][1]:.5g} mm（平时 {last['group']['depth'][0]:.5g}）→ {last['verdict']}",
              "最近各次": f"{min(len(judged), RECENT_N)} 次里 {bad} 次与平时不一样",
              "说明": "没有合格范围，只与平时比，不代表不合格；两次压装比采集间隔还近时会漏数"}
        out += [Finding(key="status", value=level, quality=Quality.OK, t=ft),
                Finding(key="press_count", value=state["count"], quality=Quality.OK, t=ft),
                Finding(key="trend", value=trend, quality=Quality.OK, t=ft),
                Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False), quality=Quality.OK, t=ft)]
        return out, state

    def train(self, dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
        """采低频基线：这段正常生产里各次压装的最终力、最终位移，按结果自动分型号组。高频模型不在这里训。"""
        if (dataset.algo or "").strip().lower() not in ("", "baseline"):
            raise ValueError(f"不认识的训练算法 {dataset.algo!r}：本模块只会采基线，高频模型要从外部导入")
        by_sample: dict[int, list[Frame]] = {}
        for it in dataset.items:
            if it.label == NORMAL_LABEL:
                by_sample.setdefault(it.sample_id, []).append(it.frame)
        presses: list[list[float]] = []
        for frames in by_sample.values():      # 各段分开数：两段之间的跳变不是一次压装
            track = None
            for fr in sorted(frames, key=lambda f: f.t_start):
                series = {r: lf.good_values(v) for r, v in fr.channels.items()}
                track, fresh = _find_presses(track, series, lf.sample_interval(series.values()), fr.t_end.timestamp())
                presses += fresh
        if len(presses) < MIN_BASELINE_PRESSES:
            raise ValueError(f"所选时段里只认出 {len(presses)} 次压装，至少要 {MIN_BASELINE_PRESSES} 次"
                             f"（训练集 {len(dataset)} 帧，标签 {dataset.label_counts()}）—— 请选更长的正常生产时段")
        report.report(0.5, f"认出 {len(presses)} 次压装")
        groups = [_group_stats(g) for g in _split_groups([(p[1], p[2]) for p in presses])]
        model = {"format": BASELINE_FORMAT, "presses": len(presses), "groups": groups}
        return TrainedArtifact(blob=json.dumps(model, ensure_ascii=False, indent=1).encode("utf-8"),
                               algo="低频基线（逐次压装）", kind="baseline", suffix=".json", feature_count=2,
                               meta={"format": BASELINE_FORMAT, "frames": str(len(dataset)), "presses": str(len(presses)),
                                     "groups": str(len(groups)), "summary": _groups_text(groups, len(presses))})

    # ── 高频模型（§0.1～0.5）───────────────────────────────────────────────
    def _high(self, frame: Frame) -> list[Finding]:
        t = frame.t_end
        art = frame.artifacts.get("model")
        if art is None:
            return self._none(t, Quality.MODEL_NOT_LOADED, "这台压装机还没有启用模型工件 —— 本域不内置模型，也不拿默认模型顶")
        try:
            model = self._model_of(art)
        except Exception as exc:  # noqa: BLE001
            return self._none(t, Quality.MODEL_NOT_LOADED, f"启用的工件用不了：{type(exc).__name__}: {exc}")
        mat, why = self._segment(frame, model)
        if mat is None:
            q = Quality.NO_INPUT if why.startswith("一路都没有") else Quality.INSUFFICIENT_SAMPLES
            return self._none(t, q, why)
        try:
            out = model.predict(mat)
        except Exception as exc:  # noqa: BLE001
            return self._none(t, Quality.COMPUTE_ERROR, f"模型算不出来：{type(exc).__name__}: {exc}")
        ev = {
            "工件": f"#{art.id} {art.name}" + (f"（{art.algo}）" if art.algo else ""),
            "取数": f"{len(mat)} 点 @ {model.rate_hz:g} Hz，均匀取 {out['windows']} 窗 × {model.window_len} 点",
            "归一化": model.normalization,
            "各类概率": "、".join(f"{c} {p:.2f}" for c, p in sorted(out["probs"].items(), key=lambda kv: -kv[1])),
            "说明": "不判漏装、零件破裂",
        }
        return [
            Finding(key="status", value=status_of(out["label"]), quality=Quality.OK, t=t),
            Finding(key="verdict", value=out["label"], quality=Quality.OK, t=t),
            Finding(key="probability", value=round(out["prob"], 4), quality=Quality.OK, t=t),
            Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False), quality=Quality.OK, t=t),
        ]

    def _model_of(self, art) -> _PressOnnx:
        m = self._models.get(art.id)
        if m is None:
            m = _PressOnnx(art.blob)
            self._models[art.id] = m
        return m

    def _segment(self, frame: Frame, model: _PressOnnx):
        """三路各取末尾 N 个（N = 三路里最少的），N 不足一窗就不算。返回 ((N,3) 矩阵, "") 或 (None, 原因)。不补数、不插值、不重采样。"""
        series = {role: list(frame.channels.get(role) or ()) for role in model.channels}
        present = [r for r, s in series.items() if s]
        if not present:
            return None, "一路都没有数据 —— 压装机的位移 / 速度 / 力可能还没接"
        if len(present) != len(model.channels):
            return None, f"三路里只有 {len(present)} 路有数据（缺 {'、'.join(_name_of(r) for r in model.channels if r not in present)}）—— 缺一路结论就不成立"
        n = min(len(s) for s in series.values())
        if n < model.window_len:
            return None, f"这一段只有 {n} 个点，不足一窗 {model.window_len} 个（{model.window_len / model.rate_hz:g} 秒）—— 不补数"
        cols = []
        for role in model.channels:
            tail = series[role][-n:]
            bad = [s for s in tail if not s.quality.is_good()]
            if bad:
                return None, f"「{_name_of(role)}」这一段有 {len(bad)} 个坏值 —— 三路是一个整体，一路坏结论就不成立"
            vals = []
            for s in tail:
                if not isinstance(s.value, (int, float)) or isinstance(s.value, bool):
                    return None, f"「{_name_of(role)}」有非数值样本 {s.value!r}"
                vals.append(float(s.value))
            want = (n - 1) / model.rate_hz
            got = (tail[-1].t - tail[0].t).total_seconds()
            if want > 0 and abs(got - want) > want * SPAN_TOLERANCE:
                return None, (f"「{_name_of(role)}」{n} 个点跨了 {got:.1f} 秒，而按 {model.rate_hz:g} Hz 应约 {want:.1f} 秒 —— "
                              "疏密对不上就不算，不拉伸时间轴")
            cols.append(vals)
        return np.asarray(cols, dtype=np.float32).T, ""

    def _none(self, t, quality: Quality, why: str, keys=_CODED) -> list[Finding]:
        """一条都给不出时：`keys` 与判据摘要全落同一个码，判据摘要带上原因（坏质量也带值）。

        ★判据摘要不标好质量：骨架硬规则「整帧没有可信输入不许出 OK 结论」（runner）会把它改成坏质量并清空原因。
        """
        out = [Finding(key=k, value=None, quality=quality, t=t) for k in keys]
        out.append(Finding(key="evidence", value=why, quality=quality, t=t))
        return out

    def _none_low(self, t, quality: Quality, why: str) -> list[Finding]:
        """低频算法给不出时。不碰「概率」：那是高频模型的结论，低频从不写它。"""
        return self._none(t, quality, why, ("status", "verdict", "score"))


def _find_presses(track: dict | None, series, interval: float | None, t_end: float) -> tuple[dict, list[list[float]]]:
    """从最终位移、最终力的变化里认出每一次压装。回 (接着用的状态, 新认出的 [[时刻, 最终位移, 最终力]…])。

    状态：`t` 看到哪一刻、`d` / `f` 当前两个值、`p` 正在变的那一次最近一次变化的时刻（两个值前后脚到，等稳定了再算）。
    """
    tr = dict(track or {"t": None, "d": None, "f": None, "p": None})
    settle = max(SETTLE_SEC, 1.5 * (interval or 0.0))
    steps: dict[float, dict[str, float]] = {}
    for key, role in (("d", FINAL_DEPTH), ("f", FINAL_FORCE)):
        for ts, v in series.get(role) or ():
            if tr["t"] is None or ts > tr["t"]:
                steps.setdefault(ts, {})[key] = v
    found: list[list[float]] = []

    def finish() -> None:
        d, f = tr["d"], tr["f"]
        if d is not None and f is not None and not (abs(d) < RESET_EPS and abs(f) < RESET_EPS):
            found.append([tr["p"], d, f])
        tr["p"] = None

    for ts in sorted(steps):
        if tr["p"] is not None and ts - tr["p"] > settle:
            finish()
        for key, v in steps[ts].items():
            old = tr[key]
            if old is not None and abs(v - old) > 1e-6 * max(abs(v), abs(old), 1.0):
                tr["p"] = ts
            tr[key] = v              # 头一次看到的值不知道是什么时候压的，不算一次
        tr["t"] = ts
    if tr["p"] is not None and t_end - tr["p"] > settle:
        finish()
    return tr, found


def _split_groups(pts: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """按结果分型号组：沿位移或力有一道明显空当（两边各自够多、空当远大于组内离散）就切开，切到切不动为止。"""
    best = None
    for dim in (0, 1):
        s = sorted(pts, key=lambda p: p[dim])
        for i in range(MIN_GROUP, len(s) - MIN_GROUP + 1):
            gap = s[i][dim] - s[i - 1][dim]
            rel = gap / max(abs(s[i][dim]), 1e-9)
            if rel <= (best[0] if best else GROUP_GAP_REL):  # 先看相对空当：绝大多数在这里就筛掉，不用逐个算离散度
                continue
            if gap > GROUP_GAP * max(lf.center_scale((p[dim] for p in side), 0.0)[1] for side in (s[:i], s[i:])):
                best = (rel, s[:i], s[i:])
    return [pts] if best is None else _split_groups(best[1]) + _split_groups(best[2])


def _group_stats(pts: list[tuple[float, float]]) -> dict:
    out = {"n": len(pts)}
    for i, key in enumerate(("depth", "force")):
        vals = [p[i] for p in pts]
        out[key] = list(lf.center_scale(vals, max(abs(lf.median(vals)) * SCALE_FLOOR, 1e-6)))
    return out


def _groups_text(groups: list[dict], total: int) -> str:
    """基线分出哪几组，写给启用基线的人看。

    ★次数很少的一组要点名：选的时段里混进一段异常，它会自成一组、以后同样的异常就判成正常；机器分不出它是小批量型号还是异常，只有人知道。
    """
    parts = [f"第 {i} 组 {g['n']} 次，最终力约 {g['force'][0]:.5g} N、最终位移约 {g['depth'][0]:.5g} mm" for i, g in enumerate(groups, 1)]
    text = f"认出 {total} 次压装，分成 {len(groups)} 个型号组：" + "；".join(parts)
    minor = [str(i) for i, g in enumerate(groups, 1) if g["n"] < total * MINOR_GROUP]
    if minor:
        text += (f"。★第 {'、'.join(minor)} 组次数很少：真有这个型号就启用；没有的话是这段里混了异常，请换一段正常生产的时间重采，"
                 "否则以后同样的异常会判成正常")
    return text


def _judge(press, groups: list[dict]) -> dict:
    """一次压装与最近的型号组比。"""
    _t, d, f = press
    best = None
    for i, g in enumerate(groups):
        zd, zf = (d - g["depth"][0]) / g["depth"][1], (f - g["force"][0]) / g["force"][1]
        if best is None or max(abs(zd), abs(zf)) < best[0]:
            best = (max(abs(zd), abs(zf)), zd, zf, i, g)
    score, zd, zf, idx, g = best
    d0, f0 = g["depth"][0], g["force"][0]
    return {"score": score, "zd": zd, "zf": zf, "gi": idx, "group": g, "verdict": _verdict(zd, zf, d - d0, f - f0, d0, f0),
            "force_dev": (f - f0) / max(abs(f0), 1e-9) * 100, "depth_dev": d - d0}


def _verdict(zd: float, zf: float, dd: float, df: float, d0: float, f0: float) -> str:
    """偏离方向 → 说法。只是按压装常理给的提示，都带「疑似」。"""
    short, deep, strong, weak = zd <= -PRESS_Z, zd >= PRESS_Z, zf >= PRESS_Z, zf <= -PRESS_Z
    if not (short or deep or strong or weak):
        return CLASS_NORMAL
    if abs(dd) > UNKNOWN_REL * abs(d0) and abs(df) > UNKNOWN_REL * abs(f0):
        return UNKNOWN_VERDICT
    if short:
        return "疑似卡滞" if strong else "疑似压装不到位"
    if weak:
        return "疑似配合间隙偏大"
    return "压装力偏大" if strong else "位移偏大"


def _drift(judged: list[dict]) -> str:
    """同一型号组最近 20 次整体偏了没有：单次都没超，但全往一边偏，也是早期变化。"""
    same = [j for j in judged if j["gi"] == judged[-1]["gi"] and j["verdict"] != UNKNOWN_VERDICT][-DRIFT_N:]
    if len(same) < DRIFT_MIN:
        return ""
    parts = [f"{name}整体偏{'大' if z > 0 else '小'}" for name, z in
             (("最终力", lf.median(j["zf"] for j in same)), ("最终位移", lf.median(j["zd"] for j in same))) if abs(z) >= DRIFT_Z]
    return f"最近 {len(same)} 次" + "、".join(parts) if parts else ""


def _parse_baseline(blob: bytes) -> dict:
    """解析基线工件。格式不认就抛 —— 拿不认识的结构去算，算出来的数没人看得出是错的。"""
    m = json.loads(blob.decode("utf-8"))
    if not isinstance(m, dict) or m.get("format") != BASELINE_FORMAT:
        raise ValueError(f"基线格式不是 {BASELINE_FORMAT}")
    if not m.get("groups"):
        raise ValueError("基线里一个型号组都没有")
    return m
