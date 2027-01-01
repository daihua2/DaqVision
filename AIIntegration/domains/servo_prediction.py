"""伺服故障预测模型 —— 高频：驱动器内部遥测判轴承退化；低频：扭矩、温度与自己的正常数据比。

> 定案见 `AIIntegration/doc/诊断配置流程定案.md`「模块 4」（2026-09-17 用户定）。
> 本模块管单台伺服（扭矩、温度）。六轴机器人整机用 `robot_prediction`（2026-12-29，AICloud docs/31B）；每个关节有驱动器遥测时，仍可按定案 4.1 每个关节配一条本诊断。

---

## 0.0 两套算法，自动选（2026-12-26 用户定，AICloud docs/31A §6）

| 算法 | 什么时候用 | 要什么 |
| --- | --- | --- |
| 高频模型（§0.1～0.5，原样保留） | 9 路都绑了、实测采样率对得上模型（10 Hz） | 模型工件 |
| 低频算法（§0.6） | 其余情况：现场经 4G 约 2 秒一轮、每台只有扭矩与温度 | 这台自己的基线 |

参数 `sampling_mode`：自动 / 只用低频 / 只用高频。自动时连续 3 拍测得该换才换（`aiintegration.lowfreq.choose_mode`）。
★光采得快不够：没绑齐 9 路，喂不了高频模型，仍走低频。用了哪套、实测间隔多少，每拍写在结论里。

## 0.1 高频模型做什么

取 9 路伺服驱动器内部量的一段窗口（定案：10 Hz、每 5 秒取最近 20 秒 —— 这两个数配在**绑定**上，
不是本域的参数），交给模型判**正常 / 轴承退化**并给概率。

★**它不是振动诊断**：一个振动传感器都不用。要接它需要的是**驱动器通讯口**（读内部寄存器），
  与振动那条采集路径完全不同 —— 现场此刻**还没有这一路**（见 §0.4）。

## 0.2 ★为什么本域自己不带模型

原项目 v4 的伺服模型（CNN-LSTM / 决策树 / SVM 三条路）**训练代码与训练数据都没找到**
（`doc/原四项目调查.md`）。★更正（2026-12-23，AICloud docs/31A §3.2）：**权重是在的** ——
`ai_diagnosis/v4/backend/servo_diagnosis/model_artifacts/bearing_cnn_lstm.pt` + `servo_bearing_meta.json`（含 scaler），
决策树 / SVM 在同目录 `tree_artifacts/`；没找到的只是训练代码与训练数据。CNN-LSTM 已由平台导出 ONNX 并逐窗对照
（`devproject/scripts/ruiteng-onnx/export_servo.py`），作为外部工件导入。

⇒ 本域**不内置任何模型**，走「外部模型导入为工件」那条路（契约 1.5）：
  没启用工件 ⇒ 整组落 `MODEL_NOT_LOADED`，**不拿任何默认值顶**。
  拿个"看起来合理"的模型顶上去，出来的「轴承退化 0.83」看起来完全正常，这是最坏的一种。

## 0.3 ★模型必须自述四件事，否则拒收

工件是 **ONNX**（与 `vision_helmet` 同一套：单文件、自带图与元数据、可校验）。
但光是"能跑"不够 —— 本域**在导入时就要求**模型的元数据里写明：

| 键 | 为什么非要不可 |
| --- | --- |
| `channels` | 9 路的**顺序**。喂错顺序不会报错，只会给出一个**自信的错结论** —— 这是本域最危险的一处，只能在导入时挡 |
| `rate_hz` | 采样率。据此核对"这段窗口的时间跨度对不对得上模型期望的长度"，否则会把一段稀疏数据当成正常窗口喂进去 |
| `classes` | 类别顺序。哪个下标是"正常"、哪个是"轴承退化"，反了就是把好说成坏 |

| `normalization` | ★原项目的 z-score 在模型之外（`servo_bearing_meta.json` 的 `scaler_mean / scaler_scale`）。ONNX 若没把它烘进图（`builtin`），就必须写 `zscore` 并带上 `scaler_mean` / `scaler_std`。漏做一次归一化不会报错，只会给出像模像样的错概率（2026-12-23 补，同 `vfd_prediction`） |

四件缺任何一件都**拒收**，并在回执里说清要补什么。**我方不猜**：
这四件都属于"猜错了看不出来"的那一类。

## 0.4 现场还没有这一路（与模块 3 同一处境）

`doc/原四项目调查.md` 已核实：伺服那 9 个量现场**没有输入**（点已建、链路未通）。
按模块 3 第 3.3 条立下的同一条做法 —— **模块先落地：能配置、能保存，无数据如实回报**。
本域不会因为"反正现在没数据"就少写判据：现场一通就要能用，而不是那时才开始想。

## 0.5 纪律

- **不补数、不插值**：窗口内样本不够就说不够，绝不拿前后值凑出模型要的长度。
- **不重采样**：跨度对不上就说对不上（`rate_hz` 核对），不悄悄拉伸时间轴。
- **一路坏就不算**：9 路是一个整体，缺一路或有一路坏值，结论就不成立。
- **参数与工件不一致就不算**：诊断上选了「决策树」而启用的工件是 CNN-LSTM ⇒ 说清，不硬算。

## 0.6 低频算法

1. **逐帧取特征**：扭矩 / 电流 / 跟随误差取绝对值的 90 分位（工作段的大小），温度取中位数。
   扭矩另取**动作扭矩** = 各样本离本帧中位数的平均距离：垂直轴停着也有很大的保持扭矩，动作又只占一小段时，90 分位落在保持扭矩上，
   阻力大了一倍也看不出（iSim op1040 实测只变 2%）；离中位数的距离不受保持扭矩影响。两个里偏得更重的那个作「扭矩」的结论。
2. **只看在动作的帧**：现场没有运行信号，用「扭矩在这一帧里有没有变化」推断；门槛从基线那段数据里定（变化幅度的一成）。
   垂直轴停着也有保持扭矩，所以看变化、不看大小。连续半小时没动作 ⇒ 停机。
3. **攒够再比**：最近 30 个动作帧取中位数，与基线里**同样长度**的滑动段比 —— 单帧随动作节拍起落很大，不能逐帧判。
4. **对照伺服**（可选：左右对称的另一台）：温度改看两台之差，车间冷热、昼夜对两台一样，差不变就不是这台的问题；
   两台扭矩一起变，多半是工件或工艺变了，降一档。
5. **只出「注意 / 警告」**：没有这类设备的限值标准，门槛（`TORQUE_BOUNDS` 等）是经验值，不足以报「危险」。
6. 只说「扭矩偏大、温度偏高」，**不说「轴承退化」**：两路标量分不出是轴承、润滑还是机械卡阻。
7. 采集间隔与采基线时差一倍以上不判：每帧点数差太多，分位数不可比，要重采基线。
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
    Dataset, Declaration, Finding, Frame, InferOut, InputSpec, OutputSpec, ParamSpec, ProgressSink, TrainedArtifact,
)

#: 9 路伺服驱动器内部量。**顺序即本域的规范顺序** —— 模型元数据里的 `channels`
#: 必须是这 9 个的一个排列；我方按模型自述的顺序去取，不按这里的顺序硬喂。
CHANNELS: tuple[tuple[str, str, str, str], ...] = (
    # (role, 显示名, 单位, 说明)
    ("pos_cmd",      "位置指令",   "",   "驱动器收到的位置指令"),
    ("pos_act",      "实际位置",   "",   "编码器反馈的实际位置"),
    ("follow_err",   "跟随误差",   "",   "指令与实际之差，轴承退化的主要征兆之一"),
    ("speed",        "转速",       "rpm", "电机转速"),
    ("torque",       "转矩",       "",   "输出转矩"),
    ("iq",           "电流 Iq",    "A",  "交轴电流，与负载转矩对应"),
    ("motor_temp",   "电机温度",   "℃",  "电机绕组温度"),
    ("bearing_temp", "轴承温度",   "℃",  "★与温升同理：振动没变而温度升了，多半是润滑/冷却"),
    ("igbt_temp",    "IGBT 温度",  "℃",  "驱动器功率器件温度"),
)
CHANNEL_ROLES: tuple[str, ...] = tuple(c[0] for c in CHANNELS)

#: 本域认得的两类结论。★下标由模型元数据 `classes` 指定，不在这里写死次序。
CLASS_NORMAL = "正常"
CLASS_BEARING = "轴承退化"
KNOWN_CLASSES = (CLASS_NORMAL, CLASS_BEARING)

#: 结论 → 检测状态（契约 1.13 `role=status`，平台据此定设备档位、发状态报警）。
#: ★原项目没有分级（只有二分类 + 概率），这里取最朴素的对应：正常 → 正常；轴承退化 → 警告（要安排检修，
#:   但还不是「危险 = 立即停机」—— 轴承退化是渐进故障）。不按概率另分档：分界没有出处，编出来的门槛最像真的。
STATUS_OF_CLASS = {CLASS_NORMAL: STATUS_NORMAL, CLASS_BEARING: STATUS_WARNING}

#: 「模型」参数的取值（定案 4.2）。值是算法标识，与工件记的 `algo` 对照。
MODEL_CHOICES = ("cnn_lstm", "decision_tree", "svm")
MODEL_DISPLAYS = ("CNN-LSTM", "决策树", "SVM")
DEFAULT_MODEL = "cnn_lstm"

#: 窗口时间跨度与模型期望长度的相对容差。
#: ★不是"差不多就行"：超出即说明这段数据的疏密与模型训练时不是一回事，
#:   照喂会得到一个**按错误时间尺度**算出来的结论，而它看起来完全正常。
SPAN_TOLERANCE = 0.25

# ── 低频算法（§0.6）──────────────────────────────────────────────────────
#: 高频模型的标称采样率；启用了工件时以工件自述为准。
NOMINAL_RATE_HZ = 10.0
#: 对照伺服（左右对称的另一台）的两路，可选。
PEER_TORQUE, PEER_TEMP = "peer_torque", "peer_motor_temp"
#: 按绝对值 90 分位取的量 / 按中位数取的温度
FORCE_ROLES = ("torque", "iq", "follow_err")
TEMP_ROLES = ("motor_temp", "bearing_temp", "igbt_temp")
EVAL_FRAMES = 30          # 一次评估用几个动作帧
MIN_ACTIVE = 10           # 至少几个动作帧才出结论
BLOCK_STEP = 5            # 基线滑动段的步长（帧）
MIN_BASELINE_FRAMES = 60  # 基线至少几个动作帧
ACTIVE_FRACTION = 0.1     # 扭矩变化幅度到正常幅度的一成，算在动作
IDLE_SEC = 1800.0         # 多久没动作算停机
INTERVAL_RATIO = 2.0      # 采集间隔与基线差几倍就不可比
#: (偏离倍数, 变化量) 两个都到才算：倍数防正常波动，变化量防「特别平稳的设备一点点变化就几十倍」。★经验值，有现场数据后再校。
TORQUE_BOUNDS = ((3.0, 10.0), (6.0, 25.0))   # 注意 / 警告；变化量单位 %
TEMP_BOUNDS = ((3.0, 5.0), (6.0, 10.0))      # 变化量单位 ℃
TORQUE_FLOOR = 0.02       # 扭矩离散度下限：中位数的 2%
TEMP_FLOOR = 0.5          # 温度离散度下限：℃
BASELINE_FORMAT = "servo-lowfreq-1"
NORMAL_LABEL = "正常"
_RANK = {STATUS_NORMAL: 0, STATUS_ATTENTION: 1, STATUS_WARNING: 2}
_LEVELS = (STATUS_NORMAL, STATUS_ATTENTION, STATUS_WARNING)


class _ServoOnnx:
    """一个已经校验过的伺服模型。**构造即校验** —— 校验不过就抛，绝不半信半疑地留着。"""

    def __init__(self, model_bytes: bytes) -> None:
        self.sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
        ins = self.sess.get_inputs()
        if len(ins) != 1:
            raise ValueError(f"模型有 {len(ins)} 个输入，本域只会喂一个时序张量")
        self.input_name = ins[0].name
        self.shape = list(ins[0].shape)
        if len(self.shape) != 3:
            raise ValueError(f"输入形状 {self.shape} 不是三维 (batch, …, …)")

        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.channels = _split(meta.get("channels", ""))
        self.classes = _split(meta.get("classes", ""))
        rate = str(meta.get("rate_hz", "")).strip()

        if not self.channels:
            raise ValueError(
                "模型元数据缺 `channels` —— 必须写明 9 路输入的顺序。"
                "★顺序喂错不会报错，只会给出一个自信的错结论，事后查不出来，所以这一项没有缺省")
        unknown = [c for c in self.channels if c not in CHANNEL_ROLES]
        if unknown:
            raise ValueError(f"`channels` 里有本域不认得的量 {unknown}；本域的 9 路是 {list(CHANNEL_ROLES)}")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError(f"`channels` 有重复：{self.channels}")
        if len(self.channels) != len(CHANNEL_ROLES):
            missing = [c for c in CHANNEL_ROLES if c not in self.channels]
            raise ValueError(f"`channels` 只有 {len(self.channels)} 路，缺 {missing}")

        if not self.classes:
            raise ValueError(
                "模型元数据缺 `classes` —— 必须写明类别顺序（哪个下标是正常、哪个是轴承退化）。"
                "★反了就是把好的说成坏的，没有缺省")
        bad = [c for c in self.classes if c not in KNOWN_CLASSES]
        if bad:
            raise ValueError(f"`classes` 里有本域不认得的类别 {bad}；本域只判 {list(KNOWN_CLASSES)}")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"`classes` 有重复：{self.classes}")

        try:
            self.rate_hz = float(rate)
        except ValueError:
            raise ValueError(
                "模型元数据缺 `rate_hz` 或写得不是数 —— 据此核对窗口跨度对不对得上；"
                f"收到 {rate!r}") from None
        if not (self.rate_hz > 0):
            raise ValueError(f"`rate_hz` 必须为正，收到 {self.rate_hz}")

        # ★归一化（2026-12-23 补，§0.3）：原项目把 z-score 放在模型之外，所以这里必须问清楚
        norm = str(meta.get("normalization", "")).strip().lower()
        if norm not in ("builtin", "zscore"):
            raise ValueError(
                "模型元数据缺 `normalization`（应为 `builtin` 或 `zscore`）—— "
                "原项目的归一化在模型之外（servo_bearing_meta.json 的 scaler_mean / scaler_scale）。"
                f"★少做一次 z-score 不会报错，只会给出像模像样的错概率，所以不许猜；收到 {norm!r}")
        self.normalization = norm
        self.mean = self.std = None
        if norm == "zscore":
            self.mean = _nums(meta.get("scaler_mean", ""), len(self.channels), "scaler_mean")
            self.std = _nums(meta.get("scaler_std", ""), len(self.channels), "scaler_std")
            if not np.all(self.std > 0):
                raise ValueError("`scaler_std` 里有非正数 —— 除下去会得到 inf/nan")

        # 9 落在哪一维就按哪一维摆：(batch, C, T) 还是 (batch, T, C)。
        n = len(self.channels)
        d1, d2 = self.shape[1], self.shape[2]
        c_is_1 = _dim_eq(d1, n)
        c_is_2 = _dim_eq(d2, n)
        if c_is_1 and c_is_2:
            raise ValueError(
                f"输入形状 {self.shape} 两维都等于 {n}，分不清哪一维是通道 —— "
                "请在导出时把时间维固定成别的长度")
        if not (c_is_1 or c_is_2):
            raise ValueError(f"输入形状 {self.shape} 没有哪一维等于通道数 {n}")
        self.channels_first = c_is_1
        t_dim = d2 if c_is_1 else d1
        if not isinstance(t_dim, int) or t_dim <= 0:
            raise ValueError(
                f"时间维是 {t_dim!r}（动态）—— 本域要模型把窗口长度固定下来，"
                "否则「这一窗该取多长」没有答案，只能靠猜")
        self.window_len = int(t_dim)

        outs = self.sess.get_outputs()
        if len(outs) != 1:
            raise ValueError(f"模型有 {len(outs)} 个输出，本域只认一个分类输出")
        self.output_name = outs[0].name

    @property
    def window_sec(self) -> float:
        return (self.window_len - 1) / self.rate_hz if self.window_len > 1 else 0.0

    def predict(self, mat: "np.ndarray") -> tuple[str, float]:
        """`mat` 是 (window_len, 9)，列序 = `self.channels`。返回 (类别, 概率)。"""
        if self.normalization == "zscore":
            mat = (mat - self.mean) / self.std
        x = mat.T if self.channels_first else mat
        x = np.ascontiguousarray(x[None, ...], dtype=np.float32)
        raw = self.sess.run([self.output_name], {self.input_name: x})[0]
        vec = np.asarray(raw).reshape(-1).astype(np.float64)
        if vec.size != len(self.classes):
            raise ValueError(
                f"模型输出 {vec.size} 个数，而 `classes` 说有 {len(self.classes)} 类 —— 对不上")
        probs = _softmax_if_needed(vec)
        i = int(np.argmax(probs))
        return self.classes[i], float(probs[i])


def _split(s: str) -> list[str]:
    return [p.strip() for p in str(s or "").replace("，", ",").split(",") if p.strip()]


def _nums(raw: str, n: int, what: str) -> "np.ndarray":
    """`zscore` 时的 scaler 一行数：逗号分隔、恰好 n 个、全是有限数。★与 vfd_prediction 的同名函数各写各的（域之间互不 import）。"""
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


def _softmax_if_needed(vec: "np.ndarray") -> "np.ndarray":
    """已经是概率就原样用；是 logits 就过一遍 softmax。

    ★判据：非负且和≈1 才当成概率。猜错的方向是安全的 —— softmax 一个已是概率的向量
      会把差距压平（概率变保守），而把 logits 当概率用会给出 >1 或负的"概率"。
    """
    if vec.size == 0:
        return vec
    if float(vec.min()) >= 0.0 and abs(float(vec.sum()) - 1.0) < 1e-3:
        return vec
    z = vec - float(vec.max())
    e = np.exp(z)
    return e / float(e.sum())


class ServoHealth(Domain):
    key = "servo_prediction"
    former_keys = ("servo_health",)  # 2026-12-26 改名；存量数据由服务启动时就地改过来（domainrename）
    display = "伺服故障预测模型"
    #: 1.1.0（2026-12-23，AICloud docs/31A）：加「检测状态」、标主要结论、导入时必须声明归一化
    #: 2.0.0（2026-12-26，docs/31A §6）：加低频算法与自动选择；高频模型那条路不变
    version = "2.0.1"

    def __init__(self) -> None:
        # 工件 id → 已校验的模型。工件只增不改，同一个 id 就是同一个模型，不必每拍重建会话。
        self._models: dict[int, _ServoOnnx] = {}

    def capabilities(self) -> set[str]:
        # `train` = 低频算法采基线；高频模型仍只能外部导入（原项目的训练代码与数据都没找到，见模块头 §0.2）。
        return {"infer", "artifact", "train"}

    def required_artifacts(self, params: dict[str, str], roles: tuple[str, ...] = ()) -> tuple[str, ...]:
        """自动时按绑了哪几路算：9 路齐的用高频模型，否则用基线。参数非法时两样都回 —— 不替没填对的参数说「不需要」。"""
        setting = lf.setting_of(params)
        if setting is None:
            return ("model", "baseline")
        high = setting == lf.MODE_HIGH or (setting == lf.MODE_AUTO and set(CHANNEL_ROLES) <= set(roles))
        return ("model",) if high else ("baseline",)

    def declare(self) -> Declaration:
        return Declaration(
            # ★没有启用中的模型就一条结论都出不来（契约 1.13，AICloud C-65 §4：不能拿 train 推）。
            requires_artifacts=("model", "baseline"),
            # 跨帧：攒最近的动作帧、按天趋势、低频 / 高频切换计数
            stateful=True,
            inputs=tuple(
                InputSpec(role=role, unit=unit, required=(role == "torque"), display=name,
                          description=desc + ("；低频、高频都要" if role == "torque" else "；高频模型 9 路要齐，低频有就用"))
                for role, name, unit, desc in CHANNELS
            ) + (
                InputSpec(role=PEER_TORQUE, required=False, display="对照伺服转矩",
                          description="左右对称或同型的另一台的转矩：两台一起变多半是工件或工艺变了，不是这台坏"),
                InputSpec(role=PEER_TEMP, unit="℃", required=False, display="对照伺服电机温度",
                          description="左右对称或同型的另一台的电机温度：看两台之差，排除车间冷热"),
            ),
            params=(
                lf.mode_param(),
                ParamSpec(
                    key="model", display="模型", value_type="enum",
                    choices=MODEL_CHOICES, choice_displays=MODEL_DISPLAYS,
                    default=DEFAULT_MODEL, has_default=True, required=False, level="position",
                    description="这条诊断打算用哪种模型（定案 4.2）。★它只表达意图，"
                                "真正算的是这台设备当前启用的模型工件；两者对不上时本域不硬算，"
                                "在判据摘要里说清。只对高频模型有意义"),
            ),
            outputs=(
                OutputSpec(key="status", display="检测状态", value_type="string", role=ROLE_STATUS, stop_behavior=STOP_LITERAL,
                           description=f"高频模型：{CLASS_NORMAL} → 正常，{CLASS_BEARING} → 警告。低频算法：扭矩、温度偏离自己的基线，"
                                       "按偏离多少出 注意 / 警告；扭矩半小时没变化 → 停机。没有限值标准，不出「危险」；给不出结论时落坏质量码，不报正常",
                           choices=(STATUS_NORMAL, STATUS_ATTENTION, STATUS_WARNING, STATUS_STOPPED),
                           choice_displays=("正常", "注意", "警告", "停机")),
                OutputSpec(key="verdict", display="结论", value_type="string", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description=f"高频模型：{CLASS_NORMAL} / {CLASS_BEARING}。低频算法：{CLASS_NORMAL}，或扭矩偏大 / 扭矩偏小 / 温度偏高等"),
                OutputSpec(key="probability", display="概率", value_type="float", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description="只有高频模型写：模型给该结论的概率 0~1。★是模型的自评，不是可靠度"),
                OutputSpec(key="score", display="偏离倍数", value_type="float", headline=True, stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：各量偏离基线多少倍正常波动，取最大；3 以下属正常波动"),
                OutputSpec(key="torque_dev", display="扭矩变化", value_type="float", unit="%", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：最近动作时的扭矩比基线大（正）或小（负）百分之几；工作段扭矩、动作扭矩两种算法里取偏得更重的"),
                OutputSpec(key="temp_dev", display="温度变化", value_type="float", unit="℃", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：比基线高（正）或低（负）几度；绑了对照伺服时是两台温差的变化"),
                OutputSpec(key="trend", display="趋势", value_type="string", stop_behavior=STOP_NOT_WRITTEN,
                           description="只有低频算法写：按天看扭矩、温度的走向，满 5 天才说。只说走向，不推算还能用几天"),
                OutputSpec(key="mode", display="所用算法", value_type="string",
                           description="这一拍用的是哪套算法", choices=(lf.MODE_LOW, lf.MODE_HIGH),
                           choice_displays=(lf.MODE_TEXT[lf.MODE_LOW], lf.MODE_TEXT[lf.MODE_HIGH])),
                OutputSpec(key="sample_interval", display="实测采集间隔", value_type="float", unit="s",
                           description="这一拍输入测点相邻两条数据隔多久（取最快的一路）"),
                OutputSpec(key="evidence", display="判据摘要", value_type="string",
                           description="用了哪个工件、窗口取了多少点、为什么没给"),
            ),
        )

    # ── 外部工件校验（导入时由骨架调用）─────────────────────────────────
    def validate_artifact(self, kind: str, blob: bytes) -> tuple[str, dict[str, str]]:
        """能不能当本域的模型用。返回 (拒收原因, 从模型里读出的事实)。

        ★这里挡的是"喂错顺序/类别反了/疏密对不上"这三类 —— 它们的共同点是
          **运行期不会报错，只会给出一个看起来完全正常的错结论**。所以只能在导入这一刻挡。
        """
        if kind != "model":
            return f"本域只接受 kind=model 的工件，收到 {kind!r}", {}
        facts: dict[str, str] = {}
        try:
            m = _ServoOnnx(bytes(blob))
        except Exception as exc:  # noqa: BLE001
            return f"不是可用的伺服 ONNX 模型：{type(exc).__name__}: {exc}", facts
        meta = m.sess.get_modelmeta().custom_metadata_map or {}
        for k in ("description", "version", "license", "date", "algo"):
            if k in meta:
                facts[k] = str(meta[k])[:300]
        facts["channels"] = ",".join(m.channels)
        facts["classes"] = ",".join(m.classes)
        facts["rate_hz"] = f"{m.rate_hz:g}"
        facts["window_len"] = str(m.window_len)
        facts["window_sec"] = f"{m.window_sec:.3f}"
        facts["normalization"] = m.normalization
        facts["layout"] = "(batch, 通道, 时间)" if m.channels_first else "(batch, 时间, 通道)"
        return "", facts

    # ── 推理 ──────────────────────────────────────────────────────────────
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
        keep = {"switch": state.get("switch")}
        if not any(series.values()):
            some = any(len(v) for v in frame.channels.values())
            return self._none_low(t, Quality.INPUT_BAD if some else Quality.NO_INPUT,
                              "有数据但质量全不可信" if some else "一路都没有数据 —— 检查采集通道通不通"), state
        art = frame.artifacts.get("baseline")
        if art is None:
            return self._none_low(t, Quality.MODEL_NOT_LOADED,
                              f"用低频算法（实测{lf.interval_text(interval)}），还没有启用基线 —— 请选一段正常生产的时段采基线"), keep
        try:
            base = _parse_baseline(art.blob)
        except Exception as exc:  # noqa: BLE001
            return self._none_low(t, Quality.MODEL_NOT_LOADED, f"启用的基线用不了：{exc}"), keep
        if interval is not None and not 1 / INTERVAL_RATIO <= interval / base["interval_sec"] <= INTERVAL_RATIO:
            return self._none_low(t, Quality.CONFIG_INCOMPLETE,
                              f"现在{lf.interval_text(interval)}，采基线时{lf.interval_text(base['interval_sec'])}，"
                              "疏密差太多不可比 —— 请按现在的采集间隔重采基线"), state

        # 换了基线就从头攒：动作门槛、对照口径都跟着基线走
        if state.get("baseline") != art.id:
            state = {**keep, "baseline": art.id}
        recent = list(state.get("recent", []))
        feat = _features(series)
        last_t = max(p[-1][0] for p in series.values() if p)
        lf.add_blind(state, last_t, IDLE_SEC)
        if feat is not None and feat["range"] >= base["active_range"] and (not recent or last_t > recent[-1]["t"]):
            recent = (recent + [{"t": last_t, **feat["values"]}])[-EVAL_FRAMES:]
            state.pop("blind", None)
        state["recent"] = recent
        ft = datetime.fromtimestamp(last_t, timezone.utc)

        window = (frame.t_end - frame.t_start).total_seconds()
        since = state.setdefault("since", last_t)
        idle = last_t - (recent[-1]["t"] if recent else since) - state.get("blind", 0.0)
        if idle >= max(IDLE_SEC, 3 * window):
            return [Finding(key="status", value=STATUS_STOPPED, quality=Quality.OK, t=ft),
                    Finding(key="evidence", value=json.dumps(
                        {"说明": f"扭矩约 {idle / 3600:.1f} 小时没有变化，按停机处理，不比基线"}, ensure_ascii=False),
                        quality=Quality.OK, t=ft)], state
        if len(recent) < MIN_ACTIVE:
            return self._none_low(t, Quality.INSUFFICIENT_SAMPLES,
                              f"刚开始攒数据：有动作的时段 {len(recent)} 个，满 {MIN_ACTIVE} 个才出结论"), state

        res = _compare(recent, base)
        if not res["items"]:
            return self._none_low(t, Quality.INSUFFICIENT_SAMPLES,
                              "基线里有的量现在一路都没有数据 —— 输入点改过的话请重采基线"), state
        state["torque_days"] = lf.push_day(state.get("torque_days"), last_t, res["torque_day"]) if res["torque_day"] is not None \
            else state.get("torque_days", [])
        state["temp_days"] = lf.push_day(state.get("temp_days"), last_t, res["temp_dev"]) if res["temp_dev"] is not None \
            else state.get("temp_days", [])
        trend = _trend_text(state["torque_days"], state["temp_days"])
        ev = {"算法": f"低频算法，实测{lf.interval_text(interval)}", "基线": f"#{art.id}，{base['frames']} 个动作时段",
              "取数": f"最近 {len(recent)} 个有动作的时段", "比较": "；".join(i["text"] for i in res["items"])}
        if res["notes"]:
            ev["说明"] = "；".join(res["notes"])
        out = [Finding(key="status", value=res["level"], quality=Quality.OK, t=ft),
               Finding(key="verdict", value=res["verdict"], quality=Quality.OK, t=ft),
               Finding(key="score", value=round(res["score"], 2), quality=Quality.OK, t=ft),
               Finding(key="trend", value=trend, quality=Quality.OK, t=ft),
               Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False), quality=Quality.OK, t=ft)]
        for key in ("torque_dev", "temp_dev"):
            if res[key] is not None:
                out.append(Finding(key=key, value=round(res[key], 2), quality=Quality.OK, t=ft))
        return out, state

    def train(self, dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
        """采低频基线：这台正常生产时的扭矩、温度，以及与对照伺服的关系。高频模型不在这里训。"""
        if (dataset.algo or "").strip().lower() not in ("", "baseline"):
            raise ValueError(f"不认识的训练算法 {dataset.algo!r}：本模块只会采基线，高频模型要从外部导入")
        rows, intervals = [], []
        for it in sorted((i for i in dataset.items if i.label == NORMAL_LABEL), key=lambda i: i.frame.t_start):
            series = {r: lf.good_values(v) for r, v in it.frame.channels.items()}
            iv = lf.sample_interval(series.values())
            if iv is not None:
                intervals.append(iv)
            feat = _features(series)
            if feat is not None:
                rows.append(feat)
        if not rows or not intervals:
            raise ValueError(f"所选时段里取不到够用的转矩数据（训练集 {len(dataset)} 帧，标签 {dataset.label_counts()}）")
        spread = lf.quantile(sorted(r["range"] for r in rows), 0.95)
        if spread <= 0:
            raise ValueError("所选时段里转矩一直没变化，像是停机 —— 请选正常生产的时段")
        active = [r["values"] for r in rows if r["range"] >= spread * ACTIVE_FRACTION]
        if len(active) < MIN_BASELINE_FRAMES:
            raise ValueError(f"有动作的时段只有 {len(active)} 个，至少要 {MIN_BASELINE_FRAMES} 个（共 {len(rows)} 个，其余判为没动作）"
                             " —— 请选更长的正常生产时段，最好包含一个完整班次")
        report.report(0.4, f"{len(rows)} 个时段里 {len(active)} 个有动作")
        blocks = [_block(active[i:i + EVAL_FRAMES]) for i in range(0, len(active) - EVAL_FRAMES + 1, BLOCK_STEP)]
        channels = {}
        for key in blocks[0]:
            vals = [b[key] for b in blocks if key in b]
            if len(vals) < len(blocks) / 2:
                continue
            med = lf.median(vals)
            med, scale = lf.center_scale(vals, _floor_of(key, med))
            channels[key] = {"median": med, "scale": scale}
        if "torque" not in channels:
            raise ValueError("转矩没能采到足够样本")
        model = {"format": BASELINE_FORMAT, "interval_sec": lf.median(intervals), "active_range": spread * ACTIVE_FRACTION,
                 "frames": len(active), "idle_excluded": len(rows) - len(active), "channels": channels}
        report.report(0.9, "统计完成")
        return TrainedArtifact(blob=json.dumps(model, ensure_ascii=False, indent=1).encode("utf-8"),
                               algo="低频基线（分段中位数）", kind="baseline", suffix=".json", feature_count=len(channels),
                               meta={"format": BASELINE_FORMAT, "frames": str(len(active)), "stopped_excluded": str(len(rows) - len(active)),
                                     "interval_sec": f"{model['interval_sec']:.3g}",
                                     "summary": f"{len(rows)} 个时段里 {len(active)} 个有动作，平时：" + "，".join(
                                         f"{_SHOW[k]} {channels[k]['median']:.4g}" for k in channels if not k.endswith("_ratio"))})

    # ── 高频模型（§0.1～0.5）───────────────────────────────────────────────
    def _high(self, frame: Frame) -> list[Finding]:
        t = frame.t_end
        art = frame.artifacts.get("model")
        if art is None:
            return self._none(t, Quality.MODEL_NOT_LOADED,
                              "这台设备还没有启用伺服模型工件 —— 本域不内置模型，"
                              "也不拿默认模型顶（顶上去的结论看起来完全正常）")

        try:
            model = self._model_of(art)
        except Exception as exc:  # noqa: BLE001
            return self._none(t, Quality.MODEL_NOT_LOADED,
                              f"启用的工件用不了：{type(exc).__name__}: {exc}")

        # 诊断上选的模型与工件实际是什么，对不上就不算（定案 4.2 那一项只表达意图）。
        want = (frame.params.get("model") or DEFAULT_MODEL).strip()
        got = (art.algo or "").strip()
        if want and got and want.lower() != got.lower():
            return self._none(
                t, Quality.CONFIG_INCOMPLETE,
                f"这条诊断选的是「{_display_of(want)}」，而启用的工件是「{got}」—— "
                "不硬算：两者判据不同，拿哪个都说不清结论是谁给的。"
                "请改诊断上的模型参数，或启用对应的工件")

        mat, why = self._window(frame, model)
        if mat is None:
            q = Quality.NO_INPUT if why.startswith("一路都没有") else Quality.INSUFFICIENT_SAMPLES
            return self._none(t, q, why)

        try:
            label, prob = model.predict(mat)
        except Exception as exc:  # noqa: BLE001
            return self._none(t, Quality.COMPUTE_ERROR,
                              f"模型算不出来：{type(exc).__name__}: {exc}")

        ev = {
            "工件": f"#{art.id} {art.name}" + (f"（{art.algo}）" if art.algo else ""),
            "窗口": f"{model.window_len} 点 @ {model.rate_hz:g} Hz ≈ {model.window_sec:.1f} 秒",
            "通道顺序": ",".join(model.channels),
            "归一化": model.normalization,
        }
        return [
            Finding(key="status", value=STATUS_OF_CLASS[label], quality=Quality.OK, t=t),
            Finding(key="verdict", value=label, quality=Quality.OK, t=t),
            Finding(key="probability", value=round(prob, 4), quality=Quality.OK, t=t),
            Finding(key="evidence", value=json.dumps(ev, ensure_ascii=False),
                    quality=Quality.OK, t=t),
        ]

    # ── 内部 ──────────────────────────────────────────────────────────────
    def _model_of(self, art) -> _ServoOnnx:
        m = self._models.get(art.id)
        if m is None:
            m = _ServoOnnx(art.blob)
            self._models[art.id] = m
        return m

    def _window(self, frame: Frame, model: _ServoOnnx):
        """按模型自述的通道顺序与窗口长度取一段。返回 ((T,9) 矩阵, "") 或 (None, 原因)。

        ★**不补数、不插值、不重采样**。凑出来的那几个点在下游看来与真数据无异。
        """
        need = model.window_len
        picked: list[list[float]] = []
        spans: list[tuple[datetime, datetime]] = []
        present = 0
        for role in model.channels:
            samples = list(frame.channels.get(role) or ())
            if samples:
                present += 1
            if len(samples) < need:
                if present == 0:
                    continue
                return None, (f"「{_name_of(role)}」这一路只有 {len(samples)} 个点，"
                              f"不足模型要的 {need} 个 —— 不补数")
            tail = samples[-need:]
            bad = [s for s in tail if not s.quality.is_good()]
            if bad:
                return None, (f"「{_name_of(role)}」窗口内有 {len(bad)} 个坏值 —— "
                              "9 路是一个整体，一路坏结论就不成立")
            vals = []
            for s in tail:
                if not isinstance(s.value, (int, float)) or isinstance(s.value, bool):
                    return None, f"「{_name_of(role)}」有非数值样本 {s.value!r}"
                vals.append(float(s.value))
            picked.append(vals)
            spans.append((tail[0].t, tail[-1].t))

        if present == 0:
            return None, "一路都没有数据 —— 伺服 9 个量要驱动器通讯口，现场这一路可能还没通"
        if len(picked) != len(model.channels):
            have = present
            return None, (f"9 路里只有 {have} 路有数据 —— 缺一路结论就不成立")

        # 跨度核对：这段窗口的疏密与模型训练时是不是一回事。
        want_sec = model.window_sec
        if want_sec > 0:
            for role, (a, b) in zip(model.channels, spans):
                got_sec = (b - a).total_seconds()
                if abs(got_sec - want_sec) > want_sec * SPAN_TOLERANCE:
                    return None, (
                        f"「{_name_of(role)}」取到的 {need} 个点跨了 {got_sec:.1f} 秒，"
                        f"而模型按 {model.rate_hz:g} Hz 期望约 {want_sec:.1f} 秒 —— "
                        "疏密对不上就不算，不拉伸时间轴")

        return np.asarray(picked, dtype=np.float32).T, ""

    def _none(self, t, quality: Quality, why: str, keys=("status", "verdict", "probability")) -> list[Finding]:
        """一条都给不出时：`keys` 与判据摘要全落同一个码，判据摘要带上原因（坏质量也带值）。

        ★判据摘要不标好质量：骨架硬规则「整帧没有可信输入不许出 OK 结论」（runner）会把它改成坏质量并清空原因；
          照 vibration_prediction 的 `_bad_all`，跟其它结论同一个码。
        """
        return [Finding(key=k, value=None, quality=quality, t=t) for k in keys] + [
            Finding(key="evidence", value=why, quality=quality, t=t)]

    def _none_low(self, t, quality: Quality, why: str) -> list[Finding]:
        """低频算法给不出时。不碰「概率」：那是高频模型的结论，低频从不写它。"""
        return self._none(t, quality, why, ("status", "verdict", "score"))


def _swing(vals: list[float]) -> float:
    """动作扭矩：各样本离中位数的平均距离（§0.6 第 1 条）。"""
    mid = lf.median(vals)
    return sum(abs(v - mid) for v in vals) / len(vals)


def _features(series) -> dict | None:
    """一帧 → {range: 转矩变化幅度, values: {量: 特征}}；转矩不足 2 个好样本回 None。

    与对照伺服的关系也当成一个量：`torque_ratio`、`torque_move_ratio` = 本台 / 对照，`temp_diff` = 本台 − 对照。
    """
    def vals(role):
        return [v for _t, v in series.get(role) or ()]

    tq = vals("torque")
    if len(tq) < 2:
        return None
    out = {}
    for role in FORCE_ROLES:
        v = vals(role)
        if len(v) >= 2:
            out[role] = lf.quantile(sorted(abs(x) for x in v), 0.9)
    out["torque_move"] = _swing(tq)
    for role in TEMP_ROLES:
        v = vals(role)
        if v:
            out[role] = lf.median(v)
    peer = vals(PEER_TORQUE)
    if len(peer) >= 2:
        p = lf.quantile(sorted(abs(x) for x in peer), 0.9)
        if p > 0:
            out["torque_ratio"] = out["torque"] / p
        p = _swing(peer)
        if p > 0:
            out["torque_move_ratio"] = out["torque_move"] / p
    peer_temp = vals(PEER_TEMP)
    if peer_temp and "motor_temp" in out:
        out["temp_diff"] = out["motor_temp"] - lf.median(peer_temp)
    return {"range": max(tq) - min(tq), "values": out}


def _block(rows: list[dict]) -> dict[str, float]:
    """一段动作帧 → 各量的中位数。基线与在线用同一个统计量，才能直接比。"""
    keys = {k for r in rows for k in r if k != "t"}
    return {k: lf.median([r[k] for r in rows if k in r]) for k in keys}


def _is_temp(key: str) -> bool:
    return key in TEMP_ROLES or key == "temp_diff"


def _floor_of(key: str, med: float) -> float:
    return TEMP_FLOOR if _is_temp(key) else max(abs(med) * TORQUE_FLOOR, 1e-6)


def _level_of(z: float, change: float, bounds) -> str:
    """偏离倍数与变化量两个都到才升档。"""
    level = STATUS_NORMAL
    for (bz, bc), lv in zip(bounds, _LEVELS[1:]):
        if abs(z) >= bz and abs(change) >= bc:
            level = lv
    return level


_SHOW = {"torque": "转矩", "torque_move": "动作转矩", "iq": "电流", "follow_err": "跟随误差", "motor_temp": "电机温度", "bearing_temp": "轴承温度",
         "igbt_temp": "IGBT 温度", "torque_ratio": "转矩 / 对照伺服", "torque_move_ratio": "动作转矩 / 对照伺服", "temp_diff": "电机温度 − 对照伺服"}
_VERDICT = {"torque": ("扭矩偏大", "扭矩偏小"), "torque_move": ("扭矩偏大", "扭矩偏小"), "iq": ("电流偏大", "电流偏小"), "follow_err": ("跟随误差偏大", ""),
            "motor_temp": ("温度偏高", ""), "temp_diff": ("温度偏高", ""), "bearing_temp": ("轴承温度偏高", ""),
            "igbt_temp": ("IGBT 温度偏高", "")}


def _compare(recent: list[dict], base: dict) -> dict:
    """最近的动作帧与基线比，合成一档。只认基线里有、现在也有的量。"""
    now, chans, notes, items = _block(recent), base["channels"], [], []
    for key, b in chans.items():
        if key not in now:
            continue
        diff = now[key] - b["median"]
        change = diff if _is_temp(key) else diff / max(abs(b["median"]), 1e-9) * 100
        z = diff / b["scale"]
        lv = _level_of(z, change, TEMP_BOUNDS if _is_temp(key) else TORQUE_BOUNDS)
        if change < 0 and not (_VERDICT.get(key) or ("", ""))[1]:
            if key == "temp_diff" and lv != STATUS_NORMAL:
                notes.append("相对对照伺服变凉了 —— 多半是对照那台升温，去看它的诊断")
            lv = STATUS_NORMAL                      # 温度、误差变小不是坏事
        items.append({"key": key, "z": z, "change": change, "level": lv,
                      "text": f"{_SHOW[key]} {now[key]:.4g}，基线 {b['median']:.4g}（{change:+.1f}{' ℃' if _is_temp(key) else '%'}，偏离 {abs(z):.1f} 倍）"})
    by = {i["key"]: i for i in items}

    # 对照伺服：温度以两台之差为准；转矩两台同变就降一档
    if "temp_diff" in by and "motor_temp" in by and by["motor_temp"]["level"] != STATUS_NORMAL:
        if by["temp_diff"]["level"] == STATUS_NORMAL and not notes:  # 上面已说「相对变凉」的，温差不是没变
            notes.append("温度升了，但与对照伺服的温差没变 —— 多半是环境或产量，不算这台异常")
        by["motor_temp"]["level"] = STATUS_NORMAL
    elif "temp_diff" not in by and "motor_temp" in by and by["motor_temp"]["level"] == STATUS_WARNING:
        by["motor_temp"]["level"] = STATUS_ATTENTION
        notes.append("没有对照伺服，分不清是这台发热还是车间变热，温度最多报「注意」")
    for key, ratio in (("torque", "torque_ratio"), ("torque_move", "torque_move_ratio")):
        if ratio not in by:
            continue
        if key in by and by[ratio]["level"] == STATUS_NORMAL and by[key]["level"] != STATUS_NORMAL:
            by[key]["level"] = _LEVELS[_RANK[by[key]["level"]] - 1]
            note = "对照伺服的转矩也同样变了 —— 多半是工件或工艺变了，降一档"
            if note not in notes:
                notes.append(note)
        by[ratio]["level"] = STATUS_NORMAL  # 只作旁证，不单独报

    # 两个扭矩量只报偏得更重的那个：说法一致，也不会一句里又大又小
    torques = sorted((by[k] for k in ("torque", "torque_move") if k in by), key=lambda i: (_RANK[i["level"]], abs(i["z"])))
    lead = torques[-1] if torques else None
    said = [i for i in items if i not in torques or i is lead]
    level = max((i["level"] for i in items), key=lambda lv: _RANK[lv], default=STATUS_NORMAL)
    words = []
    for i in said:
        if i["level"] != STATUS_NORMAL:
            w = _VERDICT[i["key"]][0 if i["change"] > 0 else 1]
            if w not in words:
                words.append(w)
    # 偏离倍数只数「变坏的方向」：温度比平时低不是问题，算进去会出现「正常、偏离 12 倍」
    judged = [i for i in items if not i["key"].endswith("_ratio") and not (i["key"] == "motor_temp" and "temp_diff" in by)
              and (i["change"] > 0 or _VERDICT[i["key"]][1])]
    temp = by.get("temp_diff") or by.get("motor_temp")
    return {"items": items, "notes": notes, "level": level, "verdict": "、".join(words) or CLASS_NORMAL,
            "score": max((abs(i["z"]) for i in judged), default=0.0),
            "torque_dev": lead["change"] if lead else None,
            "torque_day": (by.get("torque_move") or lead or {}).get("change"), "temp_dev": temp["change"] if temp else None}


def _trend_text(torque_days, temp_days) -> str:
    """按天走向。一天变化不到转矩 0.5%、温度 0.2 ℃ 算稳定。"""
    parts = []
    for name, days, unit, floor in (("扭矩", torque_days, "%", 0.5), ("温度", temp_days, " ℃", 0.2)):
        k = lf.slope_per_day(days)
        if k is not None:
            parts.append(f"{name}稳定" if abs(k) < floor else f"{name}每天约{'升' if k > 0 else '降'} {abs(k):.1f}{unit}")
    return "，".join(parts) or f"还不满 {lf.TREND_MIN_DAYS} 天，暂不看走向"


def _parse_baseline(blob: bytes) -> dict:
    """解析基线工件。格式不认就抛 —— 拿不认识的结构去算，算出来的数没人看得出是错的。"""
    m = json.loads(blob.decode("utf-8"))
    if not isinstance(m, dict) or m.get("format") != BASELINE_FORMAT:
        raise ValueError(f"基线格式不是 {BASELINE_FORMAT}")
    if not m.get("channels") or not float(m.get("interval_sec") or 0) > 0:
        raise ValueError("基线内容不全")
    return m


def _name_of(role: str) -> str:
    for r, name, _u, _d in CHANNELS:
        if r == role:
            return name
    return role


def _display_of(choice: str) -> str:
    for c, d in zip(MODEL_CHOICES, MODEL_DISPLAYS):
        if c == choice:
            return d
    return choice
