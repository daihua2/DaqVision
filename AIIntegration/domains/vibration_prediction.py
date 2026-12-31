"""振动故障预测模型（低频） —— 一个振动传感器上的「经典算法（国标判级）」与「AI 自训（基线偏离）」，可选其一或两者都用。

> 2026-10-05 用户定：模块 1（`vibration_iso`）与模块 2（`vibration_baseline`）**合并为本模块**，
> 界面只放一个选项（用户 10-05 定名「低频采集AI振动诊断」，12-26 与另三个模块一起改为「振动故障预测模型（低频）」；高频那一路即模块 3「高频采集AI振动诊断」）。理由：两种算法的结论要合成一个检测状态，彼此不一致时要能解释，
> 采基线时要先用国标查一遍所选时段 —— 这些**跨算法的判断**在一个模块里一次做完，不靠平台去拼。
> 现役两条旧绑定的数据是仿真（AICloud `C-66 §3.3`），换新 key 造成的历史断档没有损失。
> 两种算法各自的判据与取舍沿用原两模块（定案「模块 1、2 的内容」、契约 1.13），本文件只记合并带来的新东西。

依据与定案：`AIIntegration/doc/诊断配置流程定案.md`。

---

## 0.1 做什么

| 部分 | 结论 | 依据 |
| --- | --- | --- |
| 经典算法 | 速度最大值、最大值所在轴、烈度区（文字 / 数值）、距下一档余量、轴向/径向比、方向性提示 | 工业机器 GB/T 6075.3、泵 GB/T 6075.7；方向性是经验判据，只作提示 |
| AI 自训 | 速度 / 加速度 / 位移 / 频率偏离、三轴比例漂移、温升、异常分 | 与这台设备自己采的基线比（中位数 + 四分位距） |
| 故障分类 | 故障类别、票数占比 | 13 标量随机森林（§0.7），**只报、不推检测状态** |
| 共用 | **检测状态**、运行状态、判据摘要 | 见 §0.3 |

输入按原 v5 补齐为 13 标量（2026-10-08 用户定）：温度 + 三轴 ×（速度、加速度、位移、频率）。
★经典判级**只看速度** —— 国标限值本就是按速度有效值定的，别的量套不上那张表。

## 0.2 启用哪种算法：参数 `algorithms`，必填、无缺省

`classic` 经典 / `baseline` 自训 / `both` 两者。**没启用的那一半结论不写**（点上保持空），
判据摘要注明「未启用」；本绑定要不要基线也随之而定（`required_artifacts`，契约 1.14 `Binding.requires_artifacts`）。
没填或非法 ⇒ 整组落 `CONFIG_INCOMPLETE` —— 「没填」与「不想用」分得开，不猜。

## 0.3 检测状态怎么合

| 部分 | 会出的档 |
| --- | --- |
| 经典 | A、B → 正常；C → 警告；D → 危险（★B 区即「可长期运行」，不对「注意」） |
| 自训 | 速度、加速度、位移任一偏离 ≥ 3 → 注意，否则正常（★不出警告、危险：本部分门槛无标定依据，不该把设备说成危险；★频率偏离只报不推，主频在几个谱峰间跳是常态，10-08 用户定） |
| 故障分类 | **不参与**（10-08 用户定：现场没有真实故障标签，分类准不准没有依据） |

合成规则（`_combine_status`）：
1. 停机 ⇒ 停机；
2. 已启用的部分里**算得出的取最高档**；只要高于「正常」就照报 —— 另一部分算不出不能把它压下去；
3. ★**自训算不出（没采基线、基线读不懂、本帧与基线不可比）⇒ 按经典判级出状态**，好质量，判据摘要写明
   「只按经典判」；采到基线后自动回到第 2 条。只启用自训的绑定同样借经典判级，但要求判级参数齐全
   （借来的只是状态，经典那几个结论点仍不写）。
   由来：实时库对**任何**坏码都落 BAD 报警（严重度 500、不去抖，`H-282 §2.1`）；按原第 3 条「没基线就落坏码」，
   采到基线之前会一直挂着一条报警。经典算出来的是真结论、只是少了自训那一半，且已写明 ——
   这不是写一个假的「正常」（2026-10-06 hs 用户定、AICloud `C-67 §4` 同意、我方用户同日接受）；
4. 经典也算不出（判级参数不全、没取到数）⇒ 落经典的坏码，**不报正常** —— 这时确实判不了，挂报警是对的。

两部分**不一致**时判据摘要写明怎么读（`_disagreement`）：国标偏大而相对自身没变 ⇒ 振动可能长期偏高、
基线或采于异常状态、或判级参数需核对；国标正常而偏离自身常态 ⇒ 早期变化。

## 0.4 采基线先用国标查一遍（`train`）

判级参数齐全时，所选时段里**有任何一帧按国标落在 C / D 区就拒采**并说清：用偏大的那段作基线，
等于把异常当常态，之后再大也显得「没变」。判级参数不全时不查，并在工件元数据里写明「未做国标核查」。

## 0.5 不防抖

每拍如实写。去抖交给实时库报警状态机（`OnDelaySec`），历史里留真实的每一拍（`AI-74 §4`）。

## 0.6 纪律：缺什么落什么码，绝不猜缺省

参数没填、口径没确认、没有基线、样本全是坏值 —— 每一种都对应一条特定的坏质量结论，
而不是"给个看起来合理的数"。**猜错的烈度分级会把"该停机"说成"可长期运行"，而且从数值上看不出来。**

## 0.7 故障分类（13 标量 → 人标的类别）

> 2026-10-08 用户定：恢复原 v5 的 13 标量分类，**撤销定案 2.3「先不做」**；分类器手写、零第三方依赖
> （守定案 2.4：本域一旦声明 `REQUIRES`，现场 venv 缺包就整域不铺，现役判级跟着掉）。

- 参数 `fault_classify`：`true` 启用；**留空或 `false` 不启用**（`blank_meaning=not_evaluated`，老绑定不受影响）。
- 训练走同一条训练面，按 `Dataset.algo` 分派：空 / `baseline` 采基线（平台现役就传空），`classifier` 训分类器，
  其余拒绝并说清。分类器是**另一类工件**（`kind="classifier"`），与基线各占各的启用位。
- 算法对齐 v5 现场实际在跑的那个（`RandomForest fallback`：类权重均衡、深度 6），但补上 v5 缺的三件
  （research/lowfreq-layer3 §3）：**按样本分层留出验证集**（同一条样本切出的帧高度相关，按帧分会泄漏）、
  每类精确率/召回率与混淆矩阵、每类最小样本量门槛 —— 不够就训练失败并说清，不训一个「永远答多数类」的模型。
  `accuracy` 是**留出集**上的，不是训练集自测（v5 那 71 个 1.0 就是这么来的）。
- 结论「故障类别」「票数占比」**只报，不推检测状态**；票数占比是各树叶子分布的平均，★不是概率。

## 0.8 结论时刻：窗口末尾

> 2026-12-31 用户定。原先取窗内最大值那笔样本的时刻（`AI-77 §2`），平台把窗长改大后窗口重新包进更早的高值，
> 结论时刻就倒回；坏值结论本就取窗口末尾，其后的正常结论也会退到它之前（hs 12-31 统计：一天 67 条、最多早 578 秒）。

好坏结论一律取 `frame.t_end`：节拍只往前走，每个点的时刻也就只往前走。
峰值落在哪由判据摘要写明「窗口结束前 N 秒」。
"""

from __future__ import annotations

import bisect
import json
import math
import random
from datetime import datetime

# ★域模块 import 骨架一律用**绝对包名**：装载器按文件路径 exec，相对 import 会当场炸。
from aiintegration.domains import Domain
from aiintegration.quality import Quality
from aiintegration.types import (
    ROLE_STATUS, STATUS_ATTENTION, STATUS_DANGER, STATUS_LEVELS, STATUS_NORMAL, STATUS_STOPPED,
    STATUS_WARNING, STOP_LITERAL, STOP_NOT_WRITTEN, Dataset, Declaration, Finding, Frame,
    InputSpec, LabeledFrame, OutputSpec, ParamSpec, ProgressSink, TrainedArtifact,
)

# ─────────────────────────────── 限值表 ───────────────────────────────
#
# 速度有效值 mm/s。三个边界依次是 A/B、B/C、C/D。
#   A 新投运 │ B 可长期运行 │ C 不宜长期连续运行 │ D 足以造成损坏
# ★这两张表是**判据本身**，不是可调参数：动它等于改国标结论。

#: GB/T 6075.3-2011（等同 ISO 10816-3:2009）工业机器，(机器分组, 支承方式) → 边界。
#: 数值与 ISO 20816-3:2022 表 A.1、A.2 相同（2026-09-17 核对原文）。
#: ★键的取值逐字照平台台账（`C-64 §2.3`）：平台原样拷贝、不换算。
_MACHINE_LIMITS: dict[tuple[str, str], tuple[float, float, float]] = {
    ("group1", "rigid"):    (2.3, 4.5, 7.1),
    ("group1", "flexible"): (3.5, 7.1, 11.0),
    ("group2", "rigid"):    (1.4, 2.8, 4.5),
    ("group2", "flexible"): (2.3, 4.5, 7.1),
}

#: GB/T 6075.7-2015（等同 ISO 10816-7:2009）旋转动力泵，(泵类别, 功率档) → 边界。
#: 出处：AICloud `C-43 §4` 转引 Europump 2013 摘录（用户 2026-09-18 定「先按此实现」）。
#: ★2026-10-12 已按 ISO 10816-7:2009 与 GB/T 6075.7-2015 原文表 A.1 核对，12 值逐值相同。
#:   国标把 Category Ⅰ/Ⅱ 译作「1 组 / 2 组」；界面用「第Ⅰ/Ⅱ类」，免与 GB/T 6075.3 的机器分组混淆。
_PUMP_LIMITS: dict[tuple[str, str], tuple[float, float, float]] = {
    ("category1", "le200"): (2.5, 4.0, 6.6),
    ("category1", "gt200"): (3.5, 5.0, 7.6),
    ("category2", "le200"): (3.2, 5.1, 8.5),
    ("category2", "gt200"): (4.2, 6.1, 9.5),
}
PUMP_POWER_SPLIT_KW = 200.0

#: 国标适用范围（用户 2026-10-12 定：按标准判级，不在标准范围的不出烈度区、只给数值并警示）。
#: GB/T 6075.3 第 1 章：功率 >15 kW、转速 120~15 000 r/min、第 1 组 ≤50 MW；GB/T 6075.7 表 A.1：功率 >1 kW。
MACHINE_MIN_KW, MACHINE_MAX_KW = 15.0, 50_000.0
MACHINE_MIN_RPM, MACHINE_MAX_RPM = 120.0, 15_000.0
PUMP_MIN_KW = 1.0
#: 设备类别与型式（用户 2026-10-12 定：适用与否由本模块判，平台只传事实）。
#: 用户 2026-10-13 读完 ISO 14224:2016 原文后定「同意改用 ISO 代码」：类别取表 A.4、型式取附录 A 型式表；
#: 扩展类与兜底类用小写词（`AI-99 §3 / §5`）。键名 AICloud `C-94` 照 `AI-99 §6.1` 定，`machineType` 作废。
#: ★不声明成 enum：电气、机械大类的设备挂了振动诊断也照收，按「无适用标准」处理并写明代码（`AI-99 §6.1`）。
P_CLASS, P_KIND = "equipmentClass", "equipmentType"
_CLASSES: dict[str, str] = {
    "EM": "电动机", "EG": "发电机", "BL": "风机 / 鼓风机", "CO": "压缩机", "GT": "燃气轮机", "ST": "汽轮机",
    "PU": "泵", "CE": "内燃机", "CF": "离心机", "TE": "透平膨胀机", "LE": "液体膨胀机", "MI": "搅拌机",
    "windTurbine": "风电机组", "hydroUnit": "水力发电与泵站机组", "other": "其他旋转设备",
    # AICloud 用户 10-13 定伺服电动机单独成类（`C-98 §1`）。GB/T 2900.26-2008 3.2.68 定为电动机的一种，
    # GB/T 6075.3 涵盖「electrical motors of any type」⇒ 判级与 EM 同（`C-98 §3`）
    "servoMotor": "伺服电动机",
}
#: 附录 A 型式表（表 A.5 / A.8 / A.11 / A.14 / A.17 / A.20 / A.23 / A.26）。BL、CF、LE、MI 与扩展类无型式。
_KINDS: dict[str, dict[str, str]] = {
    "CE": {"DE": "柴油机", "GE": "燃气发动机"},
    "CO": {"CE": "离心", "RE": "往复", "SC": "螺杆", "AX": "轴流", "rotaryPD": "回转容积式（刮板、液环等）"},
    # 扩展型式 rotaryPD（用户 10-14 定，AI-109）：ISO 型式表没有、平台却分得出的回转容积式，小写词以别于 ISO 代码（同 AI-99 §3）
    "BL": {"rotaryPD": "回转容积式（螺杆、罗茨等）"},
    "EG": {"TD": "燃气轮机驱动", "SD": "汽轮机驱动", "TE": "透平膨胀机驱动", "MD": "发动机驱动"},
    "EM": {"AC": "交流", "DC": "直流"},
    "GT": {"IN": "工业型", "AD": "航改型", "HD": "重型"},
    "PU": {"CE": "离心（旋转动力）", "RE": "往复", "RO": "回转"},
    "ST": {"MS": "多级", "SS": "单级"},
    "TE": {"CE": "离心", "AX": "轴流"},
    "servoMotor": {"AC": "交流伺服", "DC": "直流伺服"},   # GB/T 2900.26 3.2.76 / 3.2.69（`C-98 §2`）
}
#: GB/T 6075.3 与 6075.7 都不管的「类别 + 型式」（`AI-99 §4`；型式为空 = 整个类别）。
#: 值为 (原因, 不套附录 C)：另有专门标准、或未核清有无专门标准的，不套附录 C 缺省（表 C.1 注 1 只许用于「没有特定标准」的机器）。
_NOT_COVERED: dict[tuple[str, str], tuple[str, bool]] = {
    ("CE", ""): ("内燃机为往复式机器，另依 GB/T 6075.6 / ISO 10816-6", True),
    ("CO", "RE"): ("往复压缩机另依 GB/T 41850.8 / ISO 20816-8", True),
    ("CO", "SC"): ("螺杆等回转容积式压缩机 GB/T 6075.3 明文排除，另依 GB/T 7777", True),
    ("CO", "rotaryPD"): ("回转容积式压缩机（刮板、液环等）GB/T 6075.3 第 1 章排除，另依 GB/T 7777（容积式压缩机）", True),
    ("BL", "rotaryPD"): ("回转容积式风机（螺杆、罗茨等）与回转容积式压缩机同理按 GB/T 6075.3 第 1 章排除处理，"
                         "未核到专门的现场判级标准", True),
    ("PU", "RE"): ("往复泵为往复式机器，另依 GB/T 6075.6 / ISO 10816-6", True),
    ("PU", "RO"): ("回转容积泵不在 GB/T 6075.3 涵盖之列，GB/T 6075.7 第 1 章也排除", False),
    ("EG", "MD"): ("发动机驱动的发电机与往复式机器联接，GB/T 6075.3 第 1 章排除，另依 GB/T 2820.9", True),
    ("CF", ""): ("离心机不在 GB/T 6075.3 涵盖之列，另依 GB/T 10895", True),
    ("TE", ""): ("透平膨胀机不在 GB/T 6075.3 涵盖之列，未找到专门的现场判级标准", False),
    ("LE", ""): ("液体膨胀机不在 GB/T 6075.3 涵盖之列，未找到专门的现场判级标准", False),
    ("MI", ""): ("搅拌机不在 GB/T 6075.3 涵盖之列，未找到专门的现场判级标准", False),
    ("windTurbine", ""): ("风电机组另依 ISO 10816-21（另见 GB/T 35854）", True),
    ("hydroUnit", ""): ("水力发电与泵站机组另依 GB/T 6075.5 / ISO 10816-5", True),
    ("other", ""): ("设备类别为「其他」（双方约定，不是 ISO 14224 的类别），无适用标准", False),
}
#: 联接设备（`C-94 §2.1`，平台由「机组」推出）：多台以英文逗号连接，类别与型式逐台对应，没有型式的留空位。
P_DRIVER = ("driverClass", "driverType")
P_DRIVEN = ("drivenClass", "drivenType")
#: 往复式机器（`C-94 §2.1`）：GB/T 6075.3 第 1 章排除「machines coupled to reciprocating machines」。
_RECIPROCATING = (("CE", ""), ("CO", "RE"), ("PU", "RE"))
#: 泵的安装环境（`C-94 §2.2`，ISO 14224 表 A.22）：GB/T 6075.7 第 1 章排除潜水泵。
P_PUMP_ENV = "pumpEnvironment"
_ELECTRICAL = ("EM", "EG", "servoMotor")      # 电机（electrical machines）：第 1/2 组按轴中心高分，没有再按功率
_MOTORS = ("EM", "servoMotor")
GAS_TURBINE_MAX_KW = 3_000.0                  # >3 MW 的燃机另依 GB/T 6075.4 / ISO 10816-4
FAN_SPLIT_KW = 300.0                          # ≤300 kW 且柔性支承的风机：GB/T 6075.3 第 1 章注排除，应依 ISO 14694
GROUP1_MIN_KW = 300.0                         # GB/T 6075.3 §4.2：第 1 组 >300 kW，第 2 组 >15 kW 且 ≤300 kW
SHAFT_GROUP1_MIN_MM = 315.0                   # GB/T 6075.3 §4.2：电机轴中心高 H≥315 mm 第 1 组，160≤H<315 mm 第 2 组
SHAFT_GROUP2_MIN_MM = 160.0

#: 警示前缀：判据摘要里凡是「没有标准依据 / 标准要求的量测不到」都以它开头，平台与人一眼可辨。
NO_STD = "⚠无适用的现场判级标准"

_GROUPS = ("group1", "group2")
GROUP_NONE = "none"                           # 结论「机器分组」：泵、无适用标准的不分组
#: 结论「分组依据」（C-104 §2，用户 2026-10-14 定另出一项）
BY_SHAFT, BY_POWER, BY_PUMP, BY_NO_STD = "shaftHeight", "ratedPower", "pump", "noStandard"
_PUMPS = ("category1", "category2")
_NA = "notApplicable"

#: 平台台账的键（`C-64 §2.3`）。
P_SUPPORT, P_PUMP = "supportClass", "pumpCategory"
P_POWER, P_SPEED, P_AXIAL = "ratedPowerKw", "ratedSpeedRpm", "axialAxis"
P_SHAFT = "shaftHeightMm"                     # 轴中心高，与平台台账同名（`C-103 §2.1`）
P_ALGOS = "algorithms"
_MACHINE_STD = "GB/T 6075.3-2011"
_PUMP_STD = "GB/T 6075.7-2015"

#: 启用哪种算法（§0.2）。
ALGO_CLASSIC, ALGO_BASELINE, ALGO_BOTH = "classic", "baseline", "both"

#: 低速阈值（r/min）。工业机器低于它时，标准要求评价频带改为 2~1000 Hz 且应另看位移。
LOW_SPEED_RPM = 600.0

#: 运行状态的三个取值。
RUNNING, STOPPED, UNJUDGED = "运行", "停机", "未判"

#: 烈度区 → 检测状态（用户 2026-10-05 同意）。★B 区不对「注意」：国标 B 区即「可长期运行」。
_ZONE_STATUS = {"A": STATUS_NORMAL, "B": STATUS_NORMAL, "C": STATUS_WARNING, "D": STATUS_DANGER}
#: 用户自定门槛（用户 2026-10-12 定「除了有国际标准的，阈值应该能配置」）：**只在无适用标准时采用**。
#: 三条线依次为预警 / 报警 / 危险 ⇒ 四段 A/B/C/D 对 正常 / 注意 / 警告 / 危险（与国标 B 区算正常不同：自定的第二段就是「预警」）。
P_CUSTOM = ("limitAttention", "limitWarning", "limitDanger")
_CUSTOM_STATUS = {"A": STATUS_NORMAL, "B": STATUS_ATTENTION, "C": STATUS_WARNING, "D": STATUS_DANGER}
#: 自定门槛**三条都没填**时的缺省（用户 2026-10-13 定「设置适当缺省值，并说明出处」）：
#: GB/T 41850.1-2024（= ISO 20816-1:2016，IDT）附录 C 表 C.1 的 A/B · B/C · C/D 区界**下端**。
#: 出处：表 C.1 注 1「本表仅适用于没有特定标准和没有合适经验可用的机器」；注 2「小型机器（如功率不大于 15 kW 的电动机）
#: 倾向于取范围的下端」。⇒ 只用于 ≤15 kW（泵 ≤1 kW）且**确无专门标准**的设备；附录 C 为资料性，判据摘要注明「非专门标准」。
#: ★这是国标区界，不是「预警 / 报警 / 危险线」⇒ 区→状态照国标（B 区为正常），不用 `_CUSTOM_STATUS`。
#: ★不做成 ParamSpec 缺省：界面预置后就分不出「用户填的预警线」与「附录 C 区界」，B 区会被判成「注意」。
ANNEX_C_LOWER = (0.71, 1.8, 4.5)
ANNEX_C_STD = "GB/T 41850.1-2024 附录 C 表 C.1"

#: 档位高低（停机不参与比较）。
_RANK = {STATUS_NORMAL: 0, STATUS_ATTENTION: 1, STATUS_WARNING: 2, STATUS_DANGER: 3}
_LEVEL_TEXT = {STATUS_NORMAL: "正常", STATUS_ATTENTION: "注意", STATUS_WARNING: "警告", STATUS_DANGER: "危险"}

_AXES = ("x", "y", "z")
TEMP_ROLE = "temp"

#: 四个振动量（角色名后缀）。单位、显示分辨率取自有人 USR-SVT10-01B 手册（doc/传感器资料）。
VEL, ACC, DISP, FREQ = "vel", "acc", "disp", "freq"
#: 量 → (单位, 物理量 quantity, 显示名)。★`frequency` 不在 `H-261 §2.1` 首批五个里，已提请 hs 收录。
_QTY: dict[str, tuple[str, str, str]] = {
    VEL: ("mm/s", "velocity", "速度"),
    ACC: ("g", "acceleration", "加速度"),
    DISP: ("μm", "displacement", "位移"),
    FREQ: ("Hz", "frequency", "频率"),
}
#: 幅值类：窗口内取最大值（与速度同口径）；其余（频率、温度）取窗口均值。
_PEAK_QTYS = (VEL, ACC, DISP)
#: 偏离能把检测状态推到「注意」的量。★频率不在内（用户 10-08 定）：主频在几个谱峰之间跳是常态。
_STATUS_QTYS = (VEL, ACC, DISP)
#: 加速度、位移、频率偏离的结论键。速度偏离仍是 `vel_z_max`。
_Z_KEY = {ACC: "acc_z_max", DISP: "disp_z_max", FREQ: "freq_z_max"}
_STATUS_Z_KEYS = ("vel_z_max",) + tuple(_Z_KEY[q] for q in _STATUS_QTYS if q != VEL)


def _role(axis: str, qty: str) -> str:
    return f"{axis}_{qty}"


def _qty_of(role: str) -> str:
    """角色 → 量；温度回空串。"""
    return role.split("_", 1)[1] if "_" in role else ""


#: 13 标量，顺序照原 v5 `FEATURE_SCHEMA`（`single_frame_models.py:23`）。
FEATURE_ROLES = (TEMP_ROLE,) + tuple(_role(a, q) for a in _AXES for q in (ACC, FREQ, DISP, VEL))

#: 方向性判据阈值。**经验值**，不是国标。
#: ★出处要分清：判据**方向**（轴向偏高→不对中、径向主导→不平衡、三轴均衡→松动）出自改造方案 §3 轨A④
#:   现象/倾向表；那张表只有「显著」「异常升高」等定性说法，**这两个数是 2026-09-11 落码时我方取的，
#:   没有文献或实测标定**。★常被引的「单测点 0.767」**不是这条规则的成绩**：那是 MAFAULDA 上训练出来的
#:   12 维标量小网络判「垂直 vs 水平不对中」（research/scalar-capability §5），只说明单测点标量有判别力但有限；
#:   本规则本身从未上数据验过。
_AXIAL_SIGNIFICANT = 0.5   # 轴向 / 径向 ≥ 此值 ⇒ 轴向占比异常
_RADIAL_BALANCED = 0.8     # 径向两轴互比落在 [0.8, 1/0.8] ⇒ 视为各向同性

#: 基线格式。**存进工件里**：格式一变，老工件要能被认出来而不是被误读。
#: ★沿用 `vibration_baseline` 的格式号：内容一字未变，合并前采的基线照样能读。
BASELINE_FORMAT = "vibration_baseline/baseline@1"

#: 采基线至少要几帧（定案 2.2）。
MIN_BASELINE_FRAMES = 5

#: 稳健尺度的下限（mm/s，温度同用）。传感器分辨率决定它不可能真是 0；
#: ★不设下限的后果是除零或天文数字的 z 分数，后者更坏，因为它看着像个结论。
MIN_SCALE = 0.01
#: 加速度、位移、频率各按自己的**显示分辨率**设下限（SVT10-01B：0.01 g / 1 μm / 1 Hz）。
#: ★不能套速度的 0.01：位移分辨率 1 μm，四分位距为 0 时差 1 μm 就成了 100 个尺度单位。
_MIN_SCALE_BY_QTY = {ACC: 0.01, DISP: 1.0, FREQ: 1.0}

#: 四分位距折算成与标准差同尺度的系数（正态分布下 IQR ≈ 1.349σ）。
_IQR_TO_SIGMA = 1.349

#: 认为"偏离显著"的 z 分数。经验值，用于检测状态（注意）、异常分与摘要措辞，**不是国标**。
_Z_NOTABLE = 3.0

DEFAULT_NORMAL_LABEL = "正常"

#: 两部分各自的结论键。没启用的那一半不写。
CLASSIC_KEYS = ("vel_max", "dominant_axis", "iso_zone", "iso_zone_code", "iso_margin",
                "axial_ratio", "direction_hint", "machine_group", "machine_group_basis")
BASELINE_KEYS = ("vel_z_max", "acc_z_max", "disp_z_max", "freq_z_max",
                 "ratio_drift", "temp_rise", "anomaly_score")
CLASSIFY_KEYS = ("fault_class", "fault_vote")

#: 启用故障分类的参数（§0.7）。
P_CLASSIFY = "fault_classify"

#: 训练时 `Dataset.algo` 认的值（§0.7）。★空串 = 采基线：平台现役采基线就传空（现场 train_jobs 实查）。
TRAIN_BASELINE, TRAIN_CLASSIFIER = "baseline", "classifier"
#: ★兼容：契约 1.17 之前 `algo` 从没交到域手里，调用方随手填过中文 —— 现场 09-15 有一条「基线统计」、
#:   本仓用例用「基线」。这两个照旧按采基线走；其余不认识的拒绝，不猜。
_BASELINE_ALIASES = ("", TRAIN_BASELINE, "基线", "基线统计")


def _vel_role(axis: str) -> str:
    return _role(axis, VEL)


class Vibration(Domain):
    """振动诊断（经典 / 自训，可选其一或两者）。"""

    key = "vibration_prediction"
    former_keys = ("vibration",)  # 2026-12-26 改名；存量数据由服务启动时就地改过来（domainrename）
    display = "振动故障预测模型（低频）"
    version = "1.5.0"   # 1.5.0（2026-12-31）：结论时刻改取窗口末尾，原取峰值样本时刻、窗长改大时会倒回；峰值在窗口结束前多少秒写进判据摘要（§0.8）。1.4.2（2026-12-10）：客户看得到的两处不写算法名 —— 「启用故障分类」说明与分类器的算法名改为「AI 故障分类」（C-166）；已存模型的算法名不随之变。1.4.1（2026-10-15）：删去已作废参数 machineGroup 的声明 —— 平台全环境已不再下发（C-108），再带即按未声明拒存。1.4.0（2026-10-14）：分组改由本模块推出 —— 新增参数 shaftHeightMm，电机按轴中心高分组、缺则按功率并警示；machineGroup 作废不采用；新增结论「机器分组」「分组依据」（C-103、C-104）。1.3.1（2026-10-14）：扩展型式 rotaryPD，回转容积式压缩机 / 风机判无适用标准（AI-109）。1.3.0（2026-10-12）：按标准判级 —— 只取径向判区、不在国标范围不出烈度区并警示、低速警示可能判轻（定案 §1.5.2）；适用与否与分组由本模块按设备类别 / 功率 / 转速判（§1.5.3）；无标准时可用自定门槛（§1.5.4）；自定门槛不填时 ≤15 kW 且无专门标准的按 GB/T 41850.1 附录 C 下端判（§1.5.4，10-13）；设备类型改为 ISO 14224 类别 + 型式，接机组推出的联接设备与泵安装环境（§1.5.5，C-94，10-13）；扩展类 servoMotor 判级同电动机并警示变工况（C-98，10-13）；10-13 已部署

    # ── 声明 ──────────────────────────────────────────────────────────────
    def declare(self) -> Declaration:
        inputs = [
            InputSpec(
                role=_vel_role(axis), unit="mm/s", required=(axis == "x"),
                # ★按字段绑到结构值点时（契约 1.11）：物理量须是速度；x/y/z 必须出自同一个点
                #   （同一条记录），否则"同一时刻"的保证就没了。
                quantity="velocity", axis=axis, record="point1",
                display=f"{axis.upper()} 轴速度",
                description=("速度有效值。至少选 X 轴速度" if axis == "x" else "速度有效值，可不选"))
            for axis in _AXES]
        # 10-08 按原 v5 补齐：加速度、位移、频率。都可选；经典判级不用它们（§0.1）。
        _uses = {ACC: "AI 自训（偏离 ≥3 推「注意」）与故障分类用",
                 DISP: "AI 自训（偏离 ≥3 推「注意」）与故障分类用",
                 FREQ: "AI 自训（偏离只报、不推状态）与故障分类用"}
        for qty in (ACC, DISP, FREQ):
            unit, quantity, name = _QTY[qty]
            inputs += [InputSpec(
                role=_role(axis, qty), unit=unit, required=False,
                quantity=quantity, axis=axis, record="point1",
                display=f"{axis.upper()} 轴{name}", description=f"{_uses[qty]}，可不选")
                for axis in _AXES]
        inputs.append(InputSpec(
            role=TEMP_ROLE, unit="℃", required=False, quantity="temperature",
            display="温度", description="AI 自训与故障分类用：有就算温升，没有就不给温升"))
        return Declaration(
            inputs=tuple(inputs),
            # ★「可能要」：启用了 AI 自训才要基线、启用了故障分类才要分类器，按绑定算的见 `required_artifacts`。
            requires_artifacts=("baseline", "classifier"),
            params=(
                ParamSpec(
                    key=P_ALGOS, display="启用算法", value_type="enum",
                    choices=(ALGO_CLASSIC, ALGO_BASELINE, ALGO_BOTH),
                    choice_displays=("经典算法（国标判级）", "AI 自训（基线偏离）", "两者都用"),
                    required=True, level="position",
                    description="没有缺省。只启用经典即保存即出结论；启用 AI 自训须先采基线"),
                ParamSpec(
                    key=P_CLASS, display="设备类别（ISO 14224）", value_type="string",
                    required=False, level="machine",
                    description="ISO 14224:2016 表 A.4 类别代码：EM 电动机、EG 发电机、BL 风机、CO 压缩机、GT 燃气轮机、"
                                "ST 汽轮机、PU 泵、CE 内燃机、CF 离心机、TE 透平膨胀机、LE 液体膨胀机、MI 搅拌机；"
                                "扩展类 servoMotor 伺服电动机（判级同电动机）、windTurbine 风电机组、hydroUnit 水力机组，兜底 other 其他旋转设备。"
                                "经典算法据此判是否在国标范围，不在的不出烈度分级；其他代码按无适用标准处理。"
                                "未填时照判并警示「未能核对是否在标准范围」"),
                ParamSpec(
                    key=P_KIND, display="设备型式（ISO 14224）", value_type="string",
                    required=False, level="machine",
                    description="所属类别型式表的代码，如 CO 的 CE 离心 / RE 往复 / SC 螺杆 / AX 轴流、PU 的 CE / RE / RO、"
                                "EG 的 TD / SD / TE / MD、servoMotor 的 AC / DC；扩展型式 rotaryPD（回转容积式）用于 CO、BL。"
                                "往复、螺杆、回转容积式等不在国标范围。无型式表的类别不填"),
                ParamSpec(
                    key=P_DRIVER[0], display="驱动机类别（由机组推出）", value_type="string",
                    required=False, level="machine",
                    description="同机组驱动机的设备类别，多台以英文逗号连接。与往复式机器联接的不在 GB/T 6075.3 范围；"
                                "往复式发动机驱动的泵不在 GB/T 6075.7 范围"),
                ParamSpec(
                    key=P_DRIVER[1], display="驱动机型式（由机组推出）", value_type="string",
                    required=False, level="machine",
                    description="与驱动机类别逐台对应，没有型式的留空位（如「CE,」）"),
                ParamSpec(
                    key=P_DRIVEN[0], display="被驱动机类别（由机组推出）", value_type="string",
                    required=False, level="machine",
                    description="同机组被驱动机的设备类别，多台以英文逗号连接。与往复式机器联接的不在 GB/T 6075.3 范围"),
                ParamSpec(
                    key=P_DRIVEN[1], display="被驱动机型式（由机组推出）", value_type="string",
                    required=False, level="machine",
                    description="与被驱动机类别逐台对应，没有型式的留空位"),
                ParamSpec(
                    key=P_PUMP_ENV, display="泵安装环境", value_type="enum",
                    choices=("submerged", "dryMounted"), choice_displays=("潜没", "干式安装"),
                    required=False, level="machine",
                    description="ISO 14224 表 A.22。潜水泵不在 GB/T 6075.7 范围，不出烈度分级"),
                ParamSpec(
                    key=P_SUPPORT, display="支承方式", value_type="enum",
                    choices=("rigid", "flexible"), choice_displays=("刚性", "柔性"),
                    required=False, level="machine",
                    description="经典算法、工业机器必填（泵不看支承）。机器与支承系统在测量方向上的最低固有频率比转频高 25% 以上为刚性，否则柔性"),
                ParamSpec(
                    key=P_PUMP, display="泵类别（GB/T 6075.7）", value_type="enum",
                    choices=(*_PUMPS, _NA),
                    choice_displays=(
                        "第Ⅰ类：对可靠性、可用性或安全性要求高的泵",
                        "第Ⅱ类：一般用途的泵",
                        "（已作废）不适用：本模块不再采用，是否为泵、是否在范围内由本模块按设备类别判定",
                    ),
                    required=False, level="machine",
                    description="经典算法、旋转动力泵（PU 离心型）必填，工业机器不填。设备类别未填时，选第Ⅰ/Ⅱ类即按泵判级"),
                ParamSpec(
                    key=P_POWER, display="额定功率", value_type="float", unit="kW",
                    required=False, level="machine",
                    description="经典算法须填。泵：按 200 kW 分两档，≤1 kW 无适用标准。"
                                "工业机器：据此定分组、核对 GB/T 6075.3 范围（>15 kW 且 ≤50 MW），不在范围不出烈度分级"),
                ParamSpec(
                    key=P_SHAFT, display="轴中心高", value_type="float", unit="mm",
                    required=False, level="machine",
                    description="电机（电动机、发电机、伺服电动机）按此分组（GB/T 6075.3 §4.2）：H≥315 mm 第 1 组，"
                                "160≤H<315 mm 第 2 组；未传或 <160 mm 按额定功率分组。与按功率推出的组别不一致时以轴中心高为准并警示。"
                                "口径照 ISO 496：出厂状态下轴中心线到机座底面的距离；无底脚、底脚抬高或立式的取同机座号卧式底脚型的，"
                                "机座号不明取机器直径的一半（§4.2 注 2）。其他设备不用"),
                ParamSpec(
                    key=P_SPEED, display="额定转速", value_type="float", unit="r/min",
                    required=False, level="machine",
                    description="经典算法须填。工业机器不在 120~15 000 r/min 时不出烈度分级；"
                                "低于 600 r/min 时照常按速度出分级，但判据摘要警示标准要求另看位移、可能判轻（泵同）"),
                ParamSpec(
                    key="vel_is_rms", display="速度口径确认为有效值", value_type="enum",
                    choices=("true", "false"),
                    # ★惯例（用户 2026-10-12 定「速度是 RMS、位移是峰峰值……以此为惯例！」）：手册没写口径的按有效值算；
                    #   只有手册明写峰值 / 峰峰值时才选「否」。仁科、博感明写的正是这一组合（传感器资料 README）。
                    choice_displays=("是：有效值（手册未注明的按惯例视为有效值）", "否：手册明写为峰值或峰峰值"),
                    required=True, level="position",
                    description="烈度判级要求速度有效值。按惯例，手册未注明口径的视为有效值；"
                                "手册明写峰值 / 峰峰值时选「否」，此时不出烈度分级，只给数值"),
                ParamSpec(
                    key=P_AXIAL, display="轴向是哪一轴", value_type="enum",
                    choices=("x", "y", "z"), choice_displays=("X 轴", "Y 轴", "Z 轴"),
                    required=True, level="sensor",
                    description="沿转轴方向的那一轴，在振动传感器上填。没有缺省：猜错会把不对中说成不平衡。"
                                "国标判区只取径向两轴，缺它则按三轴最大判并警示；也决定方向性与比例漂移。★改了它，已采基线的比例那一项作废，须重采"),
                ParamSpec(
                    key="normal_label", display="采基线时认哪个标签算正常",
                    value_type="string", default=DEFAULT_NORMAL_LABEL, has_default=True,
                    required=False, level="position",
                    description="AI 自训用。采基线只用被标成这个标签的样本。允许有缺省：猜错会当场可见"
                                "（一条样本都匹配不上，采基线直接失败并说清）"),
                ParamSpec(
                    key="stop_threshold", display="停机门槛", value_type="float", unit="mm/s",
                    required=False, level="position",
                    # ★has_default=False（缺省即是）：界面**不要替它预置任何值** ——
                    #   替它填一个"看起来合理"的数，会在某些设备上把运行判成停机 ⇒ 静默停止诊断。
                    blank_meaning="not_evaluated", min="0",
                    description="速度最大值低于它即判停机：停机时不判烈度与方向、不出偏离与异常分，采基线时剔除停机帧。"
                                "不填不判；没有缺省，按设备自己定"),
                ParamSpec(
                    key=P_CUSTOM[0], display="自定预警线", value_type="float", unit="mm/s",
                    required=False, level="position", min="0",
                    description="★只在无适用标准时采用（如 ≤15 kW 小电机、伺服、≤300 kW 柔性风机、往复机），有国标的填了也不用。"
                                "速度有效值，三条线须都填且递增：超预警线为「注意」，超报警线为「警告」，超危险线为「危险」。"
                                "判据摘要会注明「依用户自定门槛，非标准」。机器人等变工况设备宜在固定工况下比较。"
                                "★三条都不填时的缺省：额定功率 ≤15 kW（泵 ≤1 kW）且无专门标准的设备，"
                                "按 GB/T 41850.1-2024（等同 ISO 20816-1:2016）附录 C 表 C.1 区界下端 0.71 / 1.8 / 4.5 mm/s 判区，"
                                "区的含义照国标（B 区为正常，不是「注意」）。出处：表 C.1 注 1「本表仅适用于没有特定标准和没有合适经验可用的机器」，"
                                "注 2「小型机器（如功率不大于 15 kW 的电动机）倾向于取范围的下端」；附录 C 为资料性，原文要求宜由供需双方商定，"
                                "判据摘要注明「非专门标准」。另有专门标准而本模块未实现的设备（往复式机器、与之联接的设备、螺杆压缩机、离心机、风机等）不套用此缺省，须自填"),
                ParamSpec(
                    key=P_CUSTOM[1], display="自定报警线", value_type="float", unit="mm/s",
                    required=False, level="position", min="0",
                    description="见「自定预警线」。须大于预警线"),
                ParamSpec(
                    key=P_CUSTOM[2], display="自定危险线", value_type="float", unit="mm/s",
                    required=False, level="position", min="0",
                    description="见「自定预警线」。须大于报警线（与判设备停机的「停机门槛」无关）"),
                ParamSpec(
                    key=P_CLASSIFY, display="启用故障分类", value_type="enum",
                    choices=("true", "false"), choice_displays=("启用", "不启用"),
                    required=False, level="position", blank_meaning="not_evaluated",
                    description="AI 故障分类模型（13 项振动特征），按人标的类别（如不平衡 / 不对中 / 松动）给出最像哪一类。"
                                "须先用多类标注样本训练分类器并启用。结果只作参考、不影响检测状态。留空即不启用"),
            ),
            outputs=(
                OutputSpec(key="status", display="检测状态", value_type="string",
                           role=ROLE_STATUS, stop_behavior=STOP_LITERAL,
                           description="经典：A、B → 正常，C → 警告，D → 危险；AI 自训：速度、加速度、位移任一偏离 ≥ 3 → 注意，否则正常"
                                       "（频率偏离与故障分类不参与）；"
                                       "两者都用取较高档。停机 → 停机。自训算不出（如未采基线）时按经典判、判据摘要注明；"
                                       "经典也算不出时落坏质量码，不报正常",
                           choices=(STATUS_NORMAL, STATUS_ATTENTION, STATUS_WARNING, STATUS_DANGER,
                                    STATUS_STOPPED),
                           choice_displays=("正常", "注意", "警告", "危险", STOPPED)),
                OutputSpec(key="vel_max", display="速度最大值", value_type="float", unit="mm/s",
                           headline=True, description="经典。窗口内三轴速度的最大值"),
                OutputSpec(key="dominant_axis", display="最大值所在轴", value_type="string",
                           description="经典。x / y / z"),
                OutputSpec(key="iso_zone", display="烈度区", value_type="string", headline=True,
                           description="经典。A 新投运 / B 可长期运行 / C 不宜长期连续运行 / D 足以造成损坏；停机时为「停机」",
                           stop_behavior=STOP_LITERAL,
                           choices=("A", "B", "C", "D", STOPPED),
                           choice_displays=("A 新投运", "B 可长期运行", "C 不宜长期连续运行",
                                            "D 足以造成损坏", STOPPED),
                           # 只管显示（C-91）：B 属正常、检测状态也判正常，蓝色只为与 A 区分。
                           choice_tones=("success", "info", "warning", "error", "default")),
                OutputSpec(key="iso_zone_code", display="烈度区(数值)", value_type="int",
                           description="经典。1=A 2=B 3=C 4=D，0=停机，给趋势曲线与报警门限用",
                           stop_behavior=STOP_LITERAL,
                           choices=("0", "1", "2", "3", "4"),
                           choice_displays=(STOPPED, "A", "B", "C", "D")),
                OutputSpec(key="iso_margin", display="距下一档余量", value_type="float", unit="mm/s",
                           description="经典。离更差一档的边界还有多远；已在 D 区时为负",
                           stop_behavior=STOP_NOT_WRITTEN),
                # 平台撤掉人填的「机器分组」后，组别由本模块推出，须让人看得到（用户 2026-10-14 定加，C-103）
                OutputSpec(key="machine_group", display="机器分组", value_type="string",
                           description="经典。GB/T 6075.3 §4.2 由本模块推出：电机按轴中心高，未传或 <160 mm 按额定功率，"
                                       "其他设备按额定功率；怎么定的见判据摘要。泵与无适用标准的为「不分组」；"
                                       "参数不足、判据立不起来时不给值",
                           stop_behavior=STOP_NOT_WRITTEN,
                           choices=(*_GROUPS, GROUP_NONE),
                           choice_displays=("第 1 组（大型）", "第 2 组（中型）", "不分组")),
                OutputSpec(key="machine_group_basis", display="分组依据", value_type="string",
                           description="经典。机器分组是怎么定的；具体数值见判据摘要。与机器分组同出同缺",
                           stop_behavior=STOP_NOT_WRITTEN,
                           choices=(BY_SHAFT, BY_POWER, BY_PUMP, BY_NO_STD),
                           choice_displays=("按轴中心高", "按额定功率", "泵（GB/T 6075.7 不分组）", "无适用标准")),
                OutputSpec(key="axial_ratio", display="轴向/径向比", value_type="float",
                           description="经典。轴向 ÷ 径向两轴较大者",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="direction_hint", display="方向性提示", value_type="string",
                           description="经典。★提示，不是结论：无频谱数据，仅凭三轴比例判断倾向；停机时为「停机」",
                           stop_behavior=STOP_LITERAL,
                           choices=(STOPPED,)),
                OutputSpec(key="vel_z_max", display="速度偏离", value_type="float",
                           description="AI 自训。各速度通道 (当前−基线中位数)/(四分位距/1.349) 的最大值。≥3 视为显著偏离",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="acc_z_max", display="加速度偏离", value_type="float",
                           description="AI 自训。各加速度通道偏离的最大值，算法同速度偏离。≥3 推「注意」；没选加速度则不给",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="disp_z_max", display="位移偏离", value_type="float",
                           description="AI 自训。各位移通道偏离的最大值，算法同速度偏离。≥3 推「注意」；没选位移则不给",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="freq_z_max", display="频率偏离", value_type="float",
                           description="AI 自训。各频率通道偏离里绝对值最大的那个，带符号（负 = 比基线低）。"
                                       "只报、不推检测状态；没选频率则不给",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="ratio_drift", display="三轴比例漂移", value_type="float",
                           description="AI 自训。轴向/径向比相对基线的变化量",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="temp_rise", display="温升", value_type="float", unit="℃",
                           description="AI 自训。相对基线的温度变化",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="anomaly_score", display="异常分", value_type="float", headline=True,
                           description="AI 自训。0~100，由速度/加速度/位移偏离、比例漂移、温升合成。★不是概率，是排序用的分数",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="fault_class", display="故障类别", value_type="string",
                           description="故障分类。分类器判为最像的那一类（训练时人标的标签原文）。只作参考、不影响检测状态",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="fault_vote", display="票数占比", value_type="float",
                           description="故障分类。判出那一类在各棵树里的平均占比，0~1。★不是概率，也不是准确率",
                           stop_behavior=STOP_NOT_WRITTEN),
                OutputSpec(key="run_state", display="运行状态", value_type="string",
                           description="运行 / 停机 / 未判（未填停机门槛）。停机时数值类结论不更新，界面据此置灰",
                           choices=(RUNNING, STOPPED, UNJUDGED)),
                OutputSpec(key="evidence", display="判据摘要", value_type="string",
                           description="用了哪几路、判到哪一档、两种算法是否一致、为什么没给"),
            ),
        )

    def required_artifacts(self, params: dict[str, str], roles: tuple[str, ...] = ()) -> tuple[str, ...]:
        """按绑定参数算：启用了 AI 自训才要基线、启用了故障分类才要分类器（契约 1.14 `Binding.requires_artifacts`）。
        `algorithms` 没填或非法、`fault_classify` 非法时按「可能要」回 —— 不替没填对的参数下结论说「不需要」。"""
        algos = _algos(params)
        need: list[str] = []
        if algos is None or ALGO_BASELINE in algos:
            need.append("baseline")
        if _classify_on(params) is not False:
            need.append("classifier")
        return tuple(need)

    # ── 训练 ──────────────────────────────────────────────────────────────
    def train(self, dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
        """按 `dataset.algo` 分派（§0.7）：空 / `baseline` 采基线，`classifier` 训故障分类器。"""
        algo = (dataset.algo or "").strip().lower()
        if algo in _BASELINE_ALIASES:
            return self._train_baseline(dataset, report)
        if algo == TRAIN_CLASSIFIER:
            return _train_classifier(dataset, report)
        raise ValueError(f"不认识的训练算法 {dataset.algo!r}：本模块只认 {TRAIN_BASELINE!r}（采基线，留空同此）"
                         f"与 {TRAIN_CLASSIFIER!r}（故障分类器），不猜")

    def _train_baseline(self, dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
        """采一条基线：这台设备正常运行时各通道的中位数与四分位距，以及三轴比例。

        ★判级参数齐全时先用国标查所选时段：有一帧落 C / D 区就拒采（§0.4）。
        """
        wanted = DEFAULT_NORMAL_LABEL
        params: dict[str, str] = {}
        for it in dataset.items:            # 参数在帧上，各帧同一条诊断，取第一个
            params = it.frame.params
            wanted = params.get("normal_label", "").strip() or DEFAULT_NORMAL_LABEL
            break
        axial = (params.get(P_AXIAL, "") or "").strip().lower()

        algos = _algos(params)
        if algos is not None and ALGO_BASELINE not in algos:
            raise ValueError(f"本诊断只启用了经典算法（{P_ALGOS}={params.get(P_ALGOS)!r}），不需要也不采基线")

        # 定案 2.5：停机帧不进基线 —— 否则基线把"停着"当成常态，开机后每拍都显得偏高。
        _state, state_q, state_note = run_state(params, 0.0)
        if state_q is not Quality.OK:
            raise ValueError(f"{state_note} —— 判不了哪些帧是停机，不采基线")
        labeled = [it for it in dataset.items if it.label == wanted]
        normals = [it for it in labeled if not _frame_stopped(it.frame, params)]
        stopped = len(labeled) - len(normals)
        if len(normals) < MIN_BASELINE_FRAMES:
            raise ValueError(
                f"基线样本不足：需要至少 {MIN_BASELINE_FRAMES} 帧标为 {wanted!r} 的运行样本，"
                f"实际只有 {len(normals)} 帧（训练集共 {len(dataset)} 帧，"
                f"标签分布 {dataset.label_counts()}"
                + (f"，其中 {stopped} 帧判为停机已剔除" if stopped else "")
                + "）—— 样本太少算出来的离散度没有意义")

        # ★国标核查：用偏大的那段作基线，之后再大也显得「没变」。
        limits, iso_bad, basis, _is_pump, _, _, _ = _basis(params)
        if iso_bad:
            iso_check = f"未做国标核查：{iso_bad}"
        else:
            hot = []
            for it in normals:
                fp = {a: p for a in _AXES if (p := _window_peak(it.frame, _vel_role(a))) is not None}
                peak = _radial_peak(fp, params)[0] if fp else None
                if peak is not None and _classify(peak, limits)[0] in ("C", "D"):  # type: ignore[arg-type]
                    hot.append((it, peak))
            if hot:
                it_hot, v_hot = max(hot, key=lambda h: h[1])
                raise ValueError(
                    f"所选时段有 {len(hot)} 帧按 {basis} 已在 C / D 区（最大 {v_hot:.3f} mm/s，"
                    f"{_where_in_segment(it_hot, normals)}）—— 用它作基线会把异常当常态，之后再大也显得「没变」。"
                    "请另选一段国标判为 A / B 区的正常运行时段")
            iso_check = f"已按 {basis} 核查，所选 {len(normals)} 帧均在 A / B 区"

        report.report(0.2, f"用 {len(normals)} 帧 {wanted!r} 样本采基线"
                           + (f"（剔除停机帧 {stopped}）" if stopped else "") + f"；{iso_check}")

        channels: dict[str, dict[str, float]] = {}
        for role in FEATURE_ROLES:          # 13 路有数的都记（10-08 补齐）；没选的自然采不到
            vals = []
            for it in normals:
                v = _feature(it.frame, role)
                if v is not None:
                    vals.append(v)
            if len(vals) >= MIN_BASELINE_FRAMES:
                med, iqr = _median_iqr(vals)
                channels[role] = {"median": med, "iqr": iqr, "n": len(vals)}

        if not any(k.endswith("_vel") for k in channels):
            raise ValueError("一路速度都没能采到足够样本 —— 检查所选采集点与这段时间实时库里有没有数据")

        report.report(0.8, "统计完成")

        # 三轴比例进基线：不对中的抓手是"比例变了"，不是"值变大了"。
        # ★格式沿用 `{"1": 比值}`（BASELINE_FORMAT 不变）。
        ratios: dict[str, float] = {}
        if axial in _AXES:
            ax = channels.get(_vel_role(axial))
            rad = [channels[_vel_role(a)]["median"] for a in _AXES
                   if a != axial and _vel_role(a) in channels]
            if ax and rad and max(rad) > 0:
                ratios["1"] = ax["median"] / max(rad)

        model = {
            "format": BASELINE_FORMAT,
            "label": wanted,
            "frames": len(normals),
            "stopped_excluded": stopped,
            "t_from": min(it.frame.t_start for it in normals).isoformat(),
            "t_to": max(it.frame.t_end for it in normals).isoformat(),
            "axial_axis": axial,
            "axial_ratios": ratios,
            "iso_check": iso_check,
            "channels": channels,
        }
        blob = json.dumps(model, ensure_ascii=False, indent=1).encode("utf-8")
        return TrainedArtifact(
            blob=blob, algo="基线统计（中位数/四分位距）", kind="baseline", suffix=".json",
            # ★基线没有"准确率"这回事 —— 给 None，别拿 1.0 顶（界面会显示成 100%）。
            accuracy=None, feature_count=len(channels),
            meta={"format": BASELINE_FORMAT, "normal_label": wanted,
                  "frames": str(len(normals)), "stopped_excluded": str(stopped),
                  "t_from": model["t_from"], "t_to": model["t_to"], "iso_check": iso_check})

    # ── 推理 ──────────────────────────────────────────────────────────────
    def infer(self, frame: Frame) -> list[Finding]:
        algos = _algos(frame.params)
        if algos is None:
            raw = frame.params.get(P_ALGOS, "")
            return _bad_all(self, frame, None, Quality.CONFIG_INCOMPLETE,
                            f"未出结论：启用算法 {P_ALGOS}={raw or '未填'} 非法 —— "
                            f"须为 {ALGO_CLASSIC} / {ALGO_BASELINE} / {ALGO_BOTH}，不猜")
        classic, baseline_on = ALGO_CLASSIC in algos, ALGO_BASELINE in algos

        peaks, times, bad, empty = _peaks(frame)

        # ① 一路好样本都没有 —— 区分"没数据"与"有数据但全是坏值"，两者处置相反。
        if not peaks:
            q = Quality.INPUT_BAD if bad else Quality.NO_INPUT
            why = (f"{'/'.join(bad)} 有样本但质量码全不可信"
                   if bad else f"{'/'.join(empty) or '所有已选通道'} 在本窗口内没有样本")
            return _bad_all(self, frame, algos, q, f"未出结论：{why}")

        dominant = max(peaks, key=lambda k: peaks[k])
        vel_max = peaks[dominant]
        t = frame.t_end                        # ★T 取窗口末尾，不取峰值样本的时刻（§0.8）
        when = _before_end(frame, times[dominant])

        out: list[Finding] = []
        if classic:
            out += [Finding(key="vel_max", value=round(vel_max, 4), quality=Quality.OK, t=t),
                    Finding(key="dominant_axis", value=dominant, quality=Quality.OK, t=t)]

        # 运行状态。停机 ⇒ 不判烈度与方向、不比基线；数值类这一拍不写（定案 1.6 / 2.5）。
        state, state_q, state_note = run_state(frame.params, vel_max)
        out.append(Finding(key="run_state", value=state, quality=state_q, t=t))
        if state == STOPPED:
            out.append(Finding(key="status", value=STATUS_STOPPED, quality=Quality.OK, t=t))
            if classic:
                out += [Finding(key="iso_zone", value=STOPPED, quality=Quality.OK, t=t),
                        Finding(key="iso_zone_code", value=0, quality=Quality.OK, t=t),
                        Finding(key="direction_hint", value=STOPPED, quality=Quality.OK, t=t)]
            out.append(Finding(key="evidence", value=f"{state_note}（{when}）；不判烈度与方向、不比基线",
                               quality=Quality.OK, t=t))
            return out

        parts: list[str] = [f"取窗口内最大值：{'/'.join(f'{k}={peaks[k]:.3f}' for k in sorted(peaks))}"
                            f"；最大在 {dominant} {vel_max:.3f} mm/s（{when}）"]
        c_level, c_bad = None, None          # 经典部分的档位 / 算不出的码
        b_level, b_bad = None, None          # 自训部分的档位 / 算不出的码

        # ② 经典：烈度分级 + 方向性
        if classic:
            c_level, c_bad = self._classic(frame, peaks, vel_max, t, out, parts)
        else:
            parts.append("经典算法未启用")

        # ③ 自训：相对基线的偏离
        if baseline_on:
            b_level, b_bad = self._baseline(frame, peaks, t, out, parts)
        else:
            parts.append("AI 自训未启用")

        # ③' 自训算不出 ⇒ 状态按经典判（§0.3 第 3 条，`H-282 §2.2`）
        if baseline_on and b_level is None:
            if not classic:
                c_level, c_bad, note = _classic_fallback(frame.params, peaks)
                parts.append(note)
            elif c_level is not None:
                parts.append("★AI 自训部分本次算不出，检测状态只按经典算法判；采到可用基线后自动按两者合成")

        # ④ 检测状态与两部分是否一致
        level, q = _combine_status(c_level, c_bad, b_level, b_bad)
        out.append(Finding(key="status", value=level, quality=q, t=t))
        note = _disagreement(c_level, b_level)
        if note:
            parts.append(note)

        # ⑤ 故障分类：只报，不推检测状态（§0.7）
        _classify_frame(frame, t, out, parts)

        parts.append(state_note)
        if bad:
            parts.append(f"降级：{'/'.join(bad)} 本窗口全是坏值，未参与判定")
        if empty:
            parts.append(f"降级：{'/'.join(empty)} 本窗口无样本")
        out.append(Finding(key="evidence", value="；".join(p for p in parts if p),
                           quality=Quality.OK, t=t))
        return out

    # ── 两部分各自 ────────────────────────────────────────────────────────
    @staticmethod
    def _classic(frame: Frame, peaks: dict[str, float], vel_max: float, t: datetime,
                 out: list[Finding], parts: list[str]) -> tuple[str | None, Quality | None]:
        """烈度分级 + 方向性。返回 `(档位, 算不出时的码)`。"""
        limits, iso_bad, basis, is_pump, grade_notes, zone_status, (group, group_by) = _basis(frame.params)
        level: str | None = None
        bad_q: Quality | None = None
        v_grade, ax_grade, radial_note = _radial_peak(peaks, frame.params)
        if not iso_bad and v_grade is None:
            iso_bad, radial_note = radial_note, ""
        if iso_bad:
            out += _bad_group(("iso_zone", "iso_zone_code", "iso_margin"), Quality.CONFIG_INCOMPLETE, t)
            parts.append(f"烈度分级未给：{iso_bad}")
            parts.extend(grade_notes)
            bad_q = Quality.CONFIG_INCOMPLETE
        else:
            zone, code, margin = _classify(v_grade, limits)  # type: ignore[arg-type]
            level = zone_status[zone]
            out += [Finding(key="iso_zone", value=zone, quality=Quality.OK, t=t),
                    Finding(key="iso_zone_code", value=code, quality=Quality.OK, t=t),
                    Finding(key="iso_margin", value=round(margin, 4), quality=Quality.OK, t=t)]
            parts.append(
                f"{basis} 按径向 {ax_grade} {v_grade:.3f} mm/s 判为 {zone} 区，"
                + (f"已超出 C/D 界 {-margin:.3f} mm/s" if margin < 0 else f"距下一档还有 {margin:.3f} mm/s"))
            parts.append(radial_note)
            parts.extend(grade_notes)
            parts.append(_speed_note(frame.params.get(P_SPEED, ""), is_pump))
        if group:
            out += [Finding(key="machine_group", value=group, quality=Quality.OK, t=t),
                    Finding(key="machine_group_basis", value=group_by, quality=Quality.OK, t=t)]
        else:
            out += _bad_group(("machine_group", "machine_group_basis"), Quality.CONFIG_INCOMPLETE, t)

        axial = frame.params.get(P_AXIAL, "").strip().lower()
        dir_bad, dir_q, ratio, hint = _direction_check(peaks, axial)
        if dir_bad:
            out += _bad_group(("axial_ratio", "direction_hint"), dir_q, t)
            parts.append(f"方向性提示未给：{dir_bad}")
        else:
            out += [Finding(key="axial_ratio", value=round(ratio, 4), quality=Quality.OK, t=t),
                    Finding(key="direction_hint", value=hint, quality=Quality.OK, t=t)]
            parts.append(f"方向性提示：{hint}")
        parts.append("★无频谱数据，方向性仅为提示而非结论")
        return level, bad_q

    @staticmethod
    def _baseline(frame: Frame, peaks: dict[str, float], t: datetime,
                  out: list[Finding], parts: list[str]) -> tuple[str | None, Quality | None]:
        """相对基线的偏离。返回 `(档位, 算不出时的码)`。"""
        artifact = frame.artifacts.get("baseline")
        if artifact is None:
            out += _bad_group(BASELINE_KEYS, Quality.MODEL_NOT_LOADED, t)
            parts.append("无可用基线（未采或未启用），偏离与异常分未给")
            return None, Quality.MODEL_NOT_LOADED
        try:
            model = _parse_baseline(artifact.blob)
        except Exception as exc:  # noqa: BLE001 —— 坏工件不许掀翻整拍推理
            out += _bad_group(BASELINE_KEYS, Quality.MODEL_NOT_LOADED, t)
            parts.append(f"基线工件读不懂（{type(exc).__name__}: {exc}），偏离与异常分未给")
            return None, Quality.MODEL_NOT_LOADED
        found, note = _deviation(model, peaks, frame, t)
        out += found
        parts.append(note)
        z = next(f for f in found if f.key == "vel_z_max")
        if z.value is None:                  # 「自训算不出」仍以速度为准（§0.3 不动）
            return None, z.quality
        return (STATUS_ATTENTION if _status_z(found) >= _Z_NOTABLE else STATUS_NORMAL), None


# ─────────────────────────────── 合成 ───────────────────────────────

def _algos(params: dict[str, str]) -> frozenset[str] | None:
    """`algorithms` → 启用的部分；没填或非法回 None。"""
    raw = (params.get(P_ALGOS) or "").strip()
    if raw == ALGO_BOTH:
        return frozenset({ALGO_CLASSIC, ALGO_BASELINE})
    if raw in (ALGO_CLASSIC, ALGO_BASELINE):
        return frozenset({raw})
    return None


def _classify_on(params: dict[str, str]) -> bool | None:
    """`fault_classify` → 是否启用故障分类。留空即不启用（`blank_meaning=not_evaluated`）；非法回 None。"""
    raw = (params.get(P_CLASSIFY) or "").strip().lower()
    if raw == "true":
        return True
    if raw in ("", "false"):
        return False
    return None


def _combine_status(c_level: str | None, c_bad: Quality | None,
                    b_level: str | None, b_bad: Quality | None) -> tuple[str | None, Quality]:
    """§0.3：算得出的取最高档、高于正常就照报；经典算不出 ⇒ 落经典的码；
    经典算得出（含只启用自训时借来的判级）⇒ 自训算不出不拦它（`H-282 §2.2`）。"""
    levels = [lv for lv in (c_level, b_level) if lv is not None]
    top = max(levels, key=lambda lv: _RANK[lv]) if levels else None
    if top is not None and _RANK[top] > _RANK[STATUS_NORMAL]:
        return top, Quality.OK
    if c_bad is not None:                    # 经典的码优先：它不依赖工件，算不出多半是配置问题
        return None, c_bad
    if top is not None:
        return top, Quality.OK
    assert b_bad is not None, "两部分都没给档位，算不出的那部分必须给码"
    return None, b_bad


def _classic_fallback(params: dict[str, str], peaks: dict[str, float]
                      ) -> tuple[str | None, Quality | None, str]:
    """只启用自训、自训又算不出时，借经典判级出状态。返回 `(档位, 算不出时的码, 判据摘要)`。

    ★借的只是状态：经典那几个结论点**没启用就不写**（§0.2）。判级参数不全就不借 ——
      码返回 None，让状态落自训那部分的码（那才是这条绑定缺的东西）。
    """
    limits, why, basis, _, _, zone_status, _ = _basis(params)
    v_grade, _, radial_note = _radial_peak(peaks, params)
    if not why and v_grade is None:
        why = radial_note
    if why:
        return None, None, f"无可用基线，经典判级也给不出（{why}），检测状态无从借经典判"
    zone, _, _ = _classify(v_grade, limits)  # type: ignore[arg-type]
    return zone_status[zone], None, (f"★无可用基线：检测状态暂借经典算法判（{basis} 判为 {zone} 区；"
                                      "经典未启用，其结论点不写）；采到基线后自动改按 AI 自训")


def _disagreement(c_level: str | None, b_level: str | None) -> str:
    """两部分不一致时怎么读。只在两部分都算得出时说。"""
    if c_level is None or b_level is None:
        return ""
    if _RANK[c_level] >= _RANK[STATUS_WARNING] and b_level == STATUS_NORMAL:
        return (f"★国标判为{_LEVEL_TEXT[c_level]}、相对自身基线无明显变化：振动可能长期偏高"
                "（基线或采于异常状态，不宜作健康参照），或判级参数需核对")
    if c_level == STATUS_NORMAL and b_level == STATUS_ATTENTION:
        return "★国标范围内、但已偏离自身常态：早期变化，宜关注"
    return ""


# ─────────────────────────────── 经典部分 ───────────────────────────────

def _peaks(frame: Frame) -> tuple[dict[str, float], dict[str, datetime], list[str], list[str]]:
    """逐轴取窗口内**可信样本**的最大值。键为 `x`/`y`/`z`。

    返回 `(轴→峰值, 轴→该峰值样本时刻, 全是坏值的轴, 选了但无样本的轴)`。
    ★只有 `Quality.OK` 的样本参与；全坏的通道单独记出来，不当作没发生。
    ★没选的通道不记入"无样本" —— 那与"选了但没数据"不是一回事。
    """
    peaks: dict[str, float] = {}
    times: dict[str, datetime] = {}
    bad: list[str] = []
    empty: list[str] = []
    for axis in _AXES:
        role = _vel_role(axis)
        if role not in frame.channels:
            continue
        samples = list(frame.channels[role])
        if not samples:
            empty.append(axis)
            continue
        best_v: float | None = None
        best_t: datetime | None = None
        for s in samples:
            if s.quality is not Quality.OK:
                continue
            v = _as_float(s.value)
            if v is None:
                continue
            if best_v is None or v > best_v:
                best_v, best_t = v, s.t
        if best_v is None or best_t is None:
            bad.append(axis)
        else:
            peaks[axis] = best_v
            times[axis] = best_t
    return peaks, times, bad, empty


def run_state(params: dict[str, str], vel_max: float) -> tuple[str | None, Quality, str]:
    """定案 1.6 / 2.5：返回 `(运行状态, 质量, 摘要)`。门槛非法落 CONFIG_INCOMPLETE，其余照常判。"""
    raw = (params.get("stop_threshold") or "").strip()
    if not raw:
        return UNJUDGED, Quality.OK, ""
    thr = _num(raw)
    if thr is None or thr <= 0:
        return None, Quality.CONFIG_INCOMPLETE, f"停机门槛 {raw!r} 不是正数，运行状态未判"
    if vel_max < thr:
        return STOPPED, Quality.OK, f"停机：速度最大值 {vel_max:.3f} < 停机门槛 {thr:g} mm/s"
    return RUNNING, Quality.OK, ""


def _as_float(value) -> float | None:
    """★不用 `float(x) except: 0.0`：那会让坏值静默变成 0，而 0 在速度上是最好的读数。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    return None


def _num(raw: str) -> float | None:
    try:
        v = float((raw or "").strip())
    except ValueError:
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _grading(params: dict[str, str]
             ) -> tuple[tuple[float, float, float] | None, str, str, bool, list[str]]:
    """选判据、查边界。返回 `(边界, 未给原因, 判据说明, 是否按泵, 警示)`；原因为空表示可以判。

    ★**适用与否由本模块判**（用户 2026-10-12 定「不适用应由你判定」）：平台只传事实（设备类别与型式、联接设备、
      泵安装环境、额定功率、额定转速、支承方式、泵类别），不在国标范围的不出烈度区，原因以 `NO_STD` 开头。
      分组按 GB/T 6075.3 §4.2「额定功率或轴中心高」由本模块推出：电机按轴中心高，没有再按功率；
      平台原填的 `machineGroup` 已作废（C-103，用户 2026-10-14 定），1.4.1 起声明也删了。
    ★不适用 / 缺参数 / 自相矛盾，都属于「判据立不起来」—— 正是 CONFIG_INCOMPLETE 的定义，不另立新码。
    """
    mount = params.get(P_SUPPORT, "").strip()
    pump = params.get(P_PUMP, "").strip()
    cls, kind = params.get(P_CLASS, "").strip(), params.get(P_KIND, "").strip()
    is_rms = params.get("vel_is_rms", "").strip().lower()
    power, rpm = _num(params.get(P_POWER, "")), _num(params.get(P_SPEED, ""))
    power = power if power is not None and power > 0 else None
    rpm = rpm if rpm is not None and rpm > 0 else None
    notes: list[str] = []

    if kind and not cls:
        return None, f"填了设备型式（{P_KIND}={kind}）却没有设备类别，不猜", "", False, notes
    if kind and cls in _CLASSES and kind not in _KINDS.get(cls, {}):
        allowed = " / ".join(_KINDS.get(cls, {})) or "无型式表"
        return None, (f"设备型式取值不认（{P_KIND}={kind}；{_CLASSES[cls]} {cls} 的型式：{allowed}），"
                      "不猜"), "", False, notes
    is_pump = _is_pump(params)
    if pump in _PUMPS and cls not in ("", "PU"):
        return None, (f"参数自相矛盾：填了泵类别（{pump}），设备类别却是「{_CLASSES.get(cls, cls)}」，"
                      "不猜哪个对"), "", True, notes
    if is_rms != "true":
        why = {"false": "手册明写为峰值 / 峰峰值", "": "未填"}.get(is_rms, "取值不认")
        return None, (f"速度口径不是有效值（vel_is_rms={is_rms or '未填'}：{why}）"
                      "—— 拿峰值套有效值判据会整档偏高，故不给分级"), "", is_pump, notes

    # ── 先按类别、型式、联接设备排除（`AI-99 §4`、`C-94 §2`）
    if cls and cls not in _CLASSES:
        return None, (f"{NO_STD}：设备类别 {cls} 不在本模块所认的旋转设备之列，只给数值"), "", is_pump, notes
    excluded = _excluded(cls, kind)
    if excluded:
        why, special = excluded
        return None, f"{NO_STD}：{why}{'，本模块未实现' if special else ''}，只给数值", "", is_pump, notes
    why, coupling_notes = _coupled_reciprocating(params, is_pump)
    if why:
        return None, f"{NO_STD}：{why}，本模块未实现，只给数值", "", is_pump, notes
    notes += coupling_notes
    # 风机的型式只有扩展的 rotaryPD 一种，叶轮式风机本来就不带型式 ⇒ 风机不提示「型式未传」
    if cls in _KINDS and not kind and cls != "BL":
        out = "、".join(name for k, name in _KINDS[cls].items() if (cls, k) in _NOT_COVERED)
        if out:
            notes.append(f"⚠设备型式未传（{P_KIND}），未核是否为{out}型（不在国标范围）")
    # GB/T 6075.3 第 1 章排除一体式电机泵与潜水电泵的电机。约定这两种整台建成一台 PU、不拆机组（`C-95` 选甲），
    # 平台不强制 ⇒ 拆成了机组的电机照判，注明未核（`C-95 §1`、`AI-100 §3.1` 末句）
    if cls in _MOTORS and any(c == "PU" for c, _ in _partners(params, P_DRIVEN)[0]):
        notes.append("⚠被驱动机含泵：未核是否一体式电机泵 / 潜水电泵（GB/T 6075.3 第 1 章排除；"
                     "此类应整台建成一台泵，按 GB/T 6075.7 判）")
    # GB/T 6075.3 表 A.1 注 1：限值「do not apply when the machine is undergoing a transient condition
    # (i.e. changing speed or load)」；GB/T 41850.1 的区界同样针对稳态。机器人关节等伺服多在变速变载（`C-98 §3`）
    if cls == "servoMotor":
        notes.append("⚠伺服电动机多为变速、变载运行：国标限值只适用于稳态（GB/T 6075.3 表 A.1 注 1：转速或负载变化的"
                     "瞬态不适用），本模块分不出读数是否取自稳态，变工况下的分级只作参考")

    # ── 泵：GB/T 6075.7
    if is_pump:
        env = params.get(P_PUMP_ENV, "").strip()
        if env == "submerged":
            return None, f"{NO_STD}：潜水泵 {_PUMP_STD} 第 1 章排除，只给数值", "", True, notes
        if not env:
            notes.append(f"⚠泵安装环境未传（{P_PUMP_ENV}），未核是否潜水泵（{_PUMP_STD} 第 1 章排除）")
        # ISO 14224 表 A.22 无此项，平台台账也没有 ⇒ 只能注明（`AI-100 §3.2`）
        notes.append(f"⚠未核是否固体输送 / 渣浆泵（{_PUMP_STD} 第 1 章排除）")
        if pump not in _PUMPS:
            return None, f"设备类别为泵，按 {_PUMP_STD} 判级需要泵类别（第Ⅰ/Ⅱ类）", "", True, notes
        if power is None:
            raw = params.get(P_POWER, "").strip()
            return None, (f"泵按 {_PUMP_STD} 判级需要额定功率（{P_POWER}={raw or '未填'}），"
                          "无法确定功率档"), "", True, notes
        if power <= PUMP_MIN_KW:
            return None, (f"{NO_STD}：额定 {power:g} kW ≤ {PUMP_MIN_KW:g} kW，"
                          f"{_PUMP_STD} 表 A.1 只适用于功率 >1 kW 的泵，只给数值"), "", True, notes
        band = "le200" if power <= PUMP_POWER_SPLIT_KW else "gt200"
        roman = "Ⅰ" if pump == "category1" else "Ⅱ"
        basis = (f"{_PUMP_STD}（第{roman}类 / 额定 {power:g} kW，"
                 f"{'≤' if band == 'le200' else '>'}200 kW 档）")
        if not cls:
            notes.append(f"⚠设备类别未传（{P_CLASS}），按所填泵类别认作泵")
        return _PUMP_LIMITS[(pump, band)], "", basis, True, notes

    # ── 工业机器：GB/T 6075.3。再按功率、转速核范围
    if cls == "GT" and power is not None and power > GAS_TURBINE_MAX_KW:
        return None, (f"{NO_STD}：额定 {power:g} kW 的燃气轮机 >3 MW，另依 GB/T 6075.4 / ISO 10816-4，"
                      "本模块未实现，只给数值"), "", False, notes
    if cls == "BL" and mount == "flexible" and power is not None and power <= FAN_SPLIT_KW:
        return None, (f"{NO_STD}：额定 {power:g} kW、柔性支承的风机不在 {_MACHINE_STD} 范围（第 1 章注），"
                      "应依 ISO 14694，本模块未实现，只给数值"), "", False, notes
    if power is not None and not (MACHINE_MIN_KW < power <= MACHINE_MAX_KW):
        return None, (f"{NO_STD}：额定 {power:g} kW 不在 {_MACHINE_STD} 范围"
                      f"（>{MACHINE_MIN_KW:g} kW 且 ≤50 MW），只给数值"), "", False, notes
    if rpm is not None and not (MACHINE_MIN_RPM <= rpm <= MACHINE_MAX_RPM):
        return None, (f"{NO_STD}：额定 {rpm:g} r/min 不在 {_MACHINE_STD} 范围"
                      f"（{MACHINE_MIN_RPM:g}~{MACHINE_MAX_RPM:g} r/min），只给数值"), "", False, notes
    if not cls:
        notes.append(f"⚠设备类别未传（{P_CLASS}），未能核对是否在 {_MACHINE_STD} 范围"
                     "（往复式机器、螺杆压缩机、≤300 kW 柔性支承风机等不适用）")
    group, _by, how, why = _machine_group(params, notes)
    if not group:
        return None, why, "", False, notes
    limits = _MACHINE_LIMITS.get((group, mount))
    if limits is None:
        return None, (f"支承方式未填或取值非法（{P_SUPPORT}={mount or '未填'}），"
                      f"查不到 {_MACHINE_STD} 边界"), "", False, notes
    basis = f"{_MACHINE_STD}（{how} / {'刚性' if mount == 'rigid' else '柔性'}支承）"
    return limits, "", basis, False, notes


def _machine_group(params: dict[str, str], notes: list[str]) -> tuple[str, str, str, str]:
    """GB/T 6075.3 §4.2「额定功率或轴中心高」分组。返回 `(组别, 依据代码, 怎么定的, 定不了的原因)`，警示追加进 `notes`。

    电机（electrical machines：电动机、发电机、伺服电动机）按轴中心高，未传或 <160 mm 再按功率；两者不一致以轴中心高为准。
    ★平台原填的 `machineGroup` 已作废、1.4.1 起不再声明（`C-103`、`C-108`；用户 2026-10-14 定「就当没这个参数」「缺轴心高时，也提示缺轴心高参数」）。
    """
    cls = params.get(P_CLASS, "").strip()
    power = _num(params.get(P_POWER, ""))
    power = power if power is not None and power > 0 else None
    by_power = ("group1" if power > GROUP1_MIN_KW else "group2") if power is not None else ""
    by_shaft, shaft, shaft_why = "", None, ""
    if cls in _ELECTRICAL:
        raw = params.get(P_SHAFT, "").strip()
        shaft = _num(raw)
        shaft = shaft if shaft is not None and shaft > 0 else None
        if shaft is None:
            shaft_why = f"轴中心高{'取值非法' if raw else '未传'}（{P_SHAFT}={raw or '未填'}）"
        elif shaft >= SHAFT_GROUP1_MIN_MM:
            by_shaft = "group1"
        elif shaft >= SHAFT_GROUP2_MIN_MM:
            by_shaft = "group2"
        else:
            shaft_why = f"轴中心高 {shaft:g} mm <{SHAFT_GROUP2_MIN_MM:g} mm，不按轴中心高分组"
    if by_shaft:
        if by_power and by_power != by_shaft:
            notes.append(f"⚠按轴中心高为第 {by_shaft[-1]} 组、按额定 {power:g} kW 应为第 {by_power[-1]} 组，"
                         "以轴中心高为准（GB/T 6075.3 §4.2）")
        if power is None:
            notes.append(f"⚠额定功率未传（{P_POWER}），未核 {_MACHINE_STD} 的功率范围")
        return by_shaft, BY_SHAFT, f"按轴中心高 {shaft:g} mm 定为第 {by_shaft[-1]} 组", ""
    if by_power:
        if shaft_why:
            notes.append(f"⚠{shaft_why}，按额定功率分组")
        return by_power, BY_POWER, f"按额定 {power:g} kW 定为第 {by_power[-1]} 组", ""
    why = f"额定功率未传（{P_POWER}）" + (f"，{shaft_why}" if shaft_why else "")
    return "", "", "", f"{why}，无法确定 {_MACHINE_STD} 的分组"


def _is_pump(params: dict[str, str]) -> bool:
    """设备类别为 PU；类别未传时，填了泵类别也认作泵（过渡）。"""
    cls = params.get(P_CLASS, "").strip()
    return cls == "PU" or (not cls and params.get(P_PUMP, "").strip() in _PUMPS)


def _excluded(cls: str, kind: str) -> tuple[str, bool] | None:
    """`_NOT_COVERED` 查表：先查「类别 + 型式」，再查整个类别。"""
    return _NOT_COVERED.get((cls, kind)) or _NOT_COVERED.get((cls, ""))


def _partners(params: dict[str, str], keys: tuple[str, str]) -> tuple[list[tuple[str, str]], str]:
    """联接设备的 `[(类别, 型式)]` 与警示。都没传 ⇒ `([], "")`；类别与型式个数不符 ⇒ 按未传，不猜对应关系。"""
    raw_cls, raw_kind = (params.get(k, "").strip() for k in keys)
    if not raw_cls and not raw_kind:
        return [], ""
    classes = [c.strip() for c in raw_cls.split(",")] if raw_cls else []
    kinds = [k.strip() for k in raw_kind.split(",")] if raw_kind else [""] * len(classes)
    if not classes or len(kinds) != len(classes):
        return [], (f"⚠联接设备类别与型式个数不符（{keys[0]}={raw_cls or '未传'} / "
                    f"{keys[1]}={raw_kind or '未传'}），按未传处理")
    return list(zip(classes, kinds)), ""


def _coupled_reciprocating(params: dict[str, str], is_pump: bool) -> tuple[str, list[str]]:
    """与往复式机器联接 ⇒ `(原因, [])`；否则 `("", 警示)`。

    GB/T 6075.3 第 1 章排除「machines coupled to reciprocating machines」——驱动机、被驱动机任一台是往复式即排除；
    GB/T 6075.7 第 1 章排除「reciprocating engine driven pumps」——泵只看驱动机是不是内燃机。
    两侧都没传（不在机组里等）⇒ 照判并注明未核（`AI-99 §6.2` 末条）。
    """
    sides = ((P_DRIVER, "驱动机"),) if is_pump else ((P_DRIVER, "驱动机"), (P_DRIVEN, "被驱动机"))
    notes: list[str] = []
    known = False
    for keys, who in sides:
        parts, bad = _partners(params, keys)
        if bad:
            notes.append(bad)
        known = known or bool(parts)
        for c, k in parts:
            if c == "CE" or (not is_pump and (c, k) in _RECIPROCATING):
                code = f"{c}-{k}" if k else c
                if is_pump:
                    return f"由往复式发动机驱动的泵（{who} {code}），{_PUMP_STD} 第 1 章排除，另依 GB/T 6075.6", []
                return f"与往复式机器联接（{who} {code}），{_MACHINE_STD} 第 1 章排除，另依 GB/T 6075.6 / ISO 10816-6", []
    if not known:
        what = "是否由往复式发动机驱动" if is_pump else "是否与往复式机器联接"
        notes.append(f"⚠联接设备未传（{' / '.join(k[0] for k, _ in sides)}），未核{what}")
    return "", notes


def _annex_c_applies(params: dict[str, str]) -> bool:
    """自定门槛没填时，可否按 GB/T 41850.1 附录 C 下端判（见 `ANNEX_C_LOWER`）。

    只在 `_grading` 已判「无适用标准」后调用。条件：额定功率 ≤15 kW（泵 ≤1 kW），且该设备**没有专门标准**
    —— `_NOT_COVERED` 里标了另有标准的（往复式机器、螺杆压缩机、离心机、水力机组、风电机组等）、风机（ISO 14694）、
    与往复式机器联接的（GB/T 6075.6），表 C.1 注 1 只许用于「没有特定标准」的机器，故不套。
    不认的类别（电气、机械大类等）也不套：附录 C 是机器振动的区界。
    """
    power = _num(params.get(P_POWER, ""))
    if power is None or power <= 0:
        return False
    cls, kind = params.get(P_CLASS, "").strip(), params.get(P_KIND, "").strip()
    if (cls and cls not in _CLASSES) or cls == "BL":
        return False
    excluded = _excluded(cls, kind)
    if excluded and excluded[1]:
        return False
    if _coupled_reciprocating(params, _is_pump(params))[0]:
        return False
    # 泵只在 ≤1 kW 时才落到「无适用标准」（>1 kW 归 6075.7），故与其他设备同用 ≤15 kW 一条即可
    return power <= MACHINE_MIN_KW


def _custom_limits(params: dict[str, str]) -> tuple[tuple[float, float, float] | None, str]:
    """用户自定的三条线。返回 `(门槛, 不采用的原因)`；三条都没填 ⇒ `(None, "")`。"""
    raws = [(params.get(k, "") or "").strip() for k in P_CUSTOM]
    if not any(raws):
        return None, ""
    vals = [_num(r) for r in raws]
    if any(v is None for v in vals) or not (0 < vals[0] < vals[1] < vals[2]):  # type: ignore[operator]
        shown = " / ".join(r or "未填" for r in raws)
        return None, f"自定门槛须三条都填且递增（预警 / 报警 / 危险 = {shown}），不采用"
    return (vals[0], vals[1], vals[2]), ""  # type: ignore[return-value]


def _basis(params: dict[str, str]
           ) -> tuple[tuple[float, float, float] | None, str, str, bool, list[str], dict[str, str], tuple[str, str]]:
    """判据来源：**有适用国标按国标；没有的才用用户自定门槛**（用户 2026-10-12 定）；
    自定门槛**三条都没填**、且 ≤15 kW 确无专门标准的，按 GB/T 41850.1 附录 C 下端（用户 2026-10-13 定，见 `ANNEX_C_LOWER`）。
    自定门槛填了却不全 / 不递增的，**不退回缺省**（退回会掩盖填错），照旧不出分级并说明。

    返回 `(边界, 未给原因, 判据说明, 是否按泵, 警示, 区→状态, (机器分组, 分组依据))`。自定门槛的第二段是「注意」，故区→状态随来源而变。
    机器分组：按 GB/T 6075.3 判的为 `group1` / `group2`（依据 `shaftHeight` / `ratedPower`），泵与无适用标准的为 `none`
    （依据 `pump` / `noStandard`），判据立不起来的两项都为空。
    """
    limits, why, basis, is_pump, notes = _grading(params)
    group = ((GROUP_NONE, BY_PUMP) if is_pump else (GROUP_NONE, BY_NO_STD) if why.startswith(NO_STD)
             else ("", "") if why else _machine_group(params, [])[:2])
    custom, cwhy = _custom_limits(params)
    if why.startswith(NO_STD):
        if custom is None and not cwhy and _annex_c_applies(params):
            a, b, c = ANNEX_C_LOWER
            if not params.get(P_CLASS, "").strip():
                notes = [*notes, f"⚠设备类别未传（{P_CLASS}），未能核对是否另有专门标准"]
            return ANNEX_C_LOWER, "", (f"⚠依 {ANNEX_C_STD} 下端（A/B {a:g} / B/C {b:g} / C/D {c:g} mm/s，"
                                       "小型机器倾向下端；资料性），非专门标准"), is_pump, \
                [why.replace("，只给数值", "") + f"，自定门槛未填，改依 {ANNEX_C_STD} 下端", *notes], _ZONE_STATUS, group
        if custom is None:
            return None, why + "；" + (cwhy or "可在诊断上填自定预警线 / 报警线 / 危险线"), "", is_pump, notes, \
                _ZONE_STATUS, group
        a, b, c = custom
        return custom, "", f"⚠依用户自定门槛（预警 {a:g} / 报警 {b:g} / 危险 {c:g} mm/s），非标准", is_pump, \
            [why.replace("，只给数值", "") + "，改依用户自定门槛", *notes], _CUSTOM_STATUS, group
    if not why and (custom is not None or cwhy):
        notes = [*notes, "有适用国标，自定门槛不采用"]
    return limits, why, basis, is_pump, notes, _ZONE_STATUS, group


def _classify(vel: float, limits: tuple[float, float, float]) -> tuple[str, int, float]:
    """按边界表判区；边界值本身归好的那一档（≤）。D 区余量为负。"""
    ab, bc, cd = limits
    if vel <= ab:
        return "A", 1, ab - vel
    if vel <= bc:
        return "B", 2, bc - vel
    if vel <= cd:
        return "C", 3, cd - vel
    return "D", 4, cd - vel


def _direction_check(peaks: dict[str, float], axial: str) -> tuple[str, Quality, float, str]:
    """返回 `(未给原因, 坏质量码, 比值, 提示)`；原因为空表示算出来了。"""
    if axial not in _AXES:
        return (f"轴向 {P_AXIAL}={axial or '未填'} 非法 —— 不知道哪根是轴向就分不开不对中与不平衡",
                Quality.CONFIG_INCOMPLETE, 0.0, "")
    if axial not in peaks:
        return f"轴向轴 {axial} 本窗口没有可信样本", Quality.INPUT_BAD, 0.0, ""
    radial_keys = [a for a in _AXES if a != axial and a in peaks]
    if not radial_keys:
        return "只有轴向轴有数据，没有径向轴可比", Quality.INSUFFICIENT_SAMPLES, 0.0, ""
    ratio, hint = _direction(peaks, axial, radial_keys)
    return "", Quality.OK, ratio, hint


def _direction(peaks: dict[str, float], ax_key: str, radial_keys: list[str]) -> tuple[float, str]:
    """方向性倾向。经验判据，不是国标；阈值出处见 `_AXIAL_SIGNIFICANT` 处。"""
    radial_max = max(peaks[k] for k in radial_keys)
    if radial_max <= 0:
        return 0.0, "径向读数为 0，比值无意义；仅轴向有振动，建议现场核对安装与接线"
    ratio = peaks[ax_key] / radial_max
    # ★均衡这一档必须先判：三轴均衡时轴向比同样 ≥ _AXIAL_SIGNIFICANT，先判轴向偏高会把
    #   每一台各向同性的机器都说成不对中。
    if len(radial_keys) == 2:
        a, b = (peaks[k] for k in radial_keys)
        lo, hi = (a, b) if a <= b else (b, a)
        if hi > 0 and lo / hi >= _RADIAL_BALANCED and ratio >= _RADIAL_BALANCED:
            return ratio, "三轴接近均衡、无明显方向性 —— 提示：可能是松动 / 基础问题"
    if ratio >= _AXIAL_SIGNIFICANT:
        return ratio, "轴向占比偏高 —— 提示：可能是不对中 / 联轴器问题"
    return ratio, "径向主导且轴向较弱 —— 提示：可能是不平衡"


def _speed_note(raw: str, is_pump: bool) -> str:
    """低速设备照常按速度出分级（定案 1.2），但标准还要求看位移、我方测不到 ⇒ 警示「可能判轻」。

    ★只会判轻不会判重：标准规定速度与位移取较严一档，缺了位移那一项，结果只可能比标准的轻。
    """
    raw = (raw or "").strip()
    what = "泵" if is_pump else "设备"
    if not raw:
        return f"额定转速未填，无法判断是否低速{what}（<600 r/min 时标准要求另看位移）"
    rpm = _num(raw)
    if rpm is None:
        return f"额定转速 {raw!r} 不是数，无法判断是否低速{what}"
    if rpm >= LOW_SPEED_RPM:
        return ""
    if is_pump:
        return (f"⚠低速泵（额定 {rpm:g} r/min < 600）：{_PUMP_STD} §3.1 / 表 A.2 要求另测 0.5/1/2 倍工频的"
                "峰峰值位移，本模块测不到，结果只按速度，可能判轻")
    return (f"⚠低速设备（额定 {rpm:g} r/min < 600）：{_MACHINE_STD} 附录 A 要求速度与位移都看、取较严一档，"
            "本模块只按速度，可能判轻")


def _radial_peak(peaks: dict[str, float], params: dict[str, str]
                 ) -> tuple[float | None, str, str]:
    """判区用的速度：按国标**只取径向**。返回 `(值, 轴, 说明)`；值为 None 表示没有可判的径向读数。

    ★GB/T 6075.3 §5.2.3 / §5.2.4、GB/T 6075.7 §5.3：限值表按两个正交径向取大，适用于所有轴承的径向振动，
      推力轴承才含轴向（用户 2026-10-12 定按标准做）。本模块不知道轴承类型，一律只取径向；
      轴向偏大另由「轴向/径向比」与方向性提示说。`vel_max`（速度最大值）照旧是三轴最大，只是不拿它判区。
    """
    axial = (params.get(P_AXIAL, "") or "").strip().lower()
    if axial not in _AXES:
        ax = max(peaks, key=lambda k: peaks[k])
        return peaks[ax], ax, (f"⚠轴向未指明（{P_AXIAL}={axial or '未填'}），按三轴最大判区，"
                               "可能把轴向读数算进去（国标只认径向）")
    radial = {k: v for k, v in peaks.items() if k != axial}
    if not radial:
        return None, "", f"{NO_STD}：只有轴向 {axial} 有读数，国标判区只认径向振动，只给数值"
    ax = max(radial, key=lambda k: radial[k])
    note = (f"轴向 {axial} 读数最大（{peaks[axial]:.3f} mm/s），按国标不参与判区（推力轴承除外）"
            if axial in peaks and peaks[axial] > radial[ax] else "")
    return radial[ax], ax, note


# ─────────────────────────────── 自训部分 ───────────────────────────────

def _frame_stopped(frame: Frame, params: dict[str, str]) -> bool:
    """采基线用：这一帧按停机门槛算不算停机。一路可信速度都没有的帧不算停机（交给后面按通道缺样本处理）。"""
    peaks = [p for p in (_window_peak(frame, _vel_role(a)) for a in _AXES) if p is not None]
    return bool(peaks) and run_state(params, max(peaks))[0] == STOPPED


def _window_peak(frame: Frame, role: str) -> float | None:
    """窗口内可信样本的最大值 —— 与推理侧同口径。"""
    best = None
    for s in frame.channels.get(role, []):
        if s.quality is not Quality.OK:
            continue
        v = _as_float(s.value)
        if v is not None and (best is None or v > best):
            best = v
    return best


def _window_mean(frame: Frame, role: str) -> float | None:
    """窗口内可信样本的均值（温度用它，温度本来就慢）。"""
    vals = [v for s in frame.channels.get(role, [])
            if s.quality is Quality.OK and (v := _as_float(s.value)) is not None]
    return sum(vals) / len(vals) if vals else None


def _feature(frame: Frame, role: str) -> float | None:
    """一路在一个窗口上的特征值：幅值类取最大值、频率与温度取均值。★基线与分类同口径。"""
    if _qty_of(role) in _PEAK_QTYS:
        return _window_peak(frame, role)
    return _window_mean(frame, role)


def _quantile(sorted_vals: list[float], q: float) -> float:
    """线性插值分位数（与 numpy 缺省口径一致）。"""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _median_iqr(vals: list[float]) -> tuple[float, float]:
    s = sorted(vals)
    return _quantile(s, 0.5), _quantile(s, 0.75) - _quantile(s, 0.25)


def _scale(chan: dict, qty: str = VEL) -> float:
    """四分位距折算成与标准差同尺度，并套该量的下限。"""
    return max(float(chan.get("iqr") or 0.0) / _IQR_TO_SIGMA, _MIN_SCALE_BY_QTY.get(qty, MIN_SCALE))


def _parse_baseline(blob: bytes) -> dict:
    """解析基线工件。**格式不认就抛** —— 拿不认识的结构去算，算出来的数没人看得出是错的。"""
    model = json.loads(blob.decode("utf-8"))
    if not isinstance(model, dict):
        raise ValueError("基线工件不是一个对象")
    fmt = model.get("format", "")
    if fmt != BASELINE_FORMAT:
        raise ValueError(f"基线格式是 {fmt!r}，本模块只认 {BASELINE_FORMAT!r}")
    if not isinstance(model.get("channels"), dict) or not model["channels"]:
        raise ValueError("基线里一路通道都没有")
    return model


def _deviation(model: dict, peaks: dict[str, float], frame: Frame,
               t: datetime) -> tuple[list[Finding], str]:
    """相对基线的偏离。逐条各判质量。"""
    chans = model["channels"]
    out: list[Finding] = []
    notes: list[str] = []

    # ① 速度偏离：只比基线里有的通道。
    zs: dict[str, float] = {}
    for axis, cur in peaks.items():
        c = chans.get(_vel_role(axis))
        if c:
            zs[axis] = (cur - float(c["median"])) / _scale(c)
    if zs:
        worst = max(zs, key=lambda k: zs[k])
        out.append(Finding(key="vel_z_max", value=round(zs[worst], 3), quality=Quality.OK, t=t))
        if zs[worst] >= _Z_NOTABLE:
            notes.append(f"{worst} 较基线偏高 {zs[worst]:.1f} 个尺度单位")
    else:
        out.append(Finding(key="vel_z_max", value=None, quality=Quality.INSUFFICIENT_SAMPLES, t=t))
        notes.append("本帧没有与基线同通道的可信样本，速度偏离未给")

    # ①' 加速度、位移、频率偏离（10-08 补齐输入）。
    for qty in (ACC, DISP, FREQ):
        found, note = _qty_deviation(chans, frame, qty, t)
        out.append(found)
        if note:
            notes.append(note)

    # ② 三轴比例漂移。
    axial = frame.params.get(P_AXIAL, "").strip().lower()
    base_ratio = (model.get("axial_ratios") or {}).get("1")
    base_axial = str(model.get("axial_axis") or "")
    if axial not in _AXES:
        out.append(Finding(key="ratio_drift", value=None, quality=Quality.CONFIG_INCOMPLETE, t=t))
        notes.append(f"轴向 {P_AXIAL}={axial or '未填'} 非法，比例漂移未给")
    elif base_ratio is None:
        out.append(Finding(key="ratio_drift", value=None, quality=Quality.CONFIG_INCOMPLETE, t=t))
        notes.append("基线里没有三轴比例（采基线时轴向未填或径向无数据），比例漂移未给")
    elif base_axial != axial:
        # ★基线的比例是按采集时的轴向算的。轴向改了还照减，得出的漂移是两把尺子的差，且看不出错。
        out.append(Finding(key="ratio_drift", value=None, quality=Quality.MODEL_NOT_LOADED, t=t))
        notes.append(f"基线采集时轴向为 {base_axial}，现在为 {axial}：比例漂移未给，请重采基线")
    else:
        ax = peaks.get(axial)
        rad = [peaks[a] for a in _AXES if a != axial and a in peaks]
        if ax is None or not rad or max(rad) <= 0:
            out.append(Finding(key="ratio_drift", value=None,
                               quality=Quality.INSUFFICIENT_SAMPLES, t=t))
        else:
            drift = ax / max(rad) - float(base_ratio)
            out.append(Finding(key="ratio_drift", value=round(drift, 4), quality=Quality.OK, t=t))
            if abs(drift) >= 0.2:
                notes.append(f"三轴比例较基线漂移 {drift:+.2f}"
                             f"（{'轴向占比升高，提示：可能不对中' if drift > 0 else '轴向占比下降'}）")

    # ③ 温升：没选温度 ⇒ NO_INPUT；选了但基线里没有 ⇒ MODEL_NOT_LOADED。
    rise: float | None = None
    temp_q = Quality.NO_INPUT
    if TEMP_ROLE in frame.channels:
        base = chans.get(TEMP_ROLE)
        cur = _window_mean(frame, TEMP_ROLE)
        if base is None:
            temp_q = Quality.MODEL_NOT_LOADED
        elif cur is not None:
            rise = cur - float(base["median"])
    if rise is not None:
        out.append(Finding(key="temp_rise", value=round(rise, 3), quality=Quality.OK, t=t))
        if rise >= 5.0:
            notes.append(f"温度较基线高 {rise:.1f}℃")
    else:
        out.append(Finding(key="temp_rise", value=None, quality=temp_q, t=t))

    # ④ 异常分：★不是概率、不是置信度，一个 0~100 的数最容易被当成概率读。
    if not zs:
        out.append(Finding(key="anomaly_score", value=None, quality=Quality.INSUFFICIENT_SAMPLES, t=t))
    else:
        z_part = min(1.0, max(0.0, _status_z(out)) / (2 * _Z_NOTABLE))
        got_drift = next((f for f in out if f.key == "ratio_drift"), None)
        d_part = (min(1.0, abs(got_drift.value) / 0.5)
                  if got_drift is not None and got_drift.value is not None else 0.0)
        got_temp = next((f for f in out if f.key == "temp_rise"), None)
        t_part = (min(1.0, max(0.0, got_temp.value) / 10.0)
                  if got_temp is not None and got_temp.value is not None else 0.0)
        score = 100.0 * (0.6 * z_part + 0.25 * d_part + 0.15 * t_part)
        out.append(Finding(key="anomaly_score", value=round(score, 1), quality=Quality.OK, t=t))

    head = f"基线{_baseline_age(model, t)}（{model.get('frames', '?')} 帧）"
    return out, "；".join([head] + notes)


def _status_z(found: list[Finding]) -> float:
    """能推状态的那几项偏离（速度、加速度、位移）里最大的。调用方保证速度偏离已算出。"""
    return max(f.value for f in found if f.key in _STATUS_Z_KEYS and f.value is not None)


def _qty_deviation(chans: dict, frame: Frame, qty: str, t: datetime) -> tuple[Finding, str]:
    """一个量（加速度 / 位移 / 频率）相对基线的偏离：各轴取最大，频率按绝对值取、带符号。

    没选这个量 ⇒ NO_INPUT（照温升）；选了但基线里没有 ⇒ MODEL_NOT_LOADED，说清要重采；
    选了、基线也有，但本窗口没有可信样本 ⇒ INSUFFICIENT_SAMPLES。
    """
    key, name = _Z_KEY[qty], _QTY[qty][2]
    chosen = [a for a in _AXES if _role(a, qty) in frame.channels]
    if not chosen:
        return Finding(key=key, value=None, quality=Quality.NO_INPUT, t=t), ""
    zs: dict[str, float] = {}
    no_base: list[str] = []
    for a in chosen:
        role = _role(a, qty)
        base = chans.get(role)
        if base is None:
            no_base.append(a)
            continue
        cur = _feature(frame, role)
        if cur is not None:
            zs[a] = (cur - float(base["median"])) / _scale(base, qty)
    notes = []
    if no_base:
        notes.append(f"{'/'.join(no_base)} 轴{name}基线里没有（基线采于选它之前），重采基线后才有")
    if not zs:
        q = Quality.MODEL_NOT_LOADED if len(no_base) == len(chosen) else Quality.INSUFFICIENT_SAMPLES
        if q is Quality.INSUFFICIENT_SAMPLES:
            notes.append(f"{name}本窗口没有可信样本，{name}偏离未给")
        return Finding(key=key, value=None, quality=q, t=t), "；".join(notes)
    two_sided = qty not in _PEAK_QTYS        # 频率：偏高偏低都是变化
    worst = max(zs, key=lambda a: abs(zs[a]) if two_sided else zs[a])
    v = zs[worst]
    if (abs(v) if two_sided else v) >= _Z_NOTABLE:
        notes.append(f"{worst} 轴{name}较基线偏移 {v:+.1f} 个尺度单位（只报，不影响检测状态）"
                     if qty not in _STATUS_QTYS else f"{worst} 轴{name}较基线偏高 {v:.1f} 个尺度单位")
    return Finding(key=key, value=round(v, 3), quality=Quality.OK, t=t), "；".join(notes)


# ─────────────────────────────── 故障分类 ───────────────────────────────

#: 分类器格式。**存进工件里**：格式一变，老工件要能被认出来而不是被误读。
CLASSIFIER_FORMAT = "vibration_classifier/rf@1"
#: 分类器的算法名：经平台显示在模型列表 / 训练记录里，也拼进模型文件名。★客户看得到，不写具体算法名（C-166：属商业机密）。
CLASSIFIER_ALGO_DISPLAY = "AI 故障分类（13 项特征）"

#: 每类至少几帧、几条样本（§0.7）。★至少 2 条样本：一条进训练、一条进留出集，否则这一类根本没被验过。
MIN_CLASS_FRAMES = 10
MIN_CLASS_SAMPLES = 2
#: 留出集占比（**按样本计**，不按帧）。
HOLDOUT_FRACTION = 0.25

#: 随机森林。深度与类权重对齐 v5 现场在跑的 `RandomForestClassifier(n_estimators=120, max_depth=6,
#: class_weight="balanced")`；树数取 100、切点按分位数取 ≤32 个 —— 纯 Python 要在十几秒内训完 5000 帧。
RF_TREES = 100
RF_MAX_DEPTH = 6
RF_MIN_LEAF = 2
RF_MAX_CUTS = 32
RF_SEED = 42


def _unit_of(role: str) -> str:
    return "℃" if role == TEMP_ROLE else _QTY[_qty_of(role)][0]


def _train_classifier(dataset: Dataset, report: ProgressSink) -> TrainedArtifact:
    """训一个 13 标量故障分类器（§0.7）。样本够不够、验没验过，都在这里说清，不够就失败。"""
    # ① 停机帧不进训练：停着的帧哪一类都像，只会把各类搅在一起。
    running: list[LabeledFrame] = []
    stopped = 0
    for it in dataset.items:
        _state, q, note = run_state(it.frame.params, 0.0)
        if q is not Quality.OK:
            raise ValueError(f"{note} —— 判不了哪些帧是停机，不训分类器")
        if _frame_stopped(it.frame, it.frame.params):
            stopped += 1
        else:
            running.append(it)

    # ② 特征集 = 训练帧里出现过的那几路（按 13 标量的固定顺序）；缺任一路的帧剔除并计数。
    rows = [(it, {r: _feature(it.frame, r) for r in FEATURE_ROLES}) for it in running]
    feats = [r for r in FEATURE_ROLES if any(v[r] is not None for _, v in rows)]
    if not feats:
        raise ValueError(f"训练集 {len(dataset)} 帧里一路可信特征都没取到"
                         + (f"（其中 {stopped} 帧判为停机已剔除）" if stopped else "")
                         + " —— 检查所选采集点与这段时间实时库里有没有数据")
    X: list[list[float]] = []
    y_lab: list[str] = []
    groups: list[tuple[str, int]] = []
    incomplete = 0
    for it, v in rows:
        if any(v[r] is None for r in feats):
            incomplete += 1
            continue
        X.append([v[r] for r in feats])         # type: ignore[misc]
        y_lab.append(it.label)
        groups.append((it.label, it.sample_id))

    labels = sorted(set(y_lab))
    frames_by = {lb: y_lab.count(lb) for lb in labels}
    samples_by = {lb: sorted({g[1] for g in groups if g[0] == lb}) for lb in labels}
    dist = "、".join(f"{lb} {frames_by[lb]} 帧 / {len(samples_by[lb])} 条样本" for lb in labels) or "无"
    dropped = "".join([f"；{stopped} 帧判为停机已剔除" if stopped else "",
                       f"；{incomplete} 帧缺特征已剔除" if incomplete else ""])
    if len(labels) < 2:
        raise ValueError(f"故障分类至少要两类，实际只有 {len(labels)} 类（{dist}{dropped}）—— 一类训不出分类器")
    short = [lb for lb in labels
             if frames_by[lb] < MIN_CLASS_FRAMES or len(samples_by[lb]) < MIN_CLASS_SAMPLES]
    if short:
        raise ValueError(
            f"类别 {'、'.join(short)} 样本不足：每类至少 {MIN_CLASS_FRAMES} 帧、{MIN_CLASS_SAMPLES} 条样本"
            f"（一条进训练、一条留作验证）；各类：{dist}{dropped}")
    report.report(0.2, f"特征 {len(feats)} 路，{len(X)} 帧（{dist}{dropped}）")

    # ③ ★按样本分层留出：同一条样本切出的帧高度相关，按帧分会把考题漏给考生。
    rng = random.Random(RF_SEED)
    hold: set[tuple[str, int]] = set()
    for lb in labels:
        sids = list(samples_by[lb])
        rng.shuffle(sids)
        k = min(len(sids) - 1, max(1, round(len(sids) * HOLDOUT_FRACTION)))
        hold.update((lb, s) for s in sids[:k])
    index = {lb: k for k, lb in enumerate(labels)}
    y = [index[lb] for lb in y_lab]
    tr = [i for i in range(len(X)) if groups[i] not in hold]
    ho = [i for i in range(len(X)) if groups[i] in hold]

    forest = _rf_fit([X[i] for i in tr], [y[i] for i in tr], len(labels),
                     lambda p: report.report(0.2 + 0.35 * p, "在训练部分上训练、准备验证"))
    pred = [_argmax(_rf_proba(forest, X[i], len(labels))) for i in ho]
    metrics = _metrics([y[i] for i in ho], pred, labels)
    metrics["samples"] = len(hold)
    report.report(0.6, f"留出集 {len(ho)} 帧（{len(hold)} 条样本）准确率 {metrics['accuracy']:.3f}；"
                       f"用全部 {len(X)} 帧重训")

    # ④ 评估完用全部数据重训 —— 交付的是它；准确率仍是上面留出集上的。
    forest = _rf_fit(X, y, len(labels), lambda p: report.report(0.6 + 0.35 * p, "用全部数据重训"))

    model = {
        "format": CLASSIFIER_FORMAT,
        "features": feats,
        "units": {r: _unit_of(r) for r in feats},
        "labels": labels,
        "class_frames": frames_by,
        "class_samples": {lb: len(samples_by[lb]) for lb in labels},
        "frames": len(X),
        "stopped_excluded": stopped,
        "incomplete_excluded": incomplete,
        "holdout": metrics,
        "params": {"trees": RF_TREES, "max_depth": RF_MAX_DEPTH, "min_leaf": RF_MIN_LEAF,
                   "max_cuts": RF_MAX_CUTS, "seed": RF_SEED, "holdout_fraction": HOLDOUT_FRACTION},
        "forest": forest,
    }
    blob = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    report.report(1.0, "完成")
    return TrainedArtifact(
        blob=blob, algo=CLASSIFIER_ALGO_DISPLAY, kind="classifier", suffix=".json",
        # ★留出集上的准确率，不是训练集自测（v5 那 71 个 1.0 就是自测出来的）。
        accuracy=metrics["accuracy"], feature_count=len(feats),
        meta={"format": CLASSIFIER_FORMAT, "labels": json.dumps(labels, ensure_ascii=False),
              "features": json.dumps(feats), "frames": str(len(X)),
              "class_frames": json.dumps(frames_by, ensure_ascii=False),
              "stopped_excluded": str(stopped), "incomplete_excluded": str(incomplete),
              "holdout": json.dumps(metrics, ensure_ascii=False),
              "accuracy_basis": f"按样本分层留出 {len(hold)} 条样本 / {len(ho)} 帧"})


def _metrics(truth: list[int], pred: list[int], labels: list[str]) -> dict:
    """留出集上的混淆矩阵（行 = 真实，列 = 判成）与每类精确率 / 召回率。分母为 0 给 None，不给 0。"""
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for a, b in zip(truth, pred):
        cm[a][b] += 1
    per = {}
    for k, lb in enumerate(labels):
        col = sum(cm[r][k] for r in range(n))
        row = sum(cm[k])
        per[lb] = {"precision": round(cm[k][k] / col, 4) if col else None,
                   "recall": round(cm[k][k] / row, 4) if row else None, "support": row}
    acc = sum(cm[k][k] for k in range(n)) / len(truth)
    return {"frames": len(truth), "accuracy": round(acc, 4), "per_class": per, "confusion": cm}


def _cut_points(col: list[float]) -> list[float]:
    """一个特征的候选切点：相邻不同值的中点，多于 `RF_MAX_CUTS` 个时按分位取。严格递增。"""
    u = sorted(set(col))
    mids = [(u[i] + u[i + 1]) / 2 for i in range(len(u) - 1)]
    if len(mids) <= RF_MAX_CUTS:
        return mids
    return sorted({mids[round(j * (len(mids) - 1) / (RF_MAX_CUTS - 1))] for j in range(RF_MAX_CUTS)})


def _rf_fit(X: list[list[float]], y: list[int], n_classes: int, progress=None) -> list[list]:
    """纯 Python 随机森林：有放回抽样、每次分裂随机看 ⌈√F⌉ 个特征、基尼系数、类权重均衡。

    ★先把每个特征分箱（`bisect_left(切点, x)` = 小于 x 的切点个数），分裂时只扫箱的直方图 ——
      不分箱就得每个节点每个特征排一次序，纯 Python 训 5000 帧要以分钟计。
    节点：内部 `[特征号, 阈值, 左, 右]`（x ≤ 阈值走左）；叶子 `[-1, 各类占比]`。
    """
    n, F = len(X), len(X[0])
    cuts = [_cut_points([row[f] for row in X]) for f in range(F)]
    bins = [[bisect.bisect_left(cuts[f], row[f]) for row in X] for f in range(F)]
    counts = [0] * n_classes
    for c in y:
        counts[c] += 1
    cw = [n / (n_classes * c) if c else 0.0 for c in counts]
    w = [cw[c] for c in y]
    mtry = max(1, math.ceil(math.sqrt(F)))
    rng = random.Random(RF_SEED)
    trees: list[list] = []
    for k in range(RF_TREES):
        idx = [rng.randrange(n) for _ in range(n)]
        nodes: list = []
        _grow(bins, cuts, y, w, idx, n_classes, mtry, rng, 0, nodes)
        trees.append(nodes)
        if progress is not None and k % 10 == 9:
            progress((k + 1) / RF_TREES)
    return trees


def _grow(bins, cuts, y, w, idx: list[int], n_classes: int, mtry: int,
          rng: random.Random, depth: int, nodes: list) -> int:
    dist = [0.0] * n_classes
    for i in idx:
        dist[y[i]] += w[i]
    me = len(nodes)
    nodes.append(None)
    total = sum(dist)
    if (depth >= RF_MAX_DEPTH or len(idx) < 2 * RF_MIN_LEAF
            or max(dist) >= total * (1 - 1e-12)):
        nodes[me] = [-1, [round(d / total, 6) for d in dist]]
        return me
    parent = total - sum(d * d for d in dist) / total      # 加权基尼 × 总权
    best: tuple[float, int, int] | None = None
    for f in rng.sample(range(len(cuts)), mtry):
        nb = len(cuts[f]) + 1
        if nb < 2:
            continue
        hist = [[0.0] * n_classes for _ in range(nb)]
        cnt = [0] * nb
        col = bins[f]
        for i in idx:
            b = col[i]
            hist[b][y[i]] += w[i]
            cnt[b] += 1
        left = [0.0] * n_classes
        nl = 0
        for k in range(nb - 1):
            for c in range(n_classes):
                left[c] += hist[k][c]
            nl += cnt[k]
            if cnt[k] == 0:                  # 与上一个切点分出的两边相同
                continue
            if nl < RF_MIN_LEAF or len(idx) - nl < RF_MIN_LEAF:
                continue
            wl = sum(left)
            wr = total - wl
            if wl <= 0 or wr <= 0:
                continue
            imp = ((wl - sum(v * v for v in left) / wl)
                   + (wr - sum((dist[c] - left[c]) ** 2 for c in range(n_classes)) / wr))
            if best is None or imp < best[0] - 1e-12:
                best = (imp, f, k)
    if best is None or best[0] >= parent - 1e-12:
        nodes[me] = [-1, [round(d / total, 6) for d in dist]]
        return me
    _imp, f, k = best
    col = bins[f]
    li = [i for i in idx if col[i] <= k]
    ri = [i for i in idx if col[i] > k]
    node = [f, cuts[f][k], 0, 0]
    nodes[me] = node
    node[2] = _grow(bins, cuts, y, w, li, n_classes, mtry, rng, depth + 1, nodes)
    node[3] = _grow(bins, cuts, y, w, ri, n_classes, mtry, rng, depth + 1, nodes)
    return me


def _rf_proba(trees: list[list], x: list[float], n_classes: int) -> list[float]:
    """各棵树叶子上的类别占比取平均。★是票数占比，不是概率。"""
    acc = [0.0] * n_classes
    for nodes in trees:
        j = 0
        while nodes[j][0] >= 0:
            f, thr, left, right = nodes[j]
            j = left if x[f] <= thr else right
        for c, p in enumerate(nodes[j][1]):
            acc[c] += p
    return [a / len(trees) for a in acc]


def _argmax(vals: list[float]) -> int:
    """并列取靠前的那一类 —— 结果确定，不随机。"""
    return max(range(len(vals)), key=lambda k: (vals[k], -k))


def _parse_classifier(blob: bytes) -> dict:
    """解析分类器工件。**格式不认就抛** —— 拿不认识的结构去算，算出来的类别没人看得出是错的。"""
    model = json.loads(blob.decode("utf-8"))
    if not isinstance(model, dict):
        raise ValueError("分类器工件不是一个对象")
    fmt = model.get("format", "")
    if fmt != CLASSIFIER_FORMAT:
        raise ValueError(f"分类器格式是 {fmt!r}，本模块只认 {CLASSIFIER_FORMAT!r}")
    feats, labels, forest = model.get("features"), model.get("labels"), model.get("forest")
    if not isinstance(feats, list) or not feats or any(r not in FEATURE_ROLES for r in feats):
        raise ValueError(f"分类器的特征表不认识：{feats!r}")
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError(f"分类器的类别表不对：{labels!r}")
    if not isinstance(forest, list) or not forest:
        raise ValueError("分类器里一棵树都没有")
    return model


def _classify_frame(frame: Frame, t: datetime, out: list[Finding], parts: list[str]) -> None:
    """故障分类（§0.7）。只写结论与摘要，**不碰检测状态**。"""
    on = _classify_on(frame.params)
    if on is False:
        return
    if on is None:
        out += _bad_group(CLASSIFY_KEYS, Quality.CONFIG_INCOMPLETE, t)
        parts.append(f"故障分类未给：{P_CLASSIFY}={frame.params.get(P_CLASSIFY)!r} 非法，须为 true / false")
        return
    art = frame.artifacts.get("classifier")
    if art is None:
        out += _bad_group(CLASSIFY_KEYS, Quality.MODEL_NOT_LOADED, t)
        parts.append("故障分类未给：无可用分类器（未训练或未启用）")
        return
    try:
        model = _parse_classifier(art.blob)
    except Exception as exc:  # noqa: BLE001 —— 坏工件不许掀翻整拍推理
        out += _bad_group(CLASSIFY_KEYS, Quality.MODEL_NOT_LOADED, t)
        parts.append(f"故障分类未给：分类器工件读不懂（{type(exc).__name__}: {exc}）")
        return
    feats, labels = model["features"], model["labels"]
    unbound = [r for r in feats if r not in frame.channels]
    if unbound:
        out += _bad_group(CLASSIFY_KEYS, Quality.CONFIG_INCOMPLETE, t)
        parts.append(f"故障分类未给：分类器要 {'/'.join(unbound)}，本诊断没选 —— 选上，或按现有输入重训")
        return
    x = [_feature(frame, r) for r in feats]
    lacking = [r for r, v in zip(feats, x) if v is None]
    if lacking:
        out += _bad_group(CLASSIFY_KEYS, Quality.INSUFFICIENT_SAMPLES, t)
        parts.append(f"故障分类未给：本窗口 {'/'.join(lacking)} 没有可信样本")
        return
    proba = _rf_proba(model["forest"], x, len(labels))     # type: ignore[arg-type]
    k = _argmax(proba)
    out += [Finding(key="fault_class", value=str(labels[k]), quality=Quality.OK, t=t),
            Finding(key="fault_vote", value=round(proba[k], 3), quality=Quality.OK, t=t)]
    acc = (model.get("holdout") or {}).get("accuracy")
    basis = f"留出集准确率 {acc:.2f}" if isinstance(acc, (int, float)) else "未经留出验证"
    parts.append(f"故障分类：最像「{labels[k]}」（票数占比 {proba[k]:.2f}；{basis}）—— ★仅供参考，不影响检测状态")


# ─────────────────────────────── 落码 ───────────────────────────────

def _bad_group(keys: tuple[str, ...], q: Quality, t: datetime) -> list[Finding]:
    """给一组结论落同一个坏质量码。**值为 None** —— 坏质量下不许有值。"""
    return [Finding(key=k, value=None, quality=q, t=t) for k in keys]


def _baseline_age(model: dict, t: datetime) -> str:
    """基线是多久以前采的 —— 说**相对时长**，不写绝对时刻。

    ★判据摘要每拍写进实时库、平台原样照显；铁律是后台存 UTC、前端按当地时间显示，
      夹在文字里的绝对时刻前端换不了时区（原先写的是截掉时区的 UTC，人会读错 8 小时）。
      绝对时刻仍在工件 `meta`（ISO 8601 带 `+00:00`），界面要显示请从那里取、按当地时间显示。
    """
    try:
        end = datetime.fromisoformat(str(model.get("t_to", "")))
    except ValueError:
        return "采集时间不详"
    if end.tzinfo is None:
        return "采集时间不详"
    hours = (t - end).total_seconds() / 3600
    if hours < 1:
        return "采自不到 1 小时前"
    if hours < 48:
        return f"采自约 {round(hours)} 小时前"
    return f"采自约 {round(hours / 24)} 天前"


def _before_end(frame: Frame, t: datetime) -> str:
    """峰值样本在窗口结束前多久 —— 说**相对时长**，不写绝对时刻（理由同 `_baseline_age`）。"""
    return f"窗口结束前 {max(0, round((frame.t_end - t).total_seconds()))} 秒"


def _where_in_segment(hot: LabeledFrame, frames) -> str:
    """说出那一帧在人框的那一段里的**相对位置**，不写绝对时刻。

    ★这句话进任务说明、界面原样照显；铁律是后台存 UTC、前端按当地时间显示 ——
      夹在文字里的绝对时刻前端换不了时区，写 UTC 人会读错 8 小时。人是在界面上按当地时间框的这一段，
      说「开始后约几分钟」就找得到，且与时区无关。
    """
    seg_start = min(x.frame.t_start for x in frames if x.sample_id == hot.sample_id)
    minutes = round((hot.frame.t_start - seg_start).total_seconds() / 60)
    return "在该段开头那一窗" if minutes == 0 else f"在该段开始后约 {minutes} 分钟那一窗"


def _bad_all(domain: Domain, frame: Frame, algos: frozenset[str] | None,
             q: Quality, why: str) -> list[Finding]:
    """一条都算不出来时：**已启用部分**的每个输出各落一个坏值锚点，外加一句人话。
    ★不是"什么都不发"：那在下游看来是"这段没数据"，而真相是"这段算不出来"。
    ★没启用的那一半不落 —— 它本就不写；`algos=None`（启用算法本身没填）时全落。"""
    t = frame.t_end
    skip: set[str] = set()
    if algos is not None:
        if ALGO_CLASSIC not in algos:
            skip.update(CLASSIC_KEYS)
        if ALGO_BASELINE not in algos:
            skip.update(BASELINE_KEYS)
    if _classify_on(frame.params) is False:
        skip.update(CLASSIFY_KEYS)
    keys = [o.key for o in domain.declare().outputs if o.key != "evidence" and o.key not in skip]
    out = [Finding(key=k, value=None, quality=q, t=t) for k in keys]
    out.append(Finding(key="evidence", value=why, quality=q, t=t))
    return out


assert set(_RANK) | {STATUS_STOPPED} == set(STATUS_LEVELS)   # 词表变了这里要跟着改
