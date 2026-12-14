---
title: "SynGrasp-1B 训练数据集分析"
category: knowledge
date: 2026-12-12
status: final
author: alex
tags: [syngrasp-1b, dataset, lerobot, 数据质量, graspvla]
related:
  commits: [697fd45]
  paths:
    - vla_network/dataset/lerobot_dataset.py
    - vla_network/preprocessor/preprocess.py
    - vla_network/config/define.py
supersedes: null
superseded_by: null
conventions_exempt: null
---

# SynGrasp-1B 训练数据集分析

> 一句话结论：SynGrasp-1B 是 LeRobot v3 格式的双相机抓取数据集（256×256@10 fps），
> 一条训练样本 = 2 帧本体感受 + 4 步增量动作 + 1 个目标 bbox + 1 个 6 维抓取 goal；
> 本地可核查的 2 个 shard 共 1680 episodes / 139,487 帧 / 283 个物体名，且两个 shard
> 的 bbox 标注口径不一致（单目标 vs 全场景 7 物体）。

**目录**

- [1. 摘要](#1-摘要)
- [2. 元信息](#2-元信息)
- [3. 背景与目标](#3-背景与目标)
- [4. 方法与过程](#4-方法与过程)
- [5. 要点论证](#5-要点论证)
- [6. 结论](#6-结论)
- [7. 问题、风险与未覆盖项](#7-问题风险与未覆盖项)
- [8. 后续工作](#8-后续工作)
- [9. 附录](#9-附录)

---

## 1. 摘要

- **格式**：LeRobot `v3.0`，每帧一行 parquet（`data/chunk-000/file-000.parquet`）+ 每路相机若干段 AV1 视频（256×256，10 fps）；双相机 `front` / `side` 对应模型键 `right` / `left`。
- **样本构成**：1 帧图像 ×2 相机（缩放到 224）、2 帧 proprio（t = −0.3 / 0 s）、4 步动作（t = 0.2 / 0.5 / 0.8 / 1.1 s，相对各自参考帧的增量）、1 个目标 bbox、1 个 6 维 goal（xyz + rpy）。
- **规模**：本地 2 个 shard 合计 **1680 episodes / 139,487 帧 / 283 个物体名 / 1.5 GB**；官方 README 称全量 1B 帧、240 类、10,000+ 物体，复现记录称全量 4.9 TB / 1256 shard。按 10 fps 折算，1B 帧 ≈ **1.0×10⁸ s ≈ 3.17 年**连续视频。
- **时长分布**：episode 长度 73–161 帧（均值 83.0 帧 = 8.3 s，中位 79 帧 = 7.9 s）。
- **质量**：episode 级 success 率 **96.19%**，valid ≈ 100%；加载时两者都为真才产出样本，故约 **3.8% 帧被丢弃**；另有 **13.25% 帧**的动作窗口越过 episode 末尾。

---

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 代码版本 | `697fd45`（`dev/alex`） |
| 数据 | `SynGrasp-1B-mini`：`013c0f7a…`（1450 ep / 120,158 帧）、`021d4389…`（230 ep / 19,329 帧） |
| 全量规模（官方声称） | ~1B 帧 / 240 类 / 10,000+ 物体 / 4.9 TB / 1256 shard |
| 数据格式 | LeRobot `codebase_version=v3.0`，`robot_type=EPICLab_Franka` |
| 硬件 / 环境 | 未训练，仅 CPU 侧读 parquet/json；`uv run --no-sync`（lerobot 0.4.2、pyarrow） |
| 日期 | 2026-12-12 |
| 耗时 | 约 20 min（含代码走读） |
| 复跑入口 | [§4](#4-方法与过程) 命令 |

---

## 3. 背景与目标

1. **这个数据集到底是什么形态？**
   验收标准：能给出目录布局、字段清单（含 dtype/shape/单位）、采样率与规模，且能与 `meta/info.json` 对上。
2. **一条训练样本是怎么从原始行拼出来的？**
   验收标准：能给出每个张量的采样时刻与维度，并能指到具体代码行。
3. **有哪些会坑到训练的质量问题？**
   验收标准：给出可量化结论（成功率、越界比例、标注一致性），不是"看起来还行"。

---

## 4. 方法与过程

工作目录：仓库根 `GraspVLA/`。数据来自软链 `storage -> /mnt/data/graspvla`。
本次**没有训练**，全部结论来自元数据直读 + 代码走读；因此不涉及 GPU 条件。

```bash
cd /root/workspace/GraspVLA

# 1) 元信息与字段表
uv run --no-sync python -c "
import json; i=json.load(open('storage/data/SynGrasp-1B-mini/'+__import__('os').listdir('storage/data/SynGrasp-1B-mini')[0]+'/meta/info.json'))
print({k:i[k] for k in ('codebase_version','robot_type','total_episodes','total_frames','total_tasks','fps')})
print({k:(v.get('dtype'),v.get('shape')) for k,v in i['features'].items()})"

# 2) episode 长度 / 成功率
uv run --no-sync python -c "
import pandas as pd,glob,numpy as np
L=np.concatenate([pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(s+'/meta/episodes/chunk-*/*.parquet'))],ignore_index=True)['length'].values
  for s in sorted(glob.glob('storage/data/SynGrasp-1B-mini/*'))])
print('n=%d mean=%.1f median=%.0f min=%d max=%d'%(len(L),L.mean(),np.median(L),L.min(),L.max()))"

# 3) bbox 槽位占用（按 shard 分别统计，切勿合并）
uv run --no-sync python -c "
import pandas as pd,glob,numpy as np
for s in sorted(glob.glob('storage/data/SynGrasp-1B-mini/*')):
    d=pd.read_parquet(s+'/data/chunk-000/file-000.parquet',columns=['observation.object_bboxes.front'])
    B=np.stack([np.stack([np.asarray(c,float) for c in r]) for r in d.iloc[:,0]])
    ok=(B[:,:,0]>=0)&(B[:,:,2]>B[:,:,0])&(B[:,:,3]>B[:,:,1])
    print(s[-8:], 'mean slots=%.2f'%ok.sum(1).mean())"

# 4) 视频参数
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate \
  -of json storage/data/SynGrasp-1B-mini/*/videos/observation.rgbs.front/chunk-000/file-000.mp4
```

前置条件：`storage/data/SynGrasp-1B-mini/` 已下载（`./vla_network/scripts/prepare_mini_dataset.sh` 只拉 2 个 shard）。

---

## 5. 要点论证

### 5.1 数据从哪来、干什么用

SynGrasp-1B 是 GraspVLA 的**纯合成**预训练数据：Isaac Sim 里随机化场景 + Franka 机械臂执行抓取，
渲染出双视角视频与逐帧状态。论文定位是"不用真机数据也能 zero-shot 迁移"。
本地这两个 shard 的名字 `front-side-290cat-500w_lerobot` 也说明了来源形态：290 类物体、
500 万级片段、由旧 RLDS/tfds 转成 LeRobot。

与训练模型的对应关系（`config.json` 实测值）：

| 配置项 | 值 | 含义 |
| --- | --- | --- |
| `model.image_keys` | `["left","right"]` | `left` ← `side` 相机，`right` ← `front` 相机 |
| `model.image_size` | 224 | 视频 256 → 中心裁剪 + 缩放 224 |
| `model.image_steps` | 1 | 只用当前帧，不用历史图像 |
| `model.dt` | 0.3 | 相邻采样时刻间隔（秒） |
| `model.proprio_steps` | 2 | 2 帧本体感受 |
| `model.action_steps` | 4 | 4 步动作块 |
| `model.max_proprio_dim / max_action_dim / max_goal_dim` | 7 / 7 / 6 | 归一化后补零到的维度 |

### 5.2 物理格式：LeRobot v3

```text
SynGrasp-1B-mini/<shard-uuid>/
├── meta/
│   ├── info.json          # 版本、fps、字段 schema、data/video 路径模板
│   ├── stats.json         # 全量 min/max/mean/std（含 q01..q99）
│   ├── tasks.parquet      # task 字符串 → task_index
│   └── episodes/chunk-000/file-000.parquet   # 每个 episode 的长度、起始偏移、视频时间戳
├── data/chunk-000/file-000.parquet           # 每帧一行，含 state/action/bbox
└── videos/observation.rgbs.{front,side}/chunk-000/file-00N.mp4
```

实测（shard `013c0f7a`）：`codec=av1`、`256×256`、`r_frame_rate=10/1`；front 相机被切成
3 个 mp4（`file-000..002`），side 切成 4 个。**一帧图像不是存在 parquet 里**，而是按
`episodes` 表里的 `from_timestamp/to_timestamp` 去 mp4 里按时间戳取，所以随机访问的瓶颈在解码。

### 5.3 字段清单与语义

| 字段 | dtype / shape | 单位与含义 | 训练是否用 |
| --- | --- | --- | :-: |
| `observation.rgbs.front` | video `256×256×3` | front 相机（模型键 `right`） | ✅ |
| `observation.rgbs.side` | video `256×256×3` | side 相机（模型键 `left`） | ✅ |
| `observation.object_bboxes.front` | int32 `[8,4]` | 像素 xyxy；8 个槽位，`-1` 表示空槽 | ✅ 仅目标槽 |
| `observation.object_bboxes.side` | int32 `[8,4]` | 同上 | ✅ 仅目标槽 |
| `observation.object_poses` | float32 `[8,7]` | 物体 xyz+四元数，`-1` 为空 | ❌ 全库无引用 |
| `observation.state` | float32 `[8]` | 7 关节角 (rad) + 夹爪开度 (m) | ✅ 仅夹爪 |
| `observation.state.eef_pose.eef` | float32 `[7]` | EEF xyz(m) + 四元数 xyzw | ✅ proprio |
| `action` | float32 `[8]` | 同上，下一控制时刻 | ✅ 仅夹爪 |
| `action.eef_pose.eef` | float32 `[7]` | EEF xyz + 四元数 | ✅ 动作 |
| `action.subtask_id` | uint32 | `0` invalid / `1` approach / `2` grasp / `3` lift / `6` wait | ✅ 切 goal |
| `episode.extra_info` | string(JSON) | 场景配置：相机内外参、光照、材质、物体列表、subtask 名表 | ✅ 目标索引 |
| `episode.success` / `episode.valid` | bool | 成功 / 有效标记 | ✅ 过滤 |
| `episode_index` / `frame_index` / `timestamp` / `task_index` | — | 索引与时间轴 | 部分 |

`episode.extra_info` 里能查到不少有用信息（实测 shard `013c0f7a` 第 0 帧）：

- 相机：`side_rand_small` / `front_rand_small`，`256×256`，`fx=fy=322.67`、`cx=cy=128`；
- 光照：`light_num=[2,3]`、色温 ≈ 5042 K、强度 ≈ 1.05×10⁵；
- 材质：桌面/地面/物体 shader 参数逐 episode 随机（这是 sim-to-real 泛化的主要来源）；
- 物体：`object_info[]` 含 `id / category / position / orientation / scale / bTarget`；
- `subtask_id_to_name = {"0":"invalid","1":"approach","2":"grasp","3":"lift","6":"wait"}`。

注意 `subtask_id` 去重后只有 `{0,1,2,3,6}`，**没有 4/5**，映射表里也没有——不要假设它是连续枚举。

### 5.4 时长与标注分布

![左：1680 条 episode 的长度分布（中位 79 帧、均值 83.0 帧）；右：两 shard 的 bbox 有效槽位分布对比](assets/syngrasp-1b-dataset-analysis_2026-12-12/episode-and-bbox-stats.png)

| 指标 | shard `013c0f7a` | shard `021d4389` | 合计 |
| --- | --- | --- | --- |
| episodes | 1450 | 230 | 1680 |
| frames | 120,158 | 19,329 | 139,487 |
| 任务名（去重） | 269 | 130 | 283 |
| episode 长度均值 / 中位 | 82.9 / 79 | 84.0 / 80 | 83.0 / 79 |
| episode 长度范围 | 73–161 | 73–152 | 73–161 |
| episode 级 success 率（均值） | — | — | 96.19% |
| 每帧有效 bbox 槽位（front） | 0.997（99.75% 帧只有 1 个） | 6.976（97.6% 帧有 7 个） | 口径不一致，见 5.5 |

283 个任务名形如 `pick_up_cup`、`pick_up_alarm_clock`，动词只有 `pick_up` 一种；加载时把下划线
替换成空格作为 instruction（`lerobot_dataset.py:412-422`），即 `"pick up cup"`。

### 5.5 标注质量：两个 shard 的口径不一致（本次最重要的发现）

同一个"数据集"下，两个 shard 的场景复杂度与标注粒度明显不同：

| 观察项 | shard `013c0f7a` | shard `021d4389` |
| --- | --- | --- |
| 每 episode 场景物体数（抽样） | 1 | 7 |
| 每帧有效 bbox 槽位 | 1（其余 7 槽为 `-1`） | 7 |
| 期望 bbox 槽位（`object_poses`）有效数/帧 | 0.12 | 0.87 |
| 目标物体所在槽位（抽样 601 / 97 帧） | 恒为 0 | 恒为 0 |

含义与影响：

1. **训练不受影响**：加载器只取 `raw_bboxes[-1, target_index]` 这一个框（`lerobot_dataset.py:627`），
   `target_index` 由 `episode.extra_info` 的 `bTarget` 解析（`lerobot_dataset.py:391-409`），
   其余槽位被忽略。
2. **统计会被误导**：把两个 shard 合并统计"每帧 8 个槽位里有几个有效"会得到 1 与 7 的双峰分布
   （合并后 85.9% 帧为 1、13.5% 帧为 7），看起来像数据脏，实际是两种生成配置。
   **做任何 bbox 统计前先按 shard 分开**。
3. 目标框缺失时（槽位值为 `-1`，或退化）加载器把 bbox 置 `zeros(4)`（`lerobot_dataset.py:642-647`），
   预处理阶段再兜一次底（`preprocess.py:197-198`）。实测无有效框的帧只出现在 shard `013c0f7a`：
   front **0.25%**、side **0.17%**（两相机同时无框 **0.36%**）；shard `021d4389` 为 0.00%。

### 5.6 一条训练样本怎么拼出来

时间轴（`dt=0.3`、`data_dt=1/fps=0.1`，实参来自 `config.json`）：

```text
        t=-0.3s        t=0s              t=0.2s   t=0.5s   t=0.8s   t=1.1s
图像        ·         [front, side]          ·        ·        ·        ·
proprio  [p0]────────►[p1]                   ·        ·        ·        ·
参考系       ·          ref0(0.0s) ──► ref1(0.3s) ──► ref2(0.6s) ──► ref3(0.9s)
动作         ·            ·              [a0]      [a1]      [a2]      [a3]
goal         ·            ·        ← 该 episode 下一次夹爪事件处的 EEF 位姿（6 维）
```

| 张量 | 采样时刻 | 维度 | 构造 |
| --- | --- | --- | --- |
| 图像 ×2 | 0 s | 224×224×3 | 256 中心裁剪 → 缩放 224（`lerobot_dataset.py:512-525`） |
| proprio | −0.3 / 0 s | 2×7 | EEF `xyz+rpy+夹爪`（`lerobot_dataset.py:221-224`） |
| 参考 proprio | 0 / 0.3 / 0.6 / 0.9 s | 4×7 | 只用于算增量，不作为输入 |
| action | 0.2 / 0.5 / 0.8 / 1.1 s | 4×7 | `Δxyz`、`Δrpy`（相对各自参考帧的旋转差）、夹爪 |
| goal | 事件点 | 6 | EEF `xyz+rpy`，取夹爪宽度变化后下一个 subtask 切换处（`lerobot_dataset.py:299-355`） |
| bbox | 0 s | 2×4 | 目标物体 xyxy，按 224/256 缩放 |

关键细节：

- **动作是增量而非绝对位姿**：`action_xyz − ref_proprio_xyz`、旋转差用 `R_action · R_refᵀ` 再转 rpy
  （`lerobot_dataset.py:218-228`）。参考帧取"动作时刻前 0.1 s"的 proprio，而不是当前帧。
- **夹爪开度归一化**：`2·w/0.08 − 1`，闭 = −1、开 = +1（`lerobot_dataset.py:176-178`）。
- **goal 是启发式推出来的**：数据里没有显式目标标签，代码用"夹爪宽度变化点 + subtask 切换"近似
  出"下一次抓取事件"，再取该事件前一帧的 EEF 位姿。所以 goal 的语义是"这一抓应该落在哪"，
  不是最终放置位姿。
- **训练时还有本体感受增广**：10% 概率把整段 proprio 复制成最后一帧、叠加 ±0.01/3 m 平移与
  ±0.05/3 rad 旋转噪声（`lerobot_dataset.py:238-270`）。

### 5.7 归一化

`RatioMinMaxUniformRobotNormalizer`（`preprocess.py:14-127`）：

1. 采样 `normalizer_num_samples = 10000` 个样本（`config.json` 实测值）；
2. 用**分位数**而不是 min/max 作为边界：`p(ratio·100)` 与 `p((1−ratio)·100)`，其中
   `normalizer_ratio_limit = 0.01`，即取 p1 / p99（`preprocess.py:107-111`）；
3. 映射到 `[-1, 1]` 后 clip，再补零到 `max_*_dim`（`preprocess.py:28-38`）。

因此极值不会被单个异常帧拉爆，这也解释了为什么 `stats.json` 里的 min/max 与归一化区间不必一致。

### 5.8 在训练命令里怎么接

```bash
--train_datasets "$DATASET_ROOT,lerobot_franka_dataset,1"
```

三段式 `路径,数据集类型,权重`（`config/define.py` 的 `MixDatasetConfig`）。路径可以是父目录，
加载器会扫子目录里带 `meta/info.json` 的 shard（`lerobot_dataset.py:465-484`）。多 shard 用
`LimitedStreamingLeRobotDataset` 轮转读取、最多同时开 16 个 reader、按固定 seed 打乱 shard 顺序
（`lerobot_dataset.py:27-90`）——所以**全量 1256 个 shard 不会被一次性打开**，显存/句柄是可控的。

---

## 6. 结论

| 目标 | 结论 | 依据 |
| --- | --- | --- |
| 数据集形态 | ✅ 说清：LeRobot v3，parquet 存状态 + AV1 视频存图像，双相机 256×256@10 fps | §5.2、§5.3 |
| 样本构造 | ✅ 说清：2 proprio + 4 步增量动作 + 6 维 goal + 目标 bbox，时刻与维度均有代码行支撑 | §5.6 |
| 质量问题 | ✅ 量化：success 96.19%（丢弃 3.8% 帧）、13.25% 帧动作窗越界、两 shard 标注口径不一致 | §5.5、§7 |

补充判断：

1. 这套数据**只覆盖"抓取"这一个动作族**（动词恒为 `pick_up`），没有放置、推、开门等；
   模型的能力边界基本由它决定。
2. 数据本身不含"目标物体"标签，`goal` 与 `bbox` 都是代码从位姿与事件启发式推导出来的，
    **推导规则一改，监督信号就变**——这是复现或改数据时最容易踩的地方。
3. 场景随机化（材质、光照、相机位姿、物体摆放）是 sim-to-real 的主要来源，且这些信息
   在 `episode.extra_info` 里完整保留，可用来做条件化或数据筛选。

---

## 7. 问题、风险与未覆盖项

**已确认的问题**

- **标注口径不一致**：`013c0f7a` 只标目标物（1 槽），`021d4389` 标全场景（7 槽）。合并统计会得到
  错误的双峰分布；若将来要用"多物体 bbox"做监督，必须逐 shard 处理。
- **`observation.object_poses` 是死字段**：schema 里有 `[8,7]`，全库 grep 无任何引用，
  且两 shard 的填充率差异极大（0.12 vs 0.87 槽/帧）。不要指望它。
- **13.25% 帧的动作窗口越过 episode 末尾**（11/83 帧 ≈ 13.3%，实测 18,480/139,487）；另有
  **3.61% 帧**的 proprio 窗口早于 episode 开头。LeRobot 对越界时间戳是 clamp 到边界还是跳过，
  **本次未验证**。
- **约 3.8% 帧因 episode 级 success 过滤被丢弃**（96.19% 成功）。
- **类目数口径不一致**：README 称 240 类，数据目录名写 `290cat`，实测 2 个 shard 就有 **283** 个
  不同物体名。三者对不上，引用时需注明来源。

**未覆盖 / 未验证**

- 全量 1B 帧、1256 shard 的分布（本地只有 2 个 shard，占 0.16%），不能外推。
- 视频解码正确性（是否掉帧、时间戳与 parquet 是否严格对齐）未做交叉校验。
- 4.9 TB/1B 帧 ≈ 4.9 KB/帧，而本地的 1.5 GB/139,487 帧 ≈ 10.7 KB/帧，两者差 2.2 倍；
  可能因场景复杂度或统计口径不同，**未深究**。
- 未做数据可视化抽查（抽样看几帧画面与其 bbox 是否真的对得上只做了数值层面的几何一致性检查）。

---

## 8. 后续工作

| 优先级 | 事项 | 验证方式 |
| --- | --- | --- |
| P1 | 抽样 20 帧，把 bbox 画回 224 图像上人工核对 | 框住目标物体，IoU 与 `object_bboxes` 一致 |
| P1 | 确认 LeRobot 对越界 `delta_timestamps` 的行为 | 取 episode 末帧，打印实际取到的 frame_index |
| P2 | 全量 shard 抽样统计"每帧物体数"分布 | 按 shard 分组直方图，确认是否只有这两种口径 |
| P2 | 核对 240 / 290 / 283 三个类目数口径 | 找到官方 release note 或论文附录对应表述 |
| P3 | 评估是否用 `object_poses` / `extra_info` 做条件化 | 小规模消融，看 sim-to-real 指标变化 |

---

## 9. 附录

### 9.1 证据文件

| 文件 | 内容 |
| --- | --- |
| `assets/syngrasp-1b-dataset-analysis_2026-12-12/episode-and-bbox-stats.png` | 左：episode 长度直方图（n=1680）；右：两 shard 的 bbox 有效槽位占比对比 |

### 9.2 原始数据位置

| 内容 | 路径 |
| --- | --- |
| 本地 2 个 shard | `storage/data/SynGrasp-1B-mini/`（`storage` → `/mnt/data/graspvla`），合计 1.5 GB |
| 发布配置（训练超参） | `storage/ckpt/exp/graspvla/config.json` |
| 下载脚本 | `vla_network/scripts/prepare_mini_dataset.sh`（仅 2 shard，~1.5 GB） |

> 数据集与权重均**不入库**；仓库里只有脚本与路径约定。

### 9.3 参考链接

- GraspVLA 论文：<https://arxiv.org/abs/2505.03233>（访问日期 2026-12-12）
- SynGrasp-1B 数据集主页：<https://huggingface.co/datasets/vegebirrd/SynGrasp-1B>（访问日期 2026-12-12）
- GraspVLA 权重主页：<https://huggingface.co/vegebirrd/GraspVLA>（访问日期 2026-12-12）
- 格式依据：本仓库 `uv.lock` 锁定的 `lerobot 0.4.2`（`codebase_version=v3.0`）

### 9.4 相关报告

- 复现报告：[`../reproduction/REPRODUCTION_REPORT.md`](../reproduction/REPRODUCTION_REPORT.md)
- 复现操作手册：[`../reproduction/README.md`](../reproduction/README.md)
