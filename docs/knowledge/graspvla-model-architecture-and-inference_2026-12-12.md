---
title: "GraspVLA 模型结构与推理"
category: knowledge
date: 2026-12-12
status: final
author: alex
tags: [graspvla, 模型结构, 前向推理, flow-matching, 思维链]
related:
  commits: [697fd45]
  paths:
    - vla_network/model/vla/assembled_vla.py
    - vla_network/model/common/flow_matching.py
    - vla_network/model/backbone_2d/dinosiglip_vit.py
    - vla_network/model/backbone_llm/__init__.py
    - vla_network/scripts/serve.py
supersedes: null
superseded_by: null
conventions_exempt: null
---

# GraspVLA 模型结构与推理

> **一句话**：GraspVLA = 「双视觉塔 + InternLM2」组成的思维链底座 + 「flow matching 动作头」。
> 前者用语言模型自回归地"说"出该看哪个框（bbox）、该抓到哪里（goal），后者在它的 KV cache
> 条件下把一段噪声积分成 4 步动作。

**先记住三个概念，后面全部围绕它们展开：**

| 概念 | 含义 | 为什么重要 |
| --- | --- | --- |
| **一个标量 = 一个 token** | bbox 的 8 个坐标、proprio 的 14 个值、goal 的 6 个数，全部离散成 token | 所以 LLM 是在"说数字"，不是在回归 |
| **只有动作是连续的** | 动作不走 token，走 flow matching | 精度不受 256 个 bin 限制 |
| **两段式推理** | 先自回归出 bbox/goal，再让动作头在 KV cache 条件下去噪 | 决定了一次请求约 26 次前向、200 ms 级延迟 |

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

- **规模**：5 个模块共 **3156.13 M** 参数，其中可训练 **2425.22 M**（视觉塔 730.91 M 冻结）。
- **结构**：双视觉塔（DINOv2-L 1024 ⊕ SigLIP-SO400M 1152 = 2176 维）→ MLP 投影到 2048 → InternLM2-1.8B（2048 维 × 24 层）→ 独立 action expert（1024 维 × 24 层）+ flow matching。
- **推理时确实会输出 bbox 与抓取位姿**：bbox 是 **2 相机 × 4 坐标 = 8 个 token**，goal 是 **xyz+rpy = 6 个 token**，都由 LLM 自回归生成。
- **但两者都不是控制指令**：它们作为 CoT token 写进 KV cache，**间接决定**动作；对外的最终输出只有 `action`（4×7，插值后 12×7）。bbox/goal 只放在 `debug` 字段里供可视化。
- **动作**：flow matching 从 `t=1` 的纯噪声出发，10 步 Euler 积分到 `t=0`，一次并行解出 4 步动作（不是逐步生成）。

---

## 2. 元信息

| 项目 | 值 |
| --- | --- |
| 代码版本 | `697fd45`（`dev/alex`） |
| 权重 | `checkpoint-0/model.safetensors`（12.6 GB，FP32，1043 张量） |
| 语言主干 | InternLM2-1.8B：hidden 2048 / 24 层 / 16 heads / 8 KV heads / head_dim 128 / FFN 8192 / vocab 92,544 |
| 视觉主干 | `vit_large_patch14_reg4_dinov2.lvd142m` + `vit_so400m_patch14_siglip_224`，输入 224 |
| 预测模式 | `cot_flow_matching`（另有 `token_pred` / `cot_bbox_flow_matching` / `flow_matching`） |
| 模型超参 | `dt=0.3`、`proprio_steps=2`、`action_steps=4`、`max_proprio/action/goal_dim=7/7/6` |
| 日期 | 2026-12-12 |
| 环境 | torch 2.7.1+cu126 / transformers 4.57.0 / `attn_implementation=sdpa` |
| 复跑入口 | [§4](#4-方法与过程) |

---

## 3. 背景与目标

1. **这个模型由哪些部分组成？参数花在哪？**
   验收：给出模块级参数表，合计可用 checkpoint 头部复核。
2. **一次推理，数据按什么顺序流经哪些模块？**
   验收：每步能给出张量形状并指到代码行。
3. **推理出来的 bbox 和抓取位姿（goal）到底有什么用？会不会影响控制？**
   验收：分清「内部作用」与「对外接口」，并给出证据。

---

## 4. 方法与过程

工作目录仓库根 `GraspVLA/`。本次**未跑推理/训练**，结论来自代码走读 + checkpoint 头部统计 + tokenizer 实测。

```bash
cd /root/workspace/GraspVLA

# 1) 模块级参数量（只读 safetensors 头部，不加载 12.6 GB 张量）
uv run --no-sync python -c "
from safetensors import safe_open
from collections import defaultdict
agg=defaultdict(int)
with safe_open('storage/ckpt/exp/graspvla/checkpoint-0/model.safetensors',framework='pt') as f:
    for k in f.keys():
        n=1
        for d in f.get_slice(k).get_shape(): n*=d
        agg[k.split('.')[0]]+=n
for k,v in sorted(agg.items(),key=lambda x:-x[1]): print(k, round(v/1e6,2),'M')
print('total', round(sum(agg.values())/1e6,2),'M')"

# 2) 主干超参
cat storage/ckpt/pretrained/internlm/internlm2-1_8b/config.json | head -30

# 3) prompt 的文本 token 数
uv run --no-sync python -c "
from transformers import AutoTokenizer
tk=AutoTokenizer.from_pretrained('storage/ckpt/pretrained/internlm/internlm2-1_8b',trust_remote_code=True)
s='In: What action should the robot take to pick up pen?\nOut: '
print('vocab',len(tk),'text_tokens',len(tk(s,add_special_tokens=True).input_ids))"
```

---

## 5. 要点论证

### 5.1 全局视图：一条主链、两个出口

```text
front 256² ─┐
            ├─► backbone_2d（冻结）   DINOv2-L 1024 ⊕ SigLIP 1152 = 2176 维 / patch
side  256² ─┘                         2 相机 × 256 patch = 512 个 token
                 │
                 ▼  projector（2176 → 8704 → 2048）
           512 × 2048
                 │
"pick up cup" ─► tokenizer ─► 17 token
                 │
                 ▼
══════════ LLM   InternLM2-1.8B（2048 维 × 24 层，1889.37 M）══════════
     [文本 17][图像 512][bbox 8][proprio 14][goal 6][eos 1]
                          ↑生成          ↑生成    ↑生成
                 │
                 ▼  KV cache（已包含生成的 bbox / goal）
══════════ action_expert（1024 维 × 24 层，491.70 M）══════════
     flow matching：噪声 ── 10 步 Euler ──► 动作
                 │
                 ▼
           4 × 7 增量动作 ──插值×3──► 12 × 7
```

两个出口：

- **`action`（控制用）**：唯一被控制器执行的东西；
- **`debug`（观察用）**：`bbox` 与 `goal`，供可视化与排障。

### 5.2 五个模块与参数

| 模块 | 参数量 | 占比 | 训练 | 一句话职责 |
| --- | ---: | ---: | :-: | --- |
| `llm` | 1889.37 M | 59.9% | ✅ | 读懂指令与图像，自回归"说"出 bbox 和 goal |
| `backbone_2d` | 730.91 M | 23.2% | ❄ | 两路相机各取 256 个 patch 特征 |
| `action_expert` | 491.70 M | 15.6% | ✅ | 在 LLM 的 KV 条件下生成动作 |
| `projector` | 40.97 M | 1.3% | ✅ | 把 2176 维视觉特征压到 2048 维 |
| `flow_module` | 3.17 M | 0.1% | ✅ | 动作/时间/本体感受的投影与去噪接口 |
| **合计** | **3156.13** | 100% | 可训练 **2425.22** | |

> 与训练日志「3156 M total / 2425 M trainable」完全一致。
> 训练开关来自 `backbone_2d_mode=freeze`、`projector_mode=train`、`llm_mode=train`。

### 5.3 视觉塔：两塔拼维度，不融合

`DinoSigLIPViTBackbone`（`dinosiglip_vit.py:33-85`）做的事情很朴素：

```text
front ─┐                    ┌─ DINOv2-L  → 256 × 1024 ─┐
       ├─ 各自 224² 输入 ───┤                          ├─ 逐 patch concat → 512 × 2176
side  ─┘                    └─ SigLIP    → 256 × 1152 ─┘
```

- 两塔都是 `timm` 预训练权重、`model.eval()`、取**倒数第二层**（`ViT.n = len(blocks)-2`）；
- **不是 cross-attention 融合**，而是同一个 patch 位置的两段特征直接拼在最后一维；
- 2 相机 × 256 patch = **512 个视觉 token**，每个 2176 维；
- `projector` 是 3 层 MLP（`2176 → 8704 → 2048 → 2048`，GELU），恰好 40.97 M 参数。

一个容易忽略的细节：视觉前向被 `torch.set_grad_enabled(False)` 包住（`assembled_vla.py:286-290`），
**即使不冻结权重也不会回传梯度**——双保险。

### 5.4 LLM：一条序列，三种角色

对 `cot_flow_matching`，序列只有一条（`get_pi0_cot_action_pattern`，`assembled_vla.py:104-116`）：

```text
 位置   0                     17        529      537      544     551    557
        ┌────────┬────────────┬────────┬────────┬───────┬───────┬─────┐
        │ text17 │ img×512    │ bbox×8 │ hist7  │ cur7  │ goal6 │ eos1│
        └────────┴────────────┴────────┴────────┴───────┴───────┴─────┘
         └── 输入 ──┘           └生成┘   └─输入─┘        └生成┘  └生成┘
         └──── loss ✗ ───┘      └loss✓┘  └loss ✗┘       └loss✓┘ └loss✓┘

                                                            共 558 token
                                                        监督的只有 15 个
```

三种角色：

| 段 | 长度 | 来源 | 角色 |
| --- | ---: | --- | --- |
| text | 17 | `COT_PROMPT(instruction)` | 理解任务 |
| image | 512 | 视觉塔输出 | 看 |
| **bbox** | **8** | **模型生成**（2 相机 × 4 坐标） | **"该看哪里"的中间结论** |
| proprio | 14 | 2 帧 × 7 维，逐标量离散 | 本体状态 |
| **goal** | **6** | **模型生成**（xyz + rpy） | **"该抓到哪里"的中间结论** |
| eos | 1 | 模型生成 | 收尾 |

prompt 模板写死（`assembled_vla.py:34`）：

```text
In: What action should the robot take to {instruction}?
Out: 
```

**离散化**：`UniformTokenizer(256 桶, vocab 92,544)`，token id = `vocab_size − digitize(x)`，
`x ∈ [-1,1]`（`utils/tokenizer.py:12-23`）。256 个桶意味着单坐标精度 ≈ `2/256 ≈ 0.78%`。

### 5.5 注意力：为什么 4 步动作能并行算

`make_block_attn_mask`（`assembled_vla.py:37-47`）用 `block_mask` 把序列切块：**块内双向、块间因果**。

```text
序列： [ prefix .............................. ][ proprio_emb ][ a0 a1 a2 a3 ]
                  ↑ 块① 纯因果                     ↑ 块②         ↑ 块③ 块内双向

规则： block_mask 标出「块边界」，块间因果、块内全可见
```

| 谁能看谁 | prefix | proprio_emb | a0 ~ a3 |
| --- | :-: | :-: | :-: |
| prefix | 因果可见 | ✗ | ✗ |
| proprio_emb | ✓ | 只看自己 | ✗ |
| a0 ~ a3 | ✓ | ✓ | ✓ 互相可见 |

动作 4 个 token 属于**同一个块**，彼此可见，因此是"一次性并行解码"而不是逐步生成——
这也是 `--compile` 后能压到 200 ms 量级的结构性原因。

### 5.6 action expert：从 LLM 裁下来的孪生体

`_create_action_expert_from_llm`（`assembled_vla.py:251-259`）不是新建网络，而是 deepcopy LLM 的
config 后按比例缩小：

| 维度 | LLM | action_expert | 缩放 |
| --- | ---: | ---: | --- |
| hidden_size | 2048 | 1024 | ÷2 |
| intermediate_size | 8192 | 2048 | ÷4 |
| head_dim / layers | 128 / 24 | 128 / 24 | 不变 |
| vocab | 92,544 | 92,544 | 不变（**死重**） |

**接法**：每层都把 LLM 的 `past_key_values` 当额外 K/V（`assembled_vla.py:550-562`），
所以动作头能看见「指令 + 图像 + bbox + proprio + goal」的全部信息，但**不修改 LLM 权重**。

> 死重提醒：action expert 自带 vocab 92,544 的 embedding + lm_head（约 190 M，占自身 39%），
> 实际只当 transformer 用，这两块永远不参与计算。

### 5.7 flow matching：动作是"积分"出来的

`VLAFlowMatchingModule`（`flow_matching.py:65-141`）只负责 4 件事：投影、加时间、算速度、积分。

```text
后缀 5 个 token：
  [0]     proprio_emb = Linear(7 → 1024)
  [1..4]  a_i         = MLP( Linear(7 → 1024) ⊕ sinusoidal(t) )

训练： x_t = t·noise + (1−t)·x_1      u_t = noise − x_1      loss = MSE(v_θ(x_t,t), u_t)
推理： x ← x − dt·v_θ(x,t)，t 从 1.0 走到 0.0，共 10 步（dt = 0.1）
```

**注意方向**：`t=1` 是**纯噪声**，`t=0` 是**干净动作**，与很多 flow 实现的约定相反，读代码时极易看反。

时间采样用 `Beta(1.5, 1.0)` 再映射到 `[0.001, 1.0]`，偏向噪声端，让模型更多练习"从乱到整"。

### 5.8 一次推理的完整时序

```text
① 组 batch     serve.py:63-76     proprio 取 [-4,-1] 两帧；图像取 [-1]
② 预处理       preprocess         图像→224²；bbox→[-1,1]；proprio 分位数归一化
③ 视觉编码     backbone_2d        (1,2,2,3,224,224) → (1,512,2176)
④ 投影         projector          → (1,512,2048)
⑤ 前缀嵌入     embed_prefix       文本(17)+视觉(512) → (1,529,2048)
⑥ CoT 自回归   generate_autoregressive
                                  bbox 8 token → proprio 14（输入）→ goal 6 token → eos 1
⑦ 取 KV cache  generate          用 bbox 后的完整序列重算 mask，缓存 558 个位置
⑧ 动作去噪     generate_flow_matching   10 步 Euler，每步 action_expert 前向一次
⑨ 反归一化     process_output      动作回到物理量纲
⑩ 后处理       serve.py:81-85     夹爪三值化；按 dt/0.1=3 插值 → (12,7)
```

形状速查（B=1）：

| 阶段 | 张量 | 形状 |
| --- | --- | --- |
| 视觉输入 | `images` | `(1, 2, 2, 3, 224, 224)` |
| 视觉特征 | `proj_feat_2d` | `(1, 512, 2048)` |
| 前缀嵌入 | `prefix_embeds` | `(1, 529, 2048)` |
| 完整序列 | `input_ids` | `(1, 558)` |
| 动作后缀 | `suffix_embeds` | `(1, 5, 1024)` |
| 动作输出 | `x_0` | `(1, 4, 7)` |

前向次数：LLM **16 次**（bbox 8 + goal 6 + eos 1 + 收尾补 cache 1），action expert **10 次**。

### 5.9 bbox 与 goal 推理出来之后，到底怎么用？

这是最容易误解的一点，分三层看：

**第一层：对模型自己——它们是动作的"前提条件"**

```text
bbox(8)  ┐
goal(6)  ├──► 写进 LLM 的 KV cache ──► action expert 每层跨注意力读它 ──► 动作
eos(1)   ┘
```

也就是说：**bbox 和 goal 不是副产品，而是动作生成必须经过的中间符号**。
`generate` 里生成的 token 会重新走一遍 `embed_prefix` 并保留在 `kv_cache` 中，
flow matching 用的正是这份 cache（`assembled_vla.py:697-735`）。
消掉它们，动作分布会变——这是 CoT 设计的意义所在。

**第二层：对外接口——只进 `debug`，不进控制**

`serve.py:86-94` 只做一件事：

```python
debug = {}
if result.goal  is not None: debug['pose'] = (result.goal[:3], result.goal[3:6])
if result.bboxs is not None: debug['bbox'] = [result.bboxs[k][-1] for k in image_keys]
return {'result': action, 'env_id': ..., 'debug': debug}
```

控制器只消费 `result`（12×7 动作）。**bbox / goal 从不被转成运动指令**。

**第三层：它们的实际用途**

| 输出 | 维度 | 空间/单位 | 典型用途 |
| --- | --- | --- | --- |
| `debug.bbox` | 2 相机 × 4 | **224 像素空间**的 xyxy | 叠加到画面上确认"模型在看哪个物体"；抓空时判断是"看错"还是"抓偏" |
| `debug.pose` | 3 + 3 | xyz (m) + rpy (rad) | 预览抓取位姿；与真实 EEF 位姿比对，判断目标是否合理 |

三个必须知道的坑：

1. **bbox 在 224 空间，不是请求图的 256**。`predict` 用的是预处理后的
   `sample.images[key][-1].width`（`assembled_vla.py:621`），要画到 256 的原图上需乘
   `256/224 ≈ 1.143`；否则框会整体偏左上（复现报告已记录该问题）。
2. **bbox 只有目标物体**，其余 7 个槽位是 `-1` 占位（数据集本身的口径，见数据集报告）。
3. **goal 是"下一次夹爪事件处"的 EEF 位姿**，≠ 放置位姿，也 ≠ 当前动作的终点。

**不同模式的差异**：

| `pred` | 出 bbox | 出 goal | 出 action | 服务端可用 |
| --- | :-: | :-: | :-: | :-: |
| `cot_flow_matching`（发布权重） | ✅ 8 token | ✅ 6 token | flow matching | ✅ |
| `cot_bbox_flow_matching` | ✅ 8 token | ❌ | flow matching | ✅ |
| `token_pred` | ✅ | ✅ | 动作 token | ✅ |
| `flow_matching` | ❌ | ❌ | flow matching | ❌ `NotImplementedError` |

### 5.10 CoT token 如何作用于动作

前面只说"bbox/goal 进了 KV cache"，这里把它拆成**生成 → 重组 → 注意力**三步，
这也是"思维链到底怎么用"最硬的部分。

#### 第一步：逐个生成，cache 连续累积

`generate_autoregressive`（`assembled_vla.py:779-837`）按 token pattern 的顺序走：
`as_input` 的段直接拼 embedding，要生成的段就调一次 `llm.generate`。

| 顺序 | 段 | 类型 | 做什么 | 累计 cache |
| :-: | --- | :-: | --- | ---: |
| 1 | text 17 | 输入 | 嵌入；第 1 位后插入 512 个图像 token | 529 |
| 2 | **bbox 8** | **生成** | `llm.generate(max_token_num=8)` | 537 |
| 3 | hist_proprio 7 | 输入 | 嵌入 | 544 |
| 4 | cur_proprio 7 | 输入 | 嵌入 | 551 |
| 5 | **goal 6** | **生成** | `llm.generate(max_token_num=6)` | 557 |
| 6 | **eos 1** | **生成** | `llm.generate(max_token_num=1)` | 558 |

两个容易漏掉的实现细节：

- 每生成完一段，`current_input_embeddings` 被重置为**最后一个生成 token 的 embedding**
  （`:820`），下一段从这里接着算，所以 cache 没有断点；
- 最后还有一次"收尾前向"（`:830-836`）——`llm.generate` 返回的 cache **不含最后一个 token**，
  要再跑一次把它塞进 `past_key_values`，才能交给动作头。

#### 第二步：重组成完整序列

`update_tokens`（`token_pattern.py:93-133`）按 pattern 顺序把生成结果拼回 id 列表：

```text
cot_parse.input_ids = 17 text + 8 bbox + 7 hist + 7 cur + 6 goal + 1 eos = 46 个 id
```

图像**不在**这个列表里（它们是独立 embedding，不是 token id）。`embed_prefix` 先嵌入这 46 个 id，
再把 512 个图像 embedding 插到第 1 个位置之后 → 558，与 cache 长度对齐。

#### 第三步：通过注意力影响动作

`generate_flow_matching`（`:740-777`）里，动作 token 当 query，前缀（含 bbox/goal）当 K/V：

```text
        past (558 + padding)                        current (5)
 [ text | img | bbox | proprio | goal | eos ]  [ proprio_emb | a0 a1 a2 a3 ]
                 ▲ 作为 K/V                                ▲ 作为 Q
                 └──────────── action_expert 跨注意力 ────────────┘
```

三个细节决定"它们真的能被看见"：

1. **mask**：`suffix_attn_mask = full_attn_mask[:, :, -5:, :]`（`:758`），
   动作那 5 行在前缀列上全为 1；
2. **位置**：`position_ids = cumsum(full_input_mask) - 1`，动作拿到 558–562，与训练时一致；
3. **padding**：补到 16 的倍数时补的是**前导**零（`backbone_llm/__init__.py:156-157`），
   对应 mask 也前导补零（`:719-726`），填充位不会污染真实位置。

于是链路闭合：**bbox/goal 的 K/V → 改变动作 token 的注意力输出 → 改变 `v_θ` → 改变去噪结果**。

#### 没有发生的事

理解这一点，比理解"发生了什么"更能避免误用：

- ❌ 不把 bbox 当几何约束去修正动作；
- ❌ 不解析 goal 去做逆运动学；
- ❌ 不把 token 拼进动作头的输入向量（动作头只吃 proprio + 噪声动作）；
- ✅ 唯一的耦合就是 **KV cache + 注意力**。

所以"手动改 bbox 就能让机器人抓别处"是不成立的——除非改的是模型自己生成的 token。

#### 由此引出的风险：曝光偏差

| | bbox / goal 来自哪 | 后果 |
| --- | --- | --- |
| 训练 `forward` | 数据集**真值** token（teacher forcing，`:383-398`） | 动作头始终在"正确前提"下学习 |
| 推理 `generate` | 模型**自己生成** | bbox 偏了，动作跟着偏 |

这是 CoT 架构的固有脆弱点：**bbox 错 → goal 错 → 动作错**，误差会串联。
复现时 bbox 有 12/16 个坐标逐位一致，影响被掩盖了，但换数据分布时它是首要怀疑对象。

### 5.11 一个 batch 里有什么

训练时 `forward` 的入参不是 DataLoader 直接给的，而是 `model.collate` 拼出来的：
`train_vla.py:182` 把 `data_collator=model.collate` 交给 Trainer，返回值被直接解包成
`forward(**batch)`。

#### 两步拼装

```text
DataLoader ──► List[VLASample]
                  │  instruction / images / bboxs / proprio(2,7) / goal(6,) / action(4,7)
                  ▼  collate：逐条 _unify_sample() 做 token 化
            List[BatchVLAData]
                  │  input_ids 已含 text + bbox + proprio + goal + eos
                  ▼  pad_sequence / torch.cat
                 batch dict（11 个键）
```

#### 11 个键

| 键 | 形状 | dtype | 内容 | `cot_flow_matching` 用吗 |
| --- | --- | --- | --- | :-: |
| `input_ids` | `(B, 46)` | long | text17 + bbox8 + hist7 + cur7 + goal6 + eos1 | ✅ |
| `attention_mask` | `(B, 46)` | bool | `input_ids != pad_id` | ✅ |
| `labels` | `(B, 46)` | long | 只有 **15** 个位置非 −100 | ✅ |
| `images` | `(B, 2, 2, 3, 224, 224)` | float | 2 相机 × 2 视觉塔各自的归一化输入 | ✅ |
| `proprio` | `(B, 2, 7)` | float | 2 帧本体感受（已归一化） | ✅ |
| `action` | `(B, 4, 7)` | float | 4 步增量动作，flow matching 的回归目标 | ✅ |
| `is_action` | `(B,)` | bool | 恒为 True，loss 掩码 | ✅ |
| `goal` | `(B, 6)` | float | 归一化 goal | ❌ 未使用 |
| `robot_input_ids` | `(B, 0)` | float | 空 | ❌ |
| `robot_labels` | `(B, 0)` | long | 空 | ❌ |
| `robot_attention_mask` | `(B, 0)` | bool | 空 | ❌ |

> 46 是发布配置下的长度（prompt 17 token）。B 为 batch size；长度按 batch 内最长样本 pad，
> 并截断到 `model_max_length=2048`。

#### 进模型后形状怎么变

```text
input_ids (B,46) ──embed──┐
images (B,4,3,224,224) ──►│ 视觉塔 + projector → (B,512,2048)
                          ▼ 插到第 1 个位置之后
                    prefix_embeds (B, 558, 2048) ──► LLM ──► CE（仅 15 个位置）

proprio (B,2,7) ──prior_proj──► (B,1,1024) ┐
action  (B,4,7) ──加噪 + 投影──► (B,4,1024) ┤──► suffix (B,5,1024) ──► action_expert ──► FM loss
                                           ┘        ↑ 复用 LLM 的 past_key_values
总损失 = CE + FM(MSE)
```

#### 三个容易踩的点

1. **`robot_*` 三个键是空张量**：它们只在 `token_pred` 模式下承载动作 token；发布配置下
   `robot_infos=[]`，所以形状恒为 `(B, 0)`——传了但没有内容。
2. **`goal` 张量在 `forward` 里是死参数**：goal 已作为 6 个 token 混在 `input_ids` 里，
   `cot_*` 分支根本没碰它，保留该键只为接口统一。
3. **`is_action` 恒为 True**：`sum(loss * is_action) / clip(is_action.sum())` 等价于取平均；
   这套掩码是给"一个 batch 混多种任务/embodiment"预留的，单数据集训练时不起作用。

#### 推理侧不经过 collate

`VLAAgent.__call__` 逐条处理：`process_input(单条)` → `model.predict(单条)`，内部
`_unify_sample(inference=True)` 直接产出 B=1 的 `BatchVLAData`，`input_ids` 只含 text（17 token），
bbox/goal 靠自回归生成。`serve.py` 的 `--batch-size` 是**请求级攒批**，不是把多条拼进一次前向。

### 5.12 训练前向 vs 推理前向

| 维度 | 训练 `forward` | 推理 `predict/generate` |
| --- | --- | --- |
| token 来源 | 真实标签一次性喂入（teacher forcing） | 只喂 text/proprio，bbox/goal/eos 由模型生成 |
| 梯度 | 开 | `no_grad` + `autocast(bf16)` |
| 损失 | `CE(bbox+goal+eos 15 个位置) + MSE(flow)` | 无 |
| LLM 前向次数 | **1** | **16** |
| action expert 前向次数 | **1** | **10** |
| KV cache 用途 | 仅给 action expert 做前缀 | 复用 10 次去噪 |

### 5.13 后处理：从归一化动作到可执行指令

`serve.py:81-85`：

1. **夹爪三值化**：`<−0.5 → −1`、`>0.5 → 1`、其余 `0`——中间态被抹平成"保持不动"；
2. **时间插值**：`interpolate_delta_actions(action, 3)`，4 步 ×3 = **12 步**；平移按 `1/n` 均分，
   旋转走 `euler2axangle → 角度÷n → axangle2euler`（`serve.py:34-48`），夹爪只在最后一步生效。

---

## 6. 结论

| 目标 | 结论 | 依据 |
| --- | --- | --- |
| 模块与参数 | ✅ 5 模块、3156.13 M、可训练 2425.22 M，与历史日志一致 | §5.2 |
| 推理数据流 | ✅ 10 个阶段，每步形状可查、可指到代码行 | §5.8 |
| bbox/goal 的用途 | ✅ 会推理、会进 KV cache 影响动作、对外只进 `debug` 不参与控制 | §5.9 |
| CoT 的应用机制 | ✅ 生成 → 重组 → 注意力三段链路，且确认不存在显式算术耦合 | §5.10 |
| batch 构成 | ✅ 11 个键的完整清单；3 个空键、1 个死参数；损失 = CE(15 位置) + FM | §5.11 |

补充判断：

1. **参数量的大头不在动作头**：LLM 占 59.9%，视觉塔占 23.2% 但完全冻结，动作专家只有 15.6%。
2. **CoT 只监督 15 个 token**（bbox 8 + goal 6 + eos 1），文本与 proprio 都是 IGNORE——
   模型没被训练成"会解释"，它只是被要求"先指出框和位姿，再给动作"。
3. **视觉 token 占序列 92%**（512/558），是 200 ms 级延迟的主要来源：LLM 每步都要对 512 个
   视觉 K/V 做注意力。

---

## 7. 问题、风险与未覆盖项

**已确认的不一致**

- **推理端 proprio 采样时刻比训练早 0.1 s**：训练是 `(−0.3, 0.0)`，`serve.py:63` 的
  `frame_indices` 实际得到 `[-4, -1]` 即 `(−0.4, −0.1)`。复现时被"4 帧 proprio 完全相同"掩盖。
- **夹爪被三值量化**（`serve.py:83`），而训练目标是连续值 `2w/0.08−1`，中间态被丢弃。
- **bbox 输出在 224 空间**，与请求图的 256 不一致，见 §5.9 坑 1。

**未覆盖 / 未验证**

- 本次**未跑推理**：405 ms / 197 ms / 6.9 GB 均引自历史复现记录。
- `flow_matching` 模式在 `generate` 里是 `NotImplementedError`（`assembled_vla.py:693-696`），只有训练路径。
- `attn_implementation=flash_attention_2` 时走普通 causal mask（非 block mask），**该分支未测**，
  可能与 sdpa 结果不等价。
- 未做逐层激活的数值校验，也未拆解 `--compile` 具体编译了哪些子图。
- 未量化"bbox/goal 对动作的实际影响幅度"（要拿掉它们做消融，需要能改推理代码）。

---

## 8. 后续工作

| 优先级 | 事项 | 验证方式 |
| --- | --- | --- |
| P1 | 量化 bbox/goal 对动作的贡献 | 固定种子，对比"正常生成"与"喂随机 bbox/goal"的动作差异 |
| P1 | 核实推理端 proprio 0.1 s 偏差的影响 | 造 proprio 缓变输入，比 `[-4,-1]` 与 `[-3,-1]` 的输出 |
| P2 | 验证 `flash_attention_2` 分支与 sdpa 等价 | 同输入比较 bbox/goal/action，要求 IoU>0.99 |
| P2 | 实测并拆解各阶段耗时 | 在三个模块前后插 `torch.cuda.synchronize` 打点 |
| P3 | 移除 action expert 的死 embedding/lm_head | 删除后严格加载，确认无缺失 key |

---

## 9. 附录

### 9.1 代码位置索引

| 内容 | 位置 |
| --- | --- |
| prompt 模板 / CoT 模式定义 | `vla_network/model/vla/assembled_vla.py:34`、`:104-116` |
| block-causal 掩码 | `vla_network/model/vla/assembled_vla.py:37-47` |
| action expert 构造 | `vla_network/model/vla/assembled_vla.py:251-259` |
| 训练前向 | `vla_network/model/vla/assembled_vla.py:480-590` |
| 推理入口 `predict`（bbox/goal 反归一化） | `vla_network/model/vla/assembled_vla.py:593-633` |
| 自回归生成 + KV cache | `vla_network/model/vla/assembled_vla.py:779-837` |
| flow matching 去噪 | `vla_network/model/vla/assembled_vla.py:740-777` |
| flow matching 定义 | `vla_network/model/common/flow_matching.py:54-141` |
| 视觉双塔 | `vla_network/model/backbone_2d/dinosiglip_vit.py:33-85` |
| 投影层 | `vla_network/model/common/projector.py:6-17` |
| 均匀量化 tokenizer | `vla_network/utils/tokenizer.py:12-23` |
| 服务端后处理与 debug 组装 | `vla_network/scripts/serve.py:34-96` |
| KV cache 生成循环 | `vla_network/model/backbone_llm/__init__.py:121-194` |

### 9.2 变更记录

| 日期 | 变更 |
| --- | --- |
| 2026-12-12 | 初版 |
| 2026-12-12 | 按可读性重写：加入全局视图与 token 序列图、新增 §5.9「bbox 与 goal 怎么用」（原文档未展开）、统一术语、补模式对比表。结论无变化 |
| 2026-12-12 | 新增 §5.10「CoT token 如何作用于动作」：生成→重组→注意力三段机制、注意力细节、无显式算术的边界、曝光偏差；原 §5.10/§5.11 顺延为 §5.11/§5.12 |
| 2026-12-12 | 新增 §5.11「一个 batch 里有什么」：11 个键的形状与用途、空键与死参数、推理侧不走 collate；原 §5.11/§5.12 顺延为 §5.12/§5.13 |

### 9.3 参考链接

- GraspVLA 论文：<https://arxiv.org/abs/2505.03233>（访问日期 2026-12-12）
- 权重主页：<https://huggingface.co/vegebirrd/GraspVLA>（访问日期 2026-12-12）

### 9.4 相关报告

- 数据集分析：[`syngrasp-1b-dataset-analysis_2026-12-12.md`](syngrasp-1b-dataset-analysis_2026-12-12.md)
- 复现报告：[`../reproduction/REPRODUCTION_REPORT.md`](../reproduction/REPRODUCTION_REPORT.md)
