# GraspVLA 复现报告

> 📁 本文档已归档到 `docs/reproduction/`；正文所有 `./vla_network/scripts/...` 命令默认
> 从仓库根目录 `GraspVLA/` 执行。复现脚本与分析工具分别位于
> `vla_network/scripts/` 与 `vla_network/tools/`。

| 项目 | 内容 |
| --- | --- |
| 仓库 | [PKU-EPIC/GraspVLA](https://github.com/PKU-EPIC/GraspVLA)（`main` @ `6acd035`） |
| 复现分支 | `dev/alex` @ `8a2935c` |
| 复现日期 | 2026-12-11 |
| 硬件 | 单卡 NVIDIA RTX 4090（46 GB），16 vCPU / 117 GB RAM |
| 软件 | Python 3.12.15、torch 2.7.1+cu126、transformers 4.57.0、lerobot 0.4.2 |
| 结论 | 推理（模型服务）与训练（单卡冒烟）均复现成功；bbox 预测与官方录制结果达到逐坐标级一致（IoU 0.89）；发现并修复 1 个阻塞训练的 bug |

---

## 1. 摘要

本次在单张 RTX 4090 上完整跑通了 GraspVLA 的三条主链路：**模型服务（Serve）**、
**离线验证（Offline Test）**、**训练（Train）**，并用仓库自带的「真实录制请求/响应」
(`visualization/trial-20250507120350_data.npy`，任务 `pick up pen`) 做了定量对齐。

关键数字：

| 环节 | 指标 | 本次实测 | 仓库 README 声称 |
| --- | --- | --- | --- |
| 服务启动 | 加载到 `start serving` | 32–44 s | — |
| 推理延迟 | 单请求（batch=1，无 compile） | **405 ms**（n=10，382–446） | L40s ≈ 500 ms |
| 推理延迟 | 单请求（`--compile`） | **197 ms**（n=5，189–205），启动 +170 s | L40s ≈ 200 ms，启动 +3 min |
| 显存 | 服务常驻 | **6.9 GB** | ≈ 9 GB |
| 预测一致性 | COT bbox vs 官方录制 | **IoU 0.939 / 0.840（均值 0.890）**，16 个坐标 12 个逐位相同 | — |
| 训练 | 参数量 | 3156 M（可训练 2425 M） | — |
| 训练 | 从零 10 步 | loss **20.63**，19.3 s，2.0 it/s | — |
| 训练 | 从发布权重 10 步 | loss **6.10**，23.6 s，1.77 it/s | — |
| 可部署性 | 训练产物 → `VLAAgent` | 1043 个 key 与发布权重逐名一致，严格加载通过 | — |

一句话结论：**代码可复现，发布权重可服务，训练框架可跑，且我们得到的视觉定位结果与
官方录制仅差 1–3 个量化格（≈1–3 px）**。

---

## 2. 复现范围

仓库包含三类入口，本次全部覆盖：

| 入口 | 文件 | 本次覆盖 |
| --- | --- | --- |
| 模型服务 | `vla_network/scripts/serve.py` | ✅ 起服务、warmup、压测、`--compile` |
| 离线验证 | `vla_network/scripts/offline_test.py` | ✅ mock 请求 + 录制请求 |
| 训练 | `vla_network/scripts/train_vla.py` | ✅ 单卡 10 步（从零 / 从发布权重） |
| 数据管线 | `dataset/lerobot_dataset.py`、`utils/dataset_utils.py` | ✅ 读真实 SynGrasp-1B shard |
| 预处理/归一化 | `preprocessor/preprocess.py` | ✅ 复用官方统计量、重新统计两种路径 |

未覆盖：8 卡 / 多机 FSDP 全量训练（200k 步）、LIBERO 仿真评测与真机部署（依赖仓库外
的 playground / controller 项目）。

---

## 3. 环境

```bash
./vla_network/scripts/setup_env.sh        # uv sync --locked + flash-attn
```

锁定版本（`uv.lock`）实测可用：

| 组件 | 版本 |
| --- | --- |
| Python | 3.12.15 |
| PyTorch | 2.7.1+cu126（CUDA 可用，算力 sm89） |
| transformers | 4.57.0 |
| lerobot | 0.4.2 |
| timm | 1.0.15 |
| flash-attn | 2.8.0.post2（可选，配置走 sdpa） |
| numpy / pydantic / pyzmq / pillow | 1.26.4 / 2.12.5 / 26.3.0 / 12.0.0 |

驱动 595.104.02（CUDA 13.2），向下兼容 cu126 运行时。

安装过程中遇到并解决的三个环境问题：

1. **PyPI 镜像并发 403**：`pyproject.toml` 指定的清华镜像在 uv 并发拉包时返回 403
   （同 URL 单线程 curl 为 200）→ 改用 `--default-index https://mirrors.aliyun.com/pypi/simple/`。
2. **flash-attn 的 wheel 托管在 github.com（不可达）**：uv 即使 `--no-install-package`
   也会先取该 URL 的 metadata → 通过 GitHub 镜像把 wheel 预下到本地，临时从
   `pyproject.toml` 摘掉该依赖完成 `uv sync`，再 `uv pip install --no-deps <wheel>` 装回，
   最后恢复 `pyproject.toml` / `uv.lock`（仓库这两个文件保持零改动）。
3. **视觉塔权重**：`DinoSigLIPViTBackbone` 构造时 `timm.create_model(pretrained=True)` 会拉
   `timm/vit_large_patch14_reg4_dinov2.lvd142m`（1.2 GB）和
   `timm/vit_so400m_patch14_siglip_224.v2_webli`（1.6 GB）→ 设置
   `HF_ENDPOINT=https://hf-mirror.com` 后可下载。

---

## 4. 权重与数据

### 4.1 存储布局

体积大的权重与数据放在 `/mnt/data`（20 T CPFS），仓库内 `storage` 为软链接，
因此仓库所有命令里的 `storage/...` 相对路径仍然可用；也可以用
`export VLA_STORAGE_PATH=/mnt/data/graspvla` 显式指定。

```text
/root/workspace/GraspVLA/storage -> /mnt/data/graspvla
/mnt/data/graspvla/
├── ckpt/
│   ├── exp/graspvla/
│   │   ├── config.json
│   │   ├── preprocessor.npz                      # 7,517 B（pickle，不是 npz）
│   │   └── checkpoint-0/model.safetensors        # 12,624,643,076 B
│   └── pretrained/internlm/internlm2-1_8b/       # InternLM2-1.8B 权重 + tokenizer
├── data/SynGrasp-1B-mini/                        # 2 个 SynGrasp-1B shard（1.5 GB）
├── vendor/flash_attn-2.8.0.post2+cu12torch2.7...whl
└── hf_home/                                      # HF 缓存：DINOv2 + SigLIP 视觉塔（2.8 GB）
                                                  # ~/.cache/huggingface -> 这里
```

搬迁后用 `cmp` 对两个最大权重做了全字节校验（GraspVLA ckpt、InternLM），
34 个文件的大小清单与源端完全一致。

### 4.2 权重清单

| 权重 | 大小 | 作用 |
| --- | --- | --- |
| `checkpoint-0/model.safetensors` | 12.6 GB | GraspVLA 发布权重；FP32，1043 个张量（`backbone_2d` 685 / `action_expert` 171 / `llm` 171 / `flow_module` 10 / `projector` 6），加载后转 bf16 ≈ 6.3 GB |
| `internlm2-1_8b/pytorch_model.bin` | 3.8 GB | 语言主干；`LLMBackbone` 先加载它，再被上面的 ckpt 覆盖。本地存在时优先本地加载 |
| HF hub `.../vit_large_patch14_reg4_dinov2.lvd142m` | 1.2 GB | DINOv2-L 视觉塔（timm 预训练） |
| `hf_hub .../vit_so400m_patch14_siglip_224.v2_webli` | 1.6 GB | SigLIP-SO400M 视觉塔（timm 预训练） |

> HF 仓库里 checkpoint 放在 `checkpoint/model.safetensors`（无步数），而复现流程约定
> `<exp>/checkpoint-<step>/model.safetensors`，因此下载后按 `checkpoint-0/` 摆放。

### 4.3 数据集清单

| 数据 | 大小 | 内容 |
| --- | --- | --- |
| `data/SynGrasp-1B-mini/`（2 个 shard） | 1.5 GB | `front-side-290cat-500w_lerobot/<uuid>/{data,meta,videos}`，单 shard 元信息：`total_episodes=1450`、`total_frames=120158`、`fps=10`、`total_tasks=269` |

字段与 `LeRobotFrankaDataset` 的期望完全对应：`observation.rgbs.{front,side}`（256² 视频）、
`observation.object_bboxes.{front,side}`（8 物体 × 4）、`observation.state.eef_pose.eef`（7）、
`action.eef_pose.eef`（7）、`observation.state`/`action`（8 维含夹爪宽度）、
`episode.{embodiment,valid,success,extra_info}`、`action.subtask_id`。
`load_raw()` 单样本 0.1–0.2 s（PyAV 按时间戳解码两路视频）。全量数据集 4.9 TB / 1256 shard，
本次只取 2 个 shard 做训练冒烟。

---

## 5. 推理复现

### 5.1 启动与延迟

```bash
PORT=6666 ./vla_network/scripts/run_server.sh            # 或按 README 直接 uv run ... serve.py
```

日志时间线（无 `--compile`）：

```text
 9.8 s  Loading LLM weights from local path .../internlm2-1_8b
30.1 s  Initialized VLA model
32.4 s  Model loaded
32.4 s  warming up...           (10 次前向，预热后 ~2.5 it/s)
35.3 s  start serving
```

| 配置 | 单请求端到端（含 ZMQ 往返） | 启动 | 显存 |
| --- | --- | --- | --- |
| 默认 | **405 ms**（n=10，min 382 / max 446） | 35 s | 6.9 GB |
| `--compile` | **197 ms**（n=5，min 189 / max 205） | 204 s | 7.0 GB |

`torch.compile(dynamic=True)` 的提速与 README 描述一致（≈2×，代价是 +3 min 启动）。
编译只改变速度：两种配置下 bbox 输出一致；仅 goal 出现过 1 个量化格（0.7986 → 0.7747）的
差异，属于 argmax 临界处的数值噪声。

> 实测提示：以上数字都在**独占 GPU**时测得。同一张卡上同时跑两个 server 实例会互相拖慢
> （单实例 405 ms → 双实例 614 ms）；若卡上还有别的训练任务（本次复现期间另有一个
> IsaacLab 训练占用 7.4 GB 显存），同一份代码的延迟会升到 ~540 ms、且波动变大，
> 比对数值时要注意先确认 GPU 是否空闲（`nvidia-smi --query-compute-apps`）。

### 5.2 确定性

COT 部分（bbox、goal）由 argmax 解码，重复请求 bbox 抖动 **0.0 px**；动作由 flow matching
从 `torch.randn` 去噪，天然不可逐位复现，属于设计行为。

---

## 6. 与官方录制结果的数值比对

```bash
PORT=6666 ./vla_network/scripts/run_offline_test.sh
# -> vla_network/tools/out/{offline_comparison.png, reference_bbox_compare.png, reference_report.json}
```

### 6.1 bbox（COT 视觉定位）

| 相机 | 本次预测 | 官方录制（配对后） | IoU | 最大误差 |
| --- | --- | --- | --- | --- |
| side（模型 key `left`） | 78.62, 161.19, 120.78, 194.57 | 77.74, 161.19, 119.03, 194.57 | **0.939** | 1.76 px |
| front（模型 key `right`） | 145.38, 136.60, 177.00, 157.68 | 145.38, 138.35, 174.37, 157.68 | **0.840** | 2.64 px |

16 个坐标中 **12 个逐位相同**，其余各差 1–3 个量化格（256 bin，在 224 px 空间里 1 格 ≈ 0.88 px）。
两路相机都把「笔」框住（见 `vla_network/tools/out/reference_bbox_compare.png`）。

### 6.2 比对时发现的两个「坑」（不是模型问题）

1. **bbox 列表顺序相反**：官方录制（2025-05-07）是 `[front, side]`，而当前 `serve.py` 按
   `image_keys=["left","right"]` 输出 `[side, front]`。按同下标直接比，两个 IoU 都是 **0.0**
   （框落在不同物体上），必须交换配对才能得到上表结果。`offline_test.py::visualize_response`
   假设的是 `[side, front]`，所以它渲染录制那半边时会把框画错位置。
2. **bbox 坐标在 224 空间**：`predict()` 用预处理后的 `image_size=224` 反算 bbox，而请求图是
   256，画图需要 256/224 ≈ 1.143 的缩放；`offline_test.py` 未做缩放，框会整体偏左上
   （最多约 32 px）。本报告的对比图做了缩放。

### 6.3 goal（抓取位姿）

| 分量 | 本次 | 录制 | 绝对误差 |
| --- | --- | --- | --- |
| x | 0.4087 | 0.4828 | 0.074 |
| y | −0.0530 | 0.1648 | 0.218 |
| z | −0.0277 | 0.0054 | 0.033 |
| roll | −3.1287 | −3.1274 | **0.0012** |
| pitch | 0.0109 | −0.0036 | 0.015 |
| yaw | 0.7986 | 2.2211 | **1.422** |

roll 一致到 0.001 rad（同一条量化网格），yaw 差 59 个 token（yaw 量程 6.10 rad / 256 ≈ 0.024 rad/token）。
goal 在 bbox + proprio 之后自回归生成，而 bbox 已基本对齐、proprio 四帧完全相同
（录制请求里 4 帧 proprio 完全一致，所以 `frame_indices` 的取帧策略对该样本不敏感），
因此判定为**录制早于发布权重**的版本差异，而非流程问题。

### 6.4 动作

本次 `dt=0.3` → `interpolate_delta_actions(action, 3)` → **12 步**；录制响应是 **8 步**
（对应旧配置 `dt=0.2`）。加上去噪初值随机，动作只做定性比较（首步前 6 维量级一致，均 1e-2 量级）。

---

## 7. 训练复现

```bash
./vla_network/scripts/prepare_mini_dataset.sh              # 2 个真 shard（1.5 GB）
STEPS=10 ./vla_network/scripts/run_train_smoke.sh          # 从零
CKPT=1 STEPS=10 ./vla_network/scripts/run_train_smoke.sh   # 从发布权重继续
```

单卡配置：`device_bs=2 / global_bs=2 / num_workers=0 / --fsdp ""`，其余超参与 README 的
8 卡示例一致（`cot_flow_matching`、`action_expert=1`、`dinosiglip`、`dt=0.3`、`proprio_steps=2`、
`action_steps=4`、`max_*_dim=7/7/6`、`grad_ckpt=1`）。

| 运行 | 10 步耗时 | loss | grad_norm | 吞吐 |
| --- | --- | --- | --- | --- |
| 从零初始化 | 19.3 s | **20.63** | 102.0 | 2.0 it/s |
| 从发布权重（`--ckpt` + `--reuse_preprocessor 1`） | 23.6 s | **6.10** | 24.25 | 1.77 it/s |

从发布权重起点 loss 显著更低，说明权重加载与数据/归一化链路对得上。

**产物 → 部署**：训练产出 `checkpoint-<step>/model.safetensors`（bf16，6.3 GB）与
`optimizer.pt`（8.9 GB）。把该 `model.safetensors` 交给 `VLAAgent` 可**严格加载**
（1043 个 key 与发布权重逐名一一对应，无缺失/多余），证明训练与部署的权重格式闭环。

---

## 8. 代码改动与问题清单

### 8.1 唯一代码改动（`vla_network/model/vla/assembled_vla.py`）

新增两个方法：

```python
def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None): ...
def gradient_checkpointing_disable(self): ...
```

原因：README 的训练命令带 `--grad_ckpt 1`，`transformers.Trainer` 会对被包装的模型调用
`gradient_checkpointing_enable(...)`，而 `AssembledVLA` 只是 `nn.Module`（只有内层
`LLMBackbone` 实现了该方法），于是训练在第一步即失败：

```text
AttributeError: 'AssembledVLA' object has no attribute 'gradient_checkpointing_enable'
```

修复方式是把调用转发给 LLM 主干与 action expert。修复后会出现
`use_cache=True is incompatible with gradient checkpointing` 的提示，属正常行为。

### 8.2 其他会卡住复现、但不改代码的点

| 现象 | 说明 / 规避 |
| --- | --- |
| `wandb.errors.errors.UsageError: api_key not configured` | `exp_name != "debug"` 时 `report_to="wandb"`；用 `WANDB_MODE=offline` 或 `--exp_name debug` |
| `unrecognized arguments: --eval_each` | README 训练示例里的 `--eval_each` 并不是 `train_vla.py` 的 CLI 参数（只存在于 config） |
| 小步数训练也会写 ~15 GB 磁盘 | transformers 在训练结束时仍会保存一次 checkpoint（`model.safetensors` 6.3 GB + `optimizer.pt` 8.9 GB），即使 `--save_step` 远大于 `--max_steps` |
| `pred=flow_matching` 无法服务 | `predict()` / serve 中为 `NotImplementedError`（README 已注明） |
| bbox 顺序 / 坐标空间 | 见 6.2；本次在 `vla_network/tools/compare_with_reference.py` 内做自适应，不修改仓库行为 |

---

## 9. 结论与后续工作

**结论**

1. 环境、权重、数据、服务、训练五条链路全部在单卡 4090 上跑通；
2. 推理性能与 README 描述一致（405 ms，编译后 197 ms；显存 6.9 GB）；
3. COT 视觉定位与官方录制达到 IoU 0.89 / 12 of 16 坐标逐位一致，可认为复现成功；
4. 唯一阻塞性的代码 bug（gradient checkpointing 接口缺失）已修复并提交。

**后续可做**

1. 用 8 卡 + 全量 SynGrasp-1B 复现 200k 步训练曲线（本次只有 10 步冒烟）；
2. 单卡验证 `--fsdp full_shard` 路径（本次为省内存用 `--fsdp ""`）；
3. 追查录制响应与当前权重在 goal yaw 上的差异（需要 2025-05 的旧 checkpoint 才能定论）；
4. 用 LIBERO / 真机接口做闭环评测（仓库外项目）。

---

## 附录 A：一键复现

```bash
./vla_network/scripts/setup_env.sh                  # 环境（python3.12 + uv.lock + flash-attn）
./vla_network/scripts/prepare_assets.sh             # 12.6 GB ckpt + InternLM2-1.8B
PORT=6666 ./vla_network/scripts/run_server.sh &     # 等日志出现 "start serving"
PORT=6666 ./vla_network/scripts/run_offline_test.sh # offline_test + 与官方录制逐项比对
./vla_network/scripts/prepare_mini_dataset.sh       # 2 个 SynGrasp-1B shard
./vla_network/scripts/run_train_smoke.sh            # 单卡 10 步训练
```

## 附录 B：证据文件

| 文件 | 内容 |
| --- | --- |
| `vla_network/tools/out/reference_report.json` | 延迟、bbox 逐相机 IoU/误差、goal 对比、动作步数 |
| `vla_network/tools/out/reference_bbox_compare.png` | 缩放与顺序修正后的框对比（绿=本次，红=官方录制） |
| `vla_network/tools/out/offline_comparison.png` | `offline_test.py` 原版输出（保留原始行为作为对照） |
| `vla_network/tools/out/offline_mock.png` | mock 请求（白色圆）的结果 |
| [`README.md`](./README.md) | 操作手册：安装、下载、运行、排查 |

## 附录 C：环境快照

```text
GPU        : NVIDIA GeForce RTX 4090, 46068 MiB, driver 595.104.02 (CUDA 13.2)
torch      : 2.7.1+cu126 (sm89)
transformers: 4.57.0
lerobot    : 0.4.2
timm       : 1.0.15
flash-attn : 2.8.0.post2
numpy      : 1.26.4      pydantic: 2.12.5
python     : 3.12.15      pyzmq   : 26.3.0      pillow: 12.0.0
参数       : 3156.129 M total / 2425.218 M trainable
```
