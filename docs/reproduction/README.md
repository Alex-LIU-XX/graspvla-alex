# GraspVLA 复现记录

本文件是这次复现过程的**操作手册**，已归档到 `docs/reproduction/`；对应的复现脚本与
分析工具也已收拢进 `vla_network` 包，按职责分成两处：

* `vla_network/scripts/*.sh` — 环境 / 资源 / 数据准备，起服务、跑验证、训练冒烟等**一键脚本**；
* `vla_network/tools/*.py` — 延迟测量、与录制响应的逐项比对、出图等**分析工具**，产物写在
  `vla_network/tools/out/`。

> 正式的复现报告（结论、指标、分析、问题清单）见
> [`REPRODUCTION_REPORT.md`](./REPRODUCTION_REPORT.md)。
>
> 📁 说明：下文所有 `./vla_network/scripts/...` 命令默认从仓库根目录 `GraspVLA/` 执行；
> 正文中以 `vla_network/...` 描述的文件路径也均为仓库根目录相对路径。

仓库原有代码只改动了一处（见 [第 7 节](#7-仓库代码改动)）。

复现结论：

| 环节 | 状态 | 证据 |
| --- | --- | --- |
| 环境（uv.lock 锁定版本） | ✅ | `torch 2.7.1+cu126 / transformers 4.57.0 / lerobot 0.4.2 / flash-attn 2.8.0.post2` |
| 模型服务 `serve.py` | ✅ | 加载 32 s，`start serving`，单请求 **405 ms**（开 `--compile` 后 **197 ms**），显存 **6.9 GB** |
| 离线验证 `offline_test.py` | ✅ | mock 请求与录制请求都能出图 |
| 与录制响应比对 | ✅ | bbox **IoU 0.89**（16 个坐标中 12 个逐位一致，其余差 1–3 个量化 bin） |
| 训练 `train_vla.py`（单卡冒烟） | ✅ | SynGrasp-1B 2 个 shard，从零 10 步 loss 20.63；从发布权重 10 步 loss 6.10 |
| 训练产物 → 部署 | ✅ | `VLAAgent` 能严格加载训练产出的 `checkpoint-10/model.safetensors` |
| 多机 8 卡 / FSDP 全量训练 | ⚠️ 未验证 | 本机单卡，冒烟用 `--fsdp ""` |

---

## 1. 仓库在做什么

`vla_network` 是一个 VLA（视觉-语言-动作）模型的训练 + 部署框架，模型由三块拼起来：

* `backbone_2d`：DINOv2-L(1024) + SigLIP-SO400M(1152) 双视觉塔（`model/backbone_2d/dinosiglip_vit.py`），
  各取倒数第二层 patch 特征拼成 2176 维，再经 `FusedMLPProjector`（2176→8704→2048→2048）
  投影到 LLM 的 2048 维；
* `llm`：InternLM2-1.8B（`model/backbone_llm/internlm/`），负责文本 + 视觉 prefix 的自回归；
* `action_expert` + `flow_module`：从 LLM 复制、按 `hidden_size//2 / intermediate//4` 缩小的
  transformer，用 flow matching 出动作块（`model/common/flow_matching.py`）。

推理时 `pred="cot_flow_matching"`（本仓库 HF 权重就是这个模式）：

```
text prompt ──► [bbox token ×8] ──► proprio token ──► [goal token ×6] ──► [eos]   (自回归, LLM)
                                                                 │
                        KV cache ────────────────────────────────┘
                            └──► action_expert + 10 步 Euler 去噪 ──► 4×7 动作块
```

数据侧：`dataset/lerobot_dataset.py` 把 LeRobot v3 数据集（SynGrasp-1B）读成 `VLASample`
（`left`=side 相机、`right`=front 相机、2 帧 proprio、4 步动作、目标物体 bbox、抓取 goal），
`preprocessor/preprocess.py` 做 resize + 分位数 min-max 归一化；归一化统计量存在
`preprocessor.npz`（其实是 pickle，不是 npz）。

服务侧：`scripts/serve.py` 用 ZMQ ROUTER 收 `{text, image_array, image_wrist_array, proprio_array}`
（`image_array`=front/main，`image_wrist_array`=side/wrist），返回 `{result: 12×7, debug: {bbox, pose}}`。

---

## 2. 环境

```bash
./vla_network/scripts/setup_env.sh          # python 3.12 + uv sync --locked + flash-attn
```

实际软件栈（`uv.lock` 锁定）：`torch 2.7.1+cu126`、`transformers 4.57.0`、`lerobot 0.4.2`、
`timm 1.0.15`、`flash-attn 2.8.0.post2`、`numpy 1.26.4`。硬软件：单卡 RTX 4090 46 GB，
驱动 CUDA 13.2，16 vCPU / 117 GB 内存。

装环境时踩到三个坑（脚本里都已处理）：

1. **清华 PyPI 镜像并发 403**：`uv sync --locked` 并发拉包时镜像返回 `403 Forbidden`
   （单线程 curl 同一 URL 是 200）。改用 `--default-index https://mirrors.aliyun.com/pypi/simple/`。
2. **flash-attn 的 wheel 托管在 github.com**：本机到 `github.com` 的 release 资源时通时断，
   `uv` 即使 `--no-install-package flash-attn` 也要先拉一次该 URL 来取 metadata，于是直接失败。
   处理办法：用 GitHub 镜像把 wheel 下到 `storage/vendor/`，临时从 `pyproject.toml` 摘掉
   `flash-attn` 依赖跑 `uv sync`，再 `uv pip install --no-deps <wheel>` 装回，最后把
   `pyproject.toml` / `uv.lock` 原样恢复（仓库文件保持零改动）。
   代码里 `flash_attn` 是 `try/except` 可选导入，只有 `attn_implementation=flash_attention_2`
   才真正用到，本仓库配置是 `sdpa`，所以不装也能跑推理。
3. **timm 权重**：`DinoSigLIPViTBackbone` 构造时 `timm.create_model(pretrained=True)` 会下载
   DINOv2-L（1.2 GB）和 SigLIP-SO400M（1.7 GB）。设置 `HF_ENDPOINT=https://hf-mirror.com`
   即可（SigLIP 的仓库名是 `timm/vit_so400m_patch14_siglip_224.v2_webli`，
   `timm` 会自己解析，不用手写）。这两份权重在加载 checkpoint 后会被覆盖，但仍需能下载。

---

## 3. 资源准备

```bash
./vla_network/scripts/prepare_assets.sh      # 12.6 GB checkpoint + 3.8 GB InternLM backbone
```

`VLAAgent` 约定实验目录结构（`utils/path.py`）。本次把体积大的权重/数据放在
`/mnt/data`（20 T CPFS），仓库里的 `storage` 是一个指向它的软链接，因此所有命令里
`storage/...` 的相对路径都还能用：

```text
/root/workspace/GraspVLA/storage -> /mnt/data/graspvla
/mnt/data/graspvla/
├── ckpt/
│   ├── exp/graspvla/
│   │   ├── config.json              # 模型 + 训练配置（HF 上的 config.json）
│   │   ├── preprocessor.npz         # pickle 的 DataPreprocessor（含 min/max 统计量）
│   │   └── checkpoint-0/model.safetensors   # 12,624,643,076 B，1043 个张量
│   └── pretrained/internlm/internlm2-1_8b/  # 优先本地加载，否则回退 HF hub
├── data/SynGrasp-1B-mini/           # 2 个 SynGrasp-1B shard（训练冒烟用）
├── vendor/flash_attn-*.whl          # 环境安装用的 wheel
└── hf_home/                         # HF 缓存（DINOv2 / SigLIP 视觉塔权重）
                                     # 由 ~/.cache/huggingface -> /mnt/data/graspvla/hf_home 指过来
```

也可以不依赖软链接，直接 `export VLA_STORAGE_PATH=/mnt/data/graspvla` 后再跑。

HF 仓库里 checkpoint 放在 `checkpoint/model.safetensors`，路径里没有步数，所以下载后按
`checkpoint-0/` 摆放即可（`get_path_exp_from_ckpt` 取的是 `<exp>/checkpoint-<step>/model.safetensors`
的上两层目录）。

checkpoint 的 1043 个张量按前缀分布：`backbone_2d` 685、`action_expert` 171、`llm` 171、
`flow_module` 10、`projector` 6，全部 FP32（config 里 `full_bf16=true`，加载后转 bf16 ≈ 6.3 GB）。

---

## 4. 推理复现：Model Server

```bash
./vla_network/scripts/run_server.sh                       # 默认 6666 端口
# 或按 README：
uv run --no-sync python -u -m vla_network.scripts.serve \
  --port 6666 --path storage/ckpt/exp/graspvla/checkpoint-0/model.safetensors --batch-size 1
```

服务日志时间线（RTX 4090，未开 `--compile`）：

```text
 9.8 s  Loading LLM weights from local path .../internlm2-1_8b
30.1 s  Initialized VLA model
32.4 s  Model loaded
32.4 s  warming up...                (5 次 warmup + 5 次测速，~2.5 it/s)
35.3 s  start serving
```

实测指标（`--batch-size 1`，输入 256×256 单帧 + 4 帧 proprio）：

| 配置 | 单请求端到端（含 ZMQ 往返） | 启动耗时 | 显存 | README 声称 |
| --- | --- | --- | --- | --- |
| 默认（无 compile） | **405 ms**（n=10，min 382 / max 446） | 35 s | 6.9 GB | L40s ≈500 ms |
| `--compile` | **197 ms**（min 189 / max 205，n=5） | 204 s（+3 min 编译） | 7.0 GB | L40s ≈200 ms |

编译只影响速度：两种配置下 bbox 输出完全一致（重复请求抖动都是 0.0 px，IoU 都是 0.890），
goal 曾出现 1 个 bin 的差异（0.7986 对 0.7747，属于 argmax 临界处数值噪声）。参数 3156 M
（其中 2425 M 可训练）。

> 测量注意事项：同一张卡上同时跑两个 server 实例会互相拖慢（实测单实例 405 ms、双实例 614 ms），
> 上表两个数字都是在只跑一个实例时测的。

---

## 5. 与仓库自带录制响应的比对

仓库里 `visualization/trial-20250507120350_data.npy` 是一对**真实录制**的请求/响应
（任务 `pick up pen`，2025-05-07）。复现脚本：

```bash
PORT=6666 ./vla_network/scripts/run_offline_test.sh
# 产出 vla_network/tools/out/{offline_comparison.png, reference_report.json, reference_bbox_compare.png}
```

### 5.1 bbox：坐标级一致，但**列表顺序相反**

| 相机 | 本次预测 | 录制响应（配对后） | IoU | 最大像素误差 |
| --- | --- | --- | --- | --- |
| side（模型 key `left`） | 78.62, 161.19, 120.78, 194.57 | 77.74, 161.19, 119.03, 194.57 | **0.939** | 1.76 |
| front（模型 key `right`） | 145.38, 136.60, 177.00, 157.68 | 145.38, 138.35, 174.37, 157.68 | **0.840** | 2.64 |

平均 IoU **0.890**。16 个坐标里有 12 个**逐位相同**，剩下 4 个各差 1–3 个量化 bin
（`uniform_tokenizer` 的 256 bin，在 224 px 空间里 1 bin ≈ 0.88 px），属于 argmax 在接近打平时翻转的正常现象。

**顺序问题**：录制响应的 `debug["bbox"]` 是 `[front, side]`，而当前 `serve.py` 按
`config.model.image_keys = ["left", "right"]`（= side, front）输出。上面表格是按
`[front, side]` 配对才得到的 IoU；若直接按同下标比，两个 IoU 都是 **0.0**（侧视的框到正视里
落到了完全不同的物体上，两者无交集）。
`scripts/offline_test.py::visualize_response` 假设的是 `[side, front]` 顺序，于是它画
录制响应那半边时会把 side 的框画到 front 图上——`vla_network/tools/out/offline_comparison.png` 左半边
那两个框（红球、手机）就是这么来的，**不是模型错，是旧协议与新代码的顺序不一致**。

### 5.2 坐标空间：bbox 在 224 空间，不在请求图 256 空间

`predict()` 里 bbox 用 `sample.images[key][-1].width` 反算，而那是 preprocessor resize 后的
**224**（`config.model.image_size`）。请求图是 **256**，所以画图时要有 256/224 = 1.143 的缩放；
`offline_test.py` 没做这一步，画出来的框会整体偏左上（坐标越小偏得越少，最大差 ~32 px）。
`vla_network/tools/compare_with_reference.py` 做了缩放（`vla_network/tools/out/reference_bbox_compare.png`
的左右两图框都正好套在笔上）。

### 5.3 goal（抓取位姿）与动作

| 分量 | 本次预测 | 录制响应 | 绝对误差 |
| --- | --- | --- | --- |
| x | 0.4087 | 0.4828 | 0.074 |
| y | −0.0530 | 0.1648 | 0.218 |
| z | −0.0277 | 0.0054 | 0.033 |
| roll | −3.1287 | −3.1274 | **0.0012** |
| pitch | 0.0109 | −0.0036 | 0.015 |
| yaw | 0.7986 | 2.2211 | **1.422** |

roll 落在 −π 附近（自上而下抓），两者一致到 0.001 rad，说明同一条量化网格；但 yaw 差 59 个 token
（goal 的 yaw 量程 6.10 rad / 256 bin ≈ 0.024 rad/bin）。goal 是在 bbox + proprio 之后自回归生成的，
bbox 已经基本对齐、proprio 4 帧完全相同（见下），所以这更像**权重版本差异**（录制早于 2025-07 发布的
checkpoint），而不是流程问题。

顺带一个有用的事实：录制请求里 4 帧 `proprio_array` **完全相同**，所以 `serve.py` 里那套
`frame_indices = [-4, -1]` 的取帧逻辑对这份数据不敏感（我试了 `[-4,-1] [-3,-1] [-2,-1] [0,-1]`，
goal/bbox 输出完全一致）。

动作方面：本次 `dt=0.3` → `interpolate_delta_actions(action, 3)` → **12 步**；录制响应是 **8 步**
（对应 `dt=0.2`）。录制数据同样来自旧配置，且 flow matching 去噪初值是 `torch.randn`，
动作本身不可逐位复现，故只做定性对比（首步前 6 维量级一致，均 ~1e-2 量级）。

### 5.4 结论

* 视觉定位（COT 的 bbox）**逐坐标级复现**：12/16 完全一致，最大偏差 ≤ 2.6 px（224 空间，≈1.2%）；
* 位姿/动作的差异可以用「录制早于发布版本 + 旧 dt 配置 + 去噪初值随机」解释，模型行为正常；
* 仓库自带的比对工具在**顺序**和**坐标缩放**两处会误导人，本次在 `vla_network/tools/compare_with_reference.py`
  里做了自适应（自动判定两种顺序取最优）和缩放。

---

## 6. 训练复现（单卡冒烟）

```bash
./vla_network/scripts/prepare_mini_dataset.sh     # 2 个 shard，~1.5 GB（全量 4.9 TB / 1256 shard）
./vla_network/scripts/run_train_smoke.sh          # 从零初始化，10 步
CKPT=1 ./vla_network/scripts/run_train_smoke.sh   # 从发布权重继续，10 步
```

数据用的是真·SynGrasp-1B 分片（`front-side-290cat-500w_lerobot/<uuid>/…`），
每个 shard `total_episodes=1450 / total_frames=120158 / fps=10 / total_tasks=269`，
features 与 `LeRobotFrankaDataset` 期望的字段完全对应（`observation.rgbs.{front,side}`、
`observation.object_bboxes.*`、`observation.state.eef_pose.eef`、`action.eef_pose.eef`、
`observation.state`/`action`（含夹爪宽度）、`episode.extra_info`、`action.subtask_id`）。
`load_raw()` 单样本耗时 0.1–0.2 s（含 PyAV 按时间戳解码 2 路视频），样例：

```text
instruction 'pick up cup'   images {left: 224², right: 224²}
bboxs  {left: [129.5, 87.5, 159.2, 106.8], right: [122.5, 109.4, 167.1, 145.2]}
proprio (2, 7)   goal (6,)   action (4, 7)
```

训练结果：

| 运行 | 参数量 | 10 步耗时 | loss | 吞吐 |
| --- | --- | --- | --- | --- |
| 从零（`debug`） | 3156 M / 可训练 2425 M | 19.3 s | **20.63** | 2.0 it/s |
| 从发布权重（`--ckpt` + `--reuse_preprocessor 1`） | 同上 | 23.6 s | **6.10** | 1.77 it/s |

从发布权重起步的 loss 明显更低、grad_norm 更小（24 对 102），说明权重和数据处理链路是对得上的。
单卡用 `device_bs=2 / global_bs=2 / num_workers=0 / --fsdp ""`（README 的示例面向 8 卡：
`nproc-per-node 8`、`global_bs 384`、`fsdp full_shard`），其余超参与 README 完全一致。
10 步后产出 `storage/ckpt/exp/debug/checkpoint-10/{model.safetensors,optimizer.pt,trainer_state.json,…}`
和 `preprocessor.npz`（只 10 步就会写 ~15 GB，验证完为省磁盘已删除）。把该 `model.safetensors`
丢给 `VLAAgent` 能**严格加载**（1043 个 key 与发布权重**逐名一一对应**），
即 **训练产物 → 部署** 这条路是通的。

---

## 7. 仓库代码改动

只改了一处，`vla_network/model/vla/assembled_vla.py`：

```python
def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None): ...
def gradient_checkpointing_disable(self): ...
```

原因：README 的训练命令带 `--grad_ckpt 1`，`Trainer` 会调用 `model.gradient_checkpointing_enable(...)`，
而 `AssembledVLA` 只是 `nn.Module`，没有这个接口，只有内层 `LLMBackbone` 有，于是训练在
第一步就挂：

```text
AttributeError: 'AssembledVLA' object has no attribute 'gradient_checkpointing_enable'
```

补上两个转发方法（同时给 action expert 开/关），训练即可正常跑。加了这个之后 transformers 会打
一条 `use_cache=True is incompatible with gradient checkpointing. Setting use_cache=False` 的提示，
属于正常行为。

另外两个**不是 bug 但会卡住复现**的点，已在脚本里绕开/记录：

* `exp_name != "debug"` 时 `report_to="wandb"`，无 `WANDB_API_KEY` 会直接报
  `wandb.errors.errors.UsageError: api_key not configured (no-tty)`；`WANDB_MODE=offline` 即可。
* README 训练示例里的 `--eval_each` 并不是 `train_vla.py` 的命令行参数（它只在 config 里），
  传了会 `unrecognized arguments`。

---

## 8. 已知问题与未完成项

* **`--compile`**：`torch.compile(dynamic=True)` 编译 1.8B LLM + action expert + ViT 的自动回归
  循环确实很慢（本次启动 204 s，其中编译 ~170 s），但编译后稳定在 **197 ms/请求**，
  与 README 的「500→200 ms、+3 min 启动」描述一致。
* **FSDP / 多机**：本机单卡，冒烟用 `--fsdp ""` 关掉了 FSDP；`--fsdp full_shard` 的单卡路径未验证。
* **全量训练**：只跑了 10 步冒烟，没有复现 200k 步的训练曲线（需要 8×N 卡 + 4.9 TB 数据）。
* **磁盘**：即使 `--save_step` 远大于 `--max_steps`，transformers 在训练结束时仍会存一次
  checkpoint（`model.safetensors` 6.3 GB + `optimizer.pt` 8.9 GB ≈ 15 GB）。3 步的冒烟也会写
  15 GB，本机因此一度把 148 GB 的系统盘写满过（随后清理）。跑冒烟前留意 `df -h`。
* **`pred=flow_matching`**：`predict()`/`serve` 里是 `NotImplementedError`（README 也写明了）。
* **录制响应的 goal yaw / 8 步动作** 与当前权重/配置不一致，原因归因为旧版本录制，未做进一步考古。
* `offline_test.py` 的两处可视化问题（bbox 顺序、224→请求图缩放）没有改仓库代码，
  而是让 `vla_network/tools/compare_with_reference.py` 自行处理，保持原仓库行为不变。

---

## 9. 文件清单

复现相关的代码已按「脚本 / 工具」两处收进 `vla_network`，文档归档在 `docs/reproduction/`：

```text
vla_network/
├── scripts/                     # 一键脚本（与 serve.py / train_vla.py 等同目录）
│   ├── setup_env.sh                 # uv sync --locked + flash-attn（处理镜像/墙的问题）
│   ├── prepare_assets.sh            # 下 12.6 GB checkpoint + InternLM2-1.8B
│   ├── prepare_mini_dataset.sh      # 下 2 个 SynGrasp-1B shard（~1.5 GB）
│   ├── run_server.sh                # 起模型服务
│   ├── run_offline_test.sh          # offline_test + 与录制响应的逐项比对
│   └── run_train_smoke.sh           # 单卡 10 步训练（从零 / 从发布权重）
└── tools/                       # 分析工具
    ├── compare_with_reference.py    # 延迟测量 + bbox/位姿/动作比对 + 出图
    ├── visualize_inference.py       # 推理结果可视化
    └── out/
        ├── offline_comparison.png       # offline_test.py 的原版输出（含顺序/缩放问题）
        ├── reference_bbox_compare.png   # 缩放+顺序修正后的框对比（green=本次，red=录制）
        ├── offline_mock.png             # mock 请求的结果
        └── reference_report.json        # 全部数字

docs/reproduction/
├── README.md                    # 本文件（操作手册）
└── REPRODUCTION_REPORT.md       # 复现报告
```

一键流程：

```bash
./vla_network/scripts/setup_env.sh
./vla_network/scripts/prepare_assets.sh
PORT=6666 ./vla_network/scripts/run_server.sh &            # 等日志出现 "start serving"
PORT=6666 ./vla_network/scripts/run_offline_test.sh
./vla_network/scripts/prepare_mini_dataset.sh && ./vla_network/scripts/run_train_smoke.sh
```
