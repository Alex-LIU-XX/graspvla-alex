# GraspVLA 文档

文档入口。所有报告与文档的**写作、命名、归档规范**见
[`agent_skill/report-spec/SKILL.md`](agent_skill/report-spec/SKILL.md)。

## 写报告前必读

| 内容 | 位置 | 说明 |
| --- | --- | --- |
| 报告规范 | [`agent_skill/report-spec/SKILL.md`](agent_skill/report-spec/SKILL.md) | 分类目录、日期命名、front matter、必备章节、索引维护、自检清单 |
| 报告模板 | [`agent_skill/report-spec/templates/report-template.md`](agent_skill/report-spec/templates/report-template.md) | 复制到目标路径后替换 `{{…}}` 占位符 |

速记：

1. 报告路径：`docs/<分类>/<slug>_<YYYY-MM-DD>.md`（**日期在后缀**）
2. front matter 必填：`title` / `category` / `date` / `status` / `author`
3. 写完在下方「报告索引」登记一行，按日期倒序；一次性校验可跑
   [SKILL.md §11.1](agent_skill/report-spec/SKILL.md#111-一键校验脚本) 的脚本

## 分类目录

| 目录 | 中文 | 收什么 |
| --- | --- | --- |
| [`reproduction/`](reproduction/) | 复现 | 复现论文/仓库/官方结果，逐项比对与归因 |
| `testing/` | 测试 | 功能、回归、兼容、集成、性能测试结论 |
| `optimization/` | 优化 | 性能 / 显存 / 吞吐 / 成本的前后对比 |
| `smoke/` | 冒烟 | 小规模跑通、联调、最小闭环验证 |
| [`knowledge/`](knowledge/) | 知识 | 原理剖析、调研、方案对比、FAQ |
| `release/` | 发布 | 版本发布说明、变更日志、升级与回滚 |
| `incident/` | 复盘 | 故障根因分析与改进项 |

> 目录按需创建；新增分类的规则见 [SKILL.md §2.3](agent_skill/report-spec/SKILL.md#23-扩展新分类)。

## 报告索引

| 报告 | 分类 | 日期 | 状态 | 一句话结论 |
| --- | --- | --- | --- | --- |
| [GraspVLA 模型结构与推理](knowledge/graspvla-model-architecture-and-inference_2026-12-12.md) | 知识 | 2026-12-12 | final | 5 模块 3156.13 M 参数；CoT 自回归出 bbox(8)+goal(6) 并经 KV cache 条件化，10 步 flow-matching 出 4×7 动作 |
| [SynGrasp-1B 训练数据集分析](knowledge/syngrasp-1b-dataset-analysis_2026-12-12.md) | 知识 | 2026-12-12 | final | LeRobot v3 双相机 256²@10fps；2 shard 共 1680 ep / 139,487 帧，success 96.19%，两 shard bbox 口径不一致 |
| [GraspVLA 复现报告](reproduction/REPRODUCTION_REPORT.md) | 复现 | 2026-12-11 | final | 推理 405 ms（编译后 197 ms）、显存 6.9 GB，bbox 与官方录制 IoU 0.89 |
| [GraspVLA 复现操作手册](reproduction/README.md) | 复现 | 2026-12-11 | final | 环境/资源/服务/训练全链路操作步骤与踩坑规避 |

## 项目文档

| 文档 | 位置 | 说明 |
| --- | --- | --- |
| 项目总览 | [`../README.md`](../README.md) | GraspVLA 项目介绍、模型服务、SynGrasp-1B 训练、仿真 Playground / 真机控制接口、引用 |

## 代码组织

复现相关代码已收进 `vla_network` 包，按「脚本 / 工具」两类归口：

```text
vla_network/
├── scripts/                     # 可执行脚本：库入口 + 一键复现脚本
│   ├── train_vla.py                 # 训练入口
│   ├── serve.py                     # 模型服务入口
│   ├── offline_test.py              # 离线验证入口
│   ├── setup_env.sh                 # uv sync --locked + flash-attn（处理镜像/墙的问题）
│   ├── prepare_assets.sh            # 下载 12.6 GB checkpoint + InternLM2-1.8B
│   ├── prepare_mini_dataset.sh      # 下载 SynGrasp-1B 分片（训练冒烟用）
│   ├── run_server.sh                # 启动模型服务
│   ├── run_offline_test.sh          # offline_test + 与官方录制响应比对
│   └── run_train_smoke.sh           # 单卡训练冒烟
└── tools/                       # 分析 / 可视化工具（非库依赖）
    ├── compare_with_reference.py    # 延迟测量 + bbox/位姿/动作比对 + 出图
    ├── visualize_inference.py       # 推理结果可视化
    └── out/                         # 工具产物（对比图、reference_report.json）
```

> 说明：所有命令默认从仓库根目录 `GraspVLA/` 执行，例如
> `./vla_network/scripts/run_server.sh`、
> `uv run --no-sync python -m vla_network.tools.compare_with_reference`。
