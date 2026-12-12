# GraspVLA 文档

本目录集中存放仓库的文档；代码按职责组织在 `vla_network/` 包内（见下）。

## 文档目录

| 文档 | 位置 | 说明 |
| --- | --- | --- |
| 项目总览 | [`../README.md`](../README.md) | GraspVLA 项目介绍、模型服务、SynGrasp-1B 训练、仿真 Playground / 真机控制接口、引用 |
| 复现操作手册 | [`reproduction/README.md`](reproduction/README.md) | 环境 / 资源准备、端到端复现脚本、与官方录制响应的逐项比对、问题排查 |
| 复现报告 | [`reproduction/REPRODUCTION_REPORT.md`](reproduction/REPRODUCTION_REPORT.md) | 复现结论、指标、分析、已知问题与后续工作 |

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
