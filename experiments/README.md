# experiments/

按研究问题/步骤组织的可复现实验驱动。每个子目录是一个独立实验，包含驱动脚本 + README（数据来源、配置、产物）。

| 目录 | 内容 |
|---|---|
| `nsclc_rerun/` | NSCLC 主队列权威重跑（P0）：6 配置并行 + freeze_q + A5 片内空间置换分解 |

实验依赖已安装的包：`pip install -e .`（入口 `snptest`，或 `python -m spatial_niche_proteome.downstream.omics`）。
