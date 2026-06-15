# Hy-Embodied-0.5-VLA 学习笔记

本项目是对腾讯 Robotics X × Hy Team 开源机器人学习系统 [**Hy-Embodied-0.5-VLA**](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) 的学习与梳理，上游代码位于 `Hy-Embodied-0.5-VLA/` 子目录。

Hy-VLA 是一套端到端 **Vision-Language-Action（VLA）** 系统：基于 Hy-Embodied-0.5 MoT 视觉-语言骨干，通过 Flow Matching 动作专家预测连续动作块，在 RoboTwin 2.0 仿真 benchmark 上达到 **90.9%** 成功率，并支持跨 4 种真机平台的部署迁移。

## 项目结构

```
hy_vla/
├── README.md                  # 本文件
├── model.md                   # 模型结构详解（双塔架构、Flow Matching、MEM）
├── infer.md                   # 推理流程详解（输入输出 Tensor、部署）
├── train.md                   # 训练流程详解（四阶段流水线、优势分析）
└── Hy-Embodied-0.5-VLA/       # 上游开源代码（git clone）
    ├── hy_vla/                # 核心模型、训练、数据加载
    ├── scripts/               # 训练/评估/预处理脚本
    └── robotwin_eval/         # RoboTwin 仿真评测适配
```

## 核心概念速览

| 组件 | 说明 |
|------|------|
| **MoT 双塔** | VLM 塔（视觉-语言理解）+ Action Expert 塔（连续动作生成），共享 Self-Attention |
| **Flow Matching** | 条件流匹配建模动作分布，10 步 Euler 积分推理，无动作离散化 |
| **Delta-Chunk** | 相对当前 EE 位姿的增量动作块，与具体机器人运动学解耦 |
| **MEM** | 零参数时空注意力，K 帧历史压缩为当前帧 token，SFT 阶段激活 |
| **Hy-UMI-10K** | 10K+ 小时双臂遥操作数据，预训练提供跨本体操作先验 |

## 环境安装

```bash
git clone git@github.com:Tencent-Hunyuan/Hy-Embodied-0.5-VLA.git Hy-Embodied-0.5-VLA
cd Hy-Embodied-0.5-VLA
bash scripts/uv_sync_cn.sh    # 国内镜像 + 限制 flash-attn 编译并行度
source .venv/bin/activate
python scripts/quick_start.py # 验证安装
```

## 学习文档

- **[model.md](model.md)** — 模型架构：MoT 骨干、Action Expert、Token 布局、注意力掩码
- **[infer.md](infer.md)** — 推理流程：Batch 设计、Flow Matching 采样、RoboTwin 部署
- **[train.md](train.md)** — 训练流程：UMI 预训练 → SFT → FlowPRO，及训练范式优势

## 上游资源

| 资源 | 链接 |
|------|------|
| 代码 | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) |
| 预训练权重 | [Hy-VLA-UMI](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-UMI) |
| RoboTwin 权重 | [Hy-VLA-RoboTwin](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-RoboTwin) |
| 数据集 | [Hy-Embodied-0.5-VLA-Data](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) |
| 技术报告 | [arXiv:2606.14409](https://arxiv.org/abs/2606.14409) |
