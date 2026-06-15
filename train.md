# Hy-Embodied-0.5-VLA 训练详解

本文档描述 Hy-VLA 的完整训练流程、各阶段配置差异，以及这套训练范式相对传统 VLA 方法的**核心优势**。

---

## 1. 训练范式总览

Hy-VLA 采用 **「VLM 预训练 → 大规模 UMI 预训练 → 任务 SFT →（可选）FlowPRO 后训练」** 的四阶段流水线，每一阶段只引入少量新能力，避免从零端到端训练的不稳定性。

```mermaid
flowchart TB
    subgraph Stage0["Stage 0: VLM 骨干"]
        VLM["tencent/HY-Embodied-0.5<br/>MoT 视觉-语言模型<br/>（已预训练，直接加载）"]
    end

    subgraph Stage1["Stage 1: UMI 预训练"]
        UMI_DATA["Hy-UMI-10K 数据集<br/>250K+ episodes / 10K+ 小时"]
        FM1["Flow Matching 动作专家<br/>K=1 单帧 / H=50 chunk"]
        CKPT1["Hy-VLA-UMI"]
    end

    subgraph Stage2["Stage 2: 任务 SFT"]
        TASK_DATA["RoboTwin HDF5 / 真机数据"]
        MEM["激活 MEM 多帧历史<br/>K=6 / rel+abs 双头"]
        CKPT2["Hy-VLA-RoboTwin"]
    end

    subgraph Stage3["Stage 3: FlowPRO（可选）"]
        PREF["人类偏好干预数据"]
        RPRO["RPRO 偏好优化"]
        CKPT3["部署级策略"]
    end

    VLM --> FM1
    UMI_DATA --> FM1
    FM1 --> CKPT1
    CKPT1 --> MEM
    TASK_DATA --> MEM
    MEM --> CKPT2
    CKPT2 --> RPRO
    PREF --> RPRO
    RPRO --> CKPT3
```

### 为什么这样设计？

| 设计选择 | 优势 |
|---------|------|
| VLM 与 Action Expert **分离初始化** | VLM 继承 Hy-Embodied 的视觉-语言理解能力，Action Expert 专注连续动作建模，各司其职 |
| **Flow Matching** 而非动作 Token 化 | 直接建模连续动作分布，无离散化精度损失，推理仅需 10 步 Euler 积分 |
| **Delta-Chunk** 相对动作表示 | 与具体机器人运动学解耦，10K 小时 UMI 数据可跨 4 种真机平台迁移 |
| UMI 预训练 **先于** 任务 SFT | 先学通用操作先验，再在目标任务上微调，精度任务（折眼镜、拉拉链）提升显著 |
| SFT 阶段才激活 **MEM** | 预训练保持 K=1 降低计算量；SFT 引入 K=6 历史帧感知时序，Token 数不增长 |
| **rel + abs 双头** 动作解码 | 相对增量保证轨迹连贯，绝对位姿提供全局锚点，slerp 混合兼顾两者 |

---

## 2. 训练基础设施

### 2.1 技术栈

```
Hydra (配置管理)
  └── accelerate launch (分布式启动)
        └── DeepSpeed ZeRO-2 (显存优化)
              └── hy_vla/train.py (训练主循环)
                    ├── HyVLA.forward → flow_loss (+ ntp_loss)
                    ├── VLADataset + VLADataCollator
                    └── wandb 日志 / checkpoint 保存
```

### 2.2 默认超参数（`hy_vla/config/base.yaml`）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mixed_precision` | bf16 | 与模型 bfloat16 精度策略一致 |
| `batch_size` | 8（per GPU） | 全局 batch = batch_size × GPU 数 × grad_accum |
| `max_training_steps` | 200,000 | 迭代式训练（非 epoch 式） |
| `optimizer_lr` | 5e-5 | AdamW 峰值学习率 |
| `optimizer_betas` | (0.9, 0.95) | |
| `scheduler_warmup_steps` | 1,000 | 线性 warmup |
| `scheduler_decay_steps` | 150,000 | Cosine 衰减 |
| `scheduler_decay_lr` | 5e-6 | 衰减下限 |
| `max_grad_norm` | 1.0 | 梯度裁剪 |
| `ckpt_frequency` | 10,000 | 每 N 步保存 checkpoint |
| `eval_frequency` | 5,000 | 每 N 步验证 |

### 2.3 权重初始化三种模式

通过 `model.pretrain_source` 控制（`train.py`）：

| 模式 | 行为 | 使用场景 |
|------|------|---------|
| `vlm` | 仅加载 Hy-Embodied VLM 骨干，Action Expert **随机初始化** | Stage 1 UMI 预训练 |
| `vla` | 加载完整 Hy-VLA checkpoint（VLM + Expert） | Stage 2 SFT、Resume |
| `scratch` | 全部随机初始化 | 消融实验 |

---

## 3. Stage 0：准备工作

### 3.1 计算归一化统计量

训练前必须生成 `norm_stats.pkl`（Welford 在线算法，单遍扫描数据集）：

```bash
# UMI Lance 数据
python scripts/compute_norm_lance.py \
    --lance-source tencent/Hy-Embodied-0.5-VLA-Data \
    --downsample-rate 3 \
    --chunk-size 50 \
    --output /path/to/norm_stats.pkl

# RoboTwin HDF5 数据
python scripts/compute_norm_hdf5.py \
    --hdf5-dir /path/to/robotwin/hdf5 \
    --downsample-rate 3 \
    --chunk-size 20 \
    --output /path/to/norm_stats.pkl
```

**pkl 结构**：

```python
{
    "qpos_mean":       (20,),          # 状态归一化均值
    "qpos_std":        (20,),
    "action_mean":     (chunk, 20),    # 相对动作归一化（按 chunk 逐步）
    "action_std":      (chunk, 20),
    "action_mean_abs": (chunk, 20),    # 绝对动作（relabs 模式才需要）
    "action_std_abs":  (chunk, 20),
}
```

归一化公式：`normalized = (raw - mean) / std`

### 3.2 环境安装

```bash
cd Hy-Embodied-0.5-VLA
bash scripts/uv_sync_cn.sh    # 国内镜像 + 限制编译并行度
source .venv/bin/activate
```

---

## 4. Stage 1：UMI 大规模预训练

### 4.1 目标

在 **10K+ 小时** UMI 遥操作数据上，让随机初始化的 Action Expert 学会通用的双臂操作先验。VLM 塔提供视觉-语言 grounding，Expert 塔通过 Flow Matching 建模连续动作分布。

### 4.2 数据配置（`dataset/umi_lance.yaml`）

| 参数 | 预训练值 | 说明 |
|------|---------|------|
| `lance_source` | `tencent/Hy-Embodied-0.5-VLA-Data` | Lance 格式，LeRobot v3.0 schema |
| `action_chunk_size` | 50 | 每次预测 50 步未来动作（10 Hz） |
| `downsample_rate` | 3 | 原始 30 Hz → 10 Hz |
| `act_type` | `relative_chunk_ee_RT` | RT 相对 Delta-Chunk，20 维 |
| `img_history_size` | 1 | **单帧**，不使用 MEM |
| `use_video_encoder` | False | 预训练不激活时空注意力 |
| `deterministic` | False | 无限随机采样（UMI 数据量极大） |

### 4.3 训练命令

```bash
# 全量语料，64 GPU（8 节点 × 8 卡）
export CHIEF_IP=<chief-ip> INDEX=0
export LANCE_SOURCE=tencent/Hy-Embodied-0.5-VLA-Data
export NORM_PATH=/path/to/norm_stats.pkl
bash scripts/train_umi_vlm.sh

# 单表快速迭代（调试 / 小规模实验）
export TABLE_NAME=table_001
bash scripts/train_table_vlm.sh
```

关键 CLI 覆盖：

```
model.pretrain_source=vlm          # 只加载 VLM 骨干
model.vlm_model_path=tencent/HY-Embodied-0.5
dataset=umi_lance
training.batch_size=16
```

### 4.4 发布配置

| 项目 | 值 |
|------|-----|
| 总步数 | 200K steps |
| 全局 batch size | 1,024（64 GPU × 16） |
| 动作 chunk | H=50 @ 10 Hz |
| 历史帧 | K=1 |
| 产出 | `tencent/Hy-VLA-UMI` |

### 4.5 预训练的核心优势

**① 大规模跨任务数据注入通用操作先验**

10K 小时 UMI 数据覆盖 70+ 任务、4 种机器人平台。没有这一阶段的模型在跨本体部署时成功率从 90% 暴跌至 38%（Track B 实验），证明 UMI 预训练是跨本体迁移的关键。

**② VLM 提供语义 grounding，Expert 专注动作**

VLM 塔继承 Hy-Embodied 的视觉-语言理解（无需从头训练 ViT + LLM），Action Expert 只需学习「看到什么、听到什么 → 做什么动作」的映射。这比端到端从零训练 VLA 收敛更快、数据效率更高。

**③ Flow Matching 天然适合 chunk 预测**

一次前向预测 50 步动作块，训练目标为：

```
x_t = t · noise + (1-t) · actions     # 噪声插值
u_t = noise - actions                  # 目标速度场
L_flow = MSE(v_t, u_t)                # 预测 vs 目标
```

相比逐步自回归预测，Flow Matching 对整个 chunk 联合建模，轨迹更平滑、时序一致性更好。

---

## 5. Stage 2：任务监督微调（SFT）

### 5.1 目标

在 UMI 预训练基础上，针对具体任务（RoboTwin 仿真 / 真机部署）微调，同时激活 MEM 多帧历史与 rel+abs 双头动作解码。

### 5.2 数据配置（`dataset/robotwin_hdf5.yaml`）

| 参数 | SFT 值 | vs 预训练 |
|------|--------|----------|
| `hdf5_dir` | RoboTwin HDF5 根目录 | 数据源切换 |
| `action_chunk_size` | 20 | 50 → 20（配合 downsample_rate=3） |
| `act_type` | `relative_chunk_ee_RT_with_absolute` | 新增绝对位姿头 |
| `img_history_size` | 6 | 1 → 6（MEM 历史帧） |
| `img_history_interval` | 5 | 历史帧间隔（action steps） |
| `use_video_encoder` | True | 激活 MEM |
| `downsample_rate` | 3 | 30 Hz → 10 Hz |
| `filter_dirty` | True | 过滤低质量 episode |
| `deterministic` | True | 确定性枚举，保证 epoch 完整性 |

### 5.3 训练命令

```bash
# 从 Hy-VLA-UMI 微调（推荐）
export CHIEF_IP=<chief-ip> INDEX=0
export PRETRAIN=tencent/Hy-VLA-UMI
export HDF5_DIR=/path/to/robotwin/hdf5
export NORM_PATH=/path/to/norm_stats.pkl
bash scripts/train_robotwin_umi.sh

# 从 VLM 骨干直接训练（消融 / 无 UMI 预训练）
bash scripts/train_robotwin_vlm.sh
```

关键 CLI 覆盖：

```
model.pretrain_source=vla          # 加载完整 Hy-VLA-UMI
model.vla_model_path=tencent/Hy-VLA-UMI
dataset=robotwin_hdf5
dataset.use_video_encoder=True
dataset.act_type=relative_chunk_ee_RT_with_absolute
model.visual_segment_isolation=True  # RoboTwin ckpt 需要
```

### 5.4 发布配置

| 项目 | RoboTwin SFT | 真机 SFT |
|------|-------------|---------|
| 起始 ckpt | Hy-VLA-UMI | Hy-VLA-UMI |
| 总步数 | ~60K | ~60K |
| 全局 batch size | 128 | 32 |
| 动作 chunk | H=20 @ 10 Hz | H=50 @ 10 Hz |
| 历史帧 | K=6 | K=6 |
| 产出 | Hy-VLA-RoboTwin | 真机部署 ckpt |

### 5.5 SFT 阶段引入的新能力

**① MEM 紧凑记忆编码器（零参数时空注意力）**

SFT 阶段激活 `use_video_encoder=True`，ViT 内部每隔 4 层插入 SpaceTimeBlock：

```
时间注意力（因果）: 同一空间位置跨帧混合 Value
空间注意力（双向）: 帧内 patch 标准 flash attention
帧压缩: 仅保留当前帧 token → VLM token 数不随 K 增长
```

优势：模型能感知「刚才发生了什么」，但推理成本与单帧模型相同。

**② rel + abs 双头动作表示**

`act_type=relative_chunk_ee_RT_with_absolute` 使模型输出 `(2×chunk, 20)`：

```
前半 chunk (T=20): RT 相对增量 → 保证轨迹局部连贯
后半 chunk (T=20): 绝对 PosRotMat → 提供全局空间锚点
推理混合: slerp(0.5) 四元数 + 算术均值位置/夹爪
```

这比纯相对或纯绝对表示更鲁棒：相对头处理精细操作，绝对头防止误差累积漂移。

**③ 视觉段隔离注意力**

RoboTwin ckpt 使用 `visual_segment_isolation=True`：每个相机的视觉段内部双向可见、段外不可见，与 VLM 预训练时的 MoT 注意力行为一致，减少跨相机干扰。

---

## 6. 训练主循环详解

### 6.1 单步训练流程

```python
# train.py 核心循环（简化）
for step in range(max_training_steps):
    batch = next(train_loader_iter)

    # batch 格式（VLADataCollator 输出）:
    # {
    #   "observation.images.top_head":   (B, K, C, H, W) 或 (B, C, H, W)
    #   "observation.images.hand_left":  ...
    #   "observation.images.hand_right": ...
    #   "observation.state":             (B, 32)   归一化状态
    #   "action":                        (B, H, 32) 归一化动作 chunk
    #   "task":                          list[str]  语言指令
    # }

    output = policy.forward(batch)
    loss = output["loss"]          # flow_loss (+ ntp_loss 若含 text_label)
    accelerator.backward(loss)
    clip_grad_norm_(params, 1.0)
    optimizer.step()
    lr_scheduler.step()
```

### 6.2 Batch Tensor 示例

**UMI 预训练 batch**（K=1, H=50）：

```python
batch = {
    "observation.images.top_head":   torch.Size([16, 3, 224, 224]),   # float, [0,1]
    "observation.images.hand_left":  torch.Size([16, 3, 224, 224]),
    "observation.images.hand_right": torch.Size([16, 3, 224, 224]),
    "observation.state":             torch.Size([16, 32]),             # 归一化
    "action":                        torch.Size([16, 50, 32]),        # 归一化 chunk
    "task":                          ["pick up the cup", ...],        # len=16
}
# loss = flow_loss, shape 无关, scalar
```

**RoboTwin SFT batch**（K=6, H=40=2×20 relabs）：

```python
batch = {
    "observation.images.top_head":   torch.Size([8, 6, 3, 224, 224]),  # 5D 历史栈
    "observation.images.hand_left":  torch.Size([8, 6, 3, 224, 224]),
    "observation.images.hand_right": torch.Size([8, 6, 3, 224, 224]),
    "observation.state":             torch.Size([8, 32]),
    "action":                        torch.Size([8, 40, 32]),         # 2×chunk relabs
    "task":                          ["place the object", ...],
}
```

### 6.3 损失函数

**Flow Matching 损失**（主损失，始终启用）：

```
采样 t ~ Beta(1.5, 1.0), 缩放到 [0.001, 0.999]
x_t = t · ε + (1-t) · a*          # ε ~ N(0,I), a* 为 GT 动作
u_t = ε - a*                       # 目标速度场
v_t = action_out_proj(expert_out)  # 模型预测
L_flow = mean(MSE(v_t, u_t))       # 逐元素, 再 mean
```

**Next-Token Prediction 损失**（可选，联合 VLM 训练时）：

```
L_ntp = CrossEntropy(lm_head(prefix_out), text_labels)
L_total = L_flow + L_ntp
```

Hy-VLA 默认训练仅使用 `L_flow`；NTP 用于需要同时微调 VLM 语言能力的场景。

### 6.4 验证指标

每 `eval_frequency` 步运行验证：

```python
# 验证时使用 forward_evaluate 生成预测动作
pred = policy.forward_evaluate(batch)["pred"]   # (B, H, 32)
gt   = batch["action"]                         # (B, H, 32)

# 记录指标
val/loss       = flow_loss.mean()
val/angle dist = |pred[..., :20] - gt[..., :20]|.mean()  # 有效维度 L1 距离
```

---

## 7. 数据增强策略

训练时 `VLADataset.__getitem__` 应用以下增强（提升泛化）：

| 增强 | 概率 | 说明 |
|------|------|------|
| ColorJitter | ~50% 有效帧 | brightness/contrast/saturation/hue 扰动 |
| image_corrupt | ~50% 有效帧 | 高斯/拉普拉斯/泊松噪声 |
| RandomCrop (head) | ~50% 头部相机 | 95% 裁剪后 resize 回原尺寸 |
| 自动亮度提升 | 暗帧 (≤0.15) | ColorJitter brightness=1.75 |
| 条件 masking | `cond_mask_prob` | 随机 blank 语言指令（默认 0，关闭） |

SFT 阶段额外处理：
- **历史帧 episode 起始 padding**：不足的历史槽填零像素
- **dirty episode 过滤**：跳过 `is_dirty=1` 的低质量轨迹

---

## 8. 分布式训练

### 8.1 拓扑

```bash
# UMI 预训练: 8 节点 × 8 GPU = 64 进程
accelerate launch \
    --multi_gpu \
    --num_machines 8 \
    --num_processes 64 \
    --main_process_ip $CHIEF_IP \
    --machine_rank $INDEX \
    hy_vla/train.py ...

# RoboTwin SFT: 2 节点 × 8 GPU = 16 进程
```

### 8.2 DeepSpeed ZeRO-2

```json
{
    "bf16": { "enabled": "auto" },
    "zero_optimization": {
        "stage": 2,
        "overlap_comm": true,
        "contiguous_gradients": true
    }
}
```

ZeRO-2 将优化器状态和梯度分片到各 GPU，使 ~2B 参数模型可在 16GB 显存 GPU 上训练（per-GPU batch=8）。

### 8.3 Checkpoint 保存

```
ckpt_save_dir/
├── base.yaml              # 完整 Hydra 配置快照
├── wandb/                 # wandb 运行记录
├── 9999/model/            # step 9999 的模型
│   ├── config.json        # HyVLAConfig（含 vlm_config_dict）
│   ├── model.safetensors  # 全部权重
│   └── tokenizer.json     # 自包含 tokenizer
└── 19999/model/           # step 19999 ...
```

Resume 训练：

```bash
accelerate launch hy_vla/train.py resume_ckpt=/path/to/ckpt/9999
```

---

## 9. Stage 3：FlowPRO 后训练（可选）

SFT 之后的偏好优化阶段（代码即将发布），适用于真机部署的精度提升。

```
1. 收集偏好对：遥操作干预 + 回滚 → (preferred, dispreferred) action chunks
2. Smooth Interpolation：稀疏修正 → 稠密 per-state 训练样本
3. RPRO 损失：对比 preferred vs dispreferred + 对称 proximal 正则
```

FlowPRO 结果（X-Trainer 四任务）：成功率 83-95% → **94-99%**，完成时间缩短 30-40%。

---

## 10. 训练优势总结

### 10.1 vs 传统 Token 化 VLA（如 RT-1 / OpenVLA）

| 维度 | Token 化 VLA | Hy-VLA |
|------|-------------|--------|
| 动作表示 | 离散 bin → 语言 token | 连续 Flow Matching |
| 精度 | 受 bin 分辨率限制 | 无离散化损失 |
| 推理 | 自回归逐 token 生成 | 10 步 Euler 并行去噪 |
| chunk 预测 | 困难（序列过长） | 天然支持（一次预测 H 步） |

### 10.2 vs 纯模仿学习（无 UMI 预训练）

| 任务 | 无 UMI 预训练 | 有 UMI 预训练 |
|------|-------------|-------------|
| 折眼镜 (X-Trainer) | 65% | **94%** |
| 拉拉链 | 43% | **73%** |
| 跨本体 JAKA K1 | 38% | **90%** |
| 跨本体 Astribot S1 | 44% | **89%** |

UMI 预训练提供了与具体机器人解耦的通用操作先验，是跨本体迁移和精度操作的关键。

### 10.3 vs 单阶段端到端训练

| | 单阶段 | Hy-VLA 多阶段 |
|---|--------|-------------|
| 数据需求 | 需要目标任务大量数据 | UMI 通用数据 + 少量任务数据 |
| 收敛速度 | 慢（同时学视觉+语言+动作） | 快（VLM 已就绪，Expert 专注动作） |
| 泛化能力 | 受限于任务数据分布 | UMI 10K 小时广覆盖 |
| 部署灵活性 | 绑定训练本体 | Delta-Chunk 跨本体迁移 |

### 10.4 架构级优势

1. **双塔共享注意力**：VLM 理解「做什么」，Expert 决定「怎么做」，注意力层共享保证语义 grounding 直接指导动作生成

2. **Delta-Chunk 解耦运动学**：动作是相对于当前 EE 位姿的增量，不依赖特定 URDF / 关节配置，同一策略部署到 Dobot / JAKA / Astribot

3. **MEM 零参数时序感知**：SFT 引入历史帧但不增加模型参数或推理 token 数，计算开销与单帧模型相同

4. **Action Chunking 摊销推理**：一次网络调用预测 H 步动作，环境逐步执行，降低推理频率、提升控制平滑度

5. **Flow Matching 训练稳定性**：相比 Diffusion 需要复杂噪声调度，Flow Matching 目标简洁（MSE 速度场），Beta 时间采样 `[0.001, 0.999]` 避免边界数值问题

---

## 11. 快速启动命令汇总

```bash
# 0. 安装
bash scripts/uv_sync_cn.sh && source .venv/bin/activate

# 1. 计算归一化统计量
python scripts/compute_norm_lance.py \
    --lance-source tencent/Hy-Embodied-0.5-VLA-Data \
    --output ./norm_stats.pkl

# 2. UMI 预训练（单 GPU 调试）
accelerate launch hy_vla/train.py \
    model.pretrain_source=vlm \
    dataset=umi_lance \
    dataset.lance_tables=table_001 \
    dataset.mean_std_path=./norm_stats.pkl \
    training.batch_size=2 \
    training.max_training_steps=1000 \
    debug=True

# 3. RoboTwin SFT（单 GPU 调试）
accelerate launch hy_vla/train.py \
    model.pretrain_source=vla \
    model.vla_model_path=tencent/Hy-VLA-UMI \
    dataset=robotwin_hdf5 \
    dataset.hdf5_dir=/path/to/hdf5 \
    dataset.mean_std_path=./norm_stats.pkl \
    dataset.use_video_encoder=True \
    training.batch_size=2 \
    training.max_training_steps=1000 \
    debug=True

# 4. 多机正式训练
export CHIEF_IP=<ip> INDEX=0
bash scripts/train_umi_vlm.sh        # Stage 1
bash scripts/train_robotwin_umi.sh   # Stage 2
```

---

## 12. 参考

- 模型结构：[`model.md`](model.md)
- 推理流程：[`infer.md`](infer.md)
- 训练入口：[`hy_vla/train.py`](Hy-Embodied-0.5-VLA/hy_vla/train.py)
- 配置：[`hy_vla/config/`](Hy-Embodied-0.5-VLA/hy_vla/config/)
- 数据集：[`Hy-Embodied-0.5-VLA-Data`](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data)
- 技术报告：[arXiv:2606.14409](https://arxiv.org/abs/2606.14409)
