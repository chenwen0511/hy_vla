# Hy-Embodied-0.5-VLA 模型结构详解

**Hy-VLA**（Hy-Embodied-0.5-VLA）是腾讯 Robotics X 与 Hy Team 联合发布的端到端 Vision-Language-Action 系统。模型基于 [Hy-Embodied-0.5](https://github.com/Tencent-Hunyuan/HY-Embodied) MoT 视觉-语言骨干，扩展了 **Flow Matching 动作专家（Action Expert）** 与 **紧凑记忆编码器（Compact Memory Encoder, MEM）**，用于连续动作块预测与多帧历史感知。

---

## 1. 整体架构

Hy-VLA 采用 **双塔共享注意力（Dual-Tower Shared Attention）** 架构：VLM 塔负责视觉-语言理解，Action Expert 塔负责连续动作生成，两塔在每一层 Transformer 中通过共享 Self-Attention 进行跨模态交互。

```mermaid
flowchart TB
    subgraph Inputs["输入"]
        IMG["多视角图像<br/>(B, K, C, H, W)"]
        LANG["语言指令<br/>task tokens"]
        STATE["机器人状态<br/>observation.state"]
        NOISE["噪声 x_t<br/>(训练/推理)"]
    end

    subgraph Prefix["Prefix 嵌入 (VLM 塔)"]
        SIGLIP["Hy-ViT 2.0 视觉编码器<br/>+ MEM 时空注意力"]
        LANG_EMB["语言 Token 嵌入"]
        PREFIX["Prefix Embeddings"]
    end

    subgraph Suffix["Suffix 嵌入 (Action Expert 塔)"]
        STATE_PROJ["state_proj"]
        ACTION_IN["action_in_proj + 时间编码"]
        SUFFIX["Suffix Embeddings"]
    end

    subgraph DualTower["HyDualTower 共享注意力"]
        EXPERT_LAYERS["Action Expert 32 层 MoT Decoder"]
        VLM_LAYERS["VLM 32 层 MoT Decoder"]
        SHARED_ATTN["共享 Self-Attention<br/>Q/K/V 拼接后统一计算"]
    end

    subgraph Output["输出"]
        VELOCITY["速度场 v_t<br/>action_out_proj"]
        ACTIONS["动作块<br/>(B, H, action_dim)"]
    end

    IMG --> SIGLIP
    LANG --> LANG_EMB
    SIGLIP --> PREFIX
    LANG_EMB --> PREFIX

    STATE --> STATE_PROJ
    NOISE --> ACTION_IN
    STATE_PROJ --> SUFFIX
    ACTION_IN --> SUFFIX

    PREFIX --> DualTower
    SUFFIX --> DualTower
    VLM_LAYERS --> SHARED_ATTN
    EXPERT_LAYERS --> SHARED_ATTN
    SHARED_ATTN --> VELOCITY
    VELOCITY --> ACTIONS
```



### 核心类层次


| 类名                                     | 文件                        | 职责                                                                     |
| -------------------------------------- | ------------------------- | ---------------------------------------------------------------------- |
| `HyVLA`                                | `modeling_hy_vla.py`      | 顶层入口：HuggingFace 风格 `from_pretrained` / `save_pretrained`、数据预处理、动作队列推理 |
| `HyVLAFlowMatching`                    | `modeling_hy_vla.py`      | 内部核心：Prefix/Suffix 嵌入、Flow Matching 训练与采样                              |
| `HyDualTower`                          | `modeling_dual_tower.py`  | 双塔容器：VLM + Action Expert，共享注意力前向                                       |
| `HunYuanVLMoTForConditionalGeneration` | `hunyuan_vl_mot/`         | Hy-Embodied-0.5 MoT 视觉-语言骨干                                            |
| `SpaceTimeBlock`                       | `space_time_attention.py` | MEM 紧凑记忆编码器（零新增参数）                                                     |


---

## 2. 骨干网络：Hy-Embodied-0.5 MoT

### 2.1 Mixture-of-Transformers (MoT)

MoT 是 Hy-Embodied 的核心设计，为不同模态提供**独立的计算路径**，同时通过共享 Self-Attention 实现跨模态交互：

- **文本 Token**：使用标准参数（`input_layernorm`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `mlp`）
- **视觉 Token**：使用视觉专用参数（`input_layernorm_v`, `q_proj_v`, `k_proj_v`, `v_proj_v`, `o_proj_v`, `mlp_v`）
- **共享 Self-Attention**：两塔的 Q/K/V 在序列维度拼接后统一计算注意力，再按模态路由回各自的输出投影

在 `HyDualTower.forward` 中，通过 `mask_apply` 函数按 `modality_mask` 对 Token 进行模态路由：

```python
# modality_mask: True → 视觉/动作 Token, False → 文本 Token
query_state, key_state, value_state = mask_apply(
    hidden_states, modality_mask,
    text_funcs=[q_proj, k_proj, v_proj],      # 文本路径
    vision_funcs=[q_proj_v, k_proj_v, v_proj_v],  # 视觉路径
)
```

### 2.2 视觉编码器：Hy-ViT 2.0

- **架构**：27 层 ViT，patch size 16，hidden size 1152，输出维度 2048（经 merger 投影）
- **AnyRes 支持**：原生分辨率编码，训练/推理时统一 resize 至 224×224（带 padding）
- **多视角**：默认支持 3 路相机（`top_head`, `hand_left`, `hand_right`），缺失相机以全 -1 图像填充

### 2.3 语言模型


| 参数                      | 默认值     |
| ----------------------- | ------- |
| hidden_size             | 2048    |
| intermediate_size       | 6144    |
| num_hidden_layers       | 32      |
| num_attention_heads     | 16      |
| num_key_value_heads     | 4 (GQA) |
| vocab_size              | 120,818 |
| max_position_embeddings | 262,144 |


语言模型使用 RoPE 位置编码、RMSNorm、SiLU 激活，并支持 Q/K LayerNorm（`use_qk_norm=True`）以提升 MoT 训练稳定性。

---

## 3. Action Expert（动作专家）

Action Expert 是与 VLM 同架构但更窄的 MoT Decoder，专门建模连续动作分布。

### 3.1 规模对比


| 组件              | hidden_size         | intermediate_size | 参数量（约） |
| --------------- | ------------------- | ----------------- | ------ |
| VLM 塔           | 2048                | 6144              | ~1.5B  |
| Action Expert 塔 | 1024 (`proj_width`) | 2048              | ~370M  |


Expert 与 VLM **共享层数（32 层）、注意力头数、RoPE 配置**，仅 hidden size 不同。Expert 复用 VLM 的 `embed_tokens`（不单独维护词嵌入表）。

### 3.2 动作投影层

Action Expert 前后各有一层线性投影（float32 精度）：

```
action_in_proj:  Linear(max_action_dim → proj_width)   # 32 → 1024
action_out_proj: Linear(proj_width → max_action_dim)   # 1024 → 32
state_proj:      Linear(max_state_dim → proj_width)    # 32 → 1024
```

此外还有时间-动作融合 MLP：

```
action_time_mlp_in:  Linear(proj_width * 2 → proj_width)
action_time_mlp_out: Linear(proj_width → proj_width)
```

---

## 4. Token 序列布局

模型将输入组织为 **Prefix（观测）** + **Suffix（动作）** 两段序列。

### 4.1 Prefix 布局（VLM 塔）

```
<bos> <hy_User>
  <vision_start>
    [image_patch_grid 按行插入 <vision_split>]
  <vision_end>
  ... (多视角重复) ...
  [language_tokens ...]
```

- 每个图像的 patch grid 为 **正方形**（如 14×14 = 196 patches），每行末尾插入 `<vision_split>` 分隔符
- 视觉 patch Token 的 `modality_mask=True`，特殊 Token 为 `False`
- 语言 Token 以 `<｜hy_Assistant｜>` 结尾（推理 prompt 格式）

### 4.2 Suffix 布局（Action Expert 塔）

```
[state_token]  [action_token_1] [action_token_2] ... [action_token_H]
```

- **1 个 state token**：机器人本体状态（关节/EEF 位姿等），经 `state_proj` 投影
- **H 个 action token**：对应 `n_action_steps`（默认 50）的动作块，每个 token 融合噪声动作与时间编码

### 4.3 注意力掩码

采用 **Prefix-LM + Block Causal** 混合掩码（参考 big_vision 的 `make_att_2d_masks`）：

- Prefix 内部：图像 patch 在同一视角内双向可见；语言 Token 因果可见
- Suffix 内部：state token 与 action chunk 共享一个 attention block
- **Prefix 不能 attend 到 Suffix**（观测不影响动作生成时的因果性）
- Suffix 可以 attend 到全部 Prefix（动作生成以观测为条件）

视觉段隔离模式（`visual_segment_isolation`）：

- `False`（默认）：仅 patch token 双向可见，split 行保持因果路径
- `True`：整个视觉段（patch + split）内部双向、段外不可见（RoboTwin 后训练 ckpt 使用此模式）

---

## 5. Flow Matching 动作生成

Hy-VLA 不将动作离散化为语言 Token，而是通过 **条件 Flow Matching** 直接建模连续动作分布。

### 5.1 训练目标

给定真实动作 `actions` 和随机噪声 `noise ~ N(0,1)`，采样时间 `t ~ Beta(1.5, 1.0)` 缩放到 `[0.001, 0.999]`：

```
x_t = t * noise + (1 - t) * actions    # 插值状态
u_t = noise - actions                   # 目标速度场
```

模型预测速度场 `v_t = action_out_proj(suffix_out)`，损失为：

```
L_flow = MSE(u_t, v_t)
```

### 5.2 推理采样

推理时从纯噪声 `x_1 ~ N(0,1)` 出发，通过 **10 步 Euler 积分**（`num_steps=10`）沿速度场反向流动：

```
dt = -1.0 / num_steps
x_t += dt * v_t        # Euler step
t  += dt               # t: 1.0 → 0.0
```

**KV Cache 优化**：Prefix（图像+语言）只需前向一次并缓存 KV，每步去噪仅前向 Suffix 部分，显著加速推理。

### 5.3 时间编码

动作 Token 的时间信息通过 **正弦-余弦位置编码** 注入（`create_sinusoidal_pos_embedding`），周期范围 `[4e-3, 4.0]`，与噪声动作拼接后经 MLP 融合。

---

## 6. 紧凑记忆编码器（MEM）

MEM 是 Hy-VLA 处理多帧历史的核心模块，以 **零新增参数** 的方式在 ViT 编码器内部注入时空分离注意力。

### 6.1 设计原理

在 ViT 的特定层（默认每 4 层插入一次，`spacetime_layer_stride=4`）将标准 Block 包装为 `SpaceTimeBlock`：

1. **时间注意力**（因果）：同一空间位置跨帧的 Token 做 causal softmax，混合 Value
2. **空间注意力**（双向）：每帧内部 Token 做标准 flash attention
3. **时间嵌入**：固定正弦编码 `e(t)`，`e(0)=0`，K=1 时退化为原始 ViT Block

### 6.2 历史帧压缩

输入 `(B, K, C, H, W)` 的 K 帧历史，经 MEM 处理后：

- 中间层可选 `past_drop_layer`：在指定层丢弃过去帧 Token，仅保留当前帧
- 最终输出：仅保留 **当前帧（t=K-1）** 的 patch token，VLM token 数量不随历史长度增长

### 6.3 启用方式

```python
policy = HyVLA.from_pretrained(ckpt)
policy.enable_video_encoder_if_needed()  # 读取 config.use_video_encoder
```

配置项：


| 参数                       | 默认值   | 说明                    |
| ------------------------ | ----- | --------------------- |
| `use_video_encoder`      | False | 是否启用 MEM              |
| `spacetime_layer_stride` | 4     | 每隔几层插入 SpaceTimeBlock |
| `past_drop_layer`        | None  | 提前丢弃历史帧的层索引           |
| `max_num_frames`         | 18    | 最大支持帧数                |


预训练阶段 K=1（不使用 MEM），SFT 阶段激活 MEM 并设置 K=6。

---

## 7. 输入 / 输出规范

### 7.1 观测输入

```python
batch = {
    # 图像：4D (B,C,H,W) 单帧 或 5D (B,K,C,H,W) 多帧历史
    "observation.images.top_head":   Tensor,  # 头部相机
    "observation.images.hand_left":  Tensor,  # 左腕相机
    "observation.images.hand_right": Tensor,  # 右腕相机

    # 机器人状态：归一化后的本体状态
    "observation.state": Tensor,  # (B, state_dim)，pad 至 max_state_dim=32

    # 语言指令
    "task": ["pick up the bottle"],  # 字符串列表
}
```

图像预处理流程：

1. Resize 至 224×224（保持宽高比 + padding）
2. 像素值从 `[0, 1]` 映射至 `[-1, 1]`（SigLIP 期望范围）

### 7.2 动作输出

```python
actions = policy.select_action(batch)       # 单步动作（带动作队列）
actions = policy.forward_evaluate(batch)["pred"]  # 完整动作块

# actions.shape = (B, n_action_steps, action_dim)
# 默认: (B, 50, 32)，实际有效维度由 action_feature.shape[0] 决定（如 20 维 EEF）
```

### 7.3 动作表示：Delta-Chunk

动作以 **相对当前帧的末端执行器增量块（Delta-Chunk）** 表示，与具体机器人运动学解耦，支持跨本体迁移：

```
[xyz(3) + rot6d(6) + gripper(1)] × 2 arms = 20 维（双臂）
```

---

## 8. 训练模式

Hy-VLA 支持两种训练目标，可联合优化：


| 目标                              | 条件                   | 损失                                     |
| ------------------------------- | -------------------- | -------------------------------------- |
| **Flow Matching**               | batch 含 `action`     | `L_flow = MSE(u_t, v_t)`               |
| **Next-Token Prediction (NTP)** | batch 含 `text_label` | `L_ntp = CrossEntropy(logits, labels)` |


总损失：`L = L_flow + L_ntp`

### 8.1 微调策略


| 配置项                          | 说明                         |
| ---------------------------- | -------------------------- |
| `freeze_vision_encoder=True` | 冻结 ViT 视觉编码器               |
| `train_expert_only=True`     | 仅训练 Action Expert，冻结整个 VLM |
| `train_state_proj=True`      | 是否训练 state 投影层             |


典型训练流程：

1. **预训练**（10K 小时 UMI 数据）：VLM 从 Hy-Embodied-0.5 初始化，Expert 随机初始化，K=1
2. **SFT**（RoboTwin / 真机数据）：激活 MEM（K=6），在任务数据上微调

---

## 9. 配置参数一览

`HyVLAConfig`（`configuration_hy_vla.py`）核心字段：


| 参数                         | 默认值                       | 说明                        |
| -------------------------- | ------------------------- | ------------------------- |
| `chunk_size`               | 50                        | 动作块上限                     |
| `n_action_steps`           | 50                        | 每次预测的动作步数 H               |
| `max_state_dim`            | 32                        | 状态向量最大维度（不足 padding）      |
| `max_action_dim`           | 32                        | 动作向量最大维度（不足 padding）      |
| `proj_width`               | 1024                      | Action Expert hidden size |
| `num_steps`                | 10                        | Flow Matching 推理积分步数      |
| `tokenizer_max_length`     | 64                        | 语言 Token 最大长度             |
| `resize_imgs_with_padding` | (224, 224)                | 图像 resize 目标尺寸            |
| `use_cache`                | True                      | 推理时启用 KV Cache            |
| `attention_implementation` | "eager"                   | 注意力后端（eager / fa2 / flex） |
| `vlm_model_path`           | "tencent/HY-Embodied-0.5" | 上游 VLM 路径                 |
| `visual_segment_isolation` | False                     | 视觉段注意力隔离模式                |


---

## 10. 代码文件索引

```
Hy-Embodied-0.5-VLA/hy_vla/
├── modeling_hy_vla.py          # HyVLA + HyVLAFlowMatching 主模型
├── modeling_dual_tower.py      # HyDualTower 双塔共享注意力
├── configuration_hy_vla.py     # HyVLAConfig 配置类
├── space_time_attention.py     # MEM SpaceTimeBlock + patch 注入
├── hunyuan_vl_mot/             # Hy-Embodied MoT 骨干（vendor fallback）
│   ├── configuration_hunyuan_vl_mot.py
│   ├── modeling_hunyuan_vl_mot.py
│   └── ...
└── config/
    └── base.yaml               # 训练默认超参
```

---

## 11. 推理流程概览

```python
import torch
from hy_vla import HyVLA, HyVLAConfig

# 1. 加载模型
config = HyVLAConfig.from_pretrained("tencent/Hy-Embodied-0.5-VLA-RoboTwin")
policy = HyVLA.from_pretrained("tencent/Hy-Embodied-0.5-VLA-RoboTwin", config=config)
policy.enable_video_encoder_if_needed()
policy = policy.to("cuda", dtype=torch.bfloat16).eval()
policy.reset()  # 清空动作队列

# 2. 构造 batch 并推理
with torch.no_grad():
    action = policy.select_action(batch)  # 单步动作，内部管理 50 步队列
```

`select_action` 内部逻辑：

1. 动作队列为空时，调用 `sample_actions` 生成 `(B, 50, action_dim)` 动作块
2. 将动作块 transpose 后逐帧入队
3. 每次调用返回队列中的下一个动作

---

## 12. 参考资料

- 技术报告：[arXiv:2606.14409](https://arxiv.org/abs/2606.14409)
- 上游 VLM：[Hy-Embodied-0.5](https://github.com/Tencent-Hunyuan/HY-Embodied)
- 预训练权重：[Hy-VLA-UMI](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-UMI)
- RoboTwin 权重：[Hy-VLA-RoboTwin](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-RoboTwin)
- 数据集：[Hy-Embodied-0.5-VLA-Data](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data)

