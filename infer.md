# Hy-Embodied-0.5-VLA 推理详解

本文档描述 Hy-VLA 从原始观测到机器人控制指令的完整推理流程，包含各阶段的 **Tensor 形状、数值范围与代码示例**。

---

## 1. 推理总览

Hy-VLA 推理采用 **Flow Matching 采样**：先编码观测（图像 + 语言 + 状态）并缓存 KV，再对噪声动作块做 10 步 Euler 去噪，输出连续动作 chunk。

```mermaid
flowchart LR
    subgraph Raw["原始输入"]
        IMG_RAW["RGB 图像<br/>uint8 HWC"]
        STATE_RAW["EE 位姿<br/>16-d wxyz"]
        TASK["语言指令<br/>str"]
    end

    subgraph Preprocess["HyVLA 预处理"]
        IMG["图像<br/>(B,K,C,H,W) [-1,1]"]
        STATE["状态<br/>(B,32) normalized"]
        LANG["Token<br/>(B,64) int64"]
    end

    subgraph Model["HyVLAFlowMatching.sample_actions"]
        PREFIX["Prefix 前向 + KV Cache"]
        DENOISE["10 步 Flow Matching 去噪"]
    end

    subgraph Post["后处理（部署层）"]
        DENORM["反归一化"]
        DECODE["相对→绝对位姿解码"]
        CTRL["16-d EE 控制指令"]
    end

    IMG_RAW --> IMG
    STATE_RAW --> STATE
    TASK --> LANG
    IMG --> PREFIX
    LANG --> PREFIX
    STATE --> DENOISE
    PREFIX --> DENOISE
    DENOISE --> DENORM --> DECODE --> CTRL
```

### 三种推理 API

| API | 位置 | 用途 |
|-----|------|------|
| `policy.forward_evaluate(batch)` | `HyVLA` | 一次返回完整动作块 `(B, H, D)`，适合验证/离线评估 |
| `policy.select_action(batch)` | `HyVLA` | 逐步返回单帧动作，内部维护动作队列 |
| `wrapper.get_action(batch)` | `robotwin_eval/policy_wrapper.py` | RoboTwin 部署：含归一化、历史帧、动作解码 |

---

## 2. 模型加载

```python
import torch
from huggingface_hub import snapshot_download
from hy_vla import HyVLA, HyVLAConfig

ckpt = snapshot_download("tencent/Hy-Embodied-0.5-VLA-RoboTwin")

config = HyVLAConfig.from_pretrained(ckpt)
policy = HyVLA.from_pretrained(ckpt, config=config)
policy.enable_video_encoder_if_needed()   # use_video_encoder=True 时激活 MEM
policy = policy.to(device="cuda", dtype=torch.bfloat16).eval()
policy.reset()                            # 清空动作队列
```

关键配置（来自 `config.json`）：

| 字段 | RoboTwin ckpt 典型值 | 含义 |
|------|---------------------|------|
| `n_action_steps` | 50 | 每次推理预测的动作步数 H |
| `max_action_dim` | 32 | 动作向量 padding 上限 |
| `max_state_dim` | 32 | 状态向量 padding 上限 |
| `num_steps` | 10 | Flow Matching Euler 积分步数 |
| `use_video_encoder` | True | 是否启用 MEM 多帧历史 |
| `action_feature.shape[0]` | 20 | 有效动作维度 D |

---

## 3. 输入 Batch 设计

### 3.1 字段一览

```python
batch = {
    # 三路相机（键名须与 config.image_features 一致）
    "observation.images.top_head":   Tensor,   # 头部相机
    "observation.images.hand_left":  Tensor,   # 左腕相机
    "observation.images.hand_right": Tensor,   # 右腕相机

    "observation.state": Tensor,               # 机器人状态（已归一化）
    "task": ["pick up the bottle"],            # 语言指令，list[str]
}
```

### 3.2 图像 Tensor

**单帧模式**（`use_video_encoder=False`，预训练 ckpt）：

```python
# 形状: (B, C, H, W)
# dtype: float32 / bfloat16
# 范围: [0.0, 1.0]  ← prepare_images 内部会映射到 [-1, 1]

img = torch.rand(1, 3, 224, 224, device="cuda")  # 模拟 [0,1] 像素

batch = {
    "observation.images.top_head":   img,
    "observation.images.hand_left":  img,
    "observation.images.hand_right": img,
    ...
}
```

**MEM 多帧模式**（`use_video_encoder=True`，RoboTwin 后训练 ckpt）：

```python
# 形状: (B, K, C, H, W)
# K = img_history_size（默认 6）
# 最后一帧 [:, -1] 是当前帧，前面是历史帧

K = 6
img_history = torch.rand(1, K, 3, 224, 224, device="cuda")  # [0, 1]

batch = {
    "observation.images.top_head":   img_history,
    "observation.images.hand_left":  img_history,
    "observation.images.hand_right": img_history,
    ...
}
```

`prepare_images` 内部变换：

```
输入 (B, K, C, H, W)  [0, 1]
  → resize_with_pad → (B, K, C, 224, 224)
  → x * 2.0 - 1.0    → [-1, 1]（SigLIP 期望范围）
  → 送入 Hy-ViT 2.0 + MEM
```

### 3.3 状态 Tensor

网络期望 **已归一化的 20 维 EEF 表示**（双臂 PosRotMat），padding 到 32 维：

```python
# 形状: (B, max_state_dim) = (B, 32)
# 有效前 20 维，后 12 维为 0 padding

state_normalized = torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16)
# state_normalized[0, :20] = (ee_prop - qpos_mean) / qpos_std

batch["observation.state"] = state_normalized
```

**20 维 EEF 编码布局**（单臂 10 维 × 2）：

```
[left_xyz(3), left_rot6d(6), left_gripper(1),
 right_xyz(3), right_rot6d(6), right_gripper(1)]
```

原始 16 维 EE 位姿（RoboTwin wxyz 格式）到 20 维的转换见 `robotwin_eval/transforms.py::convert_pose`：

```python
# 原始输入 (16,) — RoboTwin 四元数为 wxyz
eepose16_wxyz = np.array([
    # 左臂: xyz(3) + quat_wxyz(4) + gripper(1)
    0.3, 0.1, 0.5,   1.0, 0.0, 0.0, 0.0,   0.8,
    # 右臂: xyz(3) + quat_wxyz(4) + gripper(1)
    0.3, -0.1, 0.5,  1.0, 0.0, 0.0, 0.0,   0.8,
], dtype=np.float32)

# convert_pose 输出
state_20d = convert_pose(eepose16_wxyz, qpos_mean, qpos_std)
# state_20d.shape == (1, 20)

# padding 到 32 维后送入网络
state_padded = np.zeros((1, 32), dtype=np.float32)
state_padded[:, :20] = state_20d
# → torch.Tensor (1, 32)
```

### 3.4 语言指令

```python
batch["task"] = ["pick up the bottle"]
# prepare_language 会自动追加 "<｜hy_Assistant｜>" 后缀
# Tokenize → (B, 64) int64
```

Tokenize 后示例：

```python
lang_tokens.shape  # (1, 64)  int64
lang_masks.shape   # (1, 64)  bool
# 例: lang_tokens[0, :8] = [120000, ..., 120001]  # <bos>, <hy_User>, ...
```

---

## 4. 完整推理示例（含 Tensor 形状）

### 4.1 最简 Smoke Test

```python
import torch
from huggingface_hub import snapshot_download
from hy_vla import HyVLA, HyVLAConfig

ckpt = snapshot_download("tencent/Hy-Embodied-0.5-VLA-RoboTwin")
config = HyVLAConfig.from_pretrained(ckpt)
policy = HyVLA.from_pretrained(ckpt, config=config)
policy.enable_video_encoder_if_needed()
policy = policy.to("cuda", dtype=torch.bfloat16).eval()

B, K, H, D = 1, 6, config.n_action_steps, config.action_feature.shape[0]
# B=1, K=6, H=50, D=20

img = torch.zeros(B, K, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
state = torch.zeros(B, config.max_state_dim, device="cuda", dtype=torch.bfloat16)

batch = {
    "observation.images.top_head":   img,
    "observation.images.hand_left":  img,
    "observation.images.hand_right": img,
    "observation.state": state,
    "task": ["pick up the bottle"],
}

with torch.no_grad():
    out = policy.forward_evaluate(batch)

pred = out["pred"]
print(pred.shape)          # torch.Size([1, 50, 32])
print(pred[..., :D].shape)  # torch.Size([1, 50, 20])  ← 有效动作维度
```

**输出 Tensor 说明**：

| Tensor | Shape | dtype | 含义 |
|--------|-------|-------|------|
| `out["pred"]` | `(1, 50, 32)` | float32 | 归一化动作块，后 12 维为 padding |
| `out["pred"][..., :20]` | `(1, 50, 20)` | float32 | 有效 Delta-Chunk 动作 |
| `out["gt"]` | `(1, 50, 32)` | float32 | 仅当 batch 含 `"action"` 时出现 |

单步动作（带队列）：

```python
policy.reset()
action_step = policy.select_action(batch)
print(action_step.shape)   # torch.Size([1, 20])  ← 队列中的第 1 步
# 后续 49 次 select_action 不再触发网络前向，直接从队列弹出
```

---

## 5. 模型内部推理流程

`HyVLAFlowMatching.sample_actions` 分两阶段：

### 5.1 阶段一：Prefix 编码 + KV Cache

```
输入:
  images:     list[Tensor], 每个 (B, K, C, H, W) 或 (B, C, H, W)
  lang_tokens:(B, 64)

embed_prefix 输出:
  prefix_embs: (B, S_prefix, 2048)   # S_prefix ≈ 数千（含图像 patch + 语言 token）
  past_key_values: dict[layer_idx → {key_states, value_states}]

Prefix 序列布局:
  <bos> <hy_User>
    <vision_start> [patch×patch + split]×3相机 <vision_end>
  [language_tokens...]
```

### 5.2 阶段二：Flow Matching 去噪（10 步 Euler）

```python
# 初始化
x_t = torch.randn(B, H, max_action_dim)   # (1, 50, 32)，纯噪声
time = 1.0
dt = -1.0 / num_steps                      # -0.1

# 循环 10 次
for step in range(10):
    # embed_suffix: state + (x_t, time) → suffix_embs (B, 1+H, 1024)
    v_t = action_out_proj(suffix_out)       # (B, 50, 32) 预测速度场
    x_t = x_t + dt * v_t                    # Euler 步
    time = time + dt                        # 1.0 → 0.0

# 最终 x_t 即为预测动作块 (B, 50, 32)
```

**每步 denoise_step 的 Suffix 布局**：

```
[state_token(1)] [action_token(1)] [action_token(2)] ... [action_token(50)]
     ↓                  ↓
 state_proj         action_in_proj(noisy_action) + time_emb → MLP 融合
```

Tensor 流：

| 步骤 | Tensor | Shape |
|------|--------|-------|
| 噪声初始化 | `x_t` | `(B, 50, 32)` |
| state 投影 | `state_emb` | `(B, 1, 1024)` |
| 动作+时间嵌入 | `action_time_emb` | `(B, 50, 1024)` |
| suffix 输出 | `suffix_out` | `(B, 51, 1024)` |
| 速度场 | `v_t` | `(B, 50, 32)` |
| 去噪后 | `x_t` | `(B, 50, 32)` |

---

## 6. 部署层后处理（RoboTwin）

模型输出的 `(T, 20)` 是 **归一化的相对 Delta-Chunk**，需经反归一化 + 位姿解码才能驱动机器人。

### 6.1 反归一化

```python
# 网络原始输出 (T, 20)，T = n_action_steps = 50
actions_raw = pred[0, :, :20].cpu().numpy()   # (50, 20)

# rel_only 模式
actions_denorm = actions_raw * act_std + act_mean   # (50, 20)
```

### 6.2 相对 → 绝对位姿解码

```python
# initial_ee_pose: 推理时刻的 16-d EE 状态 (xyzw 四元数)
# actions_denorm: (50, 20) 相对增量

actions_abs = relative_to_dual_arm_poses(actions_denorm, initial_ee_pose_xyzw)
# actions_abs.shape == (50, 16)
```

**16 维输出布局**（xyzw 四元数）：

```
[left_xyz(3), left_quat_xyzw(4), left_gripper(1),
 right_xyz(3), right_quat_xyzw(4), right_gripper(1)]
```

示例值：

```python
actions_abs[0]
# array([ 0.301,  0.102,  0.498,   # 左臂 xyz
#         0.0,    0.0,    0.0,    1.0,  # 左臂 quat_xyzw
#         0.85,                        # 左夹爪
#         0.299, -0.098,  0.501,       # 右臂 xyz
#         0.0,    0.0,    0.0,    1.0,  # 右臂 quat_xyzw
#         0.82])                       # 右夹爪
```

### 6.3 rel_abs 混合模式（RoboTwin 默认）

RoboTwin 后训练 ckpt 输出 `(2T, 20)`：前 T 步为相对增量，后 T 步为绝对 PosRotMat，再 slerp 混合：

```python
# actions.shape == (100, 20)  ← 2 × chunk_size
half = 50
rel_part = actions[:half] * act_std + act_mean          # (50, 20) 相对
abs_part = actions[half:] * act_std_abs + act_mean_abs  # (50, 20) 绝对

poses_rel = relative_to_dual_arm_poses(rel_part, initial_ee_pose)  # (50, 16)
poses_abs = decode_abs_posrotmat(abs_part)                          # (50, 16)
poses_final = blend(poses_rel, poses_abs)                           # (50, 16) slerp 0.5
```

---

## 7. RoboTwin 闭环部署流程

### 7.1 观测编码

```python
from robotwin_eval.deploy_policy import encode_obs

# RoboTwin observation dict（仿真器原始输出）
observation = {
    "endpose": {
        "left_endpose":  [0.3, 0.1, 0.5, 1, 0, 0, 0],   # xyz + quat_wxyz
        "left_gripper":  0.8,
        "right_endpose": [0.3, -0.1, 0.5, 1, 0, 0, 0],
        "right_gripper": 0.8,
    },
    "observation": {
        "head_camera":  {"rgb": np.zeros((480, 640, 3), dtype=np.uint8)},
        "left_camera":  {"rgb": np.zeros((480, 640, 3), dtype=np.uint8)},
        "right_camera": {"rgb": np.zeros((480, 640, 3), dtype=np.uint8)},
    },
}

batch = encode_obs(observation, "pick up the bottle")
```

`encode_obs` 输出 Tensor 形状：

| 键 | Shape | dtype | 说明 |
|----|-------|-------|------|
| `observation.images.top_head` | `(1, 3, H, W)` | float32 | `[0,1]`，H/W 为原始分辨率 |
| `observation.state` | `(1, 32)` | float32 | 16-d EE padding，**尚未归一化** |
| `task` | `list[str]` | — | 语言指令 |
| `raw_images.top_head` | `(480, 640, 3)` | uint8 | MEM 历史帧缓冲用 |

### 7.2 动作缓存机制

RoboTwin 部署通过 `exc_action_size` 控制推理频率：

```yaml
# deploy_policy.yml
exc_action_size: 7          # 每 7 步环境 tick 才调用一次网络
img_history_size: 6         # MEM 历史帧数 K
img_history_interval: 5     # 历史帧采样间隔（步）
```

```
环境 tick 1:  encode_obs → get_action → 网络前向 → 缓存 actions[1:7] → 返回 actions[0]
环境 tick 2:  encode_obs → get_action → 从缓存弹出 actions[1]
...
环境 tick 7:  encode_obs → get_action → 从缓存弹出 actions[6]
环境 tick 8:  encode_obs → get_action → 网络前向 → 新 chunk ...
```

### 7.3 MEM 历史帧构建

当 `use_video_encoder=True` 时，wrapper 自动维护每路相机的帧缓冲：

```python
# 第 step_id 步，构建 K=6 的历史栈
# idx_list = [step_id-25, step_id-20, step_id-15, step_id-10, step_id-5, step_id]
# episode 开头不足的历史槽填零

history_stack = torch.zeros(1, 6, 3, 224, 224)  # (B, K, C, H, W)
# history_stack[0, -1] = 当前帧（已 resize + /255）
# history_stack[0, :valid_count] = 历史帧
# history_stack[0, invalid_slots] = 全零（episode 起始 padding）

batch["observation.images.top_head"] = history_stack
```

---

## 8. 两种 Checkpoint 推理差异

| | Hy-VLA-UMI（预训练） | Hy-VLA-RoboTwin（后训练） |
|---|---|---|
| `use_video_encoder` | False | True |
| 图像输入 | `(B, C, H, W)` 单帧 | `(B, 6, C, H, W)` 6 帧历史 |
| 动作解码 | rel_only | rel_abs（需 `norm_stats.pkl` 含 abs 统计量） |
| 输出维度 | `(B, 50, 20)` | `(B, 50, 20)` 或 `(B, 100, 20)` 若 relabs |
| 典型用途 | 迁移学习起点 | RoboTwin 评测 / 直接部署 |

---

## 9. 端到端 Tensor 形状速查

```
┌─────────────────────────────────────────────────────────────────────┐
│                        推理 Tensor 形状速查表                          │
├──────────────────┬──────────────────────┬───────────────────────────┤
│ 阶段              │ Tensor               │ Shape                     │
├──────────────────┼──────────────────────┼───────────────────────────┤
│ 原始图像          │ rgb uint8            │ (H, W, 3)                 │
│ 预处理后图像       │ img float            │ (1, K, 3, 224, 224)       │
│ 原始 EE 状态      │ eepose               │ (16,)  wxyz               │
│ 归一化状态         │ state                │ (1, 32)  前20维有效         │
│ 语言 Token        │ lang_tokens          │ (1, 64)                   │
│ Prefix 嵌入       │ prefix_embs          │ (1, S, 2048)              │
│ 噪声动作          │ x_t                  │ (1, 50, 32)               │
│ 速度场            │ v_t                  │ (1, 50, 32)               │
│ 网络输出          │ pred                 │ (1, 50, 32)               │
│ 有效动作          │ pred[..., :20]       │ (1, 50, 20)               │
│ 单步动作          │ select_action 返回    │ (1, 20)                   │
│ 解码后 EE 指令     │ actions_abs          │ (50, 16)  xyzw            │
│ RoboTwin 控制     │ take_action 输入      │ (16,)  wxyz               │
└──────────────────┴──────────────────────┴───────────────────────────┘
```

---

## 10. 常见问题

**Q: 图像必须是 224×224 吗？**  
A: 不需要。输入可以是任意分辨率（如 480×640），`prepare_images` 会 aspect-ratio-preserving resize 到 224×224 并 padding。

**Q: 状态可以不归一化直接送入吗？**  
A: 不建议。网络训练时使用 `(state - qpos_mean) / qpos_std` 归一化。RoboTwin wrapper 会自动处理；直接调用 `HyVLA` 时需自行归一化。

**Q: 推理需要 GPU 吗？**  
A: 强烈建议使用 CUDA + bfloat16。CPU 推理极慢且 flash-attn 仅支持 GPU。

**Q: 如何加速推理？**  
A: Prefix KV Cache 已启用（`use_cache=True`）；10 步去噪中 Prefix 只前向一次。可进一步减少 `num_steps`（牺牲精度）或使用异步部署栈。

---

## 11. 参考

- 模型结构：[`model.md`](model.md)
- Smoke test：[`scripts/quick_start.py`](Hy-Embodied-0.5-VLA/scripts/quick_start.py)
- RoboTwin 部署：[`robotwin_eval/deploy_policy.py`](Hy-Embodied-0.5-VLA/robotwin_eval/deploy_policy.py)
- 位姿变换：[`robotwin_eval/transforms.py`](Hy-Embodied-0.5-VLA/robotwin_eval/transforms.py)
- 权重：[Hy-VLA-RoboTwin](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-RoboTwin) / [Hy-VLA-UMI](https://huggingface.co/tencent/Hy-Embodied-0.5-VLA-UMI)
