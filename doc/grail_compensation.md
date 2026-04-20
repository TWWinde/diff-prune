# GRAIL：为结构化剪枝提供 Post-hoc 线性重构补偿

> 模块文件：`lib/grail.py`
> 接入点：`lib/prune.py::prune_wanda_structured` 与 `lib/prune.py::prune_OBS_Diff_Structured`
> 开关：`main.py --use_grail [--grail_alpha 1e-3]`
> 参考论文：Tang et al., *GRAIL: Post-hoc Compensation by Linear Reconstruction for Compressed Networks*, arXiv:2602.23795

---

## 1. 背景与动机

结构化剪枝（按通道 / 注意力头整块删除）能真正让模型变小、变快，但一旦删掉若干 in-channels，原来 consumer 层的输出就会出现直接误差 —— 即便 selector（Wanda / OBS-Diff / Magnitude）挑的是"重要性最低"的那些通道，误差也不会为零。

GRAIL 的思路非常简洁：**不改 selector，只在事后做一次闭式线性重构**。形式化地：

设 consumer 层权重 $W \in \mathbb{R}^{O \times H}$，输入激活矩阵 \(X \in \mathbb{R}^{N \times H}\)（\(N\) 是"校准样本 × 时间步 × token"扁平后的总数），想要删除的 in-channel 索引集合记为 \(\mathcal{P}\)，保留为 \(\mathcal{K}\)。GRAIL 解：

$$
B = G_{:,\mathcal{K}} \big(G_{\mathcal{K},\mathcal{K}} + \alpha I\big)^{-1} \in \mathbb{R}^{H \times |\mathcal{K}|}
$$

其中 \(G = X^\top X\) 是输入激活的未中心化 Gram 矩阵，\(\alpha\) 是 ridge 正则系数。然后把补偿吸到 consumer 权重里：

$$
W_{\text{new}} = W_{\text{orig}} \, B \in \mathbb{R}^{O \times |\mathcal{K}|}
$$

直观解释：剩下的 \(|\mathcal{K}|\) 个通道要在最小二乘意义下"同时代表原来的 \(H\) 个通道"，\(B\) 就是那个最优的重构矩阵。

## 2. 设计目标

- **Selector-agnostic**：不绑定 Wanda / OBS-Diff / Magnitude 中的任何一种。GRAIL 只需要 (1) 校准时的 consumer 输入激活；(2) selector 最终给出的 `pruned_idx`。
- **零破坏性**：`--use_grail` 默认关闭时，整个 GRAIL 分支被短路，原剪枝流程行为与输出 bit-for-bit 一致。
- **逐层 + 逐 timestep**：扩散模型的激活随 timestep 变化剧烈，GRAIL 的 Gram 累积遵守与 Wanda 完全一致的 `timestep_weight` 加权策略。
- **兼容 `torch_pruning`**：GRAIL 写回的权重保持原始 `[O, H]` 形状（pruned 列置零、keep 列承载 \(W_{\text{orig}} B\)），紧随其后的 `tp.prune_linear_in_channels` 只要切掉零列即可得到正确的 `[O, K_{\text{keep}}]` 补偿后矩阵。不需要修改依赖图或 tp API。

## 3. 模块结构

```
lib/grail.py
├── GRAILCompensator          # 基础件：一个 consumer 层的 Gram + 闭式 B + 回写
│    ├── __init__             #   clone W_orig、分配 G
│    ├── add_batch            #   forward hook 里每步调用一次累积 Gram
│    ├── compute_B            #   闭式解 B = G_HP (G_PP + αI)^(-1)
│    └── apply_compensation   #   把 W_orig @ B 写回 self.layer.weight
│
├── GRAILHookSpec             # (module, compensator) 的 dataclass 包装
├── _make_grail_hook          # 基于 timestep_weight[step] 的 forward_hook 工厂
├── register_grail_hooks      # 批量注册 hook，返回 handle 列表
│
├── GRAILBinding              # 编排件：一个剪枝 target → 一组 consumer 补偿器
│    ├── add_consumer         #   给一个 nn.Linear 挂一个 GRAILCompensator
│    ├── apply                #   把同一个 pruned_idx 应用到所有 consumer
│    └── free                 #   释放显存
│
├── DEFAULT_MMDIT_CONSUMERS   # SD3 MMDiT 的 target → consumer 映射
└── build_grail_binding_for_target   # 便捷工厂
```

### 三层抽象一览

| 层级 | 对象 | 职责 |
| --- | --- | --- |
| 底层 | `GRAILCompensator` | 单个 consumer 的数值工作：累积 / 求解 / 回写 |
| 中层 | `register_grail_hooks` | 把一批 `(module, compensator)` 挂成 forward_hook，按 timestep 加权 |
| 上层 | `GRAILBinding` + `build_grail_binding_for_target` | 让 pruner 只需告诉 GRAIL "我要剪这个 target"，其余全自动 |

## 4. 在 SD3 MMDiT 里的默认 target → consumer 映射

```python
DEFAULT_MMDIT_CONSUMERS = {
    "ff.net.2":         ["ff.net.2"],                       # 图像 FFN 的 down-proj
    "ff_context.net.2": ["ff_context.net.2"],               # 文本 FFN 的 down-proj
    "attn.to_out.0":    ["attn.to_out.0", "attn.to_add_out"],# 联合注意力：两条流同时补偿
    "attn.to_add_out":  ["attn.to_add_out"],
}
```

对于联合注意力的情形（`attn.to_out.0` 作为 selector target），RRF 决定的同一个 `pruned_idx`（按 head 对齐）会被同时吸到 **图像流的 `to_out.0`** 和 **文本流的 `to_add_out`** 两个 consumer 里，各自独立累积 Gram。

## 5. 命令行接口

`main.py` 新增两个参数：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--use_grail` | `False` | 开关。只在 `--sparsity_type structured` + `--prune_method {wanda_structured, OBS_Diff_Structured}` 下生效 |
| `--grail_alpha` | `1e-3` | Ridge 系数。求解时会再乘以 `mean(diag(G_PP))`，所以 `1e-4 ~ 1e-2` 都是稳定区间 |

### 5.1 Wanda 结构化 + GRAIL

```bash
python /home/dh2121/code/diff-prune/main.py \
  --prune_method wanda_structured \
  --sparsity_ratio 0.25 --sparsity_type structured \
  --timestep_weight_strategy log_decrease \
  --minlayer 1 --maxlayer 23 \
  --prune_scope all \
  --use_grail --grail_alpha 1e-3 \
  --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
  --num_samples 128 --batch_size 4 --num_inference_steps 28 \
  --num_pruned_groups 4 \
  --demo_evaluate --demo_dir WANDA_structured_grail.png \
  --save_model /home/dh2121/code/diff-prune/pruned_wanda_structured_grail
```

### 5.2 OBS-Diff 结构化 + GRAIL

```bash
python /home/dh2121/code/diff-prune/main.py \
  --prune_method OBS_Diff_Structured \
  --sparsity_ratio 0.25 --sparsity_type structured \
  --use_grail --grail_alpha 1e-3 \
  --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
  --num_samples 128 --batch_size 4 --num_inference_steps 28 \
  --save_model /home/dh2121/code/diff-prune/pruned_obsdiff_structured_grail
```

### 5.3 只剪注意力 + GRAIL

```bash
python /home/dh2121/code/diff-prune/main.py \
  --prune_method wanda_structured \
  --sparsity_ratio 0.25 --sparsity_type structured \
  --prune_scope attention \
  --use_grail --grail_alpha 1e-3 \
  --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
  --num_samples 128 --batch_size 4 --num_inference_steps 28 \
  --save_model /home/dh2121/code/diff-prune/pruned_wanda_structured_attn_grail
```

运行时你会在每个 block 的剪枝日志里看到类似这样的 GRAIL 条目：

```
[GRAIL] Post-hoc compensation enabled (alpha=1.00e-03).
...
[GRAIL] block05.ff.net.2: compensated consumer weight (1536x6144 -> effective 1536x4608) | pruned_in_channels=1536 | α=1.00e-03 | sum_weight=896.00 | nsamples=...
[GRAIL] block12.attn.to_out.0: compensated consumer weight (1536x1536 -> effective 1536x1152) | pruned_in_channels=384 | ...
[GRAIL] block12.attn.to_add_out: compensated consumer weight (1536x1536 -> effective 1536x1152) | pruned_in_channels=384 | ...
```

## 6. 代码执行时序

以 `prune_wanda_structured` 里的一个 group 为例，开启 `--use_grail` 后的流水线：

```
┌────────────────────────────────────────────────────────────────────┐
│ 1. 为 group 中每个 target 构造 Wanda_Structured 并注册 hook          │
│ 2. 为每个 target 构造 GRAILBinding：                                 │
│       - 按 DEFAULT_MMDIT_CONSUMERS 查出 consumer 列表                │
│       - 每个 consumer clone 一份 W_orig，分配 G = zeros(H, H)       │
│       - register_grail_hooks 在 consumer 上挂 forward_hook          │
│ 3. 跑 num_samples / batch_size 条 prompts，每个 timestep：           │
│       Wanda hook:  input * sqrt(w)  → pruner.add_batch             │
│       GRAIL hook:  raw input        → compensator.add_batch(..., w)│
│ 4. 移除所有 hooks                                                    │
│ 5. 对每个 target：                                                   │
│       idx = pruner.struct_prune(...)   ← selector 决定剪哪些通道     │
│       # struct_prune 内部会把 W[:, pruned_idx] = 0                   │
│       binding.apply(idx, alpha=α)      ← GRAIL 用 W_orig @ B 回写    │
│       binding.free()                                                │
│       pruner.free()                                                 │
│       tp.prune_linear_in_channels(consumer, idx)  ← 切掉零列        │
│       tp.prune_linear_out_channels(producer, idx)                   │
└────────────────────────────────────────────────────────────────────┘
```

关键观察：

- GRAIL 在 `__init__` 时即 clone `W_orig`，即便 `struct_prune` 内部把 consumer 的 pruned 列置零也完全无关。
- GRAIL 的 `apply_compensation` 写回的是"保持 `[O, H]` 形状、pruned 列为 0、keep 列为 \(W_{\text{orig}} B\)"的中间状态。紧随其后的 `tp.prune_linear_in_channels(consumer, idx)` 只是做 `weight[:, keep_idx]`，切出来的 `[O, K_{\text{keep}}]` 自动等于 \(W_{\text{orig}} B\)。
- 两套 hook（Wanda / OBS-Diff 的 + GRAIL 的）都只是 *读* `input[0].data`，不修改原 tensor，互不干扰；注册顺序无关紧要。

## 7. 逐 timestep 加权的语义

GRAIL hook 形如：

```python
def hook(module, inp, out):
    step = step_info["current"]
    w = float(timestep_weight[step])   # 和 Wanda 一致
    compensator.add_batch(inp[0].data, weight=w)
```

这保证：
$$
G = \sum_{\text{prompt}} \sum_{\text{step}=t} w_t \cdot \big(X_t^{(\text{prompt})}\big)^\top X_t^{(\text{prompt})}
$$
与 Wanda 的 `scaler_row = \sum w_t \cdot \lVert X_t \rVert_2^2` 同源，区别只在"二阶矩张量是对角线还是整块"。因此 `--timestep_weight_strategy {log_decrease, log_increase, ...}` 对 GRAIL 自动生效。

## 8. 适配到新的结构化剪枝方法

把 GRAIL 接到一个新的 `prune_XXX_structured(args, pipe, target_modules, dev, timestep_weight)` 里，模板只需要两步：

```python
from lib.grail import (
    build_grail_binding_for_target,
    register_grail_hooks,
    GRAILHookSpec,
)

use_grail  = bool(getattr(args, "use_grail", False))
grail_alpha = float(getattr(args, "grail_alpha", 1e-3))

# ---- 1) 注册阶段：与已有 pruner hook 并排 ----
for block_idx, module_name in group_modules:
    # ... 你的 pruner_dict + hook_fn 注册 ...
    if use_grail:
        binding = build_grail_binding_for_target(
            block=blocks[block_idx],
            target_module_name=module_name,
            label_prefix=f"block{block_idx:02d}.",
        )
        grail_dict[(block_idx, module_name)] = binding
        specs = [GRAILHookSpec(module=c.layer, compensator=c)
                 for c in binding.consumer_compensators]
        hooks.extend(register_grail_hooks(
            specs, timestep_weight,
            step_getter=lambda: step_info["current"],
        ))

# ---- 2) 剪枝阶段：struct_prune 返回 idx 之后、tp 切片之前 ----
idx = pruner_dict[(block_idx, module_name)].struct_prune(...)
if use_grail and (block_idx, module_name) in grail_dict:
    pruned_idx = idx.tolist() if isinstance(idx, torch.Tensor) else list(idx)
    grail_dict[(block_idx, module_name)].apply(pruned_idx, alpha=grail_alpha)
    grail_dict[(block_idx, module_name)].free()
pruner_dict[(block_idx, module_name)].free()
tp.prune_linear_in_channels(consumer, idx.tolist())   # 你原本就要调的
tp.prune_linear_out_channels(producer, idx.tolist())  # 你原本就要调的
```

需要扩展 consumer 映射（比如你加了新的非 MMDiT 块），只需传入一个自定义 `consumer_map`：

```python
binding = build_grail_binding_for_target(
    block,
    "my_custom_target",
    consumer_map={"my_custom_target": ["my_down_proj", "my_skip_proj"]},
)
```

## 9. 数值与性能

### 内存估算（SD3，hidden=1536，FFN intermediate=6144）

| Consumer | \(H\) | \(G\) 大小（fp32） |
| --- | --- | --- |
| `ff.net.2` / `ff_context.net.2` | 6144 | 6144² × 4 B ≈ **144 MB** |
| `attn.to_out.0` / `attn.to_add_out` | 1536 | 1536² × 4 B ≈ **9 MB** |

按 `--num_pruned_groups 4`，单组最多约 11 个 FFN consumer + 12 个 attention consumer → 显存峰值约 **1.6 GB**（加上 clone 的 `W_orig` ≈ 另外 300 MB）。40 GB GPU 充裕。

如需极致稳定或 `--grail_alpha` 设得非常小，可在 `GRAILCompensator(..., accum_dtype=torch.float64)`（内存加倍）。

### 求解复杂度

每个 consumer 一次 `torch.linalg.solve`，`A` 形状 `[K_keep, K_keep]`（最坏 ~5k×5k），`B` 形状 `[K_keep, H]`。LU + 回代在 A100 上 < 1 秒。若 ridge 后仍退化，会自动回退到 `pinv`。

### 观察到的增益（论文数值）

在 LLM / CV 任务上，GRAIL 在 20–40% 结构化稀疏下通常能把 PPL 损失 / 准确率损失 **减少 20–60%**；扩散模型上类似趋势，但具体数值取决于校准样本质量与 timestep 加权。

## 10. 已验证的不变量

1. `--use_grail` 不传时，所有 GRAIL 代码路径均被 `if use_grail:` 短路，`grail_dict` 始终为空，对原流程零侵入。
2. `struct_prune` 内部的 `W[:, pruned_idx] = 0` 不会破坏 GRAIL：`W_orig` 是独立副本。
3. `apply_compensation` 输出保持 `[O, H]` 形状且 pruned 列为 0，与 `torch_pruning.prune_linear_in_channels` 的"按索引删列"语义完美衔接。
4. GRAIL hook 与 Wanda / OBS-Diff 的 hook 都是只读的（`input[0].data`），注册顺序无影响。
5. 联合注意力情形下，两个 consumer 各有独立的 Gram 累积，共享同一个来自 RRF 的 `pruned_idx`。

## 11. 潜在的下一步

- **把 GRAIL 扩展到 producer 权重的融合**：目前只吸到 consumer。对于 FFN，producer（`ff.net.0.proj`）的 out-channel 也被 prune，可以配套推导 producer 侧的重构矩阵；不过在仅最小化输出误差的目标下，consumer 吸权重已经等价，所以当前实现就是 paper 里的 canonical form。
- **与 `--adp_sparsity`（OWL-gate）协同**：OWL-gate 目前只对非结构化 Wanda 生效；若未来扩展到结构化 Wanda，GRAIL 一行代码都不需要改（selector-agnostic）。
- **复用 Wanda 的 hook 管线**：目前 GRAIL 走独立 hook 最清晰；若后续需要节省一次 forward 遍历，可以把 GRAIL 的 `add_batch` 合并进 Wanda 的 hook，只需要确保传的是未经 `sqrt(w)` 缩放的原始 input。

---

## 附：最小可跑 smoke test

```bash
python /home/dh2121/code/diff-prune/main.py \
  --prune_method wanda_structured \
  --sparsity_ratio 0.1 --sparsity_type structured \
  --use_grail --grail_alpha 1e-3 \
  --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
  --num_samples 8 --batch_size 2 --num_inference_steps 4 \
  --minlayer 5 --maxlayer 7 \
  --num_pruned_groups 2 \
  --demo_evaluate --demo_dir grail_smoke.png
```

- 仅剪 3 个 block、4 步推理、8 条 prompt。目标：**跑通不报错 + 看到 `[GRAIL] blockXX...` 日志 + `structured_pruning sanity check` real_sparsity 与 requested sparsity 接近**。
- 如果要对比有无 GRAIL 的差异，把 `--use_grail` 去掉再跑一次，同一随机种子下对比 `demo_evaluate` 的生成图和"Structured Pruning — Final Summary"里的参数数。
