# diff-prune 中的 Wanda 结构化剪枝梳理

本文件整理 `/home/dh2121/code/diff-prune` 仓库中 Wanda 结构化剪枝的实现细节，涵盖：

1. 是否支持 Wanda 结构化剪枝及入口参数；
2. FFN（`ff.net.2 / ff_context.net.2`）的剪枝粒度及残差连接为什么不会错位；
3. Attention（`to_out.0 / to_add_out` 以及 `to_q/k/v`、`add_q/k/v_proj`）的联合剪枝流程。

---

## 一、是否支持 Wanda 结构化剪枝

**结论：完整支持 channel / head 级别的 Wanda 结构化剪枝（不仅仅是 unstructured 或 N:M 半结构化）。**

### 1.1 核心类

Wanda 结构化剪枝的核心类定义在 `lib/wanda.py`：

- `Wanda_Structured`：处理 `ff.net.2`、`ff_context.net.2`、`ff.net.0.proj`、`ff_context.net.0.proj` 等 FFN 投影层，按列（输入通道）聚合分数，直接删通道。

```156:255:lib/wanda.py
class Wanda_Structured(object):
    """
    Wanda Structured Pruning Implementation Base.
    Instead of clearing discrete points, it aggregates scores across each column (i.e., over output channels),
    physically truncating and obliterating channels by directly comparing entire column scores ...
    """
    ...
    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        ...
        error = W_metric.sum(dim=0)
        target_columns = round(self.columns // headsize * sparsity) * headsize
        ...
        if headsize > 1:
            head_sort_idx = error.view(-1, headsize).sum(1).argsort()
            ...
```

- `Wanda_Structured_Joint_Attn`：专门处理 `attn.to_out.0` 与 `attn.to_add_out`（图像流和文本流共用 attention 头），用 Reciprocal Rank Fusion (RRF) 联合决策该丢弃哪些 head。

```263:381:lib/wanda.py
class Wanda_Structured_Joint_Attn(object):
    """
    Wanda Joint Attention Structural Aggregator.
    Specifically designed for bounding evaluations on tightly coupled projection blocks like 
    attn.to_out.0 and attn.to_add_out ...
    """
    ...
    head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()])
```

### 1.2 调度器 `prune_wanda_structured`

在 `lib/prune.py` 中有完整的管线实现：hook、激活统计、调用 `struct_prune`，并通过 `torch_pruning` 物理收缩张量、删除注意力头。

```1017:1163:lib/prune.py
def prune_wanda_structured(args, pipe, target_modules, dev, timestep_weight=None):
    """
    Structured Wanda operational flow function. ...
    After calculating the column index set (idx) intended for pruning elimination, 
    it passes these indices directly down to the underlying `torch_pruning` operators.
    """
    ...
    if module_name == 'attn.to_out.0':
        module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
        pruner_dict[(block_idx, module_name)] = Wanda_Structured_Joint_Attn(module, module_2, block_idx, args)
    ...
    pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
```

### 1.3 `main.py` 的入口参数

```91:92:main.py
parser.add_argument("--sparsity_type", type=str, default="unstructured", choices=["unstructured", "4:8", "2:4", "structured"])
parser.add_argument("--prune_method", type=str, choices=["magnitude", "wanda", "wanda_structured", "OBS-Diff", "OBS-Diff-Structured", "dsnot", "magnitude_structured"])
```

dispatch 分支：

```290:306:main.py
elif args.prune_method == "wanda_structured":
    ...
    prune_wanda_structured(args, pipe, target_modules, device, timestep_weight=timestep_weight)
```

### 1.4 使用命令示例

参考现有脚本（如 `scripts/OBS_Diff_Structured.sh`），把 `--prune_method` 改为 `wanda_structured`、`--sparsity_type` 设为 `structured` 即可：

```bash
python main.py \
    --prune_method wanda_structured \
    --sparsity_type structured \
    --sparsity_ratio 0.25 \
    --num_samples 128 \
    --batch_size 4 \
    --num_inference_steps 28 \
    --num_pruned_groups 4 \
    --percdamp 0.01 \
    --save_model /path/to/pruned_wanda_structured
```

### 1.5 几点注意事项

1. **`--adp_sparsity`（OWL-gate 自适应稀疏分配）目前只在 unstructured Wanda 分支里实现**，结构化分支会在 `prepare_wanda_owl_gate_blockwise_sparsity` 里直接报错：

    ```446:451:lib/prune.py
    if args.sparsity_type != "unstructured":
        raise ValueError(
            "--adp_sparsity currently only supports --sparsity_type unstructured in the Wanda path. ..."
        )
    ```
    所以做 Wanda 结构化时不要开 `--adp_sparsity`。

2. **结构化粒度**：attention 走 head（`headsize=64`，整头剪），FFN 走输入通道（`ff.net.0.proj` 出通道 + `ff.net.2` 入通道成对收缩），由 `torch_pruning` 物理缩小矩阵（不是仅置零）。

3. **Gate (Mod-Wanda) 扩展** 也在结构化类里支持：开 `--use_gate` 时会把 AdaLN 的 gate 幅值注入到 metric 里（见 `Wanda_Structured.struct_prune` 中的 `gate_scaling` 那段）。

---

## 二、FFN 部分：`ff_context.net.2` 输出通道和残差连接问题

> 疑问：`ff_context.net.2` 输出通道被删除之后，怎么和后面的残差连接对上维度？

**答：代码里其实没有删 `ff_context.net.2` 的输出通道。** `Wanda_Structured` 剪的是**输入通道（columns / in_features）**，对 FFN 而言就是 FFN 的**中间隐层维度**，所以输出维度保持不变，残差自然对得上。

### 2.1 `Wanda_Structured` 打分的到底是哪一维

看 `lib/wanda.py` 里统计量的形状：

```170:175:lib/wanda.py
self.rows = W.shape[0]     # out_features
self.columns = W.shape[1]  # in_features

# Track norm statistics for each inflow channel across global diffusion time
self.scaler_row = torch.zeros((self.columns,), device=self.dev)
```

`scaler_row` 长度为 `columns = in_features`，评分沿 output 方向聚合：

```228:243:lib/wanda.py
# For structured deletion: score sum along the output channels (dim=0) 
# (forming aggregated expectation of each input channel's overall importance)
error = W_metric.sum(dim=0)

target_columns = round(self.columns // headsize * sparsity) * headsize
...
column_sort_idx = error.argsort()

# Select the lowest-performing input columns
pruned_idx = column_sort_idx[:target_columns]
```

因此 `struct_prune` 返回的 `idx` 是 `ff_context.net.2` 的**输入通道索引**，即 FFN 的隐藏维度（通常是 `4 * dim`）。

### 2.2 `prune_wanda_structured` 怎么配对收缩

```1126:1130:lib/prune.py
if module_name == "ff_context.net.2":
    target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
    id = idx.tolist()
    tp.prune_linear_in_channels(target_layer, id)       # net.2 的 in_features 减
    tp.prune_linear_out_channels(target_layer_in, id)   # net.0.proj 的 out_features 减
```

等价于把 FFN 结构从：

```
x -> net.0.proj (dim -> 4*dim) -> GELU -> net.2 (4*dim -> dim) -> + residual
```

收缩成：

```
x -> net.0.proj (dim -> 4*dim - k) -> GELU -> net.2 (4*dim - k -> dim) -> + residual
```

两头一起裁掉 `k` 个隐藏通道，`net.2` 的 `out_features` 依然是原来的 `dim`，残差连接当然对得上。

`ff.net.2`（图像流）完全同样处理：

```1120:1124:lib/prune.py
if module_name == "ff.net.2":
    target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
    id = idx.tolist()
    tp.prune_linear_in_channels(target_layer, id)
    tp.prune_linear_out_channels(target_layer_in, id)
```

### 2.3 命名导致的误解

类里注释写的是 `"pruned columns"`，加上变量名叫 `column_mask`，容易让人以为是删 `net.2` 的"输出列"。实际上 PyTorch 里 `nn.Linear.weight` 形状为 `[out_features, in_features]`，该仓库约定：

- `rows = out_features`
- `columns = in_features`
- 结构化剪枝删的是 `columns`，即**输入通道**

因此对于 `ff.net.2 / ff_context.net.2` 这两个"下投影层"，剪枝作用在 FFN 的**瓶颈 / 隐层维度**，不会触及和残差相连的主干 `dim`，不存在维度不匹配的问题。

---

## 三、Attention 部分是如何被剪枝的

Attention 块是整个结构化剪枝里**最复杂也最关键**的部分，因为它涉及两条并行的数据流（图像流 `attn.to_q/k/v → to_out.0`、文本流 `attn.add_q/k/v_proj → to_add_out`），而且必须**按 head 为最小单元整体裁剪**。

### 3.1 为什么必须用 `Joint` 专类

图像流和文本流虽然是两条独立的线性投影，但它们在 self-attention 内部会**拼在一起**做 attention：

```
x_img --to_q/k/v-->  q_img,k_img,v_img  ┐
                                        ├─ concat -> scaled_dot_product_attn
x_txt --add_q/k/v--> q_txt,k_txt,v_txt  ┘                 │
                                                          ▼
                              split back ─┬──> to_out.0 ──> +x_img (残差)
                                          └──> to_add_out ─> +x_txt (残差)
```

也就是说**同一个 head 维度既是 `to_out.0` 的输入通道，又是 `to_add_out` 的输入通道**。如果两边各自独立打分，很可能一边想裁 head 3、另一边想裁 head 5，导致 head 结构错位，attention 根本跑不起来。所以专门写了 `Wanda_Structured_Joint_Attn`，把两边绑定在一起决策。

### 3.2 打分阶段：两路激活独立统计

注册 hook 时，对同一个 pruner 挂两个入口，用 `layer_name` 区分分流：

```1065:1078:lib/prune.py
if module_name == 'attn.to_out.0':
    module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
    pruner_dict[(block_idx, module_name)] = Wanda_Structured_Joint_Attn(module, module_2, block_idx, args)
    hook_fn  = create_hook_fn_Joint_Attn(block_idx, module_name,      pruner_dict, timestep_weight)
    hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
    hooks.append(module.register_forward_hook(hook_fn))
    hooks.append(module_2.register_forward_hook(hook_fn2))
```

`Wanda_Structured_Joint_Attn` 内部维护两套独立的 Wanda 激活统计 `scaler_row_1 / scaler_row_2`：

```296:325:lib/wanda.py
def add_batch(self, inp, out, layer_name, W_new, gate=None):
    ...
    if layer_name == "attn.to_out.0":
        ...
        self.scaler_row_1 += torch.sum(inp.float() ** 2, dim=0)
        ...
    elif layer_name == "attn.to_add_out":
        ...
        self.scaler_row_2 += torch.sum(inp.float() ** 2, dim=0)
```

推理过程中，每一步 denoise 都会把实时激活的 L2 能量累计到对应通道，再乘以 `current_weight` 做时间步加权（Gate-Wanda 扩展时还会乘 AdaLN gate）。这样就对"图像流 → to_out.0"和"文本流 → to_add_out"各自得到一份输入通道重要性。

### 3.3 决策阶段：以 head 为粒度 + RRF 融合

核心思想：**把每个 head 内部 64 个通道的分数求和，作为该 head 的整体重要性；两路分别排序，再用 RRF 融合成统一排名。**

```358:376:lib/wanda.py
# Sub-components evaluate their Wanda Metric expectations individually
error_1 = W_metric_1.sum(dim=0)   # 图像流每个通道打分
error_2 = W_metric_2.sum(dim=0)   # 文本流每个通道打分

target_columns_1 = round(self.to_out_columns // headsize * sparsity) * headsize
target_columns_2 = round(self.to_add_out_columns // headsize * sparsity) * headsize
assert target_columns_1 == target_columns_2   # 两流必须裁同样数量的 head
...

if headsize > 1:
    head_sort_idx_1 = error_1.view(-1, headsize).sum(1).argsort()   # 图像流按 head 排序
    head_sort_idx_2 = error_2.view(-1, headsize).sum(1).argsort()   # 文本流按 head 排序

    # Using RRF to fuse dual attention group (Head) scores into unified deployment discard list
    head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()])
    sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)

    column_sort_idx = torch.hstack([torch.arange(x*headsize, x*headsize+headsize) for x in sorted_heads])
```

几个要点：

1. **`headsize=64`** 是调用处硬编码的 SD3 attention head dim（见 `prune.py` L1106-1110）。
2. **`error.view(-1, headsize).sum(1)`** 把 `[channels]` 重新视为 `[num_heads, 64]`，沿 head 内聚合成 `[num_heads]` 分数。
3. **RRF (Reciprocal Rank Fusion, k=60)**：两个排序列表里，同一个 head 的位次越靠前得分越高（\(1/(k+\text{rank}+1)\)）。融合后得到所有 head 的统一分数，越高越该保留；反向取 `[:target_columns]` 即为要删的 head。
4. 之所以用 RRF 而不是加权平均，是因为两路激活能量量纲差很多（prompt 的 token 数远少于 latent patches），直接相加会被图像流压制；用排名融合天然归一化。

最终得到的 `pruned_idx`（长度 = 删的 head 数 × 64）是**对两条流都生效的同一组通道索引**，保证了 head 同步裁剪。

### 3.4 物理收缩：连带 8 个投影层 + 更新 `attn.heads`

拿到被删 head 的索引之后，在 `prune_wanda_structured` 里用 `torch_pruning` 把 8 个投影层的对应维度物理删掉：

```1141:1161:lib/prune.py
if module_name == 'attn.to_out.0':
    target_add_layer   = get_module_by_name(blocks[block_idx], "attn.to_add_out")
    target_q_layer     = get_module_by_name(blocks[block_idx], "attn.to_q")
    target_k_layer     = get_module_by_name(blocks[block_idx], "attn.to_k")
    target_v_layer     = get_module_by_name(blocks[block_idx], "attn.to_v")
    target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
    target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
    target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
    idx_1 = idx_1.tolist()

    # 入口侧：缩 in_features
    tp.prune_linear_in_channels(target_layer,     idx_1)   # to_out.0
    tp.prune_linear_in_channels(target_add_layer, idx_1)   # to_add_out

    # 出口侧：缩 out_features（q/k/v 的输出就是 attention 拼接通道）
    tp.prune_linear_out_channels(target_q_layer,     idx_1)
    tp.prune_linear_out_channels(target_k_layer,     idx_1)
    tp.prune_linear_out_channels(target_v_layer,     idx_1)
    tp.prune_linear_out_channels(target_add_k_layer, idx_1)
    tp.prune_linear_out_channels(target_add_q_layer, idx_1)
    tp.prune_linear_out_channels(target_add_v_layer, idx_1)

    print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
    pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
    print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
```

各层实际发生的事情如下：

| 层 | 剪哪一维 | 原因 |
|---|---|---|
| `to_q/k/v` | `out_features` ↓ | 这些 head 不再产生 Q/K/V |
| `add_q/k/v_proj` | `out_features` ↓ | 文本流的 Q/K/V 同样不再产生这些 head |
| `to_out.0` | `in_features` ↓ | 拼接后的 attention 输出少了这些 head |
| `to_add_out` | `in_features` ↓ | 同上，文本流侧 |
| `attn.heads` | `-= k/64` | `scaled_dot_product_attention` 的 reshape 要对得上 |

**注意**两个 `to_*_out` 的 `out_features`（回到主干 `dim`）没动，所以两条流各自的残差 `x_img + attn_out`、`x_txt + attn_add_out` 都能正常相加 —— 和 FFN 的情况是同一种思路。

### 3.5 整体管线

1. `prune_wanda_structured` 遍历 `selected_block_indices`，收集待剪模块。
2. 对含 `attn.to_out.0` 的 block 创建 `Wanda_Structured_Joint_Attn(to_out.0, to_add_out)`，挂双 hook。
3. 跑 `args.num_samples / batch_size` 次扩散推理，每一步 denoise：
   - `to_out.0` 和 `to_add_out` 的 forward_hook 分别调用 `add_batch(..., layer_name=...)` 积累各自的 `scaler_row_*`；
   - 同步地，`norm1 / norm1_context` 的 hook 可选地把 AdaLN `c_gate_msa` 缓存进 `global_gates_storage`（开 `--use_gate` 时才用）。
4. 推理结束后调用 `struct_prune(sparsity, headsize=64)`：各自算 Wanda metric → 按 head 求和 → 排序 → RRF 融合 → 输出统一的 head 索引集合。
5. `torch_pruning` 对 8 个投影层物理收缩，并把 `attn.heads` 计数相应减小。
6. 释放统计张量、清 CUDA 缓存，进入下一组。

---

## 四、一句话总结

- **FFN 部分**：剪的是 `ff.net.0.proj` 的 `out_features` + `ff.net.2` 的 `in_features`，即 FFN 的**隐藏维度**；`ff_context.*` 同理。`net.2` 的输出维度保持为 block 的 `dim`，残差连接无缝对齐。
- **Attention 部分**：以 **head 为最小结构单元**，以 Wanda metric \((|W|\cdot\|X\|)\) 为打分，用 **RRF 融合图像流与文本流** 得到一致的删除 head 集合；然后 `torch_pruning` 同步缩减 `q/k/v/add_q/k/v_proj` 的 `out_features` 和 `to_out.0 / to_add_out` 的 `in_features`，并把 `attn.heads` 减去相应数量；`to_out.0 / to_add_out` 的 `out_features` 保持不变，残差连接依旧成立。
- **整体**：`--prune_method wanda_structured --sparsity_type structured` 即可启用；注意不要和 `--adp_sparsity` 同用（后者只在 unstructured 分支实现）。
