import time 
import heapq 
import torch 
import torch.nn as nn 
from .OBS_Diff import OBS_Diff 
from .OBS_Diff_Structured import OBS_Diff_Structured, OBS_Diff_Structured_Joint_Attn
from .wanda import Wanda, Wanda_Structured, Wanda_Structured_Joint_Attn
from .grail import (
    GRAILBinding,
    build_grail_binding_for_target,
    register_grail_hooks,
)
from collections import defaultdict
from .dataloader import get_loaders 
from collections import OrderedDict
import numpy as np
import torch_pruning as tp


def get_module_by_name(layer, name):
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)
    return module

def find_layers(module, layers=[nn.Linear], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

def check_sparsity(transformer_model, target_names):
    print("\n" + "="*50)
    print("Calculating Sparsity for Target Modules...")
    print("="*50)

    all_linear_layers = find_layers(transformer_model)

    individual_sparsities = OrderedDict()
    
    total_target_params = 0
    total_target_zeros = 0


    for layer_name, layer_module in all_linear_layers.items():
        is_target = False
        for target_suffix in target_names:
            if layer_name.endswith(target_suffix):
                is_target = True
                break
        
        if is_target:
            weight = layer_module.weight
            
            if weight.numel() > 0:
                zeros = torch.sum(weight == 0).item()
                total = weight.numel()
                sparsity_percentage = (zeros / total) * 100 if total > 0 else 0
                
                individual_sparsities[layer_name] = sparsity_percentage
                
                total_target_zeros += zeros
                total_target_params += total

    print("--- Individual Module Sparsity ---")
    if not individual_sparsities:
        print("No target modules found.")
    else:
        for name, sparsity in individual_sparsities.items():
            print(f"{name:<50s} | Sparsity: {sparsity:.4f}%")
            
    print("--- Aggregate Sparsity for Targets ---")
    if total_target_params > 0:
        aggregate_percentage = (total_target_zeros / total_target_params) * 100
        print(f"Total Parameters in Target Modules : {total_target_params}")
        print(f"Zero Parameters in Target Modules  : {total_target_zeros}")
        print(f"Overall Sparsity of Target Modules : {aggregate_percentage:.4f}%")
    else:
        print("No parameters found in target modules.")
    
    print("\n" + "="*50)
    print("Calculation finished.")
    print("="*50)

    return aggregate_percentage


def _expanded_structured_target_names(target_names):
    """Copy of target suffix list plus dependent layers (same rules as structured check_size)."""
    names = list(target_names)
    if "ff.net.2" in names:
        names.append("ff.net.0.proj")
    if "ff_context.net.2" in names:
        names.append("ff_context.net.0.proj")
    if "attn.to_out.0" in names:
        names.extend([
            "attn.to_add_out",
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
        ])
    return names


def collect_structured_target_stats(transformer_model, target_names):
    """Snapshot parameter counts for structured-pruning target modules (+ dependents)."""
    expanded = _expanded_structured_target_names(target_names)
    all_linear_layers = find_layers(transformer_model)
    per_layer = OrderedDict()
    total_target_params = 0
    for layer_name, layer_module in all_linear_layers.items():
        if not any(layer_name.endswith(s) for s in expanded):
            continue
        w = layer_module.weight
        b = layer_module.bias
        nw = w.numel()
        nb = b.numel() if b is not None else 0
        per_layer[layer_name] = {
            "weight_shape": tuple(w.shape),
            "bias_shape": tuple(b.shape) if b is not None else None,
            "num_params": nw + nb,
        }
        total_target_params += nw + nb
    total_transformer_params = sum(p.numel() for p in transformer_model.parameters())
    return {
        "per_layer": per_layer,
        "total_target_params": total_target_params,
        "total_transformer_params": total_transformer_params,
    }


def check_size(transformer_model, target_names, before_stats=None):
    print("\n" + "="*50)
    print("Checking Size for Target Modules...")
    print("="*50)

    all_linear_layers = find_layers(transformer_model)

    individual_sparsities = OrderedDict()
    individual_sparsities_structured = OrderedDict()
    individual_sparsities_bias = OrderedDict()
    total_target_params = 0
    total_target_zeros = 0

    expanded = _expanded_structured_target_names(target_names)
    for layer_name, layer_module in all_linear_layers.items():
        is_target = False
        for target_suffix in expanded:
            if layer_name.endswith(target_suffix):
                is_target = True
                break

        if is_target:
            weight = layer_module.weight

            if weight.numel() > 0:
                zeros = torch.sum(weight == 0).item()
                total = weight.numel()
                sparsity_percentage = (zeros / total) * 100 if total > 0 else 0

                individual_sparsities[layer_name] = sparsity_percentage
                individual_sparsities_structured[layer_name] = layer_module.weight.shape
                individual_sparsities_bias[layer_name] = layer_module.bias.shape
                total_target_zeros += zeros
                total_target_params += total

    after_stats = collect_structured_target_stats(transformer_model, target_names)

    if before_stats is not None:
        print("\n" + "#" * 56)
        print("# 结构化剪枝 — 参数量（剪枝前 -> 剪枝后）")
        print("# Structured pruning — parameter count (before -> after)")
        print("#" * 56)
        bt = before_stats["total_transformer_params"]
        at = after_stats["total_transformer_params"]
        dt = bt - at
        pct = 100.0 * dt / bt if bt else 0.0
        print(
            f"  [完整 Transformer / Full DiT]  剪枝前: {bt:,}  ->  剪枝后: {at:,}  |  "
            f"减少: {dt:,}  ({pct:.2f}%)"
        )
        print(
            f"  [Full DiT]  before: {bt:,}  ->  after: {at:,}  |  removed: {dt:,}  ({pct:.2f}%)"
        )

        bsub = before_stats["total_target_params"]
        asub = after_stats["total_target_params"]
        dsub = bsub - asub
        psub = 100.0 * dsub / bsub if bsub else 0.0
        print(
            f"  [目标子模块+依赖层 / Target+dep layers]  剪枝前: {bsub:,}  ->  剪枝后: {asub:,}  |  "
            f"减少: {dsub:,}  ({psub:.2f}%)"
        )
        print(
            f"  [Target subset]  before: {bsub:,}  ->  after: {asub:,}  |  "
            f"removed: {dsub:,}  ({psub:.2f}%)"
        )
        print("#" * 56)

        print("\n--- Per-layer detail (weight shape & params) ---")

        print(f"\n{'Layer':<52s} {'Weight shape':<26s} {'Params before -> after':<28s} {'Delta':>12s}")
        all_names = sorted(set(before_stats["per_layer"]) | set(after_stats["per_layer"]))
        for name in all_names:
            pb = before_stats["per_layer"].get(name)
            pa = after_stats["per_layer"].get(name)
            if pb is None:
                wshape = str(pa["weight_shape"])
                row = f"{'(new) ' + name:<52s} {wshape:<26s}"
                print(f"{row} {'n/a':<28s} {'n/a':>12s}")
                continue
            if pa is None:
                wshape = str(pb["weight_shape"])
                print(f"{name:<52s} {wshape:<26s} {pb['num_params']:>12,} -> removed{'':<12} {'n/a':>12s}")
                continue
            nb, na = pb["num_params"], pa["num_params"]
            w_b = str(pb["weight_shape"])
            w_a = str(pa["weight_shape"])
            sh = f"{w_b} -> {w_a}" if w_b != w_a else w_b
            print(f"{name:<52s} {sh:<26s} {nb:>12,} -> {na:<12,} {nb - na:>12,}")

    else:
        # 未记录剪枝前快照时仍打印当前参数量（例如未执行结构化剪枝或 sparsity_ratio=0）
        print("\n结构化 — 当前参数量 / Current parameter count (no before snapshot)")
        print(
            f"  [完整 Transformer]  {after_stats['total_transformer_params']:,}"
        )
        print(
            f"  [目标子模块+依赖层]  {after_stats['total_target_params']:,}"
        )

    print("\n--- Individual Module Sparsity ---")
    if not individual_sparsities:
        print("No target modules found.")
    else:
        for name, sparsity in individual_sparsities.items():
            print(f"{name:<50s} | {individual_sparsities_structured[name]} {individual_sparsities_bias[name]}")

    # -------- Final structured-pruning summary (real sparsity) -------- #
    full_before = before_stats["total_transformer_params"] if before_stats else None
    full_after = after_stats["total_transformer_params"]
    sub_before = before_stats["total_target_params"] if before_stats else None
    sub_after = after_stats["total_target_params"]

    full_real_sparsity = (
        (full_before - full_after) / full_before if full_before else 0.0
    )
    sub_real_sparsity = (
        (sub_before - sub_after) / sub_before if sub_before else 0.0
    )

    print("\n" + "#" * 62)
    print("#  Structured Pruning — Final Summary / 结构化剪枝最终摘要")
    print("#" * 62)
    if before_stats is not None:
        print(
            f"  Full DiT         : "
            f"{full_before:>14,} -> {full_after:>14,} "
            f"| removed {full_before - full_after:>12,} "
            f"| real sparsity = {full_real_sparsity*100:6.2f}%"
        )
        print(
            f"  Target+dep layers: "
            f"{sub_before:>14,} -> {sub_after:>14,} "
            f"| removed {sub_before - sub_after:>12,} "
            f"| real sparsity = {sub_real_sparsity*100:6.2f}%"
        )
    else:
        print(f"  Full DiT (current)          : {full_after:>14,}")
        print(f"  Target+dep layers (current) : {sub_after:>14,}")
        print("  (before snapshot missing; real sparsity not available)")
    print("#" * 62)

    print("\n" + "="*50)
    print("Calculation finished.")
    print("="*50)

    return {
        "before_stats": before_stats,
        "after_stats": after_stats,
        "full_transformer": {
            "before": full_before,
            "after": full_after,
            "removed": (full_before - full_after) if full_before is not None else None,
            "real_sparsity": full_real_sparsity if full_before is not None else None,
        },
        "target_subset": {
            "before": sub_before,
            "after": sub_after,
            "removed": (sub_before - sub_after) if sub_before is not None else None,
            "real_sparsity": sub_real_sparsity if sub_before is not None else None,
        },
        "per_module_shapes": {
            name: {
                "weight_shape": tuple(individual_sparsities_structured[name]),
                "bias_shape": tuple(individual_sparsities_bias[name]),
                "weight_zero_pct": individual_sparsities[name],
            }
            for name in individual_sparsities
        },
    }


def group_modules_with_parallelism(target_pruned_modules, num_groups):

    parallel_sets_rules = [
        {"attn.to_q", "attn.to_k", "attn.to_v", "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj"},
        {"attn.to_out.0", "attn.to_add_out"},
        {"ff_context.net.0.proj", "ff.net.0.proj"},
        {"ff.net.2", "ff_context.net.2"},
    ]
    modules_by_block = defaultdict(list)
    for block_idx, name in target_pruned_modules:
        modules_by_block[block_idx].append(name)

    groupable_items = []
    
    for block_idx in sorted(modules_by_block.keys()):
        block_modules = set(modules_by_block[block_idx])
        processed_modules = set()

        for p_set in parallel_sets_rules:
            intersection = block_modules.intersection(p_set)
            if intersection:
                parallel_unit = [(block_idx, name) for name in sorted(list(intersection))] # 排序以保证确定性
                groupable_items.append(parallel_unit)
                processed_modules.update(intersection)
        
        remaining_modules = block_modules - processed_modules
        for name in sorted(list(remaining_modules)):
            groupable_items.append([(block_idx, name)])

    num_items = len(groupable_items)
    print(f"num_items: {num_items}")
    if num_items == 0:
        return []

    group_size = num_items // num_groups
    remainder = num_items % num_groups
    
    if group_size == 0:
        group_size = 1
        num_groups = num_items
        remainder = 0
    
    final_groups = []
    start_index = 0
    for i in range(num_groups):
        end_index = start_index + group_size + (1 if i < remainder else 0)
        
        # e.g., [ [(0, 'ff.net.2'), (0, 'ff_context.net.2')], [(0, 'attn.to_q')] ]
        current_chunk = groupable_items[start_index:end_index]
        
        flat_group = [module for unit in current_chunk for module in unit]
        final_groups.append(flat_group)
        
        start_index = end_index

    return final_groups


def _is_text_stream_module(module_name):
    return "context" in module_name or "add_" in module_name or "to_add_out" in module_name


def _resolve_block_sparsity(args, block_idx, module_name):
    sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
    if hasattr(args, "text_sparsity_ratio") and args.text_sparsity_ratio is not None and _is_text_stream_module(module_name):
        sparsity = (
            args.text_sparsity_ratio[block_idx]
            if isinstance(args.text_sparsity_ratio, list)
            else args.text_sparsity_ratio
        )
    return sparsity


def _selected_block_indices(args, total_layers):
    explicit = getattr(args, "selected_block_indices", None)
    if explicit is not None:
        unique = sorted({int(idx) for idx in explicit})
        invalid = [idx for idx in unique if idx < 0 or idx >= total_layers]
        if invalid:
            raise ValueError(
                f"selected_block_indices contains invalid entries {invalid}; "
                f"valid range is [0, {total_layers - 1}]."
            )
        return unique

    minlayer = max(int(getattr(args, "minlayer", 0)), 0)
    maxlayer = min(int(getattr(args, "maxlayer", total_layers)), total_layers)
    return list(range(minlayer, maxlayer))


def _create_empty_gate_stat():
    return {"sum_abs": None, "count": 0.0}


def _update_gate_stat(stat, gate, weight=1.0):
    if gate is None:
        return
    gate = gate.detach().float()
    if gate.dim() == 1:
        gate = gate.unsqueeze(0)
    elif gate.dim() > 2:
        gate = gate.reshape(-1, gate.shape[-1])
    per_dim = gate.abs().sum(dim=0).cpu().to(torch.float64)
    if stat["sum_abs"] is None:
        stat["sum_abs"] = torch.zeros_like(per_dim, dtype=torch.float64)
    stat["sum_abs"] += per_dim * float(weight)
    stat["count"] += float(gate.shape[0]) * float(weight)


def _create_lod_accum_hook(block_stats, block_idx, gate_name, timestep_weight=None):
    gate_index = 1 if gate_name.endswith("msa") else 4

    def hook(module, inp, out):
        if not isinstance(out, tuple) or len(out) <= gate_index:
            return
        weight = 1.0
        if timestep_weight is not None:
            step = min(step_info["current"], len(timestep_weight) - 1)
            weight = float(timestep_weight[step])
        _update_gate_stat(block_stats[block_idx]["gates"][gate_name], out[gate_index], weight=weight)

    return hook


def _allocate_block_sparsities_from_lod(
    block_indices,
    block_lods,
    block_param_counts,
    target_sparsity,
    min_block_sparsity,
    max_block_sparsity,
    allocation_exponent=1.0,
):
    active_indices = [idx for idx in block_indices if block_param_counts.get(idx, 0) > 0]
    if not active_indices:
        return {}

    if not 0.0 <= min_block_sparsity <= max_block_sparsity <= 1.0:
        raise ValueError("Require 0 <= min_block_sparsity <= max_block_sparsity <= 1.")
    if not min_block_sparsity <= target_sparsity <= max_block_sparsity:
        raise ValueError(
            f"Target sparsity {target_sparsity:.4f} must lie in "
            f"[{min_block_sparsity:.4f}, {max_block_sparsity:.4f}] for OWL-gate allocation."
        )

    lods = torch.tensor([max(block_lods[idx], 1e-12) for idx in active_indices], dtype=torch.float64)
    params = torch.tensor([max(block_param_counts[idx], 1) for idx in active_indices], dtype=torch.float64)

    def weighted_mean(values):
        return (values * params).sum() / params.sum()

    log_lods = torch.log(lods)
    centered = log_lods - weighted_mean(log_lods)
    weighted_var = weighted_mean(centered.pow(2))
    weighted_std = torch.sqrt(torch.clamp(weighted_var, min=1e-12))

    # Smooth OWL-gate allocation:
    # 1. work in log(LOD) space to compress extreme ratios
    # 2. use tanh to keep blockwise deviation bounded
    normalized = torch.clamp(centered / weighted_std, min=-2.0, max=2.0)
    direction = -torch.tanh(normalized)
    direction = direction - weighted_mean(direction)

    if torch.allclose(direction.abs().max(), torch.tensor(0.0, dtype=direction.dtype)):
        assigned = torch.full_like(direction, fill_value=target_sparsity)
    else:
        direction = direction / torch.clamp(direction.abs().max(), min=1e-12)

        # allocation_exponent now controls how much of the available symmetric span we use.
        symmetric_span = min(
            target_sparsity - min_block_sparsity,
            max_block_sparsity - target_sparsity,
        )
        scale = max(float(allocation_exponent), 0.0) * 0.5 * symmetric_span
        assigned = torch.clamp(target_sparsity + scale * direction, min=min_block_sparsity, max=max_block_sparsity)

        # Small corrective offset so the parameter-weighted mean stays on target even after clipping.
        def weighted_avg_with_offset(offset):
            values = torch.clamp(assigned + offset, min=min_block_sparsity, max=max_block_sparsity)
            return float((values * params).sum().item() / params.sum().item())

        low = -1.0
        high = 1.0
        for _ in range(60):
            mid = 0.5 * (low + high)
            avg = weighted_avg_with_offset(mid)
            if avg < target_sparsity:
                low = mid
            else:
                high = mid
        assigned = torch.clamp(assigned + high, min=min_block_sparsity, max=max_block_sparsity)

    return {idx: float(value) for idx, value in zip(active_indices, assigned.tolist())}


@torch.no_grad()
def prepare_wanda_owl_gate_blockwise_sparsity(args, pipe, target_modules, dev, timestep_weight=None):
    if not getattr(args, "adp_sparsity", False):
        return None

    if args.sparsity_type != "unstructured":
        raise ValueError(
            "--adp_sparsity currently only supports --sparsity_type unstructured in the Wanda path. "
            "The current Wanda N:M/structured paths use fixed pattern sparsity per layer, "
            "so they cannot realize arbitrary blockwise sparsity assignments."
        )

    if isinstance(args.sparsity_ratio, list) or isinstance(args.text_sparsity_ratio, list):
        raise ValueError("--adp_sparsity expects scalar sparsity_ratio/text_sparsity_ratio before allocation.")

    blocks = pipe.transformer.transformer_blocks
    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)
    block_stats = OrderedDict()

    for block_idx in _selected_block_indices(args, len(blocks)):
        block = blocks[block_idx]
        all_module_dict = find_layers(block)
        image_param_count = 0
        text_param_count = 0
        for name in target_modules:
            if name not in all_module_dict:
                continue
            param_count = all_module_dict[name].weight.numel()
            if _is_text_stream_module(name):
                text_param_count += param_count
            else:
                image_param_count += param_count
        if image_param_count == 0 and text_param_count == 0:
            continue
        block_stats[block_idx] = {
            "image_param_count": image_param_count,
            "text_param_count": text_param_count,
            "lod": 0.0,
            "gate_report": {},
            "gates": {
                "gate_msa": _create_empty_gate_stat(),
                "gate_mlp": _create_empty_gate_stat(),
                "c_gate_msa": _create_empty_gate_stat(),
                "c_gate_mlp": _create_empty_gate_stat(),
            },
        }

    if not block_stats:
        raise ValueError("No target blocks found for Wanda OWL-gate allocation.")

    hooks = []
    try:
        for block_idx in block_stats.keys():
            block = blocks[block_idx]
            if hasattr(block, "norm1") and block.norm1 is not None:
                hooks.append(block.norm1.register_forward_hook(_create_lod_accum_hook(block_stats, block_idx, "gate_msa", timestep_weight)))
                hooks.append(block.norm1.register_forward_hook(_create_lod_accum_hook(block_stats, block_idx, "gate_mlp", timestep_weight)))
            if hasattr(block, "norm1_context") and block.norm1_context is not None:
                hooks.append(block.norm1_context.register_forward_hook(_create_lod_accum_hook(block_stats, block_idx, "c_gate_msa", timestep_weight)))
                hooks.append(block.norm1_context.register_forward_hook(_create_lod_accum_hook(block_stats, block_idx, "c_gate_mlp", timestep_weight)))

        print("Collecting OWL-gate statistics for blockwise Wanda sparsity allocation...")
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for batch_idx in range(num_batches):
            prompts = dataloader[batch_idx * batch_size:(batch_idx + 1) * batch_size]
            print(f"  OWL-gate prompts {batch_idx}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed),
            )
    finally:
        for hook in hooks:
            hook.remove()

    outlier_multiplier = args.wanda_owl_outlier_multiplier
    for block_idx, stats in block_stats.items():
        merged_vectors = []
        gate_report = {}
        for gate_name, gate_stat in stats["gates"].items():
            if gate_stat["sum_abs"] is None or gate_stat["count"] <= 0:
                continue
            vector = gate_stat["sum_abs"] / gate_stat["count"]
            mean_abs = float(vector.mean().item())
            threshold = outlier_multiplier * mean_abs
            outliers = int((vector > threshold).sum().item())
            lod = float(outliers / max(int(vector.numel()), 1))
            gate_report[gate_name] = {
                "num_dims": int(vector.numel()),
                "mean_abs": mean_abs,
                "threshold": float(threshold),
                "num_outliers": outliers,
                "lod": lod,
            }
            merged_vectors.append(vector)

        if merged_vectors:
            merged = torch.cat(merged_vectors)
            merged_mean = float(merged.mean().item())
            merged_threshold = outlier_multiplier * merged_mean
            merged_outliers = int((merged > merged_threshold).sum().item())
            stats["lod"] = float(merged_outliers / max(int(merged.numel()), 1))
        else:
            merged_mean = 0.0
            merged_threshold = 0.0
            merged_outliers = 0
            stats["lod"] = 1e-12

        stats["lod"] = max(stats["lod"], 1e-12)
        stats["gate_report"] = {
            "merged_mean_abs": merged_mean,
            "merged_threshold": merged_threshold,
            "merged_outliers": merged_outliers,
            "gates": gate_report,
        }

    block_indices = list(block_stats.keys())
    image_target = float(args.sparsity_ratio)
    text_target = float(args.text_sparsity_ratio) if args.text_sparsity_ratio is not None else image_target

    image_map = _allocate_block_sparsities_from_lod(
        block_indices=block_indices,
        block_lods={idx: block_stats[idx]["lod"] for idx in block_indices},
        block_param_counts={idx: block_stats[idx]["image_param_count"] for idx in block_indices},
        target_sparsity=image_target,
        min_block_sparsity=args.wanda_owl_min_block_sparsity,
        max_block_sparsity=args.wanda_owl_max_block_sparsity,
        allocation_exponent=args.wanda_owl_allocation_exponent,
    )
    text_map = _allocate_block_sparsities_from_lod(
        block_indices=block_indices,
        block_lods={idx: block_stats[idx]["lod"] for idx in block_indices},
        block_param_counts={idx: block_stats[idx]["text_param_count"] for idx in block_indices},
        target_sparsity=text_target,
        min_block_sparsity=args.wanda_owl_min_block_sparsity,
        max_block_sparsity=args.wanda_owl_max_block_sparsity,
        allocation_exponent=args.wanda_owl_allocation_exponent,
    )

    num_layers = pipe.transformer.config.num_layers
    args.sparsity_ratio = [float(image_map.get(idx, image_target)) for idx in range(num_layers)]
    args.text_sparsity_ratio = [float(text_map.get(idx, text_target)) for idx in range(num_layers)]

    args.adp_sparsity_report = {
        "block_lods": {
            idx: {
                "lod": float(block_stats[idx]["lod"]),
                "image_param_count": int(block_stats[idx]["image_param_count"]),
                "text_param_count": int(block_stats[idx]["text_param_count"]),
                "image_sparsity": float(image_map.get(idx, image_target)),
                "text_sparsity": float(text_map.get(idx, text_target)),
                "gate_report": block_stats[idx]["gate_report"],
            }
            for idx in block_indices
        }
    }

    print("\nOWL-gate blockwise sparsity allocation for Wanda:")
    for block_idx in block_indices:
        print(
            f"  Block {block_idx:02d} | LOD {block_stats[block_idx]['lod']:.6f} | "
            f"image sparsity {args.sparsity_ratio[block_idx]:.4f} | "
            f"text sparsity {args.text_sparsity_ratio[block_idx]:.4f}"
        )

    # Backward-compatible alias for older downstream code.
    args.wanda_owl_gate_report = args.adp_sparsity_report
    return args.adp_sparsity_report

# Storage bucket for intercepted Mod-Wanda AdaLN scales/gates
global_gates_storage = {}

def create_norm_hook(block_idx):
    def hook(module, inp, out):
        if block_idx not in global_gates_storage:
            global_gates_storage[block_idx] = {}
        if isinstance(out, tuple) and len(out) >= 5:
            global_gates_storage[block_idx]['gate_msa'] = out[1]
            global_gates_storage[block_idx]['gate_mlp'] = out[4]
    return hook

def create_norm_context_hook(block_idx):
    def hook(module, inp, out):
        if block_idx not in global_gates_storage:
            global_gates_storage[block_idx] = {}
        if isinstance(out, tuple) and len(out) >= 5:
            global_gates_storage[block_idx]['c_gate_msa'] = out[1]
            global_gates_storage[block_idx]['c_gate_mlp'] = out[4]
    return hook

def create_hook_fn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):
        step = step_info["current"]
        pruner = pruner_dict[(block_idx, layer_name)]
        
        # get the input data
        input_data = input[0].data

        current_weight = timestep_weight[step]
        num_samples = input_data.shape[0]
        W_new = current_weight * num_samples
        
        gate = None
        pruner_args = getattr(pruner, 'arg', getattr(pruner, 'args', None))
        if pruner_args is not None and getattr(pruner_args, 'use_gate', False):
            if block_idx in global_gates_storage:
                # Text stream gets gates, image stream safely ignored
                if "attn.to_add_out" in layer_name:
                    gate = global_gates_storage[block_idx].get("c_gate_msa")
                elif "ff_context.net.2" in layer_name:
                    gate = global_gates_storage[block_idx].get("c_gate_mlp")
        
        input_data = input_data * np.sqrt(current_weight)
        
        # Determine signature capability to support fallbacks
        try:
            pruner.add_batch(input_data, output.data, W_new, gate=gate)
        except TypeError:
            # Fallback for simpler magnitude or legacy algorithms 
            pruner.add_batch(input_data, output.data, W_new)
        #msg = f"Updated Hessian for Block {block_idx}, {layer_name}, Step {step}, Input Shape: {input[0].shape}, Weight: {timestep_weight[step]:.4f}"
        #logger.info(msg)  
    return hook_fn

def create_hook_fn_Joint_Attn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):
        step = step_info["current"]
        if layer_name == "attn.to_add_out":
            pruner = pruner_dict[(block_idx, "attn.to_out.0")]
        else:
            pruner = pruner_dict[(block_idx, layer_name)]
        
        # get the input data
        input_data = input[0].data

        current_weight = timestep_weight[step]
        num_samples = input_data.shape[0]
        W_new = current_weight * num_samples
        
        gate = None
        pruner_args = getattr(pruner, 'arg', getattr(pruner, 'args', None))
        if pruner_args is not None and getattr(pruner_args, 'use_gate', False):
            if block_idx in global_gates_storage:
                # Only feed gate to text stream attention
                if layer_name == "attn.to_add_out":
                    gate = global_gates_storage[block_idx].get("c_gate_msa")
        
        input_data = input_data * np.sqrt(current_weight)
        # call add_batch, pass the weighted input data

        pruner.add_batch(input_data, output.data, layer_name, W_new, gate=gate)
        #msg = f"Updated Hessian for Block {block_idx}, {layer_name}, Step {step}, Input Shape: {input[0].shape}, Weight: {timestep_weight[step]:.4f}"
        #print(msg)  
    return hook_fn

step_info = {"current": 0}
# callback function, update the step value in step_info after each denoising step
def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    step_info["current"] += 1
    return callback_kwargs

@torch.no_grad()
def prune_OBS_Diff(args, pipe, target_modules,  dev, prune_n=0, prune_m=0, timestep_weight=None):
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples
    )
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []


    for i in _selected_block_indices(args, len(blocks)):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            pruner_dict[(block_idx, module_name)] = OBS_Diff(module, args)
            hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))
     
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = _resolve_block_sparsity(args, block_idx, module_name)
            pruner_dict[(block_idx, module_name)].fasterprune(
                sparsity=sparsity,
                percdamp=args.percdamp,
                prunen=prune_n,
                prunem=prune_m
            )
            pruner_dict[(block_idx, module_name)].free()
        
        # Clear CUDA cache
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")

@torch.no_grad()
def prune_wanda(args, pipe, target_modules, dev, prune_n=0, prune_m=0, timestep_weight=None):
    """
    Unstructured Wanda operational flow function.
    Responsible for partitioning the network based on the grouping strategy (to avoid OOM); 
    mounting Wanda Hooks onto target linear or convolutional layers, and looping through 
    the genuine denoising inference generation steps to compute feature expectations. 
    Once completed, it triggers internal operators to initiate hard zeroing on the tensors.
    """
    print('Starting Wanda Pruning ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples
    )
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []

    for i in _selected_block_indices(args, len(blocks)):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
        
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        pruner_dict = {}
        hooks = []
        
        for block_idx in set([g[0] for g in group_modules]):
            block = blocks[block_idx]
            if getattr(args, 'use_gate', False):
                if hasattr(block, 'norm1') and block.norm1 is not None:
                    hooks.append(block.norm1.register_forward_hook(create_norm_hook(block_idx)))
                if hasattr(block, 'norm1_context') and block.norm1_context is not None:
                    hooks.append(block.norm1_context.register_forward_hook(create_norm_context_hook(block_idx)))
                
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            pruner_dict[(block_idx, module_name)] = Wanda(module, args)
            hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))
     
        print(f"Running diffusion for group {g_idx + 1} to collect activations for Wanda...")
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        for hook in hooks:
            hook.remove()
        
        print(f"Pruning group {g_idx + 1} with Wanda...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = _resolve_block_sparsity(args, block_idx, module_name)
            pruner_dict[(block_idx, module_name)].fasterprune(
                sparsity=sparsity,
                percdamp=args.percdamp,
                prunen=prune_n,
                prunem=prune_m
            )
            pruner_dict[(block_idx, module_name)].free()
        
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} Wanda pruning completed.")

@torch.no_grad()
def prune_OBS_Diff_Structured(args, pipe, target_modules, dev, timestep_weight=None):
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples  
    )

    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []


    for i in _selected_block_indices(args, len(blocks)):
        block = blocks[i]
        all_module_dict = find_layers(block)
        print(f"all_module_dict: {all_module_dict}")
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")


    use_grail = bool(getattr(args, "use_grail", False))
    grail_alpha = float(getattr(args, "grail_alpha", 1e-3))
    if use_grail:
        print(f"[GRAIL] Post-hoc compensation enabled (alpha={grail_alpha:.2e}).")

    # Process each group
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        grail_dict = {}  # (block_idx, module_name) -> GRAILBinding; empty when use_grail=False
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name == "ff.net.2" or module_name == "ff_context.net.2":
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured(module, block_idx, args)

                hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
            else:
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured_Joint_Attn(module, module_2, block_idx, args)
                hook_fn = create_hook_fn_Joint_Attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))

            # -------- GRAIL: create per-target binding + dedicated hooks -------- #
            if use_grail:
                binding = build_grail_binding_for_target(
                    block,
                    module_name,
                    label_prefix=f"block{block_idx:02d}.",
                )
                grail_dict[(block_idx, module_name)] = binding
                from .grail import GRAILHookSpec
                specs = [
                    GRAILHookSpec(module=comp.layer, compensator=comp)
                    for comp in binding.consumer_compensators
                ]
                hooks.extend(register_grail_hooks(
                    specs,
                    timestep_weight,
                    step_getter=lambda: step_info["current"],
                ))
        
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = _resolve_block_sparsity(args, block_idx, module_name)
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp
                )

            # -------- GRAIL: absorb B into consumer weights BEFORE tp -------- #
            if use_grail and (block_idx, module_name) in grail_dict:
                pruned_idx = idx_1 if module_name == "attn.to_out.0" else idx
                pruned_idx_list = (
                    pruned_idx.tolist() if isinstance(pruned_idx, torch.Tensor) else list(pruned_idx)
                )
                grail_dict[(block_idx, module_name)].apply(pruned_idx_list, alpha=grail_alpha)
                grail_dict[(block_idx, module_name)].free()

            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")


@torch.no_grad()
def prune_wanda_structured(args, pipe, target_modules, dev, timestep_weight=None):
    """
    Structured Wanda operational flow function.
    Functionally identical to standard prune_wanda, but underpinned by `Wanda_Structured` 
    and `Wanda_Structured_Joint_Attn` aggregation logic. After calculating the column 
    index set (idx) intended for pruning elimination, it passes these indices directly down 
    to the underlying `torch_pruning` operators. This facilitates the physical contraction 
    of tensor dimensions, channel destruction, and the offloading of multi-head attention redundancies.
    """
    print('Starting Wanda Structured Pruning ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples  
    )

    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []

    for i in _selected_block_indices(args, len(blocks)):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")

    use_grail = bool(getattr(args, "use_grail", False))
    grail_alpha = float(getattr(args, "grail_alpha", 1e-3))
    if use_grail:
        print(f"[GRAIL] Post-hoc compensation enabled (alpha={grail_alpha:.2e}).")

    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        pruner_dict = {}
        grail_dict = {}  # (block_idx, module_name) -> GRAILBinding; empty when use_grail=False
        hooks = []
        
        for block_idx in set([g[0] for g in group_modules]):
            block = blocks[block_idx]
            if getattr(args, 'use_gate', False):
                if hasattr(block, 'norm1') and block.norm1 is not None:
                    hooks.append(block.norm1.register_forward_hook(create_norm_hook(block_idx)))
                if hasattr(block, 'norm1_context') and block.norm1_context is not None:
                    hooks.append(block.norm1_context.register_forward_hook(create_norm_context_hook(block_idx)))
                
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name == 'attn.to_out.0':
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = Wanda_Structured_Joint_Attn(module, module_2, block_idx, args)
                hook_fn = create_hook_fn_Joint_Attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
            else:
                pruner_dict[(block_idx, module_name)] = Wanda_Structured(module, block_idx, args)
                hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))

            # -------- GRAIL: create per-target binding + dedicated hooks -------- #
            if use_grail:
                binding = build_grail_binding_for_target(
                    block,
                    module_name,
                    label_prefix=f"block{block_idx:02d}.",
                )
                grail_dict[(block_idx, module_name)] = binding
                # Attach one hook per consumer so Gram is accumulated on each
                # layer's raw input, per diffusion timestep.
                from .grail import GRAILHookSpec  # local import to keep top clean
                specs = [
                    GRAILHookSpec(module=comp.layer, compensator=comp)
                    for comp in binding.consumer_compensators
                ]
                hooks.extend(register_grail_hooks(
                    specs,
                    timestep_weight,
                    step_getter=lambda: step_info["current"],
                ))
        
        print(f"Running diffusion for group {g_idx + 1} to collect activations for Wanda...")
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        for hook in hooks:
            hook.remove()
        
        print(f"Pruning group {g_idx + 1} with Wanda Structured...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = _resolve_block_sparsity(args, block_idx, module_name)
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp
                )

            # -------- GRAIL: absorb B into consumer weights BEFORE tp -------- #
            if use_grail and (block_idx, module_name) in grail_dict:
                pruned_idx = idx_1 if module_name == "attn.to_out.0" else idx
                pruned_idx_list = (
                    pruned_idx.tolist() if isinstance(pruned_idx, torch.Tensor) else list(pruned_idx)
                )
                grail_dict[(block_idx, module_name)].apply(pruned_idx_list, alpha=grail_alpha)
                grail_dict[(block_idx, module_name)].free()

            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff.net.0.proj":
                id = idx.tolist()
                # Assuming simple pruning for the projection layer without specific pair
                tp.prune_linear_in_channels(target_layer, id)

            if module_name == "ff_context.net.0.proj":
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} Wanda Structured pruning completed.")
