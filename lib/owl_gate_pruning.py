from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from diffusers import FluxPipeline, StableDiffusion3Pipeline

from lib.dataloader import get_loaders


PIPELINE_TYPES = {
    "sd3": StableDiffusion3Pipeline,
    "flux": FluxPipeline,
}


JOINT_TARGET_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
)

SINGLE_TARGET_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "proj_mlp",
    "proj_out",
)


@dataclass
class GateAccumulator:
    name: str
    sum_abs: torch.Tensor | None = None
    count: float = 0.0

    def update(self, gate: torch.Tensor, weight: float = 1.0) -> None:
        if gate is None:
            return
        g = gate.detach().float()
        if g.dim() == 1:
            g = g.unsqueeze(0)
        elif g.dim() > 2:
            g = g.reshape(-1, g.shape[-1])
        per_dim = g.abs().sum(dim=0).cpu()
        if self.sum_abs is None:
            self.sum_abs = torch.zeros_like(per_dim, dtype=torch.float64)
        self.sum_abs += per_dim.to(torch.float64) * float(weight)
        self.count += float(g.shape[0]) * float(weight)

    def mean_abs(self) -> torch.Tensor:
        if self.sum_abs is None or self.count <= 0:
            return torch.zeros(0, dtype=torch.float64)
        return self.sum_abs / self.count


@dataclass
class InputAccumulator:
    name: str
    sum_sq: torch.Tensor | None = None
    count: int = 0

    def update(self, x: torch.Tensor) -> None:
        inp = x.detach().float()
        if inp.dim() == 1:
            inp = inp.unsqueeze(0)
        elif inp.dim() > 2:
            inp = inp.reshape(-1, inp.shape[-1])
        per_dim = (inp**2).sum(dim=0).cpu()
        if self.sum_sq is None:
            self.sum_sq = torch.zeros_like(per_dim, dtype=torch.float64)
        self.sum_sq += per_dim.to(torch.float64)
        self.count += int(inp.shape[0])

    def rms(self) -> torch.Tensor:
        if self.sum_sq is None or self.count <= 0:
            return torch.zeros(0, dtype=torch.float64)
        return torch.sqrt(self.sum_sq / self.count)


@dataclass
class BlockSpec:
    family: str
    path: str
    index: int
    module: nn.Module
    gate_hook_module_names: tuple[str, ...]
    target_suffixes: tuple[str, ...]
    prunable_modules: dict[str, nn.Linear] = field(default_factory=dict)
    param_count: int = 0
    lod: float = 0.0
    assigned_sparsity: float = 0.0
    gate_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.path


@dataclass
class CalibrationState:
    block_specs: list[BlockSpec]
    layer_inputs: dict[str, InputAccumulator]
    block_gates: dict[str, dict[str, GateAccumulator]]
    hooks: list[Any] = field(default_factory=list)

    def remove_hooks(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def detect_model_type(model_path: str) -> str:
    model_index = Path(model_path) / "model_index.json"
    if model_index.exists():
        payload = json.loads(model_index.read_text(encoding="utf-8"))
        class_name = str(payload.get("_class_name", "")).lower()
        if "flux" in class_name:
            return "flux"
        if "stablediffusion3" in class_name or "stable_diffusion_3" in class_name:
            return "sd3"
    raise ValueError(
        "Unable to detect model type from model_index.json. "
        "Please pass --model-type explicitly with sd3 or flux."
    )


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    dtype = mapping[dtype_name]
    if device.type == "cpu" and dtype != torch.float32:
        return torch.float32
    return dtype


def load_pipeline(
    model_path: str,
    model_type: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, StableDiffusion3Pipeline | FluxPipeline]:
    inferred_type = detect_model_type(model_path) if model_type == "auto" else model_type
    if inferred_type not in PIPELINE_TYPES:
        raise ValueError(f"Unsupported model_type: {inferred_type}")
    pipeline_cls = PIPELINE_TYPES[inferred_type]
    pipe = pipeline_cls.from_pretrained(model_path, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.transformer.eval()
    pipe.set_progress_bar_config(disable=True)
    return inferred_type, pipe


def _find_linear_modules(module: nn.Module, prefix: str = "") -> dict[str, nn.Linear]:
    found: dict[str, nn.Linear] = {}
    if isinstance(module, nn.Linear):
        found[prefix] = module
        return found
    for child_name, child in module.named_children():
        child_prefix = f"{prefix}.{child_name}" if prefix else child_name
        found.update(_find_linear_modules(child, child_prefix))
    return found


def build_block_specs(
    pipe: StableDiffusion3Pipeline | FluxPipeline,
    model_type: str,
    include_flux_single_blocks: bool = True,
) -> list[BlockSpec]:
    specs: list[BlockSpec] = []
    transformer = pipe.transformer

    for idx, block in enumerate(transformer.transformer_blocks):
        path = f"transformer_blocks.{idx}"
        spec = BlockSpec(
            family="joint",
            path=path,
            index=idx,
            module=block,
            gate_hook_module_names=("norm1", "norm1_context"),
            target_suffixes=JOINT_TARGET_SUFFIXES,
        )
        all_linear = _find_linear_modules(block)
        spec.prunable_modules = {
            f"{path}.{name}": mod
            for name, mod in all_linear.items()
            if name.endswith(spec.target_suffixes)
        }
        spec.param_count = sum(mod.weight.numel() for mod in spec.prunable_modules.values())
        specs.append(spec)

    if model_type == "flux" and include_flux_single_blocks and hasattr(transformer, "single_transformer_blocks"):
        for idx, block in enumerate(transformer.single_transformer_blocks):
            path = f"single_transformer_blocks.{idx}"
            spec = BlockSpec(
                family="single",
                path=path,
                index=idx,
                module=block,
                gate_hook_module_names=("norm",),
                target_suffixes=SINGLE_TARGET_SUFFIXES,
            )
            all_linear = _find_linear_modules(block)
            spec.prunable_modules = {
                f"{path}.{name}": mod
                for name, mod in all_linear.items()
                if name.endswith(spec.target_suffixes)
            }
            spec.param_count = sum(mod.weight.numel() for mod in spec.prunable_modules.values())
            specs.append(spec)

    return [spec for spec in specs if spec.prunable_modules]


def read_prompts(path: str, num_samples: int | None = None) -> list[str]:
    prompt_path = Path(path)
    suffix = prompt_path.suffix.lower()
    if suffix in {".txt", ".prompts"}:
        prompts = [line.strip() for line in prompt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif suffix == ".json":
        payload = json.loads(prompt_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            prompts = [str(item["prompt"] if isinstance(item, dict) else item).strip() for item in payload]
        else:
            raise ValueError("JSON prompt file must contain a list.")
    elif suffix == ".jsonl":
        prompts = []
        for line in prompt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                prompts.append(str(item.get("prompt", item.get("caption", ""))).strip())
            else:
                prompts.append(str(item).strip())
    elif suffix == ".tsv":
        import pandas as pd

        frame = pd.read_csv(prompt_path, sep="\t")
        if "caption" in frame.columns:
            prompts = frame["caption"].astype(str).tolist()
        elif "prompt" in frame.columns:
            prompts = frame["prompt"].astype(str).tolist()
        else:
            raise ValueError("TSV prompt file must contain `caption` or `prompt` column.")
    else:
        raise ValueError(f"Unsupported prompt file type: {suffix}")

    prompts = [prompt for prompt in prompts if prompt]
    if num_samples is not None:
        prompts = prompts[:num_samples]
    return prompts


def load_prompt_set(
    dataset_name: str | None,
    prompt_file: str | None,
    num_samples: int,
) -> list[str]:
    if prompt_file:
        return read_prompts(prompt_file, num_samples=num_samples)
    if dataset_name:
        return get_loaders(dataset_name, num_samples=num_samples)
    raise ValueError("Either prompt_file or dataset_name must be provided.")


def _make_gate_hook(block_key: str, gate_name: str, state: CalibrationState):
    def hook(_module, _inputs, output):
        if gate_name == "single_gate":
            if not (isinstance(output, tuple) and len(output) >= 2):
                return
            state.block_gates[block_key][gate_name].update(output[1])
            return

        if not isinstance(output, tuple):
            return

        if gate_name == "gate_msa" and len(output) >= 2:
            state.block_gates[block_key][gate_name].update(output[1])
        elif gate_name == "gate_mlp" and len(output) >= 5:
            state.block_gates[block_key][gate_name].update(output[4])
        elif gate_name == "c_gate_msa" and len(output) >= 2:
            state.block_gates[block_key][gate_name].update(output[1])
        elif gate_name == "c_gate_mlp" and len(output) >= 5:
            state.block_gates[block_key][gate_name].update(output[4])

    return hook


def _make_input_hook(layer_key: str, state: CalibrationState):
    def hook(_module, inputs, _output):
        if not inputs:
            return
        state.layer_inputs[layer_key].update(inputs[0])

    return hook


def register_calibration_hooks(
    block_specs: list[BlockSpec],
    score_method: str,
) -> CalibrationState:
    layer_inputs = {
        layer_key: InputAccumulator(layer_key)
        for block in block_specs
        for layer_key in block.prunable_modules
    }

    block_gates: dict[str, dict[str, GateAccumulator]] = {}
    state = CalibrationState(block_specs=block_specs, layer_inputs=layer_inputs, block_gates=block_gates)

    for block in block_specs:
        block_gates[block.key] = {}
        if block.family == "joint":
            gate_plan = {
                "norm1": ("gate_msa", "gate_mlp"),
                "norm1_context": ("c_gate_msa", "c_gate_mlp"),
            }
        else:
            gate_plan = {"norm": ("single_gate",)}

        for hook_module_name, gate_names in gate_plan.items():
            if hook_module_name not in block.gate_hook_module_names:
                continue
            if not hasattr(block.module, hook_module_name):
                continue
            hook_module = getattr(block.module, hook_module_name)
            if hook_module is None:
                continue
            for gate_name in gate_names:
                block_gates[block.key][gate_name] = GateAccumulator(gate_name)
            for gate_name in gate_names:
                state.hooks.append(hook_module.register_forward_hook(_make_gate_hook(block.key, gate_name, state)))

        if score_method == "wanda":
            for layer_key, layer_module in block.prunable_modules.items():
                state.hooks.append(layer_module.register_forward_hook(_make_input_hook(layer_key, state)))

    return state


def run_calibration(
    pipe: StableDiffusion3Pipeline | FluxPipeline,
    prompts: list[str],
    batch_size: int,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
) -> None:
    device = pipe.device if hasattr(pipe, "device") else next(pipe.transformer.parameters()).device
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        generator = torch.Generator(device=device).manual_seed(seed + start)
        _ = pipe(
            prompt=batch_prompts,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            output_type="latent",
            generator=generator,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


def compute_block_lods(
    block_specs: list[BlockSpec],
    block_gates: dict[str, dict[str, GateAccumulator]],
    outlier_multiplier: float,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    eps = 1e-12
    for block in block_specs:
        gate_payload = block_gates.get(block.key, {})
        merged_vectors = []
        gate_stats: dict[str, dict[str, Any]] = {}

        for gate_name, acc in gate_payload.items():
            vector = acc.mean_abs()
            if vector.numel() == 0:
                continue
            mean_abs = float(vector.mean().item())
            threshold = outlier_multiplier * mean_abs
            outliers = int((vector > threshold).sum().item())
            lod = float(outliers / max(int(vector.numel()), 1))
            gate_stats[gate_name] = {
                "num_dims": int(vector.numel()),
                "mean_abs": mean_abs,
                "threshold": float(threshold),
                "num_outliers": outliers,
                "lod": lod,
                "max_abs": float(vector.max().item()),
            }
            merged_vectors.append(vector)

        if merged_vectors:
            merged = torch.cat(merged_vectors)
            merged_mean = float(merged.mean().item())
            merged_threshold = outlier_multiplier * merged_mean
            merged_outliers = int((merged > merged_threshold).sum().item())
            block.lod = float(merged_outliers / max(int(merged.numel()), 1))
        else:
            merged = torch.zeros(1, dtype=torch.float64)
            merged_mean = 0.0
            merged_threshold = 0.0
            merged_outliers = 0
            block.lod = eps

        block.gate_stats = gate_stats
        summaries.append(
            {
                "block": block.key,
                "family": block.family,
                "param_count": block.param_count,
                "lod": float(block.lod),
                "merged_num_dims": int(merged.numel()),
                "merged_mean_abs": merged_mean,
                "merged_threshold": merged_threshold,
                "merged_outliers": merged_outliers,
                "gates": gate_stats,
            }
        )

    if all(block.lod == 0.0 for block in block_specs):
        for block in block_specs:
            block.lod = eps
    else:
        for block in block_specs:
            block.lod = max(block.lod, eps)
    return summaries


def allocate_block_sparsities(
    block_specs: list[BlockSpec],
    target_sparsity: float,
    min_block_sparsity: float,
    max_block_sparsity: float,
    allocation_exponent: float = 1.0,
) -> dict[str, float]:
    if not 0.0 <= min_block_sparsity <= max_block_sparsity <= 1.0:
        raise ValueError("Require 0 <= min_block_sparsity <= max_block_sparsity <= 1.")

    if not min_block_sparsity <= target_sparsity <= max_block_sparsity:
        raise ValueError(
            "Target sparsity must lie in [min_block_sparsity, max_block_sparsity] "
            "when using constrained dynamic allocation."
        )

    lods = torch.tensor([max(block.lod, 1e-12) for block in block_specs], dtype=torch.float64)
    params = torch.tensor([max(block.param_count, 1) for block in block_specs], dtype=torch.float64)
    inverse_scores = lods.pow(-allocation_exponent)

    if torch.allclose(inverse_scores, inverse_scores[0]):
        assigned = torch.full_like(inverse_scores, fill_value=target_sparsity)
    else:
        low = 0.0
        high = 1.0

        def weighted_average(scale: float) -> float:
            sparsities = torch.clamp(scale * inverse_scores, min=min_block_sparsity, max=max_block_sparsity)
            return float((sparsities * params).sum().item() / params.sum().item())

        while weighted_average(high) < target_sparsity:
            high *= 2.0
            if high > 1e6:
                break

        for _ in range(80):
            mid = 0.5 * (low + high)
            avg = weighted_average(mid)
            if avg < target_sparsity:
                low = mid
            else:
                high = mid
        assigned = torch.clamp(high * inverse_scores, min=min_block_sparsity, max=max_block_sparsity)

    result = {}
    for block, value in zip(block_specs, assigned.tolist()):
        block.assigned_sparsity = float(value)
        result[block.key] = float(value)
    return result


def _wanda_score(weight: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
    if rms.numel() == 0:
        return weight.abs()
    scale = rms.to(weight.device, dtype=weight.dtype)
    if scale.numel() != weight.shape[1]:
        return weight.abs()
    return weight.abs() * scale.unsqueeze(0)


def _magnitude_score(weight: torch.Tensor) -> torch.Tensor:
    return weight.abs()


def _flatten_topk_mask(score: torch.Tensor, num_prune: int) -> torch.Tensor:
    flat = score.reshape(-1)
    num_prune = int(max(0, min(num_prune, flat.numel())))
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if num_prune == 0:
        return mask.reshape_as(score)
    prune_idx = torch.topk(flat, k=num_prune, largest=False).indices
    mask[prune_idx] = True
    return mask.reshape_as(score)


def apply_unstructured_pruning(
    module: nn.Linear,
    sparsity: float,
    score_method: str,
    input_stats: InputAccumulator | None,
) -> dict[str, Any]:
    weight = module.weight.data
    score = _magnitude_score(weight) if score_method == "magnitude" else _wanda_score(weight, input_stats.rms() if input_stats else torch.zeros(0))
    num_prune = int(round(weight.numel() * sparsity))
    mask = _flatten_topk_mask(score, num_prune)
    module.weight.data = weight.masked_fill(mask, 0)
    return {
        "requested_sparsity": float(sparsity),
        "num_params": int(weight.numel()),
        "num_pruned": int(mask.sum().item()),
        "actual_sparsity": float(mask.float().mean().item()),
    }


def apply_semistructured_pruning(
    module: nn.Linear,
    sparsity: float,
    score_method: str,
    input_stats: InputAccumulator | None,
    n: int,
    m: int,
) -> dict[str, Any]:
    max_pattern_sparsity = n / m
    if sparsity > max_pattern_sparsity + 1e-8:
        raise ValueError(
            f"Semi-structured {n}:{m} can only realize sparsity <= {max_pattern_sparsity:.4f} "
            f"with the current group-selected implementation, but got {sparsity:.4f}."
        )

    weight = module.weight.data
    score = _magnitude_score(weight) if score_method == "magnitude" else _wanda_score(weight, input_stats.rms() if input_stats else torch.zeros(0))
    rows, cols = weight.shape
    full_groups = cols // m
    tail = cols % m
    group_fraction = 0.0 if max_pattern_sparsity == 0 else sparsity / max_pattern_sparsity

    mask = torch.zeros_like(weight, dtype=torch.bool)
    for row_idx in range(rows):
        if full_groups == 0:
            continue
        row_score = score[row_idx, : full_groups * m].reshape(full_groups, m)
        groups_to_prune = int(round(full_groups * group_fraction))
        if groups_to_prune <= 0:
            continue
        group_importance = row_score.mean(dim=1)
        chosen_groups = torch.topk(group_importance, k=groups_to_prune, largest=False).indices
        for group_idx in chosen_groups.tolist():
            start = group_idx * m
            group_slice = row_score[group_idx]
            prune_offset = torch.topk(group_slice, k=n, largest=False).indices
            mask[row_idx, start + prune_offset] = True

    if tail > 0:
        tail_sparsity = int(round(rows * tail * sparsity))
        if tail_sparsity > 0:
            tail_mask = _flatten_topk_mask(score[:, full_groups * m :], tail_sparsity)
            mask[:, full_groups * m :] = tail_mask

    module.weight.data = weight.masked_fill(mask, 0)
    return {
        "requested_sparsity": float(sparsity),
        "num_params": int(weight.numel()),
        "num_pruned": int(mask.sum().item()),
        "actual_sparsity": float(mask.float().mean().item()),
        "pattern": f"{n}:{m}",
    }


def prune_blocks(
    block_specs: list[BlockSpec],
    layer_inputs: dict[str, InputAccumulator],
    prune_format: str,
    score_method: str,
) -> dict[str, Any]:
    report: dict[str, Any] = {"blocks": [], "global": {}}
    total_params = 0
    total_zeros = 0

    if prune_format == "unstructured":
        nm = None
    else:
        n, m = [int(part) for part in prune_format.split(":")]
        nm = (n, m)

    for block in block_specs:
        block_report = {
            "block": block.key,
            "family": block.family,
            "lod": float(block.lod),
            "assigned_sparsity": float(block.assigned_sparsity),
            "modules": [],
        }
        block_params = 0
        block_zeros = 0
        for layer_key, layer_module in block.prunable_modules.items():
            input_stats = layer_inputs.get(layer_key)
            if nm is None:
                layer_report = apply_unstructured_pruning(
                    module=layer_module,
                    sparsity=block.assigned_sparsity,
                    score_method=score_method,
                    input_stats=input_stats,
                )
            else:
                layer_report = apply_semistructured_pruning(
                    module=layer_module,
                    sparsity=block.assigned_sparsity,
                    score_method=score_method,
                    input_stats=input_stats,
                    n=nm[0],
                    m=nm[1],
                )
            layer_report["module"] = layer_key
            block_report["modules"].append(layer_report)
            block_params += int(layer_module.weight.numel())
            block_zeros += int((layer_module.weight == 0).sum().item())

        block_report["num_params"] = block_params
        block_report["num_zeros"] = block_zeros
        block_report["actual_sparsity"] = float(block_zeros / max(block_params, 1))
        total_params += block_params
        total_zeros += block_zeros
        report["blocks"].append(block_report)

    report["global"] = {
        "num_params": total_params,
        "num_zeros": total_zeros,
        "actual_sparsity": float(total_zeros / max(total_params, 1)),
    }
    return report


def measure_latency(
    pipe: StableDiffusion3Pipeline | FluxPipeline,
    prompts: list[str],
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
) -> dict[str, float]:
    device = pipe.device if hasattr(pipe, "device") else next(pipe.transformer.parameters()).device
    timings = []
    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            generator = torch.Generator(device=device).manual_seed(seed + idx)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                output_type="latent",
                generator=generator,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
    return {
        "num_prompts": len(prompts),
        "mean_sec": float(np.mean(timings)) if timings else 0.0,
        "std_sec": float(np.std(timings)) if timings else 0.0,
        "min_sec": float(np.min(timings)) if timings else 0.0,
        "max_sec": float(np.max(timings)) if timings else 0.0,
    }


def generate_images(
    pipe: StableDiffusion3Pipeline | FluxPipeline,
    prompts: list[str],
    out_dir: str,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
) -> list[str]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = pipe.device if hasattr(pipe, "device") else next(pipe.transformer.parameters()).device
    image_paths = []
    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            generator = torch.Generator(device=device).manual_seed(seed + idx)
            output = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                output_type="pil",
                generator=generator,
            )
            image = output.images[0]
            image_path = out_path / f"{idx:05d}.png"
            image.save(image_path)
            image_paths.append(str(image_path.resolve()))
    return image_paths


def compute_clip_scores(
    image_paths: list[str],
    prompts: list[str],
    device: torch.device,
    model_id: str = "openai/clip-vit-large-patch14",
    batch_size: int = 4,
) -> dict[str, Any]:
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            paths = image_paths[start : start + batch_size]
            batch_prompts = prompts[start : start + batch_size]
            images = [Image.open(path).convert("RGB") for path in paths]
            inputs = processor(
                text=batch_prompts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(device)
            outputs = model(**inputs)
            image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            sim = (image_embeds * text_embeds).sum(dim=-1) * 100.0
            scores.extend(sim.float().cpu().tolist())

    arr = np.array(scores, dtype=np.float64)
    return {
        "model_id": model_id,
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std": float(arr.std()) if arr.size else 0.0,
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "per_image": scores,
    }


def compute_image_fidelity_metrics(
    baseline_paths: list[str],
    pruned_paths: list[str],
) -> dict[str, Any]:
    if len(baseline_paths) != len(pruned_paths):
        raise ValueError("Baseline image count does not match pruned image count.")

    mses = []
    psnrs = []
    for dense_path, sparse_path in zip(baseline_paths, pruned_paths):
        dense = np.asarray(Image.open(dense_path).convert("RGB"), dtype=np.float32) / 255.0
        sparse = np.asarray(Image.open(sparse_path).convert("RGB"), dtype=np.float32) / 255.0
        mse = float(np.mean((dense - sparse) ** 2))
        mses.append(mse)
        psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
        psnrs.append(psnr)

    mse_arr = np.array(mses, dtype=np.float64)
    psnr_arr = np.array(psnrs, dtype=np.float64)
    return {
        "mse_mean": float(mse_arr.mean()) if mse_arr.size else 0.0,
        "mse_std": float(mse_arr.std()) if mse_arr.size else 0.0,
        "psnr_mean": float(psnr_arr.mean()) if psnr_arr.size else 0.0,
        "psnr_std": float(psnr_arr.std()) if psnr_arr.size else 0.0,
        "per_image_mse": mses,
        "per_image_psnr": psnrs,
    }


def maybe_plot_lod_and_sparsity(block_specs: list[BlockSpec], out_path: str) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    labels = [block.key for block in block_specs]
    lods = [block.lod for block in block_specs]
    sparsities = [block.assigned_sparsity for block in block_specs]

    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(labels) * 0.3), 7), sharex=True)
    axes[0].bar(range(len(labels)), lods, color="#1f77b4")
    axes[0].set_ylabel("LOD")
    axes[0].set_title("OWL Gate Outlier Ratio per Block")

    axes[1].bar(range(len(labels)), sparsities, color="#d62728")
    axes[1].set_ylabel("Assigned Sparsity")
    axes[1].set_title("Dynamic Block Sparsity")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_pruned_artifacts(
    pipe: StableDiffusion3Pipeline | FluxPipeline,
    save_dir: str,
    save_pipeline: bool,
) -> dict[str, str]:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transformer_dir = out_dir / "transformer"
    pipe.transformer.save_pretrained(transformer_dir)
    state_path = out_dir / "transformer_state_dict.pt"
    torch.save(pipe.transformer.state_dict(), state_path)

    saved = {
        "transformer_dir": str(transformer_dir.resolve()),
        "transformer_state_dict": str(state_path.resolve()),
    }
    if save_pipeline:
        pipeline_dir = out_dir / "pipeline"
        pipe.save_pretrained(pipeline_dir)
        saved["pipeline_dir"] = str(pipeline_dir.resolve())
    return saved


def run_full_owl_pruning(
    *,
    model_path: str,
    model_type: str,
    device: str,
    dtype: str,
    calibration_dataset: str | None,
    calibration_prompts_file: str | None,
    num_calibration_samples: int,
    calibration_batch_size: int,
    eval_prompts_file: str | None,
    num_eval_samples: int,
    target_sparsity: float,
    outlier_multiplier: float,
    allocation_exponent: float,
    min_block_sparsity: float,
    max_block_sparsity: float,
    prune_format: str,
    score_method: str,
    include_flux_single_blocks: bool,
    num_inference_steps: int,
    height: int,
    width: int,
    guidance_scale: float,
    seed: int,
    save_dir: str,
    save_pipeline: bool,
    compute_clip: bool,
    clip_model_id: str,
) -> dict[str, Any]:
    torch_device = torch.device(device)
    torch_dtype = resolve_dtype(dtype, torch_device)
    inferred_type, pipe = load_pipeline(model_path, model_type, torch_device, torch_dtype)
    block_specs = build_block_specs(pipe, inferred_type, include_flux_single_blocks=include_flux_single_blocks)

    if prune_format != "unstructured":
        n, m = [int(part) for part in prune_format.split(":")]
        pattern_cap = n / m
        if target_sparsity > pattern_cap + 1e-8:
            raise ValueError(
                f"Target sparsity {target_sparsity:.4f} exceeds the maximum achievable sparsity {pattern_cap:.4f} "
                f"for semi-structured {prune_format} pruning."
            )
        max_block_sparsity = min(max_block_sparsity, pattern_cap)

    calibration_prompts = load_prompt_set(calibration_dataset, calibration_prompts_file, num_calibration_samples)
    if not calibration_prompts:
        raise ValueError("Calibration prompt set is empty.")

    eval_prompts: list[str] = []
    if eval_prompts_file:
        eval_prompts = read_prompts(eval_prompts_file, num_samples=num_eval_samples)

    baseline_eval = None
    baseline_image_paths = None
    if eval_prompts:
        baseline_dir = str(Path(save_dir) / "eval_baseline")
        baseline_latency = measure_latency(
            pipe=pipe,
            prompts=eval_prompts,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        baseline_image_paths = generate_images(
            pipe=pipe,
            prompts=eval_prompts,
            out_dir=baseline_dir,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        baseline_eval = {"latency": baseline_latency, "images_dir": baseline_dir}
        if compute_clip:
            baseline_eval["clip_score"] = compute_clip_scores(
                baseline_image_paths,
                eval_prompts,
                device=torch_device,
                model_id=clip_model_id,
            )

    calibration_state = register_calibration_hooks(block_specs, score_method=score_method)
    try:
        run_calibration(
            pipe=pipe,
            prompts=calibration_prompts,
            batch_size=calibration_batch_size,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
    finally:
        calibration_state.remove_hooks()

    lod_summary = compute_block_lods(
        block_specs=block_specs,
        block_gates=calibration_state.block_gates,
        outlier_multiplier=outlier_multiplier,
    )
    sparsity_map = allocate_block_sparsities(
        block_specs=block_specs,
        target_sparsity=target_sparsity,
        min_block_sparsity=min_block_sparsity,
        max_block_sparsity=max_block_sparsity,
        allocation_exponent=allocation_exponent,
    )
    prune_report = prune_blocks(
        block_specs=block_specs,
        layer_inputs=calibration_state.layer_inputs,
        prune_format=prune_format,
        score_method=score_method,
    )

    artifact_paths = save_pruned_artifacts(pipe, save_dir=save_dir, save_pipeline=save_pipeline)
    plot_path = maybe_plot_lod_and_sparsity(block_specs, str(Path(save_dir) / "lod_allocation.png"))

    pruned_eval = None
    if eval_prompts:
        pruned_dir = str(Path(save_dir) / "eval_pruned")
        pruned_latency = measure_latency(
            pipe=pipe,
            prompts=eval_prompts,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        pruned_image_paths = generate_images(
            pipe=pipe,
            prompts=eval_prompts,
            out_dir=pruned_dir,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        pruned_eval = {
            "latency": pruned_latency,
            "images_dir": pruned_dir,
            "fidelity_to_baseline": compute_image_fidelity_metrics(baseline_image_paths, pruned_image_paths)
            if baseline_image_paths
            else None,
        }
        if compute_clip:
            pruned_eval["clip_score"] = compute_clip_scores(
                pruned_image_paths,
                eval_prompts,
                device=torch_device,
                model_id=clip_model_id,
            )

    report = {
        "model_path": str(Path(model_path).resolve()),
        "model_type": inferred_type,
        "device": str(torch_device),
        "dtype": str(torch_dtype),
        "num_blocks": len(block_specs),
        "calibration": {
            "num_prompts": len(calibration_prompts),
            "batch_size": calibration_batch_size,
            "num_inference_steps": num_inference_steps,
            "height": height,
            "width": width,
            "guidance_scale": guidance_scale,
        },
        "owl": {
            "target_sparsity": target_sparsity,
            "outlier_multiplier": outlier_multiplier,
            "allocation_exponent": allocation_exponent,
            "min_block_sparsity": min_block_sparsity,
            "max_block_sparsity": max_block_sparsity,
            "block_lods": lod_summary,
            "block_sparsities": sparsity_map,
        },
        "pruning": {
            "prune_format": prune_format,
            "score_method": score_method,
            "report": prune_report,
        },
        "evaluation": {
            "baseline": baseline_eval,
            "pruned": pruned_eval,
        },
        "artifacts": {
            **artifact_paths,
            "lod_plot": plot_path,
        },
    }

    report_path = Path(save_dir) / "owl_gate_pruning_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["artifacts"]["report_json"] = str(report_path.resolve())
    return report
