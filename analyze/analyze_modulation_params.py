"""
Track the 6 modulation parameters (shift_msa, scale_msa, gate_msa, 
shift_mlp, scale_mlp, gate_mlp) produced by AdaLayerNormZero across 
all layers and timesteps in SD3.

We hook into the `linear` layer inside each AdaLayerNormZero (norm1 / norm1_context)
to capture the raw 9216-dim output, then chunk it into 6 × 1536 parameters and
record their statistics.

Usage:
  python analyze_modulation_params.py
  python analyze_modulation_params.py --num_inference_steps 50
  python analyze_modulation_params.py --prompts_file ./my_prompts.txt --output_dir ./mp_out
    → multi-prompt experiment: cross-prompt stability, invariant channels, plots under output_dir/multi_prompt/
    Optional: --mp_curves_by_timestep_block → curves_by_timestep_block/step_XXX_t_*/<B*_norm1...>/six_params_by_prompt.png
"""

import argparse
import os
import json
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import defaultdict
from diffusers import StableDiffusion3Pipeline


# ── Global state ──
step_info = {"current": 0, "timestep_values": []}

PARAM_NAMES = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]

PARAM_COLORS = {
    "shift_msa": "#e6194b",
    "scale_msa": "#3cb44b",
    "gate_msa":  "#4363d8",
    "shift_mlp": "#f58231",
    "scale_mlp": "#911eb4",
    "gate_mlp":  "#42d4f4",
}

PARAM_MARKERS = {
    "shift_msa": "o",
    "scale_msa": "s",
    "gate_msa":  "^",
    "shift_mlp": "D",
    "scale_mlp": "v",
    "gate_mlp":  "P",
}


def is_gate_param(param_name: str) -> bool:
    return param_name in ("gate_msa", "gate_mlp")


def mean_over_timesteps(data: np.ndarray, param_name: str, time_axis: int) -> np.ndarray:
    """Collapse time: gates use mean |·|, shift/scale use signed mean."""
    if is_gate_param(param_name):
        return np.mean(np.abs(data), axis=time_axis)
    return np.mean(data, axis=time_axis)


def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    step_info["timestep_values"].append(timestep.item() if torch.is_tensor(timestep) else float(timestep))
    step_info["current"] += 1
    return callback_kwargs


class ModulationTracker:
    """
    Hooks into the `linear` layer of each AdaLayerNormZero to capture
    the 6 modulation parameters at each timestep.
    """

    def __init__(self, pipe, block_indices):
        self.hooks = []
        # stats[layer_key][param_name] = {"mean": [...], "std": [...], "abs_mean": [...], "l2": [], "sparsity_*": []}
        self.stats = defaultdict(lambda: {
            pn: {"mean": [], "std": [], "abs_mean": [], "abs_std": [], "l2": [], "max": [], "min": [],
                 "sparsity_1e3": [], "sparsity_1e2": [], "sparsity_1e1": [],
                 "channels_history": []}
            for pn in PARAM_NAMES
        })

        blocks = pipe.transformer.transformer_blocks
        for blk_idx in block_indices:
            block = blocks[blk_idx]

            # Hook norm1 (image stream)
            if hasattr(block, 'norm1') and hasattr(block.norm1, 'linear'):
                key = f"B{blk_idx}.norm1"
                hook = block.norm1.linear.register_forward_hook(self._make_hook(key))
                self.hooks.append(hook)
                print(f"  Hooked: {key} (image stream)")

            # Hook norm1_context (text stream)
            if hasattr(block, 'norm1_context') and hasattr(block.norm1_context, 'linear'):
                key = f"B{blk_idx}.norm1_ctx"
                hook = block.norm1_context.linear.register_forward_hook(self._make_hook(key))
                self.hooks.append(hook)
                print(f"  Hooked: {key} (text stream)")

    def _make_hook(self, layer_key):
        stats = self.stats

        def hook_fn(module, input, output):
            # Diffusers AdaLayerNormZero: emb = linear(silu(timestep_emb)); then chunk → 6 parts.
            # This hook sees linear OUT (pre-chunk), same tensor as split into shift_msa, scale_msa, gate_msa, ...
            out = output.detach().float()
            chunks = out.chunk(6, dim=-1)

            for pn, chunk in zip(PARAM_NAMES, chunks):
                if pn in ["scale_msa", "scale_mlp"]:
                    chunk = chunk + 1.0
                
                # chunk: (B, dim) where dim=1536
                abs_chunk = chunk.abs()
                stats[layer_key][pn]["mean"].append(chunk.mean().item())
                stats[layer_key][pn]["std"].append(chunk.std().item())
                stats[layer_key][pn]["abs_mean"].append(abs_chunk.mean().item())
                stats[layer_key][pn]["abs_std"].append(abs_chunk.std().item())
                stats[layer_key][pn]["l2"].append(torch.norm(chunk, p=2, dim=-1).mean().item())
                stats[layer_key][pn]["max"].append(chunk.max().item())
                stats[layer_key][pn]["min"].append(chunk.min().item())
                # Sparsity: fraction of values below threshold
                numel = chunk.numel()
                stats[layer_key][pn]["sparsity_1e3"].append((abs_chunk < 1e-3).sum().item() / numel)
                stats[layer_key][pn]["sparsity_1e2"].append((abs_chunk < 1e-2).sum().item() / numel)
                stats[layer_key][pn]["sparsity_1e1"].append((abs_chunk < 1e-1).sum().item() / numel)
                
                # Per timestep, per channel: mean over batch (signed) — keep sign for scale≈-1 / cross-prompt stats.
                # When collapsing over time for plots: only gate_* use abs; shift/scale use signed mean.
                stats[layer_key][pn]["channels_history"].append(chunk.mean(dim=0).cpu().numpy().tolist())

        return hook_fn

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def load_prompts_file(path: str) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.append(s)
    return out


def run_inference_collect_modulation(
    pipe,
    block_indices: list[int],
    prompt: str,
    *,
    seed: int,
    num_inference_steps: int,
    height: int,
    width: int,
    guidance_scale: float,
    device: torch.device,
) -> tuple[list[float], dict]:
    """
    One forward pass; returns (timestep_values, tracker.stats as plain dict).
    """
    tracker = ModulationTracker(pipe, block_indices)
    step_info["current"] = 0
    step_info["timestep_values"] = []
    with torch.no_grad():
        pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            callback_on_step_end=callback_on_step_end,
            callback_on_step_end_tensor_inputs=["latents"],
            generator=torch.Generator(device).manual_seed(seed),
        )
    tracker.remove_hooks()
    return list(step_info["timestep_values"]), dict(tracker.stats)


def channels_history_to_array(stats: dict, layer_key: str, param_name: str) -> np.ndarray | None:
    """(n_steps, n_channels) float32, or None if missing."""
    hist = stats.get(layer_key, {}).get(param_name, {}).get("channels_history", [])
    if not hist:
        return None
    return np.asarray(hist, dtype=np.float32)


def analyze_cross_prompt_tensor(
    data: np.ndarray,
    *,
    eps_zero: float,
    eps_minus_one: float,
    is_scale_param: bool,
    is_gate_param_: bool,
) -> dict:
    """
    data shape (P, T, C) — P prompts, T timesteps, C channels.

    Returns summary counts and per-channel diagnostics.
    Stripe / M metrics: gates use mean_t |x| rows; shift/scale use mean_t x (signed).
    """
    p, t, c = data.shape
    abs_d = np.abs(data)

    # Near-zero at all timesteps for each prompt, then intersect across prompts
    max_over_t = abs_d.max(axis=1)  # (P, C)
    zero_per_prompt = max_over_t < eps_zero  # (P, C)
    always_zero_all_prompts = zero_per_prompt.all(axis=0)  # (C,)
    n_always_zero = int(always_zero_all_prompts.sum())

    n_always_m1 = 0
    always_m1_all_prompts = np.zeros(c, dtype=bool)
    if is_scale_param:
        near_m1 = np.abs(data + 1.0) < eps_minus_one  # (P, T, C)
        m1_per_prompt_channel = near_m1.all(axis=1)  # (P, C) all timesteps
        always_m1_all_prompts = m1_per_prompt_channel.all(axis=0)
        n_always_m1 = int(always_m1_all_prompts.sum())

    # Prompt sensitivity: per channel, std across prompts of time-averaged value
    mean_over_t = data.mean(axis=1)  # (P, C)
    std_across_prompts = mean_over_t.std(axis=0)  # (C,)
    if is_gate_param_:
        mean_abs_over_pt = np.abs(data).mean(axis=(0, 1))  # (C,)
    else:
        mean_abs_over_pt = np.mean(data, axis=(0, 1))  # (C,) signed; key name kept for JSON

    # Time-invariant per prompt: low temporal std, averaged over prompts
    std_over_t = data.std(axis=1)  # (P, C)
    mean_std_time = std_over_t.mean(axis=0)  # (C,)

    # Per-prompt row after time collapse: gates → mean_t |x|; else → mean_t x (signed).
    M = np.abs(data).mean(axis=1) if is_gate_param_ else data.mean(axis=1)
    std_across_prompts_mean_abs = M.std(axis=0)  # (C,)
    median_std_across_prompts_mean_abs = float(np.median(std_across_prompts_mean_abs))
    mean_std_across_prompts_mean_abs = float(np.mean(std_across_prompts_mean_abs))
    prof = M.mean(axis=0)
    corrs: list[float] = []
    for i in range(p):
        a, b = M[i], prof
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-12 or sb < 1e-12:
            corrs.append(1.0 if np.allclose(a, b, rtol=1e-5, atol=1e-6) else 0.0)
        else:
            c_ij = float(np.corrcoef(a, b)[0, 1])
            corrs.append(c_ij if np.isfinite(c_ij) else 0.0)
    median_corr_row_to_mean_abs_profile = float(np.median(corrs))
    mean_corr_row_to_mean_abs_profile = float(np.mean(corrs))
    min_corr_row_to_mean_abs_profile = float(np.min(corrs))

    return {
        "n_prompts": p,
        "n_steps": t,
        "n_channels": c,
        "n_always_near_zero_all_prompts": n_always_zero,
        "frac_always_near_zero": n_always_zero / max(c, 1),
        "n_always_near_minus_one_all_prompts": n_always_m1,
        "frac_always_near_minus_one": n_always_m1 / max(c, 1) if is_scale_param else 0.0,
        "always_zero_mask": always_zero_all_prompts.tolist(),
        "always_minus_one_mask": always_m1_all_prompts.tolist() if is_scale_param else [],
        "std_across_prompts": std_across_prompts.astype(np.float64).tolist(),
        "mean_abs_over_prompts_and_time": mean_abs_over_pt.astype(np.float64).tolist(),
        "mean_temporal_std_averaged_over_prompts": mean_std_time.astype(np.float64).tolist(),
        # Gates: corr≈1 & small median_std ⇒ vertical stripes in |gate| profile; shift/scale: signed mean profile
        "median_std_across_prompts_mean_abs_over_t": median_std_across_prompts_mean_abs,
        "mean_std_across_prompts_mean_abs_over_t": mean_std_across_prompts_mean_abs,
        "median_corr_row_to_mean_abs_profile": median_corr_row_to_mean_abs_profile,
        "mean_corr_row_to_mean_abs_profile": mean_corr_row_to_mean_abs_profile,
        "min_corr_row_to_mean_abs_profile": min_corr_row_to_mean_abs_profile,
    }


def plot_multi_prompt_summary_bars(summary_by_layer: dict, output_dir: str) -> None:
    """Bar chart: fraction of channels always ~0 / always ~-1 (scale only), per param, image vs text stream."""
    os.makedirs(output_dir, exist_ok=True)
    streams = [
        ("image", lambda k: "norm1" in k and "ctx" not in k),
        ("text", lambda k: "norm1_ctx" in k),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), squeeze=False)
    fig.suptitle(
        "Cross-prompt invariant channels (all prompts & all timesteps)\n"
        "Zero: max|x|<eps;  Scale≈-1: all timesteps in (-1±δ)",
        fontsize=12,
        fontweight="bold",
    )
    x = np.arange(len(PARAM_NAMES))
    width = 0.35
    for ax, (slabel, pred) in zip(np.ravel(axes), streams):
        layers = [k for k in summary_by_layer if pred(k)]
        layers.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
        if not layers:
            ax.set_visible(False)
            continue
        frac_zero = []
        frac_m1 = []
        for pn in PARAM_NAMES:
            fz_list = [
                summary_by_layer[lk][pn]["frac_always_near_zero"]
                for lk in layers
                if pn in summary_by_layer[lk]
            ]
            fm_list = [
                summary_by_layer[lk][pn]["frac_always_near_minus_one"]
                for lk in layers
                if pn in summary_by_layer[lk]
            ]
            frac_zero.append(float(np.mean(fz_list)) if fz_list else 0.0)
            frac_m1.append(float(np.mean(fm_list)) if fm_list else 0.0)
        ax.bar(x - width / 2, frac_zero, width, label="always ~0", color="#4363d8", alpha=0.85)
        ax.bar(x + width / 2, frac_m1, width, label="scale≈-1 (scale only)", color="#f58231", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(PARAM_NAMES, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("fraction of channels (mean over layers)")
        ax.set_title(f"{slabel} stream")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    path = os.path.join(output_dir, "invariant_channel_fractions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_std_across_prompts_hist_per_block(
    summary_by_layer: dict,
    output_dir: str,
    stream_pred,
    stream_name: str,
) -> None:
    """
    One figure per transformer block: 2×3 histograms (six modulation params).
    Each histogram uses only that block's channels — no pooling across blocks.
    """
    layers = [k for k in summary_by_layer if stream_pred(k)]
    layers.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    if not layers:
        return
    subdir = os.path.join(output_dir, f"hist_std_across_prompts_{stream_name}_by_block")
    os.makedirs(subdir, exist_ok=True)
    for lk in layers:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8), squeeze=False)
        fig.suptitle(
            f"Std across prompts (per channel, time-mean first) — {stream_name}\n{lk}",
            fontsize=13,
            fontweight="bold",
        )
        for i, pn in enumerate(PARAM_NAMES):
            ax = axes[i // 3][i % 3]
            if pn not in summary_by_layer[lk]:
                ax.set_visible(False)
                continue
            arr = np.array(summary_by_layer[lk][pn]["std_across_prompts"], dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                ax.set_visible(False)
                continue
            ax.hist(arr, bins=80, color=PARAM_COLORS[pn], alpha=0.85, edgecolor="white", linewidth=0.3)
            med = float(np.median(arr))
            ax.axvline(med, color="black", linestyle="--", linewidth=1, label=f"median={med:.4g}")
            ax.set_title(pn, fontweight="bold", color=PARAM_COLORS[pn])
            ax.set_xlabel("std across prompts")
            ax.set_ylabel("count")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.2)
        plt.tight_layout()
        safe = lk.replace(".", "_")
        path = os.path.join(subdir, f"{safe}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  Saved {len(layers)} block histogram figures → {subdir}/")


def plot_prompt_channel_heatmap_subsampled(
    stacked: np.ndarray,
    prompt_labels: list[str],
    title: str,
    save_path: str,
    param_name: str,
    max_channels_display: int = 384,
) -> None:
    """
    stacked (P, T, C): signed batch-mean per prompt × timestep × channel.
    Gates: cell = mean_t |x|; shift/scale: cell = mean_t x (signed).
    """
    p, t, c = stacked.shape
    mat = mean_over_timesteps(stacked, param_name, time_axis=1)
    if c > max_channels_display:
        idx = np.linspace(0, c - 1, max_channels_display, dtype=int)
        mat = mat[:, idx]
        ylabel = f"channel (subsampled {max_channels_display}/{c})"
    else:
        ylabel = "channel index"
    fig, ax = plt.subplots(figsize=(14, max(3, 0.35 * p)))
    if is_gate_param(param_name):
        im = ax.imshow(mat, aspect="auto", cmap="magma", interpolation="nearest")
        cbar_label = "mean_t |value| (gate)"
    else:
        lim = float(np.max(np.abs(mat))) if mat.size else 1.0
        if lim < 1e-12:
            lim = 1e-12
        im = ax.imshow(
            mat,
            aspect="auto",
            cmap="RdBu_r",
            interpolation="nearest",
            vmin=-lim,
            vmax=lim,
        )
        cbar_label = "mean_t value (signed)"
    ax.set_yticks(range(p))
    ax.set_yticklabels([s[:40] + "…" if len(s) > 40 else s for s in prompt_labels], fontsize=8)
    ax.set_xlabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label=cbar_label)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_mean_abs_profile_with_prompt_band(
    stacked_by_lk_pn: dict[str, dict[str, np.ndarray]],
    layer_key: str,
    stream_label: str,
    save_path: str,
) -> None:
    """
    Collapse heatmap rows: one curve per param = mean over prompts of mean_t|x|,
    shaded band = ±1 std across prompts per channel. Thin band ⇒ same vertical stripes as user's heatmap.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 7), squeeze=False)
    fig.suptitle(
        f"Profile vs channel — {layer_key} ({stream_label})\n"
        f"Gates: mean_t |·|; shift/scale: signed mean_t. Line = mean over prompts; band = ±1 std across prompts",
        fontsize=12,
        fontweight="bold",
    )
    for i, pn in enumerate(PARAM_NAMES):
        ax = axes[i // 3][i % 3]
        if layer_key not in stacked_by_lk_pn or pn not in stacked_by_lk_pn[layer_key]:
            ax.set_visible(False)
            continue
        d = stacked_by_lk_pn[layer_key][pn]
        M = mean_over_timesteps(d, pn, time_axis=1)
        mean_c = M.mean(axis=0)
        std_c = M.std(axis=0)
        ch = np.arange(mean_c.size)
        col = PARAM_COLORS[pn]
        lo, hi = mean_c - std_c, mean_c + std_c
        if is_gate_param(pn):
            lo = np.maximum(lo, 0)
        ax.fill_between(ch, lo, hi, alpha=0.22, color=col)
        ax.plot(ch, mean_c, color=col, lw=1.1)
        ax.set_title(pn, fontweight="bold", color=col)
        ax.set_xlabel("channel index")
        ax.set_ylabel("mean_t |value|" if is_gate_param(pn) else "mean_t value (signed)")
        ax.axhline(0, color="black", linewidth=0.6, alpha=0.35, linestyle="--")
        ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_layer_param_corr_matrix(
    summary_by_layer: dict,
    layer_keys_ordered: list[str],
    stream_name: str,
    save_path: str,
) -> None:
    """
    Heatmap: layers × 6 params, color = median_corr_row_to_mean_abs_profile (0–1).
    Near 1 ⇒ prompt rows match the mean row (gates: |·| profile; shift/scale: signed mean_t profile).
    """
    rows = [lk for lk in layer_keys_ordered if lk in summary_by_layer]
    if not rows:
        return
    mat = np.full((len(rows), len(PARAM_NAMES)), np.nan, dtype=np.float64)
    for i, lk in enumerate(rows):
        for j, pn in enumerate(PARAM_NAMES):
            if pn in summary_by_layer[lk]:
                mat[i, j] = summary_by_layer[lk][pn]["median_corr_row_to_mean_abs_profile"]
    fig, ax = plt.subplots(figsize=(10, max(4.0, 0.38 * len(rows))))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(PARAM_NAMES)))
    ax.set_xticklabels(PARAM_NAMES, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_title(
        f"Prompt-invariance of mean_t|modulation| profile — {stream_name}\n"
        f"median Pearson corr(each prompt row, mean row) per layer & param (1 = identical rows)",
        fontsize=11,
        fontweight="bold",
    )
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="median corr")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_six_modulation_curves_one_timestep_one_block(
    stacked_by_lk_pn: dict[str, dict[str, np.ndarray]],
    layer_key: str,
    step_index: int,
    diffusion_timestep: float,
    num_prompts: int,
    save_path: str,
) -> None:
    """
    One figure: 2×3 subplots for the six modulation params.
    X = channel index, Y = value at this denoising step (batch-mean per channel, signed raw from linear).
    One colored curve per prompt; if all prompts nearly coincide, only the last-drawn color was visible
    before — we use low-alpha overlays plus black mean and gray ±1σ across prompts.
    """
    fig, axes = plt.subplots(2, 3, figsize=(22, 10), squeeze=False)
    cmap = plt.colormaps.get_cmap("turbo")
    denom = max(num_prompts - 1, 1)
    for i, pn in enumerate(PARAM_NAMES):
        ax = axes[i // 3][i % 3]
        if layer_key not in stacked_by_lk_pn or pn not in stacked_by_lk_pn[layer_key]:
            ax.set_visible(False)
            continue
        d = np.asarray(stacked_by_lk_pn[layer_key][pn], dtype=np.float64)
        n_p, n_t, n_c = d.shape
        if step_index >= n_t:
            ax.set_visible(False)
            continue
        ch = np.arange(n_c)
        sl = d[:, step_index, :]
        mean_c = sl.mean(axis=0)
        std_p = sl.std(axis=0)
        pden = max(n_p - 1, 1)
        for pi in range(n_p):
            ax.plot(
                ch,
                sl[pi],
                color=cmap(pi / pden),
                alpha=0.22,
                lw=0.45,
                zorder=1,
            )
        ax.fill_between(
            ch,
            mean_c - std_p,
            mean_c + std_p,
            color="0.35",
            alpha=0.14,
            zorder=2,
            linewidth=0,
        )
        ax.plot(ch, mean_c, color="black", lw=1.35, zorder=5, label="mean (all prompts)")
        ax.axhline(0, color="black", lw=0.45, alpha=0.25, zorder=0)
        mx_std = float(np.max(std_p))
        ax.set_title(
            f"{pn}\nmax std across prompts (per ch): {mx_std:.3g}",
            fontweight="bold",
            color=PARAM_COLORS[pn],
            fontsize=10,
        )
        ax.set_xlabel("channel", fontsize=9)
        ax.set_ylabel("value", fontsize=9)
        ax.grid(True, alpha=0.2)
        if i == 0:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    t_label = int(diffusion_timestep) if float(diffusion_timestep).is_integer() else round(float(diffusion_timestep), 4)
    fig.suptitle(
        f"{layer_key}  scheduler t≈{t_label}  (inference step_idx={step_index})\n"
        f"{num_prompts} prompts — colored lines α=0.22 (overlap ⇒ looks like one hue before); "
        f"black = mean; gray band = ±1σ across prompts",
        fontsize=10,
        fontweight="bold",
        y=1.03,
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max(num_prompts - 1, 0)))
    sm.set_array([])
    fig.subplots_adjust(right=0.88)
    cax = fig.add_axes([0.905, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("prompt index", fontsize=9)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=115, bbox_inches="tight")
    plt.close()


def save_curves_by_timestep_and_block(
    stacked_by_lk_pn: dict[str, dict[str, np.ndarray]],
    layer_keys: list[str],
    timestep_values: list[float],
    num_prompts: int,
    root_dir: str,
) -> None:
    """
    Layout: root_dir / step_{idx:03d}_t_{sched}/ {B0_norm1, B0_norm1_ctx, ...} / six_params_by_prompt.png
    """
    n_t = len(timestep_values)
    n_saved = 0
    for t_idx in range(n_t):
        t_val = float(timestep_values[t_idx])
        t_tag = int(t_val) if abs(t_val - round(t_val)) < 1e-6 else round(t_val, 5)
        step_dir = os.path.join(root_dir, f"step_{t_idx:03d}_t_{t_tag}")
        for lk in layer_keys:
            if lk not in stacked_by_lk_pn:
                continue
            if any(pn not in stacked_by_lk_pn[lk] for pn in PARAM_NAMES):
                continue
            blk_dir = os.path.join(step_dir, lk.replace(".", "_"))
            os.makedirs(blk_dir, exist_ok=True)
            out_path = os.path.join(blk_dir, "six_params_by_prompt.png")
            plot_six_modulation_curves_one_timestep_one_block(
                stacked_by_lk_pn,
                lk,
                t_idx,
                t_val,
                num_prompts,
                out_path,
            )
            n_saved += 1
    print(f"  Saved {n_saved} curve figures (timesteps × blocks) → {root_dir}/")


def run_multi_prompt_experiment(pipe, block_indices: list[int], prompts: list[str], args) -> None:
    """
    Run one inference per prompt with the same seed/steps, stack (P,T,C) tensors,
    analyze invariance and prompt-sensitivity, write JSON + plots under args.output_dir/multi_prompt/.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_dir = os.path.join(args.output_dir, "multi_prompt")
    os.makedirs(mp_dir, exist_ok=True)

    print(f"\n[multi_prompt] Running {len(prompts)} prompts (seed={args.seed}, steps={args.num_inference_steps})...")
    runs: list[tuple[str, list[float], dict]] = []
    for i, pr in enumerate(prompts):
        print(f"  [{i+1}/{len(prompts)}] {pr[:80]}{'…' if len(pr)>80 else ''}")
        ts, st = run_inference_collect_modulation(
            pipe,
            block_indices,
            pr,
            seed=args.seed,
            num_inference_steps=args.num_inference_steps,
            height=args.height,
            width=args.width,
            guidance_scale=args.guidance_scale,
            device=device,
        )
        runs.append((pr, ts, st))

    timestep_values = runs[0][1]
    for pr, ts, _ in runs[1:]:
        if ts != timestep_values:
            print("[multi_prompt] Warning: timestep schedules differ between prompts.", file=sys.stderr)

    layer_keys = sorted(
        runs[0][2].keys(),
        key=lambda k: (0 if "ctx" not in k else 1, int(k.split(".")[0].replace("B", ""))),
    )

    eps_zero = args.mp_eps_zero
    eps_m1 = args.mp_eps_minus_one
    low_pt_std = args.mp_low_std_thresh

    stacked_by_lk_pn: dict[str, dict[str, np.ndarray]] = {lk: {} for lk in layer_keys}
    summary_by_layer: dict[str, dict[str, dict]] = {lk: {} for lk in layer_keys}

    for lk in layer_keys:
        for pn in PARAM_NAMES:
            arrs = []
            for _, _, st in runs:
                a = channels_history_to_array(st, lk, pn)
                if a is None:
                    arrs = []
                    break
                arrs.append(a)
            if len(arrs) != len(prompts):
                continue
            stack = np.stack(arrs, axis=0)  # (P, T, C)
            stacked_by_lk_pn[lk][pn] = stack
            is_scale = pn in ("scale_msa", "scale_mlp")
            summary_by_layer[lk][pn] = analyze_cross_prompt_tensor(
                stack,
                eps_zero=eps_zero,
                eps_minus_one=eps_m1,
                is_scale_param=is_scale,
                is_gate_param_=is_gate_param(pn),
            )

    # Channels with low sensitivity to both time and prompts: low temporal std AND low cross-prompt std
    structural_candidates: dict[str, dict[str, list[int]]] = {}
    for lk in layer_keys:
        structural_candidates[lk] = {}
        for pn in PARAM_NAMES:
            if pn not in summary_by_layer[lk]:
                continue
            s = summary_by_layer[lk][pn]
            std_p = np.array(s["std_across_prompts"], dtype=np.float64)
            std_t_mean = np.array(s["mean_temporal_std_averaged_over_prompts"], dtype=np.float64)
            mask = (std_p < low_pt_std) & (std_t_mean < low_pt_std)
            structural_candidates[lk][pn] = np.where(mask)[0].astype(int).tolist()

    report = {
        "num_prompts": len(prompts),
        "num_inference_steps": len(timestep_values),
        "timestep_values": timestep_values,
        "eps_zero": eps_zero,
        "eps_minus_one": eps_m1,
        "low_std_thresh_prompt_and_time": low_pt_std,
        "prompts": prompts,
        "per_layer_param": summary_by_layer,
        "structural_candidate_channels_low_std_both": structural_candidates,
    }
    # Drop huge boolean lists from main JSON copy for a slim file — full detail in extended file
    slim = {
        "num_prompts": report["num_prompts"],
        "num_inference_steps": report["num_inference_steps"],
        "timestep_values": report["timestep_values"],
        "eps_zero": eps_zero,
        "eps_minus_one": eps_m1,
        "low_std_thresh_prompt_and_time": low_pt_std,
        "prompts": prompts,
        "per_layer_param_counts": {
            lk: {
                pn: {
                    "n_always_near_zero_all_prompts": summary_by_layer[lk][pn][
                        "n_always_near_zero_all_prompts"
                    ],
                    "n_always_near_minus_one_all_prompts": summary_by_layer[lk][pn][
                        "n_always_near_minus_one_all_prompts"
                    ],
                    "n_structural_low_std": len(structural_candidates[lk].get(pn, [])),
                    "median_corr_row_to_mean_abs_profile": summary_by_layer[lk][pn][
                        "median_corr_row_to_mean_abs_profile"
                    ],
                    "median_std_across_prompts_mean_abs_over_t": summary_by_layer[lk][pn][
                        "median_std_across_prompts_mean_abs_over_t"
                    ],
                }
                for pn in summary_by_layer[lk]
            }
            for lk in summary_by_layer
        },
        "structural_candidate_channels_low_std_both": structural_candidates,
    }
    with open(os.path.join(mp_dir, "multi_prompt_summary.json"), "w", encoding="utf-8") as f:
        json.dump(slim, f, indent=2)
    print(f"  Wrote {mp_dir}/multi_prompt_summary.json")

    if args.mp_save_full_json:
        with open(os.path.join(mp_dir, "multi_prompt_full_per_channel.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"  Wrote {mp_dir}/multi_prompt_full_per_channel.json (large)")

    plot_multi_prompt_summary_bars(summary_by_layer, mp_dir)
    plot_std_across_prompts_hist_per_block(
        summary_by_layer,
        mp_dir,
        lambda k: "norm1" in k and "ctx" not in k,
        "image",
    )
    plot_std_across_prompts_hist_per_block(
        summary_by_layer,
        mp_dir,
        lambda k: "norm1_ctx" in k,
        "text",
    )

    # One mid-depth layer: heatmaps + collapsed profile (explains vertical stripes in heatmaps)
    img_layers = [k for k in layer_keys if "norm1" in k and "ctx" not in k]
    txt_layers = [k for k in layer_keys if "norm1_ctx" in k]
    for label, layers in [("image", img_layers), ("text", txt_layers)]:
        if not layers:
            continue
        mid = layers[len(layers) // 2]
        plot_mean_abs_profile_with_prompt_band(
            stacked_by_lk_pn,
            mid,
            label,
            os.path.join(mp_dir, f"profile_mean_abs_band_{label}_{mid.replace('.', '_')}.png"),
        )
        for pn in ["gate_msa", "gate_mlp", "scale_msa", "scale_mlp"]:
            if pn not in stacked_by_lk_pn[mid]:
                continue
            plot_prompt_channel_heatmap_subsampled(
                stacked_by_lk_pn[mid][pn],
                [f"{i}: {prompts[i][:40]}" for i in range(len(prompts))],
                f"{mid} — {pn}: gate=mean_t|·|, else signed mean_t; rows=prompts",
                os.path.join(mp_dir, f"heatmap_prompts_channels_{label}_{mid.replace('.', '_')}_{pn}.png"),
                param_name=pn,
            )

    for label, layers in [("image", img_layers), ("text", txt_layers)]:
        if not layers:
            continue
        plot_layer_param_corr_matrix(
            summary_by_layer,
            layers,
            label,
            os.path.join(mp_dir, f"matrix_prompt_invariance_corr_{label}.png"),
        )

    if args.mp_curves_by_timestep_block:
        curves_root = os.path.join(mp_dir, "curves_by_timestep_block")
        save_curves_by_timestep_and_block(
            stacked_by_lk_pn,
            layer_keys,
            timestep_values,
            len(prompts),
            curves_root,
        )

    print(f"\n[multi_prompt] Done. Plots + JSON under {mp_dir}/")


# ════════════════════════════════════
# Visualization
# ════════════════════════════════════

def _format_x(ax, timestep_values, fontsize=8):
    n = len(timestep_values)
    step_interval = max(1, n // 12)
    ticks = list(range(0, n, step_interval))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(timestep_values[i])}" for i in ticks], rotation=45, fontsize=fontsize)


def plot_6params_per_layer(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    """
    For each layer, plot the 6 modulation params across timesteps.
    One subplot per layer, 6 lines per subplot.
    """
    # Filter layers by stream, sorted numerically by block index
    layer_keys = [k for k in all_stats if stream_name in k]
    layer_keys.sort(key=lambda k: int(k.split('.')[0].replace('B', '')))
    n_layers = len(layer_keys)
    if n_layers == 0:
        return

    ncols = min(4, n_layers)
    nrows = (n_layers + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    stream_label = "Image Stream (norm1)" if "norm1" in stream_name and "ctx" not in stream_name else "Text Stream (norm1_context)"
    fig.suptitle(f"Modulation {ylabel} — {stream_label}", fontsize=15, fontweight='bold', y=1.02)

    x = np.arange(len(timestep_values))

    for idx, lk in enumerate(layer_keys):
        ax = axes[idx // ncols][idx % ncols]
        for pn in PARAM_NAMES:
            vals = all_stats[lk][pn][metric]
            if not vals:
                continue
            c = PARAM_COLORS[pn]
            m = PARAM_MARKERS[pn]
            ax.plot(x[:len(vals)], vals, marker=m, color=c, label=pn,
                    markersize=3, linewidth=1.8, alpha=0.9)

        ax.set_title(lk, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_ylabel(ylabel, fontsize=9)
        _format_x(ax, timestep_values, fontsize=7)
        if idx == 0:
            ax.legend(fontsize=7, loc='best', ncol=2, framealpha=0.8)

    for idx in range(n_layers, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"params_{stream_name}_{metric}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_heatmap_mean_and_std(all_stats, timestep_values, output_dir, stream_name):
    """
    生成两张热力图：
      第1张: x=Timestep, y=Block, 颜色=均值 (mean)
      第2张: x=Timestep, y=Block, 颜色=标准差 (std)
    每张图 2×3 布局，对应 6 个 modulation 参数。
    """
    # Filter layers for this stream, sorted numerically by block index
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    if not layer_keys:
        return

    n_steps = len(timestep_values)
    stream_label = "Image Stream (norm1)" if "ctx" not in stream_name else "Text Stream (norm1_ctx)"

    # Extract block indices for y-axis labels
    blk_labels = []
    for lk in layer_keys:
        blk_labels.append(lk.split(".")[0])  # e.g. "B0", "B5"

    # x-axis tick setup
    step_interval = max(1, n_steps // 12)
    xt = list(range(0, n_steps, step_interval))
    x_labels = [f"{int(timestep_values[i])}" for i in xt]

    for metric, cmap, title_suffix, fname_suffix in [
        ("abs_mean",  "Blues",  "Absolute Mean",     "mean"),
        ("abs_std",   "YlOrRd",  "Absolute Std",    "std"),
        ("sparsity_1e3", "Blues", "Sparsity (abs < 1e-3)", "sparsity_1e3"),
        ("sparsity_1e2", "Blues", "Sparsity (abs < 1e-2)", "sparsity_1e2"),
        ("sparsity_1e1", "Blues", "Sparsity (abs < 1e-1)", "sparsity_1e1"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(20, 9), squeeze=False)
        fig.suptitle(f"Modulation {title_suffix} — {stream_label}\n"
                     f"x = Timestep, y = Block Index, color = {title_suffix}",
                     fontsize=14, fontweight='bold', y=1.03)

        for pidx, pn in enumerate(PARAM_NAMES):
            ax = axes[pidx // 3][pidx % 3]
            data = []
            for lk in layer_keys:
                vals = all_stats[lk][pn][metric]
                row = vals[:n_steps] if len(vals) >= n_steps else vals + [0.0] * (n_steps - len(vals))
                data.append(row)

            data_arr = np.array(data)

            # For mean/abs_mean: use symmetric color range so zero is white if metric is "mean"
            if metric == "mean":
                vmax = np.abs(data_arr).max()
                im = ax.imshow(data_arr, aspect='auto', cmap='RdBu_r',
                               interpolation='nearest', vmin=-vmax, vmax=vmax)
            elif "sparsity" in metric:
                # Sparsity is a percentage/ratio from 0 to 1
                im = ax.imshow(data_arr, aspect='auto', cmap=cmap,
                               interpolation='nearest', vmin=0, vmax=1.0)
            else:
                im = ax.imshow(data_arr, aspect='auto', cmap=cmap,
                               interpolation='nearest')

            ax.set_yticks(range(len(blk_labels)))
            ax.set_yticklabels(blk_labels, fontsize=8)
            ax.set_ylabel("Block", fontsize=10)

            ax.set_xticks(xt)
            ax.set_xticklabels(x_labels, rotation=45, fontsize=8)
            ax.set_xlabel("Timestep", fontsize=10)

            ax.set_title(pn, fontsize=12, fontweight='bold', color=PARAM_COLORS[pn])
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=7)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"heatmap_{stream_name}_{fname_suffix}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")


def plot_aggregated_across_layers(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    """
    Aggregate each param across all blocks (mean ± std) for a given stream.
    6 lines on one plot → always clean.
    """
    layer_keys = [k for k in all_stats if stream_name in k]
    layer_keys.sort(key=lambda k: int(k.split('.')[0].replace('B', '')))
    if not layer_keys:
        return

    stream_label = "Image (norm1)" if "ctx" not in stream_name else "Text (norm1_ctx)"
    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(timestep_values))
    for pn in PARAM_NAMES:
        all_vals = []
        for lk in layer_keys:
            v = all_stats[lk][pn][metric]
            if v:
                all_vals.append(v)
        if not all_vals:
            continue
        arr = np.array(all_vals)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        c = PARAM_COLORS[pn]
        m = PARAM_MARKERS[pn]
        ax.plot(x[:len(mean)], mean, marker=m, color=c, label=pn,
                markersize=4, linewidth=2.2, alpha=0.9)
        ax.fill_between(x[:len(mean)], mean - std, mean + std, color=c, alpha=0.12)

    _format_x(ax, timestep_values)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"Modulation Parameters {ylabel} — {stream_label} (mean ± std over blocks)",
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='best', ncol=3, framealpha=0.85)
    ax.grid(True, alpha=0.2, linestyle='--')
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"aggregated_{stream_name}_{metric}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_gate_comparison(all_stats, timestep_values, output_dir):
    """
    Special plot: compare gate_msa vs gate_mlp across layers and streams.
    This directly shows how much the model 'opens' attention vs FFN at each timestep.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Gate Values: How much does the model 'open' Attention vs FFN?",
                 fontsize=14, fontweight='bold')

    x = np.arange(len(timestep_values))

    for ax, stream_name, title in [
        (axes[0], "norm1", "Image Stream"),
        (axes[1], "norm1_ctx", "Text Stream"),
    ]:
        layer_keys = [k for k in all_stats if stream_name in k
                      and ("ctx" in k) == ("ctx" in stream_name)]
        if stream_name == "norm1":
            layer_keys = [k for k in layer_keys if "ctx" not in k]
        layer_keys.sort(key=lambda k: int(k.split('.')[0].replace('B', '')))

        for gate_name, color, marker, ls in [
            ("gate_msa", "#e6194b", "o", "-"),
            ("gate_mlp", "#4363d8", "s", "--"),
        ]:
            all_vals = []
            for lk in layer_keys:
                v = all_stats[lk][gate_name]["abs_mean"]
                if v:
                    all_vals.append(v)
            if not all_vals:
                continue
            arr = np.array(all_vals)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ax.plot(x[:len(mean)], mean, marker=marker, color=color, label=gate_name,
                    markersize=4, linewidth=2.2, linestyle=ls, alpha=0.9)
            ax.fill_between(x[:len(mean)], mean - std, mean + std, color=color, alpha=0.12)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=10, loc='best', framealpha=0.85)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_ylabel("Mean |gate|", fontsize=11)
        _format_x(ax, timestep_values)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "gate_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_depth_profile(all_stats, timestep_values, output_dir, stream_name):
    """
    X-axis = block depth, one subplot per param.
    Lines = early / mid / late timestep phases.
    Shows how modulation strength varies with depth.
    """
    layer_keys = [k for k in all_stats if stream_name in k
                  and ("ctx" in k) == ("ctx" in stream_name)]
    if stream_name == "norm1":
        layer_keys = [k for k in layer_keys if "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split('.')[0].replace('B', '')))
    if not layer_keys:
        return

    n_steps = len(timestep_values)
    group_size = max(1, n_steps // 3)
    t_groups = {
        f"Early (t≈{int(timestep_values[0])}–{int(timestep_values[min(group_size-1, n_steps-1)])})":
            list(range(0, min(group_size, n_steps))),
        f"Mid (t≈{int(timestep_values[min(group_size, n_steps-1)])}–{int(timestep_values[min(2*group_size-1, n_steps-1)])})":
            list(range(group_size, min(2 * group_size, n_steps))),
        f"Late (t≈{int(timestep_values[min(2*group_size, n_steps-1)])}–{int(timestep_values[-1])})":
            list(range(2 * group_size, n_steps)),
    }
    group_colors = ["#e6194b", "#3cb44b", "#4363d8"]

    stream_label = "Image (norm1)" if "ctx" not in stream_name else "Text (norm1_ctx)"

    fig, axes = plt.subplots(2, 3, figsize=(18, 9), squeeze=False)
    fig.suptitle(f"Modulation abs_mean vs Block Depth — {stream_label}", fontsize=14, fontweight='bold', y=1.02)

    blk_indices = []
    for lk in layer_keys:
        b = int(lk.split(".")[0].replace("B", ""))
        blk_indices.append(b)

    for pidx, pn in enumerate(PARAM_NAMES):
        ax = axes[pidx // 3][pidx % 3]
        for gi, (glabel, step_indices) in enumerate(t_groups.items()):
            vals_per_block = []
            for lk in layer_keys:
                all_v = all_stats[lk][pn]["abs_mean"]
                mean_v = np.mean([all_v[s] for s in step_indices if s < len(all_v)])
                vals_per_block.append(mean_v)
            ax.plot(blk_indices, vals_per_block, 'o-', label=glabel, color=group_colors[gi],
                    markersize=5, linewidth=2, alpha=0.9)

        ax.set_title(pn, fontsize=11, fontweight='bold', color=PARAM_COLORS[pn])
        ax.set_xlabel("Block Index", fontsize=9)
        ax.set_ylabel("abs_mean", fontsize=9)
        ax.set_xticks(blk_indices)
        ax.set_xticklabels([str(b) for b in blk_indices], fontsize=7)
        ax.grid(True, alpha=0.2, linestyle='--')
        if pidx == 0:
            ax.legend(fontsize=8, loc='best', framealpha=0.85)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"depth_{stream_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_per_block_channel_heatmap(all_stats, timestep_values, output_dir, stream_name):
    """
    For each block, channel-wise strips (6 params).
    Gates: mean_t |modulation|; shift/scale: signed mean_t.
    Saves to 'channel_heatmaps' subdirectory.
    """
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "channel_heatmaps")
    os.makedirs(plot_dir, exist_ok=True)

    stream_label = "Image Stream" if "ctx" not in stream_name else "Text Stream"
    n_steps = len(timestep_values)

    for lk in layer_keys:
        fig, axes = plt.subplots(2, 3, figsize=(20, 6), squeeze=False)
        fig.suptitle(
            f"Channel heatmaps ({stream_label}) — {lk}\n"
            f"X = channel; gates = mean_t |·|, shift/scale = signed mean_t (T={n_steps})",
            fontsize=14,
            fontweight="bold",
            y=1.05,
        )

        for pidx, pn in enumerate(PARAM_NAMES):
            ax = axes[pidx // 3][pidx % 3]
            history = all_stats[lk][pn].get("channels_history", [])
            if not history:
                continue

            # (T, C) signed: gates → mean_t |·|; shift/scale → signed mean_t
            h = np.asarray(history, dtype=np.float64)
            if is_gate_param(pn):
                row = np.mean(np.abs(h), axis=0, keepdims=True)
                vmax = float(row.max())
                if vmax == 0:
                    vmax = 1e-5
                im = ax.imshow(
                    row,
                    aspect="auto",
                    cmap="Blues",
                    interpolation="nearest",
                    vmin=0,
                    vmax=vmax,
                    origin="lower",
                )
                ytick = "mean_t |·|"
            else:
                row = np.mean(h, axis=0, keepdims=True)
                lim = float(np.max(np.abs(row)))
                if lim < 1e-12:
                    lim = 1e-12
                im = ax.imshow(
                    row,
                    aspect="auto",
                    cmap="RdBu_r",
                    interpolation="nearest",
                    vmin=-lim,
                    vmax=lim,
                    origin="lower",
                )
                ytick = "mean_t (signed)"

            ax.set_title(pn, fontsize=12, fontweight="bold", color=PARAM_COLORS[pn])
            ax.set_yticks([0])
            ax.set_yticklabels([ytick])
            ax.set_xlabel("Channel index", fontsize=10)

            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"heatmap_{lk}.png")
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()

# ════════════════════════════════════
# Main
# ════════════════════════════════════

def plot_per_block_channel_mean(all_stats, output_dir, stream_name):
    """
    For each block, plot the channel-wise modulation values across the 6 parameters.
    The values are averaged over all timesteps.
    X-axis: Channel Index (0-1535), Y-axis: Mean Value over timesteps
    Saves them to a 'channel_plots' subdirectory to avoid cluttering.
    """
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "channel_plots")
    os.makedirs(plot_dir, exist_ok=True)

    stream_label = "Image Stream" if "ctx" not in stream_name else "Text Stream"

    for lk in layer_keys:
        fig, axes = plt.subplots(2, 3, figsize=(18, 9), squeeze=False)
        fig.suptitle(
            f"Channel Values ({stream_label}) for Layer {lk}\n"
            f"Gates: mean_t |·|; shift/scale: signed mean_t",
            fontsize=14,
            fontweight="bold",
            y=1.03,
        )

        for pidx, pn in enumerate(PARAM_NAMES):
            ax = axes[pidx // 3][pidx % 3]
            history = all_stats[lk][pn].get("channels_history", [])
            if not history:
                continue

            h = np.asarray(history, dtype=np.float64)
            if getattr(sys.modules[__name__], "is_gate_param", lambda p: "gate" in p)(pn) or "scale" in pn:
                vals = np.mean(np.abs(h), axis=0)
                ylab = f"Mean |value| ({'gate' if 'gate' in pn else 'scale'})"
            else:
                vals = np.mean(h, axis=0)
                ylab = "Mean value (signed)"

            ax.plot(vals, alpha=0.8, color=PARAM_COLORS[pn], linewidth=1.5)
            ax.set_title(pn, fontsize=12, fontweight='bold', color=PARAM_COLORS[pn])
            ax.set_xlabel("Channel Index", fontsize=10)
            ax.set_ylabel(ylab, fontsize=10)
            ax.grid(True, alpha=0.2)
            
            # Highlight zero line
            ax.axhline(0, color='black', linewidth=0.8, alpha=0.5, linestyle='--')

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"channels_{lk}.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

def plot_scatter_gate_vs_scale(all_stats, output_dir, stream_name):
    """
    For each block, scatter scale vs gate per channel after collapsing time.
    Scale: signed mean_t; gate: mean_t |·|.
    """
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "scatter_plots")
    os.makedirs(plot_dir, exist_ok=True)

    stream_label = "Image Stream" if "ctx" not in stream_name else "Text Stream"

    for lk in layer_keys:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(
            f"Gate vs Scale ({stream_label}) for Layer {lk}\n"
            f"x = scale mean_t |·|, y = gate mean_t |·|",
            fontsize=14,
            fontweight="bold",
            y=1.03,
        )

        # MSA
        if "scale_msa" in all_stats[lk] and "gate_msa" in all_stats[lk]:
            hist_scale_msa = all_stats[lk]["scale_msa"].get("channels_history", [])
            hist_gate_msa = all_stats[lk]["gate_msa"].get("channels_history", [])
            if hist_scale_msa and hist_gate_msa:
                val_scale = np.mean(np.abs(np.asarray(hist_scale_msa, dtype=np.float64)), axis=0)
                val_gate = np.mean(np.abs(np.asarray(hist_gate_msa, dtype=np.float64)), axis=0)

                min_len_msa = min(len(val_scale), len(val_gate))
                axes[0].scatter(val_scale[:min_len_msa], val_gate[:min_len_msa], alpha=0.6, s=15, color=PARAM_COLORS.get("gate_msa", "blue"))
                axes[0].set_title("MSA: gate vs scale", fontsize=12, fontweight='bold')
                axes[0].set_xlabel("scale_msa mean_t |·|", fontsize=10)
                axes[0].set_ylabel("gate_msa mean_t |·|", fontsize=10)
                axes[0].grid(True, alpha=0.3)

        # MLP
        if "scale_mlp" in all_stats[lk] and "gate_mlp" in all_stats[lk]:
            hist_scale_mlp = all_stats[lk]["scale_mlp"].get("channels_history", [])
            hist_gate_mlp = all_stats[lk]["gate_mlp"].get("channels_history", [])
            if hist_scale_mlp and hist_gate_mlp:
                val_scale = np.mean(np.abs(np.asarray(hist_scale_mlp, dtype=np.float64)), axis=0)
                val_gate = np.mean(np.abs(np.asarray(hist_gate_mlp, dtype=np.float64)), axis=0)

                min_len_mlp = min(len(val_scale), len(val_gate))
                axes[1].scatter(val_scale[:min_len_mlp], val_gate[:min_len_mlp], alpha=0.6, s=15, color=PARAM_COLORS.get("gate_mlp", "orange"))
                axes[1].set_title("MLP: gate vs scale", fontsize=12, fontweight='bold')
                axes[1].set_xlabel("scale_mlp mean_t |·|", fontsize=10)
                axes[1].set_ylabel("gate_mlp mean_t |·|", fontsize=10)
                axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"scatter_gate_vs_scale_{lk}.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze SD3 modulation parameters across timesteps")
    parser.add_argument('--model_path', type=str,
                        default="/gpfs/data/fs72923/tang/projects/model/sd3_medium")  #"/gpfs/data/fs72923/tang/projects/model/sd3_medium"
    parser.add_argument('--prompt', type=str,
                        default="an old rusted robot wearing pants and a jacket riding skis in a supermarket.") #A highly detailed, beautiful panda sitting under a baobab tree at sunset, breathtaking lighting")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_inference_steps', type=int, default=25)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--guidance_scale', type=float, default=7.0)
    parser.add_argument('--layers_to_track', type=int, nargs='+', default=None,
                        help="Block indices to track. Default: all 24 layers")
    parser.add_argument('--output_dir', type=str, default="/gpfs/data/fs72923/tang/projects/OBS-Diff/analysis_modulation_results/modulation_analysis_3")
    parser.add_argument(
        '--prompts_file',
        type=str,
        default=None,
        help="If set: multi-prompt experiment only — compare modulation across prompts; "
        "writes multi_prompt/ under output_dir (no single-prompt plots).",
    )
    parser.add_argument(
        '--mp_max_prompts',
        type=int,
        default=None,
        help="Cap number of lines read from --prompts_file (for quick tests).",
    )
    parser.add_argument(
        '--mp_eps_zero',
        type=float,
        default=1e-3,
        help="|x|<this at all timesteps ⇒ 'near zero' for invariance counts.",
    )
    parser.add_argument(
        '--mp_eps_minus_one',
        type=float,
        default=0.05,
        help="For scale_* : |x+1|<this for all timesteps ⇒ 'near -1'.",
    )
    parser.add_argument(
        '--mp_low_std_thresh',
        type=float,
        default=1e-4,
        help="Structural candidate: std across prompts and mean temporal std both below this.",
    )
    parser.add_argument(
        '--mp_save_full_json',
        action='store_true',
        help="Also write multi_prompt_full_per_channel.json (per-channel std/mean lists; can be large).",
    )
    parser.add_argument(
        '--mp_curves_by_timestep_block',
        action='store_true',
        help="Multi-prompt only: under multi_prompt/curves_by_timestep_block/, write one folder per "
        "inference step, each containing one subfolder per hooked layer with six_params_by_prompt.png "
        "(2×3 subplots: channel vs value, one curve per prompt). Many files — use sparingly.",
    )
    args = parser.parse_args()

    BASE_OUT_DIR = "/gpfs/data/fs72923/tang/projects/OBS-Diff/analysis_modulation_results"
    os.makedirs(BASE_OUT_DIR, exist_ok=True)

    MODELS = [
        "/gpfs/data/fs72923/tang/projects/model/sd3_medium",
        "/gpfs/data/fs72923/tang/projects/model/sd3.5_large"
    ]
    PROMPTS = [
        "A highly detailed, beautiful panda sitting under a baobab tree at sunset, breathtaking lighting",
        "A futuristic cyberpunk cityscape at night with neon lights and flying cars, high resolution",
        "An old rusted robot wearing pants and a jacket riding skis in a supermarket",
        "A serene landscape with a crystal clear lake reflecting snow-capped mountains, peaceful"
    ]

    for model_path in MODELS:
        print(f"\n=======================================================")
        print(f"Loading model from {model_path}...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path, torch_dtype=torch.float16
        ).to(device)
        pipe.transformer.eval()

        n_blocks = len(pipe.transformer.transformer_blocks)
        block_indices = args.layers_to_track if args.layers_to_track else list(range(n_blocks))
        model_name = os.path.basename(model_path.rstrip("/"))
        print(f"Model {model_name} - Tracking {len(block_indices)} blocks")

        for pidx, prompt in enumerate(PROMPTS):
            print(f"\n--- Model: {model_name} | Prompt {pidx+1}/{len(PROMPTS)} ---")
            print(f"Prompt: {prompt}")
            
            output_dir = os.path.join(BASE_OUT_DIR, model_name, f"prompt_{pidx+1}")
            os.makedirs(output_dir, exist_ok=True)
            
            tracker = ModulationTracker(pipe, block_indices)
            step_info["current"] = 0
            step_info["timestep_values"] = []

            with torch.no_grad():
                image = pipe(
                    prompt=prompt,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    callback_on_step_end=callback_on_step_end,
                    callback_on_step_end_tensor_inputs=["latents"],
                    generator=torch.Generator(device).manual_seed(args.seed),
                ).images[0]

            image.save(os.path.join(output_dir, "generated_image.png"))
            tracker.remove_hooks()

            timestep_values = step_info["timestep_values"]
            print(f"Timestep schedule ({len(timestep_values)} steps): {[int(t) for t in timestep_values]}")

            all_stats = dict(tracker.stats)

            # Save raw stats, EXCLUDE channels_history
            json_out = {}
            for lk, params in all_stats.items():
                json_out[lk] = {pn: {k: v for k, v in metrics.items() if k != "channels_history"} for pn, metrics in params.items()}
            with open(os.path.join(output_dir, "modulation_stats.json"), "w") as f:
                json.dump({"timestep_values": timestep_values, "stats": json_out}, f, indent=2)

            print("Generating visualizations...")
            for stream in ["norm1", "norm1_ctx"]:
                for metric, ylabel in [("abs_mean", "Mean |value|"), ("mean", "Mean value")]:
                    plot_6params_per_layer(all_stats, timestep_values, metric, ylabel, output_dir, stream)
                    plot_aggregated_across_layers(all_stats, timestep_values, metric, ylabel, output_dir, stream)

                plot_heatmap_mean_and_std(all_stats, timestep_values, output_dir, stream)
                plot_depth_profile(all_stats, timestep_values, output_dir, stream)
                plot_per_block_channel_heatmap(all_stats, timestep_values, output_dir, stream)
                plot_per_block_channel_mean(all_stats, output_dir, stream)
                plot_scatter_gate_vs_scale(all_stats, output_dir, stream)

            plot_gate_comparison(all_stats, timestep_values, output_dir)
            print(f"✅ Saved results for prompt {pidx+1} to: {output_dir}/")

        print("Freeing memory before next model...")
        del pipe
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n🎉 All models and prompts processed. Full results in {BASE_OUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
