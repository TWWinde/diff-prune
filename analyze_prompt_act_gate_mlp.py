"""
Activation-aware counterpart to analyze_modulation_params.py.

This script follows Prompt_Activation_Analysis.md strictly and tracks:
  - msa_in : x_mod = Norm(x) * (1 + scale_msa) + shift_msa
  - msa_gh : |attn_out| * |gate_msa|
  - mlp_in : h_mod = Norm(h) * (1 + scale_mlp) + shift_mlp
  - mlp_gh : |h_ffn| * |gate_mlp|

It produces a visualization suite parallel to analyze_modulation_params.py:
  - per-layer curves
  - aggregated curves over layers
  - timestep/block heatmaps
  - depth profiles
  - per-block channel heatmaps
  - per-block channel line plots
  - per-block scatter plots
  - global comparison plots
"""

import argparse
import gc
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import StableDiffusion3Pipeline


step_info = {"current": 0, "timestep_values": []}

FEATURE_NAMES = ["msa_in", "msa_gh", "mlp_in", "mlp_gh"]

FEATURE_COLORS = {
    "msa_in": "#e6194b",
    "msa_gh": "#3cb44b",
    "mlp_in": "#4363d8",
    "mlp_gh": "#f58231",
}

FEATURE_MARKERS = {
    "msa_in": "o",
    "msa_gh": "s",
    "mlp_in": "^",
    "mlp_gh": "D",
}


def is_nonnegative_feature(name: str) -> bool:
    """Return whether a feature should be visualized using its absolute magnitude."""
    return name in ("msa_in", "msa_gh", "mlp_in", "mlp_gh")


def mean_over_timesteps(data: np.ndarray, feature_name: str, time_axis: int) -> np.ndarray:
    """Average over time, using absolute values for nonnegative features and NaN for empty inputs."""
    if data.size == 0:
        shape = list(data.shape)
        del shape[time_axis]
        return np.full(shape, np.nan, dtype=np.float64)
    if is_nonnegative_feature(feature_name):
        return np.mean(np.abs(data), axis=time_axis)
    return np.mean(data, axis=time_axis)


def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    """Collect the denoising timestep schedule during pipeline inference."""
    step_info["timestep_values"].append(
        timestep.item() if torch.is_tensor(timestep) else float(timestep)
    )
    step_info["current"] += 1
    return callback_kwargs


class PromptActivationTracker:
    """Attach hooks to SD3 blocks and accumulate timestep-wise activation statistics."""

    def __init__(self, pipe, block_indices):
        """Register hooks for the requested blocks on image and text branches."""
        self.hooks = []
        self.stats = defaultdict(
            lambda: {
                fn: {
                    "mean": [],
                    "std": [],
                    "abs_mean": [],
                    "abs_std": [],
                    "l2": [],
                    "max": [],
                    "min": [],
                    "sparsity_1e3": [],
                    "sparsity_1e2": [],
                    "sparsity_1e1": [],
                    "channels_history": [],
                }
                for fn in FEATURE_NAMES
            }
        )
        self._stashed_gates = {}

        blocks = pipe.transformer.transformer_blocks
        for blk_idx in block_indices:
            block = blocks[blk_idx]

            if hasattr(block, "norm1"):
                key = f"B{blk_idx}.norm1"
                self.hooks.append(block.norm1.register_forward_hook(self._make_norm_hook(key)))
                print(f"  Hooked: {key} (image stream)")
            if hasattr(block, "attn"):
                key = f"B{blk_idx}.norm1"
                self.hooks.append(block.attn.register_forward_hook(self._make_attn_hook(key, branch="img")))
            if hasattr(block, "ff"):
                key = f"B{blk_idx}.norm1"
                self.hooks.append(block.ff.register_forward_hook(self._make_ff_hook(key)))

            if hasattr(block, "norm1_context"):
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.norm1_context.register_forward_hook(self._make_norm_hook(key)))
                print(f"  Hooked: {key} (text stream)")
            if hasattr(block, "attn"):
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.attn.register_forward_hook(self._make_attn_hook(key, branch="txt")))
            if hasattr(block, "ff_context") and block.ff_context is not None:
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.ff_context.register_forward_hook(self._make_ff_hook(key)))

    @staticmethod
    def _channel_mean(tensor: torch.Tensor) -> torch.Tensor:
        """Reduce a tensor to one mean value per channel."""
        if tensor.dim() == 3:
            return tensor.mean(dim=(0, 1))
        return tensor.mean(dim=0)

    def _record_tensor(self, layer_key: str, feature_name: str, tensor: torch.Tensor) -> None:
        """Append scalar and per-channel summary statistics for one captured tensor."""
        t = tensor.detach().float()
        flat = t.reshape(-1, t.shape[-1])
        abs_t = t.abs()
        numel = t.numel()
        stat = self.stats[layer_key][feature_name]

        stat["mean"].append(t.mean().item())
        stat["std"].append(t.std().item())
        stat["abs_mean"].append(abs_t.mean().item())
        stat["abs_std"].append(abs_t.std().item())
        stat["l2"].append(torch.norm(flat, p=2, dim=1).mean().item())
        stat["max"].append(t.max().item())
        stat["min"].append(t.min().item())
        stat["sparsity_1e3"].append((abs_t < 1e-3).sum().item() / max(numel, 1))
        stat["sparsity_1e2"].append((abs_t < 1e-2).sum().item() / max(numel, 1))
        stat["sparsity_1e1"].append((abs_t < 1e-1).sum().item() / max(numel, 1))
        stat["channels_history"].append(self._channel_mean(t).cpu().numpy().tolist())

    @staticmethod
    def _expand_gate(gate: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor | None:
        """Broadcast or reshape a gate tensor so it matches the target activation shape."""
        if gate is None:
            return None
        if gate.dim() == 2 and target.dim() == 3:
            return gate.unsqueeze(1)
        if gate.shape == target.shape:
            return gate
        try:
            return gate.reshape(target.shape)
        except RuntimeError:
            return gate

    def _make_norm_hook(self, layer_key: str):
        def hook(module, inp, out):
            """Capture the modulated MSA input and stash gates emitted by AdaLayerNormZero."""
            gate_msa = None
            gate_mlp = None
            if isinstance(out, tuple):
                x_mod = out[0].detach().float()
                if len(out) >= 2:
                    gate_msa = out[1].detach().float()
                if len(out) >= 5:
                    gate_mlp = out[4].detach().float()
            else:
                x_mod = out.detach().float()
            self._record_tensor(layer_key, "msa_in", x_mod)
            self._stashed_gates[layer_key] = {"gate_msa": gate_msa, "gate_mlp": gate_mlp}

        return hook

    def _make_attn_hook(self, layer_key: str, branch: str):
        def hook(module, inp, out):
            """Capture msa_gh from the branch-specific attention output and the stashed MSA gate."""
            gates = self._stashed_gates.get(layer_key, {})
            gate_msa = gates.get("gate_msa") if isinstance(gates, dict) else None
            if gate_msa is None:
                return

            if isinstance(out, tuple):
                if branch == "img":
                    if len(out) < 1 or out[0] is None:
                        return
                    attn_out = out[0].detach().float()
                else:
                    if len(out) < 2 or out[1] is None:
                        return
                    attn_out = out[1].detach().float()
            else:
                attn_out = out.detach().float()

            gate_msa = self._expand_gate(gate_msa, attn_out)
            if gate_msa is None:
                return
            msa_gh = gate_msa.abs() * attn_out.abs()
            self._record_tensor(layer_key, "msa_gh", msa_gh)

        return hook

    def _make_ff_hook(self, layer_key: str):
        def hook(module, inp, out):
            """Capture the MLP input and the gate-weighted FFN output magnitude for one branch."""
            h_mod = inp[0].detach().float()
            self._record_tensor(layer_key, "mlp_in", h_mod)

            gates = self._stashed_gates.get(layer_key, {})
            gate = gates.get("gate_mlp") if isinstance(gates, dict) else None
            h = out.detach().float()
            gate = self._expand_gate(gate, h)
            if gate is not None:
                gh = gate.abs() * h.abs()
                self._record_tensor(layer_key, "mlp_gh", gh)

            self._stashed_gates[layer_key] = None

        return hook

    def remove_hooks(self):
        """Detach all registered hooks from the model."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def _format_x(ax, timestep_values, fontsize=8):
    """Apply readable timestep labels to a matplotlib x-axis."""
    n = len(timestep_values)
    step_interval = max(1, n // 12)
    ticks = list(range(0, n, step_interval))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(timestep_values[i])}" for i in ticks], rotation=45, fontsize=fontsize)


def _stream_layer_keys(all_stats, stream_name):
    """Return sorted layer keys for the requested image or text stream."""
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    return layer_keys


def _stream_label(stream_name):
    """Map an internal stream name to a user-facing plot label."""
    return "Image Stream (norm1)" if "ctx" not in stream_name else "Text Stream (norm1_context)"


def _safe_time_slice_mean(values, step_indices):
    """Average selected timesteps while returning NaN when the slice is empty."""
    if not values:
        return np.nan
    picked = [values[s] for s in step_indices if s < len(values)]
    if not picked:
        return np.nan
    return float(np.mean(picked))


def plot_features_per_layer(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    """Plot one small multiple per block showing feature trajectories across timesteps."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    n_layers = len(layer_keys)
    if n_layers == 0:
        return

    ncols = min(4, n_layers)
    nrows = (n_layers + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle(f"Activation-aware {ylabel} — {_stream_label(stream_name)}", fontsize=15, fontweight="bold", y=1.02)

    x = np.arange(len(timestep_values))
    for idx, lk in enumerate(layer_keys):
        ax = axes[idx // ncols][idx % ncols]
        for fn in FEATURE_NAMES:
            vals = all_stats[lk][fn][metric]
            if not vals:
                continue
            ax.plot(
                x[:len(vals)],
                vals,
                marker=FEATURE_MARKERS[fn],
                color=FEATURE_COLORS[fn],
                label=fn,
                markersize=3,
                linewidth=1.8,
                alpha=0.9,
            )
        ax.set_title(lk, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.2, linestyle="--")
        ax.set_ylabel(ylabel, fontsize=9)
        _format_x(ax, timestep_values, fontsize=7)
        if idx == 0:
            ax.legend(fontsize=8, loc="best", framealpha=0.85)

    for idx in range(n_layers, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"params_{stream_name}_{metric}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_aggregated_across_layers(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    """Plot the mean and spread across blocks for each tracked feature."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(timestep_values))

    for fn in FEATURE_NAMES:
        arrs = []
        for lk in layer_keys:
            vals = all_stats[lk][fn][metric]
            if vals:
                arrs.append(vals)
        if not arrs:
            continue
        arr = np.array(arrs)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(
            x[:len(mean)],
            mean,
            marker=FEATURE_MARKERS[fn],
            color=FEATURE_COLORS[fn],
            label=fn,
            markersize=4,
            linewidth=2.2,
            alpha=0.9,
        )
        ax.fill_between(x[:len(mean)], mean - std, mean + std, color=FEATURE_COLORS[fn], alpha=0.12)

    _format_x(ax, timestep_values)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(
        f"Activation-aware {ylabel} — {_stream_label(stream_name)} (mean ± std over blocks)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10, loc="best", ncol=3, framealpha=0.85)
    ax.grid(True, alpha=0.2, linestyle="--")
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"aggregated_{stream_name}_{metric}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_heatmap_mean_and_std(all_stats, timestep_values, output_dir, stream_name):
    """Render block-by-timestep heatmaps for magnitude and sparsity statistics."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    n_steps = len(timestep_values)
    blk_labels = [lk.split(".")[0] for lk in layer_keys]
    step_interval = max(1, n_steps // 12)
    xt = list(range(0, n_steps, step_interval))
    x_labels = [f"{int(timestep_values[i])}" for i in xt]

    for metric, cmap, title_suffix, fname_suffix in [
        ("abs_mean", "Blues", "Absolute Mean", "mean"),
        ("abs_std", "YlOrRd", "Absolute Std", "std"),
        ("sparsity_1e3", "Blues", "Sparsity (abs < 1e-3)", "sparsity_1e3"),
        ("sparsity_1e2", "Blues", "Sparsity (abs < 1e-2)", "sparsity_1e2"),
        ("sparsity_1e1", "Blues", "Sparsity (abs < 1e-1)", "sparsity_1e1"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(18, 10), squeeze=False)
        fig.suptitle(
            f"Activation-aware {title_suffix} — {_stream_label(stream_name)}\n"
            f"x = Timestep, y = Block Index",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )

        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            data = []
            for lk in layer_keys:
                vals = all_stats[lk][fn][metric]
                row = vals[:n_steps] if len(vals) >= n_steps else vals + [0.0] * (n_steps - len(vals))
                data.append(row)
            data_arr = np.array(data)

            if metric == "abs_mean":
                vmax = np.abs(data_arr).max()
                vmax = max(vmax, 1e-12)
                im = ax.imshow(data_arr, aspect="auto", cmap="RdBu_r", interpolation="nearest", vmin=-vmax, vmax=vmax)
            elif "sparsity" in metric:
                im = ax.imshow(data_arr, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1.0)
            else:
                im = ax.imshow(data_arr, aspect="auto", cmap=cmap, interpolation="nearest")

            ax.set_yticks(range(len(blk_labels)))
            ax.set_yticklabels(blk_labels, fontsize=8)
            ax.set_ylabel("Block", fontsize=10)
            ax.set_xticks(xt)
            ax.set_xticklabels(x_labels, rotation=45, fontsize=8)
            ax.set_xlabel("Timestep", fontsize=10)
            ax.set_title(fn, fontsize=12, fontweight="bold", color=FEATURE_COLORS[fn])
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=7)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"heatmap_{stream_name}_{fname_suffix}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def plot_feature_comparison(all_stats, timestep_values, output_dir):
    """Compare the four tracked features side by side for image and text streams."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Activation-aware comparison: msa_in vs msa_gh vs mlp_in vs mlp_gh",
        fontsize=14,
        fontweight="bold",
    )
    x = np.arange(len(timestep_values))

    for ax, stream_name, title in [
        (axes[0], "norm1", "Image Stream"),
        (axes[1], "norm1_ctx", "Text Stream"),
    ]:
        layer_keys = _stream_layer_keys(all_stats, stream_name)
        for fn in FEATURE_NAMES:
            arrs = []
            metric_name = "abs_mean" if is_nonnegative_feature(fn) else "mean"
            for lk in layer_keys:
                vals = all_stats[lk][fn][metric_name]
                if vals:
                    arrs.append(vals)
            if not arrs:
                continue
            arr = np.array(arrs)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ax.plot(
                x[:len(mean)],
                mean,
                marker=FEATURE_MARKERS[fn],
                color=FEATURE_COLORS[fn],
                label=fn,
                markersize=4,
                linewidth=2.2,
                alpha=0.9,
            )
            ax.fill_between(x[:len(mean)], mean - std, mean + std, color=FEATURE_COLORS[fn], alpha=0.12)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=10, loc="best", framealpha=0.85)
        ax.grid(True, alpha=0.2, linestyle="--")
        ax.set_ylabel("value", fontsize=11)
        _format_x(ax, timestep_values)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "feature_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_depth_profile(all_stats, timestep_values, output_dir, stream_name):
    """Summarize how each feature varies with block depth in early, mid, and late timesteps."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    n_steps = len(timestep_values)
    group_size = max(1, n_steps // 3)
    t_groups = {
        f"Early (t≈{int(timestep_values[0])}–{int(timestep_values[min(group_size - 1, n_steps - 1)])})":
            list(range(0, min(group_size, n_steps))),
        f"Mid (t≈{int(timestep_values[min(group_size, n_steps - 1)])}–{int(timestep_values[min(2 * group_size - 1, n_steps - 1)])})":
            list(range(group_size, min(2 * group_size, n_steps))),
        f"Late (t≈{int(timestep_values[min(2 * group_size, n_steps - 1)])}–{int(timestep_values[-1])})":
            list(range(2 * group_size, n_steps)),
    }
    group_colors = ["#e6194b", "#3cb44b", "#4363d8"]
    blk_indices = [int(lk.split(".")[0].replace("B", "")) for lk in layer_keys]

    fig, axes = plt.subplots(2, 2, figsize=(18, 10), squeeze=False)
    fig.suptitle(
        f"Activation-aware profile vs Block Depth — {_stream_label(stream_name)}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    for idx, fn in enumerate(FEATURE_NAMES):
        ax = axes[idx // 2][idx % 2]
        metric_name = "abs_mean" if is_nonnegative_feature(fn) else "mean"
        for gi, (glabel, step_indices) in enumerate(t_groups.items()):
            vals_per_block = []
            for lk in layer_keys:
                all_v = all_stats[lk][fn][metric_name]
                vals_per_block.append(_safe_time_slice_mean(all_v, step_indices))
            ax.plot(
                blk_indices,
                vals_per_block,
                "o-",
                label=glabel,
                color=group_colors[gi],
                markersize=5,
                linewidth=2,
                alpha=0.9,
            )

        ax.set_title(fn, fontsize=11, fontweight="bold", color=FEATURE_COLORS[fn])
        ax.set_xlabel("Block Index", fontsize=9)
        ax.set_ylabel(metric_name, fontsize=9)
        ax.set_xticks(blk_indices)
        ax.set_xticklabels([str(b) for b in blk_indices], fontsize=7)
        ax.grid(True, alpha=0.2, linestyle="--")
        if idx == 0:
            ax.legend(fontsize=8, loc="best", framealpha=0.85)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"depth_{stream_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_per_block_channel_heatmap(all_stats, timestep_values, output_dir, stream_name):
    """Plot one channel strip heatmap per block using time-averaged channel statistics."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "channel_heatmaps")
    os.makedirs(plot_dir, exist_ok=True)
    n_steps = len(timestep_values)

    for lk in layer_keys:
        fig, axes = plt.subplots(2, 2, figsize=(18, 9), squeeze=False)
        fig.suptitle(
            f"Channel heatmaps ({_stream_label(stream_name)}) — {lk}\n"
            f"X = channel; msa_gh/mlp_gh use mean_t |·|, others use signed mean_t (T={n_steps})",
            fontsize=13,
            fontweight="bold",
            y=1.05,
        )

        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            history = all_stats[lk][fn].get("channels_history", [])
            if not history:
                ax.set_visible(False)
                continue

            h = np.asarray(history, dtype=np.float64)
            if is_nonnegative_feature(fn):
                row = np.mean(np.abs(h), axis=0, keepdims=True)
                vmax = max(float(row.max()), 1e-5)
                im = ax.imshow(row, aspect="auto", cmap="Blues", interpolation="nearest", vmin=0, vmax=vmax, origin="lower")
                ytick = "mean_t |·|"
            else:
                row = np.mean(h, axis=0, keepdims=True)
                lim = max(float(np.max(np.abs(row))), 1e-12)
                im = ax.imshow(row, aspect="auto", cmap="RdBu_r", interpolation="nearest", vmin=-lim, vmax=lim, origin="lower")
                ytick = "mean_t (signed)"

            ax.set_title(fn, fontsize=12, fontweight="bold", color=FEATURE_COLORS[fn])
            ax.set_yticks([0])
            ax.set_yticklabels([ytick])
            ax.set_xlabel("Channel index", fontsize=10)
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"heatmap_{lk}.png")
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def plot_per_block_channel_mean(all_stats, output_dir, stream_name):
    """Plot per-channel line profiles for each block and tracked feature."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "channel_plots")
    os.makedirs(plot_dir, exist_ok=True)

    for lk in layer_keys:
        fig, axes = plt.subplots(2, 2, figsize=(18, 9), squeeze=False)
        fig.suptitle(
            f"Channel Values ({_stream_label(stream_name)}) for Layer {lk}\n"
            f"msa_gh/mlp_gh: mean_t |·|; msa_in/mlp_in: signed mean_t",
            fontsize=14,
            fontweight="bold",
            y=1.03,
        )

        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            history = all_stats[lk][fn].get("channels_history", [])
            if not history:
                ax.set_visible(False)
                continue

            h = np.asarray(history, dtype=np.float64)
            if is_nonnegative_feature(fn):
                vals = np.mean(np.abs(h), axis=0)
                ylab = "Mean |value|"
            else:
                vals = np.mean(h, axis=0)
                ylab = "Mean value (signed)"

            ax.plot(vals, alpha=0.8, color=FEATURE_COLORS[fn], linewidth=1.5)
            ax.set_title(fn, fontsize=12, fontweight="bold", color=FEATURE_COLORS[fn])
            ax.set_xlabel("Channel Index", fontsize=10)
            ax.set_ylabel(ylab, fontsize=10)
            ax.grid(True, alpha=0.2)
            ax.axhline(0, color="black", linewidth=0.8, alpha=0.5, linestyle="--")

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"channels_{lk}.png")
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def plot_scatter_feature_pairs(all_stats, output_dir, stream_name):
    """Visualize channel-wise relationships between selected feature pairs for each block."""
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys:
        return

    plot_dir = os.path.join(output_dir, "scatter_plots")
    os.makedirs(plot_dir, exist_ok=True)

    for lk in layer_keys:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"Feature pair scatter — {_stream_label(stream_name)} — {lk}", fontsize=13, fontweight="bold")

        histories = {fn: all_stats[lk][fn].get("channels_history", []) for fn in FEATURE_NAMES}

        if histories["msa_in"] and histories["msa_gh"]:
            msa = np.mean(np.asarray(histories["msa_in"], dtype=np.float64), axis=0)
            gh = np.mean(np.abs(np.asarray(histories["msa_gh"], dtype=np.float64)), axis=0)
            n = min(len(msa), len(gh))
            axes[0].scatter(msa[:n], gh[:n], alpha=0.6, s=15, color="#3cb44b")
            axes[0].set_title("msa_in vs msa_gh", fontsize=11, fontweight="bold")
            axes[0].set_xlabel("msa_in mean_t (signed)", fontsize=10)
            axes[0].set_ylabel("msa_gh mean_t |·|", fontsize=10)
            axes[0].grid(True, alpha=0.3)
        else:
            axes[0].set_visible(False)

        if histories["msa_in"] and histories["mlp_in"]:
            msa = np.mean(np.asarray(histories["msa_in"], dtype=np.float64), axis=0)
            mlp = np.mean(np.asarray(histories["mlp_in"], dtype=np.float64), axis=0)
            n = min(len(msa), len(mlp))
            axes[1].scatter(msa[:n], mlp[:n], alpha=0.6, s=15, color="#4363d8")
            axes[1].set_title("msa_in vs mlp_in", fontsize=11, fontweight="bold")
            axes[1].set_xlabel("msa_in mean_t (signed)", fontsize=10)
            axes[1].set_ylabel("mlp_in mean_t (signed)", fontsize=10)
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].set_visible(False)

        if histories["mlp_in"] and histories["mlp_gh"]:
            mlp = np.mean(np.asarray(histories["mlp_in"], dtype=np.float64), axis=0)
            gh = np.mean(np.abs(np.asarray(histories["mlp_gh"], dtype=np.float64)), axis=0)
            n = min(len(mlp), len(gh))
            axes[2].scatter(mlp[:n], gh[:n], alpha=0.6, s=15, color="#f58231")
            axes[2].set_title("mlp_in vs mlp_gh", fontsize=11, fontweight="bold")
            axes[2].set_xlabel("mlp_in mean_t (signed)", fontsize=10)
            axes[2].set_ylabel("mlp_gh mean_t |·|", fontsize=10)
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].set_visible(False)

        plt.tight_layout()
        save_path = os.path.join(plot_dir, f"scatter_{lk}.png")
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def run_inference_collect_activations(
    pipe,
    block_indices,
    prompt,
    *,
    seed,
    num_inference_steps,
    height,
    width,
    guidance_scale,
    device,
):
    """Run one prompt through the pipeline and return the image, timesteps, and collected stats."""
    tracker = PromptActivationTracker(pipe, block_indices)
    step_info["current"] = 0
    step_info["timestep_values"] = []
    with torch.no_grad():
        image = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            callback_on_step_end=callback_on_step_end,
            callback_on_step_end_tensor_inputs=["latents"],
            generator=torch.Generator(device).manual_seed(seed),
        ).images[0]
    tracker.remove_hooks()
    return image, list(step_info["timestep_values"]), dict(tracker.stats)


def main() -> int:
    """Run activation-aware analysis for a fixed prompt set and write plots plus JSON summaries."""
    parser = argparse.ArgumentParser(description="Analyze activation-aware prompt flow across timesteps")
    parser.add_argument("--model_path", type=str, default="/gpfs/data/fs72923/tang/projects/model/sd3_medium")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--layers_to_track", type=int, nargs="+", default=None, help="Default: all blocks")
    parser.add_argument("--output_dir", type=str, default="/gpfs/data/fs72923/tang/projects/OBS-Diff/analysis_prompt_activation_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompts = [
        "A highly detailed photograph of a cat eating a pizza.",
        "A majestic cyberpunk city skyline at sunset.",
        "Abstract rendering of geometric shapes and colors.",
        "A portrait of an old worker covered in charcoal dust.",
    ]

    print(f"Loading model from {args.model_path}...")
    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_path, torch_dtype=torch.float16).to(device)
    pipe.transformer.eval()

    n_blocks = len(pipe.transformer.transformer_blocks)
    block_indices = args.layers_to_track if args.layers_to_track else list(range(n_blocks))
    model_name = os.path.basename(args.model_path.rstrip("/"))
    model_out_dir = os.path.join(args.output_dir, model_name)
    os.makedirs(model_out_dir, exist_ok=True)

    for pidx, prompt in enumerate(prompts):
        print(f"\n--- Model: {model_name} | Prompt {pidx + 1}/{len(prompts)} ---")
        print(f"Prompt: {prompt}")

        output_dir = os.path.join(model_out_dir, f"prompt_{pidx + 1}")
        os.makedirs(output_dir, exist_ok=True)

        image, timestep_values, all_stats = run_inference_collect_activations(
            pipe,
            block_indices,
            prompt,
            seed=args.seed,
            num_inference_steps=args.num_inference_steps,
            height=args.height,
            width=args.width,
            guidance_scale=args.guidance_scale,
            device=device,
        )

        image.save(os.path.join(output_dir, "generated_image.png"))
        print(f"Timestep schedule ({len(timestep_values)} steps): {[int(t) for t in timestep_values]}")

        json_out = {}
        for lk, feats in all_stats.items():
            json_out[lk] = {
                fn: {k: v for k, v in metrics.items() if k != "channels_history"}
                for fn, metrics in feats.items()
            }
        with open(os.path.join(output_dir, "prompt_activation_stats.json"), "w") as f:
            json.dump({"timestep_values": timestep_values, "stats": json_out}, f, indent=2)

        print("Generating visualizations...")
        for stream in ["norm1", "norm1_ctx"]:
            for metric, ylabel in [("abs_mean", "Mean |value|"), ("mean", "Mean value")]:
                plot_features_per_layer(all_stats, timestep_values, metric, ylabel, output_dir, stream)
                plot_aggregated_across_layers(all_stats, timestep_values, metric, ylabel, output_dir, stream)

            plot_heatmap_mean_and_std(all_stats, timestep_values, output_dir, stream)
            plot_depth_profile(all_stats, timestep_values, output_dir, stream)
            plot_per_block_channel_heatmap(all_stats, timestep_values, output_dir, stream)
            plot_per_block_channel_mean(all_stats, output_dir, stream)
            plot_scatter_feature_pairs(all_stats, output_dir, stream)

        plot_feature_comparison(all_stats, timestep_values, output_dir)
        print(f"Saved activation-aware results to: {output_dir}/")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nAll results saved under {model_out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
