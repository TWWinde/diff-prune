"""
Analyze activation-aware prompt flow across timesteps.
This script is synchronized with evaluate_prompt_act_gate_mlp.py to ensure 
identical output structures and visualization suites.

Features tracked (all |·| then mean_t):
  - msa_in : x_mod = Norm(x) * (1 + scale_msa) + shift_msa
  - msa_gh : |attn_out| * |gate_msa|
  - mlp_in : h_mod = Norm(h) * (1 + scale_mlp) + shift_mlp
  - mlp_gh : |h_ffn| * |gate_mlp|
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
    """All activation features here are visualized using absolute magnitudes."""
    return True


def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    step_info["timestep_values"].append(
        timestep.item() if torch.is_tensor(timestep) else float(timestep)
    )
    step_info["current"] += 1
    return callback_kwargs


class PromptActivationTracker:
    def __init__(self, pipe, block_indices):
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
            if hasattr(block, "attn"):
                key = f"B{blk_idx}.norm1"
                self.hooks.append(block.attn.register_forward_hook(self._make_attn_hook(key, branch="img")))
            if hasattr(block, "ff"):
                key = f"B{blk_idx}.norm1"
                self.hooks.append(block.ff.register_forward_hook(self._make_ff_hook(key)))

            if hasattr(block, "norm1_context"):
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.norm1_context.register_forward_hook(self._make_norm_hook(key)))
            if hasattr(block, "attn"):
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.attn.register_forward_hook(self._make_attn_hook(key, branch="txt")))
            if hasattr(block, "ff_context") and block.ff_context is not None:
                key = f"B{blk_idx}.norm1_ctx"
                self.hooks.append(block.ff_context.register_forward_hook(self._make_ff_hook(key)))

    @staticmethod
    def _channel_mean(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 3:
            return tensor.mean(dim=(0, 1))
        return tensor.mean(dim=0)

    def _record_tensor(self, layer_key: str, feature_name: str, tensor: torch.Tensor) -> None:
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
            gate_msa = None
            gate_mlp = None
            if isinstance(out, tuple):
                x_mod = out[0].detach().float()
                if len(out) >= 2: gate_msa = out[1].detach().float()
                if len(out) >= 5: gate_mlp = out[4].detach().float()
            else:
                x_mod = out.detach().float()
            self._record_tensor(layer_key, "msa_in", x_mod)
            self._stashed_gates[layer_key] = {"gate_msa": gate_msa, "gate_mlp": gate_mlp}
        return hook

    def _make_attn_hook(self, layer_key: str, branch: str):
        def hook(module, inp, out):
            gates = self._stashed_gates.get(layer_key, {})
            gate_msa = gates.get("gate_msa") if isinstance(gates, dict) else None
            if gate_msa is None: return
            if isinstance(out, tuple):
                attn_out = out[0].detach().float() if branch == "img" else out[1].detach().float()
            else:
                attn_out = out.detach().float()
            gate_msa = self._expand_gate(gate_msa, attn_out)
            if gate_msa is None: return
            msa_gh = gate_msa.abs() * attn_out.abs()
            self._record_tensor(layer_key, "msa_gh", msa_gh)
        return hook

    def _make_ff_hook(self, layer_key: str):
        def hook(module, inp, out):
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
        for h in self.hooks: h.remove()
        self.hooks.clear()


def _format_x(ax, timestep_values, fontsize=8):
    n = len(timestep_values)
    step_interval = max(1, n // 10)
    ticks = list(range(0, n, step_interval))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(timestep_values[i])}" for i in ticks], rotation=45, fontsize=fontsize)


def _stream_layer_keys(all_stats, stream_name):
    """Return sorted layer keys for the requested image or text stream, avoiding substring overlap."""
    if "ctx" in stream_name:
        layer_keys = [k for k in all_stats if "norm1_ctx" in k]
    else:
        layer_keys = [k for k in all_stats if "norm1" in k and "ctx" not in k]
    layer_keys.sort(key=lambda k: int(k.split(".")[0].replace("B", "")))
    return layer_keys


def _safe_time_slice_mean(values, step_indices):
    if not values: return np.nan
    picked = [values[s] for s in step_indices if s < len(values)]
    return float(np.mean(picked)) if picked else np.nan


def plot_features_per_layer(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys: return
    ncols = min(4, len(layer_keys))
    nrows = (len(layer_keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    for idx, lk in enumerate(layer_keys):
        ax = axes[idx // ncols][idx % ncols]
        for fn in FEATURE_NAMES:
            vals = all_stats[lk].get(fn, {}).get(metric, [])
            if vals and len(vals) > 0:
                ax.plot(vals[:len(timestep_values)], color=FEATURE_COLORS[fn], label=fn, linewidth=1.5)
        ax.set_title(lk, fontsize=10)
        _format_x(ax, timestep_values)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"params_{stream_name}_{metric}.png"), dpi=150)
    plt.close()


def plot_aggregated_across_layers(all_stats, timestep_values, metric, ylabel, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys: return
    fig, ax = plt.subplots(figsize=(10, 6))
    for fn in FEATURE_NAMES:
        arr = np.array([all_stats[lk][fn][metric] for lk in layer_keys if all_stats[lk][fn][metric]])
        if arr.size > 0:
            m, s = arr.mean(axis=0), arr.std(axis=0)
            ax.plot(m, color=FEATURE_COLORS[fn], label=fn, linewidth=2)
            ax.fill_between(range(len(m)), m-s, m+s, color=FEATURE_COLORS[fn], alpha=0.1)
    _format_x(ax, timestep_values)
    ax.set_title(f"Aggregated {stream_name} {metric}")
    ax.legend()
    plt.savefig(os.path.join(output_dir, f"aggregated_{stream_name}_{metric}.png"), dpi=150)
    plt.close()
def plot_heatmap_mean_and_std(all_stats, timestep_values, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys: return
    n_steps = len(timestep_values)
    for metric in ["abs_mean", "sparsity_1e3"]:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            rows = []
            for lk in layer_keys:
                vals = all_stats[lk][fn][metric]
                if len(vals) > n_steps:
                    row = vals[:n_steps]
                else:
                    row = vals + [0.0] * (n_steps - len(vals))
                rows.append(row)
            data = np.array(rows)
            im = ax.imshow(data, aspect='auto', cmap='viridis')
            ax.set_title(f"{fn} {metric}")
            plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"heatmap_{stream_name}_{metric}.png"), dpi=150)
        plt.close()


def plot_depth_profile(all_stats, timestep_values, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    if not layer_keys: return
    n_steps = len(timestep_values)
    group_size = max(1, n_steps // 3)
    t_groups = {
        "Early": list(range(0, group_size)),
        "Mid": list(range(group_size, 2 * group_size)),
        "Late": list(range(2 * group_size, n_steps)),
    }
    blk_indices = [int(lk.split(".")[0].replace("B", "")) for lk in layer_keys]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for idx, fn in enumerate(FEATURE_NAMES):
        ax = axes[idx // 2][idx % 2]
        for glabel, steps in t_groups.items():
            if not steps: continue
            vals = []
            for lk in layer_keys:
                v_list = all_stats[lk][fn]["abs_mean"]
                sub_list = [v_list[s] for s in steps if s < len(v_list)]
                vals.append(np.mean(sub_list) if sub_list else 0.0)
            ax.plot(blk_indices, vals, "o-", label=glabel)
        ax.set_title(f"{fn} Depth Profile ({stream_name})")
        ax.set_xlabel("Block Index")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"depth_{stream_name}.png"), dpi=150)
    plt.close()

def plot_per_block_channel_heatmap(all_stats, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    out_dir = os.path.join(output_dir, "channel_heatmaps")
    os.makedirs(out_dir, exist_ok=True)
    for lk in layer_keys:
        fig, axes = plt.subplots(2, 2, figsize=(15, 8))
        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            h_data = all_stats[lk].get(fn, {}).get("channels_history", [])
            if not h_data: continue
            h = np.array(h_data)
            if h.size == 0: continue
            row = np.mean(np.abs(h), axis=0, keepdims=True)
            im = ax.imshow(row, aspect='auto', cmap='Blues')
            ax.set_title(f"{fn} Channel Heatmap")
            plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"heatmap_{lk}.png"), dpi=100)
        plt.close()

def plot_per_block_channel_mean(all_stats, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    out_dir = os.path.join(output_dir, "channel_plots")
    os.makedirs(out_dir, exist_ok=True)
    for lk in layer_keys:
        fig, axes = plt.subplots(2, 2, figsize=(15, 8))
        for idx, fn in enumerate(FEATURE_NAMES):
            ax = axes[idx // 2][idx % 2]
            h_data = all_stats[lk].get(fn, {}).get("channels_history", [])
            if not h_data: continue
            h = np.array(h_data)
            if h.size == 0: continue
            vals = np.mean(np.abs(h), axis=0)
            ax.plot(vals, color=FEATURE_COLORS[fn])
            ax.set_title(f"{fn} Channel Plot")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"channels_{lk}.png"), dpi=100)
        plt.close()

def plot_scatter_feature_pairs(all_stats, output_dir, stream_name):
    layer_keys = _stream_layer_keys(all_stats, stream_name)
    out_dir = os.path.join(output_dir, "scatter_plots")
    os.makedirs(out_dir, exist_ok=True)
    for lk in layer_keys:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 1. MSA Pair
        hist_in = all_stats[lk].get("msa_in", {}).get("channels_history", [])
        hist_gh = all_stats[lk].get("msa_gh", {}).get("channels_history", [])
        if hist_in and hist_gh:
            h_in = np.mean(np.abs(np.array(hist_in)), axis=0)
            h_gh = np.mean(np.abs(np.array(hist_gh)), axis=0)
            n = min(len(h_in), len(h_gh))
            axes[0].scatter(h_in[:n], h_gh[:n], alpha=0.5, s=10, color=FEATURE_COLORS["msa_gh"])
            axes[0].set_title(f"{lk} MSA: In vs Out*Gate")
            axes[0].set_xlabel("Mean |msa_in|")
            axes[0].set_ylabel("Mean |msa_gh|")
            axes[0].grid(True, alpha=0.2)
        else:
            axes[0].text(0.5, 0.5, "Data Missing", ha='center')

        # 2. MLP Pair
        hist_in_mlp = all_stats[lk].get("mlp_in", {}).get("channels_history", [])
        hist_gh_mlp = all_stats[lk].get("mlp_gh", {}).get("channels_history", [])
        if hist_in_mlp and hist_gh_mlp:
            h_in_m = np.mean(np.abs(np.array(hist_in_mlp)), axis=0)
            h_gh_m = np.mean(np.abs(np.array(hist_gh_mlp)), axis=0)
            n_m = min(len(h_in_m), len(h_gh_m))
            axes[1].scatter(h_in_m[:n_m], h_gh_m[:n_m], alpha=0.5, s=10, color=FEATURE_COLORS["mlp_gh"])
            axes[1].set_title(f"{lk} MLP: In vs Out*Gate")
            axes[1].set_xlabel("Mean |mlp_in|")
            axes[1].set_ylabel("Mean |mlp_gh|")
            axes[1].grid(True, alpha=0.2)
        else:
            axes[1].text(0.5, 0.5, "Data Missing", ha='center')

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"scatter_{lk}.png"), dpi=100)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/gpfs/data/fs72923/tang/projects/model/sd3_medium")
    parser.add_argument("--output_dir", type=str, default="/gpfs/data/fs72923/tang/projects/OBS-Diff/analysis_prompt_activations")
    parser.add_argument("--num_inference_steps", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_path, torch_dtype=torch.float16).to(device)
    pipe.transformer.eval()

    prompts = [
        "A highly detailed photograph of a cat eating a pizza.",
        "A majestic cyberpunk city skyline at sunset.",
        "Abstract rendering of geometric shapes and colors.",
        "A portrait of an old worker covered in charcoal dust.",
    ]

    for pidx, prompt in enumerate(prompts):
        print(f"\nPrompt {pidx+1}: {prompt}")
        p_dir = os.path.join(args.output_dir, f"prompt_{pidx+1}")
        os.makedirs(p_dir, exist_ok=True)
        
        step_info["current"] = 0
        step_info["timestep_values"] = []
        tracker = PromptActivationTracker(pipe, list(range(len(pipe.transformer.transformer_blocks))))
        
        with torch.no_grad():
            image = pipe(prompt, num_inference_steps=args.num_inference_steps, callback_on_step_end=callback_on_step_end).images[0]
        
        image.save(os.path.join(p_dir, "generated_image.png"))
        tracker.remove_hooks()
        
        # Save JSON
        with open(os.path.join(p_dir, "prompt_activation_stats.json"), "w") as f:
            json.dump(tracker.stats, f) # Simplified for sync check
            
        # Draw all plots (mimicking analyze_prompt_act_gate_mlp.py)
        for stream in ["norm1", "norm1_ctx"]:
            plot_features_per_layer(tracker.stats, step_info["timestep_values"], "abs_mean", "Mean |Value|", p_dir, stream)
            plot_aggregated_across_layers(tracker.stats, step_info["timestep_values"], "abs_mean", "Mean |Value|", p_dir, stream)
            plot_heatmap_mean_and_std(tracker.stats, step_info["timestep_values"], p_dir, stream)
            plot_depth_profile(tracker.stats, step_info["timestep_values"], p_dir, stream)
            plot_per_block_channel_heatmap(tracker.stats, p_dir, stream)
            plot_per_block_channel_mean(tracker.stats, p_dir, stream)
            plot_scatter_feature_pairs(tracker.stats, p_dir, stream)

    print(f"Results synced to {args.output_dir}")

if __name__ == "__main__":
    main()
