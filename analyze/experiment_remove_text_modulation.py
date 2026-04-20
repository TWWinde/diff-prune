"""
Experiment: Remove text embedding from modulation parameters.

In SD3, temb = timestep_emb + text_emb. This script compares:
  1. Baseline:       temb = timestep_emb + text_emb  (normal)
  2. No-text-modulation: temb = timestep_emb only    (text removed from modulation)

Note: text still enters the model via encoder_hidden_states (cross-attention K/V).
Only the modulation (AdaLN-Zero shift/scale/gate) loses text information.

This answers: "Does text information in modulation actually matter,
or is cross-attention alone sufficient?"

Usage:
  python experiment_remove_text_modulation.py
  python experiment_remove_text_modulation.py --prompt "a dog in snow" --guidance_scale 7.0
"""

import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diffusers import StableDiffusion3Pipeline


def measure_component_magnitudes(pipe, prompt, device):
    """Measure ||timestep_emb|| vs ||text_proj|| at various timesteps."""
    time_text_embed = pipe.transformer.time_text_embed

    # Encode prompt
    prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(
        prompt=prompt, prompt_2=None, prompt_3=None,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    results = []
    test_timesteps = [999, 800, 600, 400, 200, 100, 50, 10]

    # Use model's native dtype for forward pass
    model_dtype = next(time_text_embed.parameters()).dtype

    for t_val in test_timesteps:
        with torch.no_grad():
            t = torch.tensor([t_val], device=device, dtype=model_dtype)
            pooled = pooled_prompt_embeds.to(device=device, dtype=model_dtype)

            # Compute components separately (in model dtype)
            # time_proj is sinusoidal and always outputs float32, must cast
            t_proj = time_text_embed.time_proj(t).to(dtype=model_dtype)
            t_emb = time_text_embed.timestep_embedder(t_proj)
            txt_emb = time_text_embed.text_embedder(pooled)

            # Convert to float32 for accurate norm computation
            t_emb_f = t_emb.float()
            txt_emb_f = txt_emb.float()
            combined_f = (t_emb + txt_emb).float()

            results.append({
                "timestep": t_val,
                "timestep_emb_norm": t_emb_f.norm().item(),
                "text_emb_norm": txt_emb_f.norm().item(),
                "combined_norm": combined_f.norm().item(),
                "ratio": t_emb_f.norm().item() / max(txt_emb_f.norm().item(), 1e-10),
                "text_contribution_pct": 100 * txt_emb_f.norm().item() / max(combined_f.norm().item(), 1e-10),
                "cosine_sim": torch.nn.functional.cosine_similarity(
                    t_emb_f.reshape(1, -1), txt_emb_f.reshape(1, -1)
                ).item(),
            })

    return results


def measure_per_block_component_magnitudes(pipe, prompt, device):
    """
    Measure projected ||t_emb|| vs ||txt_emb|| contribution per block.
    Since temb is identical for all blocks, the differences come from 
    the AdaLayerNormZero linear projection in each block.
    """
    time_text_embed = pipe.transformer.time_text_embed
    blocks = pipe.transformer.transformer_blocks

    prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(
        prompt=prompt, prompt_2=None, prompt_3=None,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    t_vals = [999, 800, 600, 400, 200, 100, 50, 10]  # Full schedule sampling
    model_dtype = next(time_text_embed.parameters()).dtype

    all_results = []

    for t_val in t_vals:
        with torch.no_grad():
            t = torch.tensor([t_val], device=device, dtype=model_dtype)
            pooled = pooled_prompt_embeds.to(device=device, dtype=model_dtype)

            t_proj = time_text_embed.time_proj(t).to(dtype=model_dtype)
            t_emb = time_text_embed.timestep_embedder(t_proj)
            txt_emb = time_text_embed.text_embedder(pooled)
            temb_combined = t_emb + txt_emb

            for i, block in enumerate(blocks):
                # Image stream
                if hasattr(block, 'norm1') and hasattr(block.norm1, 'linear'):
                    linear_layer = block.norm1.linear
                    proj_t_only = linear_layer(torch.nn.functional.silu(t_emb)).float()
                    proj_combined = linear_layer(torch.nn.functional.silu(temb_combined)).float()
                    
                    t_mag = proj_t_only.norm().item()
                    txt_mag = (proj_combined - proj_t_only).norm().item()
                    
                    all_results.append({
                        "timestep": t_val,
                        "block": i,
                        "stream": "image",
                        "t_mag": t_mag,
                        "txt_mag": txt_mag,
                        "ratio": t_mag / max(txt_mag, 1e-10)
                    })

                # Text stream
                if hasattr(block, 'norm1_context') and hasattr(block.norm1_context, 'linear'):
                    linear_layer = block.norm1_context.linear
                    proj_t_only = linear_layer(torch.nn.functional.silu(t_emb)).float()
                    proj_combined = linear_layer(torch.nn.functional.silu(temb_combined)).float()
                    
                    t_mag = proj_t_only.norm().item()
                    txt_mag = (proj_combined - proj_t_only).norm().item()
                    
                    all_results.append({
                        "timestep": t_val,
                        "block": i,
                        "stream": "text",
                        "t_mag": t_mag,
                        "txt_mag": txt_mag,
                        "ratio": t_mag / max(txt_mag, 1e-10)
                    })

    return all_results


def plot_block_magnitudes(block_mags, output_dir):
    """Visualize the per-block projection magnitudes."""
    os.makedirs(output_dir, exist_ok=True)
    
    # group by timestep and stream
    from collections import defaultdict
    grouped = defaultdict(lambda: defaultdict(list))
    for m in block_mags:
        grouped[m['timestep']][m['stream']].append(m)
        
    for t_val, streams in grouped.items():
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f"Projected Magnitudes per Block at Timestep {t_val}", fontsize=14, fontweight='bold')
        
        for idx, stream in enumerate(["image", "text"]):
            ax = axes[idx]
            if stream not in streams:
                continue
            
            data = sorted(streams[stream], key=lambda x: x['block'])
            blocks = [x['block'] for x in data]
            t_mags = [x['t_mag'] for x in data]
            txt_mags = [x['txt_mag'] for x in data]
            
            x = np.arange(len(blocks))
            width = 0.35
            
            ax.bar(x - width/2, t_mags, width, label='||proj_t_emb||', color='blue', alpha=0.7)
            ax.bar(x + width/2, txt_mags, width, label='||proj_txt_emb||', color='orange', alpha=0.7)
            
            ax.set_title(f"{stream.capitalize()} Stream (norm1{'_ctx' if stream == 'text' else ''})")
            ax.set_xlabel("Block Index")
            ax.set_ylabel("Magnitude (L2 Norm)")
            ax.set_xticks(x)
            ax.set_xticklabels(blocks)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"block_projection_magnitudes_t{t_val}.png")
        plt.savefig(save_path, dpi=120)
        plt.close()
        print(f"Saved block magnitude plot: {save_path}")


def generate_with_hook(pipe, prompt, hook_fn, seed, height, width,
                       num_inference_steps, guidance_scale, device):
    """Generate an image with an optional hook on time_text_embed."""
    handle = None
    if hook_fn is not None:
        handle = pipe.transformer.time_text_embed.register_forward_hook(hook_fn)

    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        image = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        ).images[0]

    if handle is not None:
        handle.remove()

    return image


def make_remove_text_hook(time_text_embed):
    """
    Hook that removes text_emb from the output of CombinedTimestepTextProjEmbeddings.

    Since output = timestep_emb + text_emb, we compute:
        timestep_emb = output - text_emb
    and return just timestep_emb.
    """
    def hook_fn(module, inputs, output):
        # inputs = (timestep, pooled_projection)
        pooled = inputs[1]
        with torch.no_grad():
            txt_emb = module.text_embedder(pooled)
        return output - txt_emb  # = timestep_emb only

    return hook_fn


def make_scale_text_hook(time_text_embed, scale_factor):
    """
    Hook that scales the text contribution:
    output = timestep_emb + scale_factor * text_emb

    Since output = timestep_emb + text_emb, we compute:
        new_output = output + (scale_factor - 1) * text_emb

    scale_factor=0.0 → same as removing text
    scale_factor=0.5 → half text contribution
    scale_factor=1.0 → normal (baseline)
    scale_factor=2.0 → double text contribution
    """
    def hook_fn(module, inputs, output):
        pooled = inputs[1]
        with torch.no_grad():
            txt_emb = module.text_embedder(pooled)
        return output + (scale_factor - 1.0) * txt_emb

    return hook_fn


def main():
    parser = argparse.ArgumentParser(
        description="Experiment: Remove text from modulation parameters")
    parser.add_argument('--model_path', type=str,
                        default="/gpfs/data/fs72923/tang/projects/model/sd3_medium")
    parser.add_argument('--prompt', type=str,
                        default="a beautiful cat sitting in a sunlit garden, highly detailed")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_inference_steps', type=int, default=28)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--guidance_scale', type=float, default=7.0)
    parser.add_argument('--output_dir', type=str,
                        default="./experiment_remove_text_modulation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model_path}...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_path, torch_dtype=torch.float16
    ).to(device)
    pipe.transformer.eval()

    # ═════════════════════════════════════════
    # Part 1: Measure component magnitudes
    # ═════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Part 1: Measuring ||timestep_emb|| vs ||text_emb||")
    print("=" * 60)

    magnitudes = measure_component_magnitudes(pipe, args.prompt, device)

    print(f"\n{'Timestep':>10} {'||t_emb||':>12} {'||txt_emb||':>12} "
          f"{'ratio':>8} {'text%':>8} {'cos_sim':>8}")
    print("-" * 70)
    for m in magnitudes:
        print(f"{m['timestep']:>10d} {m['timestep_emb_norm']:>12.2f} "
              f"{m['text_emb_norm']:>12.2f} {m['ratio']:>8.1f}x "
              f"{m['text_contribution_pct']:>7.1f}% {m['cosine_sim']:>8.4f}")

    # ═════════════════════════════════════════
    # Part 1.5: Measure component magnitudes per block
    # ═════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Part 1.5: Measuring Projected ||t_emb|| vs ||txt_emb|| PER BLOCK")
    print("=" * 60)
    
    block_mags = measure_per_block_component_magnitudes(pipe, args.prompt, device)
    print(f"{'Timestep':>8} {'Block':>6} {'Stream':>6} {'||proj_t_emb||':>15} {'||proj_txt_emb||':>15} {'ratio':>8}")
    print("-" * 65)
    for m in block_mags:
        print(f"{m['timestep']:>8d} {m['block']:>6d} {m['stream']:>6} "
              f"{m['t_mag']:>15.2f} {m['txt_mag']:>15.2f} {m['ratio']:>7.1f}x")
              
    plot_block_magnitudes(block_mags, args.output_dir)

    # ═════════════════════════════════════════
    # Part 2: Generate images with different conditions
    # ═════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Part 2: Generating comparison images")
    print("=" * 60)

    conditions = {
        "baseline": None,
        "no_text_mod": make_remove_text_hook(pipe.transformer.time_text_embed),
        "half_text_mod": make_scale_text_hook(pipe.transformer.time_text_embed, 0.5),
        "double_text_mod": make_scale_text_hook(pipe.transformer.time_text_embed, 2.0),
        "3_text_mod": make_scale_text_hook(pipe.transformer.time_text_embed, 3.0),
    }

    images = {}
    for name, hook_fn in conditions.items():
        print(f"  Generating: {name}...")
        img = generate_with_hook(
            pipe, args.prompt, hook_fn,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            device=device,
        )
        images[name] = img
        img.save(os.path.join(args.output_dir, f"{name}.png"))
        print(f"    Saved: {name}.png")

    # ═════════════════════════════════════════
    # Part 3: Comparison visualization
    # ═════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Part 3: Creating comparison figure")
    print("=" * 60)

    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 5.5))
    titles = {
        "baseline": "Baseline\n(temb = t_emb + txt_emb)",
        "no_text_mod": "No Text in Modulation\n(temb = t_emb only)",
        "half_text_mod": "Half Text\n(temb = t_emb + 0.5*txt_emb)",
        "double_text_mod": "Double Text\n(temb = t_emb + 2*txt_emb)",
        "3_text_mod": "3x Text\n(temb = t_emb + 3*txt_emb)",
    }

    for ax, (name, img) in zip(axes, images.items()):
        ax.imshow(np.array(img))
        ax.set_title(titles.get(name, name), fontsize=10, fontweight='bold')
        ax.axis('off')

    fig.suptitle(f'Prompt: "{args.prompt}"\n'
                 f'seed={args.seed}, steps={args.num_inference_steps}, '
                 f'cfg={args.guidance_scale}',
                 fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "comparison.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: comparison.png")

    # ═════════════════════════════════════════
    # Part 4: Magnitude bar chart
    # ═════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ts = [m["timestep"] for m in magnitudes]
    t_norms = [m["timestep_emb_norm"] for m in magnitudes]
    txt_norms = [m["text_emb_norm"] for m in magnitudes]
    ratios = [m["ratio"] for m in magnitudes]

    x = np.arange(len(ts))
    w = 0.35
    ax1.bar(x - w/2, t_norms, w, label="||timestep_emb||", color="#e6194b", alpha=0.8)
    ax1.bar(x + w/2, txt_norms, w, label="||text_emb||", color="#4363d8", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in ts])
    ax1.set_xlabel("Timestep", fontsize=11)
    ax1.set_ylabel("L2 Norm", fontsize=11)
    ax1.set_title("Component Magnitudes in temb", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.2, axis='y')

    ax2.bar(x, ratios, color="#3cb44b", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(t) for t in ts])
    ax2.set_xlabel("Timestep", fontsize=11)
    ax2.set_ylabel("||timestep_emb|| / ||text_emb||", fontsize=11)
    ax2.set_title("Ratio: Timestep vs Text Contribution", fontsize=13, fontweight='bold')
    ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax2.grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "magnitude_analysis.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: magnitude_analysis.png")

    print(f"\n✅ All results saved to: {args.output_dir}/")
    print("\nKey outputs:")
    print(f"  comparison.png        — Side-by-side: baseline vs no-text vs half vs double")
    print(f"  magnitude_analysis.png — ||timestep_emb|| vs ||text_emb|| bar chart")
    print(f"  baseline.png          — Normal generation")
    print(f"  no_text_mod.png       — Text removed from modulation (only timestep)")


if __name__ == "__main__":
    main()
