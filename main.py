import argparse
import os 
import numpy as np
import torch
from lib.prune import (
    prune_OBS_Diff,
    prune_wanda,
    prune_OBS_Diff_Structured,
    prune_wanda_structured,
    prepare_wanda_owl_gate_blockwise_sparsity,
    check_sparsity,
    check_size,
    collect_structured_target_stats,
)
from diffusers import StableDiffusion3Pipeline


"""
python main.py \
    --model_path  /gpfs/data/fs72923/tang/projects/model/sd3_medium \
    --prune_method OBS-Diff-Structured \
    --seed 24432 \
    --sparsity_ratio 0.20 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 \
    --maxlayer 23 \
    --dataset gcc3m \
    --num_samples 100 \
    --num_inference_steps 25 \
    --batch_size 4 \
    --height 512 \
    --width 512 \
    --guidance_scale 7.0 \
    --num_pruned_groups 4 \
    --save_model /gpfs/data/fs72923/tang/projects/OBS-Diff/pruned_model \
    --demo_evaluate \
    --demo_dir OBS_Diff_Structured_test.png


    python main.py \
  --model_path /gpfs/data/fs72923/tang/projects/model/sd3_medium \
  --prune_method OBS-Diff-Structured \
  --sparsity_type structured \
  --sparsity_ratio 0.20 \
  --timestep_weight_strategy log_decrease \
  --timestep_min_weight 0.8 \
  --timestep_max_weight 1.2 \
  --minlayer 1 \
  --maxlayer 23 \
  --dataset gcc3m \
  --num_samples 100 \
  --num_inference_steps 25 \
  --batch_size 1 \
  --height 512 \
  --width 512 \
  --guidance_scale 7.0 \
  --num_pruned_groups 4 \
  --save_model /gpfs/data/fs72923/tang/projects/OBS-Diff/pruned_model \
  --demo_evaluate \
  --demo_dir eval_output.png


  python /home/dh2121/code/diff-prune/main.py \
    --prune_method wanda \
    --sparsity_ratio 0.50 \
    --sparsity_type unstructured \
    --timestep_weight_strategy log_decrease \
    --minlayer 1 \
    --maxlayer 23 \
    --dataset gcc3m \
    --num_samples 50 \
    --batch_size 4 \
    --demo_evaluate \
    --demo_dir WANDA_gate_testing_inference.png \
    --use_gate \
    --save_model /home/dh2121/code/diff-prune/pruned_model_wanda


  # ----- Using a local prompt-image dataset (metadata.csv + images/) -----
  # The `--dataset` arg accepts either the preset name "gcc3m" or a path to a
  # directory that contains `metadata.csv` with at least a `prompt` column,
  # e.g. /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto
  python /home/dh2121/code/diff-prune/main.py \
    --prune_method wanda_structured \
    --sparsity_ratio 0.25 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --minlayer 1 \
    --maxlayer 23 \
    --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
    --num_samples 128 \
    --batch_size 4 \
    --num_inference_steps 28 \
    --num_pruned_groups 4 \
    --demo_evaluate \
    --demo_dir WANDA_structured_local_dataset.png \
    --save_model /home/dh2121/code/diff-prune/pruned_model_wanda_structured


  # ----- Scope switch: only attention / only MLP / all (default) -----
  # Attention only (structured, Wanda):
  python /home/dh2121/code/diff-prune/main.py \
    --prune_method wanda_structured \
    --sparsity_ratio 0.25 --sparsity_type structured \
    --prune_scope attention \
    --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
    --num_samples 128 --batch_size 4 --num_inference_steps 28 \
    --save_model /home/dh2121/code/diff-prune/pruned_wanda_structured_attn

  # MLP only (unstructured, Wanda):
  python /home/dh2121/code/diff-prune/main.py \
    --prune_method wanda \
    --sparsity_ratio 0.5 --sparsity_type unstructured \
    --prune_scope mlp \
    --dataset /home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto \
    --num_samples 128 --batch_size 4 --num_inference_steps 28 \
    --save_model /home/dh2121/code/diff-prune/pruned_wanda_mlp
"""
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="/home/dh2121/.cache/huggingface/hub/models--stabilityai--stable-diffusion-3-medium-diffusers/snapshots/ea42f8cef0f178587cf766dc8129abd379c90671", help='text-to-image model, e.g. SD3')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level for the main/image stream.')
    parser.add_argument('--text_sparsity_ratio', type=float, default=None, help='Specific sparsity level for the text stream (ff_context). If None, falls back to sparsity_ratio.')
    parser.add_argument('--sparsity_allocation', type=float, nargs=2, default=None, help='Allocate sparsity ratio between [Image, Text] Streams, e.g. 0.4 0.6. Keeps total expected sparsity constant.')
    parser.add_argument("--sparsity_type", type=str, default="unstructured", choices=["unstructured", "4:8", "2:4", "structured"])
    parser.add_argument("--prune_method", type=str, choices=["magnitude", "wanda", "wanda_structured", "OBS-Diff", "OBS-Diff-Structured", "dsnot", "magnitude_structured"])
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    parser.add_argument('--dataset', type=str, default="gcc3m", help='Dataset to use for calibration.')
    parser.add_argument('--num_samples', type=int, default=50, help='Number of samples to use for calibration.')
    parser.add_argument('--minlayer', type=int, default=None, help='Minimum layer to prune')
    parser.add_argument('--maxlayer', type=int, default=None, help='Maximum layer to prune')
    parser.add_argument('--use_gate', action='store_true', help='Enable Gate-Wanda oracle integration for pruning decisions.')
    parser.add_argument('--adp_sparsity', action='store_true', help='Enable the new adaptive sparsity path. For Wanda, this uses OWL-gate statistics to allocate blockwise sparsity before pruning.')
    parser.add_argument('--wanda_owl_gate', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--wanda_owl_outlier_multiplier', type=float, default=5.0, help='OWL-gate outlier threshold factor M in abs(gate) > M * mean(abs(gate)).')
    parser.add_argument('--wanda_owl_allocation_exponent', type=float, default=1.0, help='Controls how strongly OWL-gate deviates each block from the global target after smooth log-LOD normalization.')
    parser.add_argument('--wanda_owl_min_block_sparsity', type=float, default=0.0, help='Lower bound for any block sparsity assigned by OWL-gate.')
    parser.add_argument('--wanda_owl_max_block_sparsity', type=float, default=0.95, help='Upper bound for any block sparsity assigned by OWL-gate.')
    parser.add_argument('--demo_evaluate', action="store_true", help="A single image evaluation by the pruned model")
    parser.add_argument("--demo_dir", type=str, default="eval_output.png", help="Path to save the demo images.")
    parser.add_argument("--num_pruned_groups", type=int, default=4, help="Number of pruned groups.")
    parser.add_argument("--timestep_weight_strategy", type=str, default="uniform", 
                       choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"], help="Timestep weight strategy for Hessian update")
    parser.add_argument("--timestep_min_weight", type=float, default=0.8, help="Min weight for timestep-aware weighting")
    parser.add_argument("--timestep_max_weight", type=float, default=1.2, help="Max weight for timestep-aware weighting")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--height", type=int, default=512, help="Height of the image")
    parser.add_argument("--width", type=int, default=512, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--no_compensate", action="store_true", help="Skip error compensation in OBS-Diff")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian dampening factor")
    parser.add_argument(
        "--prune_scope",
        type=str,
        default="all",
        choices=["all", "attention", "mlp"],
        help=(
            "Which sub-modules to prune inside each MMDiT block. "
            "`all` (default) = attention + MLP; "
            "`attention` = only attn.{to_q,to_k,to_v,to_out.0,add_{q,k,v}_proj,to_add_out}; "
            "`mlp` = only ff(.net.2/0.proj) and ff_context(.net.2/0.proj)."
        ),
    )

    # ----- GRAIL: post-hoc linear-reconstruction compensation (optional) ----- #
    # arXiv:2602.23795. When enabled, a separate Gram accumulator is attached
    # to each consumer layer during calibration, and after the selector picks
    # pruned_idx we absorb B = G[:,K] (G[K,K]+αI)^(-1) into the consumer weight
    # so the compressed layer best reconstructs the original output. Selector-
    # agnostic and training-free; only applies to structured methods here.
    parser.add_argument(
        "--use_grail",
        action="store_true",
        help=(
            "Enable GRAIL post-hoc compensation on top of the chosen structured "
            "pruning method (wanda_structured / OBS_Diff_Structured). "
            "Default: off. Has zero effect on unstructured / N:M paths."
        ),
    )
    parser.add_argument(
        "--grail_alpha",
        type=float,
        default=1e-4,
        help=(
            "Ridge coefficient for GRAIL's closed-form B solve. "
            "Scaled by mean(diag(G_PP)) inside the solver, so values around "
            "1e-4 ~ 1e-2 are typically safe."
        ),
    )

    args = parser.parse_args()
    if getattr(args, "wanda_owl_gate", False):
        args.adp_sparsity = True
        print("`--wanda_owl_gate` is deprecated; using `--adp_sparsity`.")

    # Apply adaptive two-stream sparsity distribution logic
    if args.sparsity_allocation is not None:
        assert args.sparsity_type in ["unstructured", "structured"], "Adaptive sparsity allocation cannot be used with N:M sparsity formats (2:4, 4:8) because they require an exact 0.5 ratio natively."
        
        image_alloc, text_alloc = args.sparsity_allocation
        assert abs(image_alloc + text_alloc - 1.0) < 1e-4, "--sparsity_allocation must sum to 1.0 (e.g. 0.4 0.6)"
        
        # Multiply by 2.0 so that an even 0.5/0.5 split equals scale factor x1 for both
        scale_image = 2.0 * image_alloc
        scale_text = 2.0 * text_alloc
        
        if isinstance(args.sparsity_ratio, list):
            args.text_sparsity_ratio = [s * scale_text for s in args.sparsity_ratio]
            args.sparsity_ratio = [s * scale_image for s in args.sparsity_ratio]
        else:
            args.text_sparsity_ratio = args.sparsity_ratio * scale_text
            args.sparsity_ratio = args.sparsity_ratio * scale_image
            
        print(f"Adaptive Sparsity Weights Appled! Original Base: {args.sparsity_ratio / scale_image}")
        print(f" -> Assigned Image Sparsity: {args.sparsity_ratio}")
        print(f" -> Assigned Text  Sparsity: {args.text_sparsity_ratio}")

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured" and args.sparsity_type != "structured":
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))
  
    device = torch.device("cuda:0")
   
    
    print(f"loading model {args.model_path}")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16
    ).to("cuda")
    pipe.transformer.eval()

    if args.minlayer is not None and args.maxlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = min(args.maxlayer, pipe.transformer.config.num_layers)
    elif args.minlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = pipe.transformer.config.num_layers
    elif args.maxlayer is not None:
        args.maxlayer = min(args.maxlayer, pipe.transformer.config.num_layers)
        args.minlayer = 0
    else:
        args.minlayer = 0
        args.maxlayer = pipe.transformer.config.num_layers
    
    # To ensure the last layer is not pruned (we prune the complete MMDiT layers in structured pruning)
    if args.sparsity_type == "structured":
        if args.maxlayer == pipe.transformer.config.num_layers:
            args.maxlayer = pipe.transformer.config.num_layers - 1
    print(f"pruning from layer {args.minlayer} to {args.maxlayer}")
    print(f"use device {device}")

   
    # Unstructured / N:M full set — attention + MLP for both image/text streams.
    ATTENTION_MODULES_UNSTRUCTURED = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_k_proj",
        "attn.add_q_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    ]
    MLP_MODULES_UNSTRUCTURED = [
        "ff.net.2",
        "ff_context.net.2",
        "ff_context.net.0.proj",
        "ff.net.0.proj",
    ]

    # For structured pruning we only score the "down-projection" on each branch
    # (attn.to_out.0 drives the joint Q/K/V head removal; ff.net.2 / ff_context.net.2
    # drive FFN hidden-dim removal together with their paired up-projections).
    ATTENTION_MODULES_STRUCTURED = ["attn.to_out.0"]
    MLP_MODULES_STRUCTURED = ["ff.net.2", "ff_context.net.2"]

    if args.sparsity_type == "structured":
        attn_modules = ATTENTION_MODULES_STRUCTURED
        mlp_modules = MLP_MODULES_STRUCTURED
    else:
        attn_modules = ATTENTION_MODULES_UNSTRUCTURED
        mlp_modules = MLP_MODULES_UNSTRUCTURED

    if args.prune_scope == "attention":
        target_modules = list(attn_modules)
    elif args.prune_scope == "mlp":
        target_modules = list(mlp_modules)
    else:  # "all"
        target_modules = list(attn_modules) + list(mlp_modules)

    print(f"[prune_scope={args.prune_scope}] target_modules = {target_modules}")

    structured_before = None
    if (
        args.sparsity_type == "structured"
        and args.sparsity_ratio != 0
        and args.prune_method in ["OBS-Diff-Structured", "wanda_structured"]
    ):
        structured_before = collect_structured_target_stats(pipe.transformer, target_modules)

    if args.sparsity_ratio != 0:
        print("pruning starts")
        if args.prune_method == "OBS-Diff":

            if args.timestep_weight_strategy == "linear_increase":
                timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "linear_decrease":
                timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "uniform":
                timestep_weight = np.ones(args.num_inference_steps)
            elif args.timestep_weight_strategy == "log_increase":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)

            elif args.timestep_weight_strategy == "log_decrease":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
                timestep_weight = timestep_weight[::-1]

            print(f"timestep_weight: {timestep_weight}")

            prune_OBS_Diff(args, pipe, target_modules, device, prune_n=prune_n, prune_m=prune_m, timestep_weight=timestep_weight)

        elif args.prune_method == "wanda":

            if args.timestep_weight_strategy == "linear_increase":
                timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "linear_decrease":
                timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "uniform":
                timestep_weight = np.ones(args.num_inference_steps)
            elif args.timestep_weight_strategy == "log_increase":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
            elif args.timestep_weight_strategy == "log_decrease":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
                timestep_weight = timestep_weight[::-1]

            print(f"timestep_weight (wanda): {timestep_weight}")
            if args.adp_sparsity:
                prepare_wanda_owl_gate_blockwise_sparsity(
                    args,
                    pipe,
                    target_modules,
                    device,
                    timestep_weight=timestep_weight,
                )
            prune_wanda(args, pipe, target_modules, device, prune_n=prune_n, prune_m=prune_m, timestep_weight=timestep_weight)
        
       
        elif args.prune_method == "OBS-Diff-Structured":
            if args.timestep_weight_strategy == "linear_increase":
                timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "linear_decrease":
                timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "uniform":
                timestep_weight = np.ones(args.num_inference_steps)
            elif args.timestep_weight_strategy == "log_increase":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)

            elif args.timestep_weight_strategy == "log_decrease":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
                timestep_weight = timestep_weight[::-1]

            print(f"timestep_weight: {timestep_weight}")

            prune_OBS_Diff_Structured(args, pipe, target_modules, device, timestep_weight=timestep_weight)

        elif args.prune_method == "wanda_structured":
            if args.timestep_weight_strategy == "linear_increase":
                timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "linear_decrease":
                timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
            elif args.timestep_weight_strategy == "uniform":
                timestep_weight = np.ones(args.num_inference_steps)
            elif args.timestep_weight_strategy == "log_increase":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
            elif args.timestep_weight_strategy == "log_decrease":
                linear_space = np.arange(0, args.num_inference_steps)
                timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
                timestep_weight = timestep_weight[::-1]

            print(f"timestep_weight (wanda_structured): {timestep_weight}")
            prune_wanda_structured(args, pipe, target_modules, device, timestep_weight=timestep_weight)

    if args.sparsity_type != "structured":
        sparsity_ratio = check_sparsity(pipe.transformer, target_modules)
        print(f"sparsity sanity check {sparsity_ratio:.4f}")
    if args.sparsity_type == "structured":
        size_report = check_size(pipe.transformer, target_modules, before_stats=structured_before)

        # Compare the *requested* sparsity against the *achieved* (real) sparsity
        # after physical channel/head removal via torch_pruning.
        if isinstance(args.sparsity_ratio, list):
            target_display = (
                f"list(mean={sum(args.sparsity_ratio)/max(len(args.sparsity_ratio),1):.4f}, "
                f"min={min(args.sparsity_ratio):.4f}, max={max(args.sparsity_ratio):.4f})"
            )
            target_numeric = sum(args.sparsity_ratio) / max(len(args.sparsity_ratio), 1)
        else:
            target_display = f"{args.sparsity_ratio:.4f}"
            target_numeric = float(args.sparsity_ratio)

        full_rs = size_report["full_transformer"]["real_sparsity"]
        sub_rs = size_report["target_subset"]["real_sparsity"]

        print("\n" + "=" * 62)
        print(" Structured pruning sanity check (requested vs. real sparsity)")
        print("=" * 62)
        print(f"  Requested sparsity           : {target_display}")
        if full_rs is not None:
            print(
                f"  Real sparsity (full DiT)     : {full_rs*100:6.2f}%  "
                f"(gap vs request: {(full_rs - target_numeric)*100:+.2f} pp)"
            )
        if sub_rs is not None:
            print(
                f"  Real sparsity (target subset): {sub_rs*100:6.2f}%  "
                f"(gap vs request: {(sub_rs - target_numeric)*100:+.2f} pp)"
            )
        print("=" * 62)
   
    if args.demo_evaluate:
        height = 1024
        width = 1024
        num_inference_steps = 25
        guidance_scale = 7.0
        
        image = pipe(
            prompt="A cat holding a sign that says hello world",
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=torch.Generator("cuda").manual_seed(0)
        ).images[0] 
        os.makedirs("./eval_output", exist_ok=True)
        image.save(f"./eval_output/{args.demo_dir}")
        print(f"save image to ./eval_output/{args.demo_dir}")

    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True)
        args.save_model = args.save_model + "/pruned_model.pth"
        torch.save(pipe.transformer, args.save_model)
        print(f"save model to {args.save_model}")

if __name__ == '__main__':
    main()
