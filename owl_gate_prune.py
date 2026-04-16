from __future__ import annotations

import argparse
import json

from lib.owl_gate_pruning import run_full_owl_pruning


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OWL-style dynamic gate pruning for diffusers SD3 and FLUX MMDiT transformers."
    )
    parser.add_argument("--model-path", type=str, required=True, help="Local diffusers model directory.")
    parser.add_argument(
        "--model-type",
        type=str,
        default="auto",
        choices=["auto", "sd3", "flux"],
        help="Pipeline family. `auto` reads model_index.json.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device, e.g. cuda or cpu.")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "fp16", "bf16", "fp32"],
        help="Transformer/pipeline dtype.",
    )

    parser.add_argument(
        "--calibration-dataset",
        type=str,
        default=None,
        help="Named prompt loader, e.g. gcc3m. Ignored when --calibration-prompts-file is set.",
    )
    parser.add_argument(
        "--calibration-prompts-file",
        type=str,
        default=None,
        help="Prompt file for calibration (.txt/.json/.jsonl/.tsv).",
    )
    parser.add_argument("--num-calibration-samples", type=int, default=64, help="Number of calibration prompts.")
    parser.add_argument("--calibration-batch-size", type=int, default=1, help="Calibration prompt batch size.")

    parser.add_argument("--eval-prompts-file", type=str, default=None, help="Optional eval prompt file.")
    parser.add_argument("--num-eval-samples", type=int, default=8, help="Number of eval prompts to use.")

    parser.add_argument("--target-sparsity", type=float, required=True, help="Target global average sparsity.")
    parser.add_argument(
        "--outlier-multiplier",
        type=float,
        default=5.0,
        help="Outlier threshold factor M in `abs(gate) > M * mean(abs(gate))`.",
    )
    parser.add_argument(
        "--allocation-exponent",
        type=float,
        default=1.0,
        help="Exponent in inverse LOD weighting: sparsity ~ LOD^(-allocation_exponent).",
    )
    parser.add_argument(
        "--min-block-sparsity",
        type=float,
        default=0.0,
        help="Lower bound for any block sparsity during dynamic allocation.",
    )
    parser.add_argument(
        "--max-block-sparsity",
        type=float,
        default=0.95,
        help="Upper bound for any block sparsity during dynamic allocation.",
    )

    parser.add_argument(
        "--prune-format",
        type=str,
        default="unstructured",
        choices=["unstructured", "2:4", "4:8"],
        help="Unstructured or group-selected semi-structured pruning.",
    )
    parser.add_argument(
        "--score-method",
        type=str,
        default="magnitude",
        choices=["magnitude", "wanda"],
        help="Intra-layer score used once the OWL block sparsities are assigned.",
    )
    parser.add_argument(
        "--include-flux-single-blocks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to also prune FLUX single_transformer_blocks.",
    )

    parser.add_argument("--num-inference-steps", type=int, default=25, help="Diffusion denoising steps.")
    parser.add_argument("--height", type=int, default=512, help="Image height.")
    parser.add_argument("--width", type=int, default=512, help="Image width.")
    parser.add_argument("--guidance-scale", type=float, default=7.0, help="Guidance scale for both calibration and eval.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")

    parser.add_argument("--save-dir", type=str, required=True, help="Directory for reports and pruned weights.")
    parser.add_argument("--save-pipeline", action="store_true", help="Save the full pruned diffusers pipeline.")
    parser.add_argument("--compute-clip", action="store_true", help="Compute CLIP score on eval prompts.")
    parser.add_argument(
        "--clip-model-id",
        type=str,
        default="openai/clip-vit-large-patch14",
        help="CLIP model used in evaluation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.calibration_dataset is None and args.calibration_prompts_file is None:
        raise ValueError("Need --calibration-dataset or --calibration-prompts-file.")

    report = run_full_owl_pruning(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device,
        dtype=args.dtype,
        calibration_dataset=args.calibration_dataset,
        calibration_prompts_file=args.calibration_prompts_file,
        num_calibration_samples=args.num_calibration_samples,
        calibration_batch_size=args.calibration_batch_size,
        eval_prompts_file=args.eval_prompts_file,
        num_eval_samples=args.num_eval_samples,
        target_sparsity=args.target_sparsity,
        outlier_multiplier=args.outlier_multiplier,
        allocation_exponent=args.allocation_exponent,
        min_block_sparsity=args.min_block_sparsity,
        max_block_sparsity=args.max_block_sparsity,
        prune_format=args.prune_format,
        score_method=args.score_method,
        include_flux_single_blocks=args.include_flux_single_blocks,
        num_inference_steps=args.num_inference_steps,
        height=args.height,
        width=args.width,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        save_dir=args.save_dir,
        save_pipeline=args.save_pipeline,
        compute_clip=args.compute_clip,
        clip_model_id=args.clip_model_id,
    )

    summary = {
        "model_type": report["model_type"],
        "num_blocks": report["num_blocks"],
        "target_sparsity": report["owl"]["target_sparsity"],
        "actual_sparsity": report["pruning"]["report"]["global"]["actual_sparsity"],
        "report_json": report["artifacts"]["report_json"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
