#!/bin/bash

# Job configuration
#SBATCH -J gate_wanda_sweep
#SBATCH --output=/gpfs/data/fs72923/tang/projects/OBS-Diff/out/out_%j.out
#SBATCH --error=/gpfs/data/fs72923/tang/projects/OBS-Diff/out/err_%j.err

# Resource requirements
#SBATCH --account=p72923
#SBATCH --partition=zen3_0512_a100x2
#SBATCH --qos=zen3_0512_a100x2
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00

# Email notifications (optional)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=twwinau@gmail.com

module avail cuda
module purge
module load cuda/11.8.0-gcc-12.2.0-bplw5nu

echo "Running on node(s): $SLURM_NODELIST"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

# ─── Project configuration ───────────────────────────────────────────
PROJECT_ROOT=/gpfs/data/fs72923/tang/projects/OBS-Diff
MODEL_PATH=/gpfs/data/fs72923/tang/projects/model/sd3_medium
PY=/gpfs/data/fs72923/tang/mamba_envs/envs/pytorch_shishan/bin/python

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# ─── Sparsity sweep: Gate-Wanda × {0.1, 0.2, 0.3, 0.4, 0.5} ──
METHODS="wanda"
SPARSITIES="0.1 0.2 0.3 0.4 0.5"

for METHOD in $METHODS; do
    for SP in $SPARSITIES; do
        echo "============================================================"
        echo "  Method: Gate-${METHOD}   Sparsity: ${SP}"
        echo "============================================================"

        DEMO_NAME="gate_${METHOD}_sp${SP}_demo.png"
        SAVE_DIR="${PROJECT_ROOT}/pruned_model_gate_${METHOD}_sp${SP}"

        $PY main.py \
            --model_path "$MODEL_PATH" \
            --prune_method "$METHOD" \
            --use_gate \
            --sparsity_ratio "$SP" \
            --sparsity_type unstructured \
            --timestep_weight_strategy log_decrease \
            --minlayer 1 \
            --maxlayer 23 \
            --dataset gcc3m \
            --num_samples 50 \
            --num_inference_steps 25 \
            --batch_size 4 \
            --demo_evaluate \
            --demo_dir "$DEMO_NAME" \
            --save_model "$SAVE_DIR"

        echo ">>> Finished Gate-${METHOD} @ sparsity=${SP}, image → eval_output/${DEMO_NAME}"
        echo ""
    done
done

echo "All runs completed."
