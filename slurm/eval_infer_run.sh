#!/bin/bash
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.out
#SBATCH --error=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.err
#
# Inference eval for one Stage 2b variant.  Submit with:
#
#   sbatch --job-name=eval-baseline  --export=ALL,VARIANT=baseline_cd   slurm/eval_infer_run.sh
#   sbatch --job-name=eval-lam0      --export=ALL,VARIANT=cf_lambda0    slurm/eval_infer_run.sh
#
# Chain after Stage 2b with --dependency=afterok:JOBID if the checkpoint
# isn't saved yet.  VARIANT matches the logdir name used during training.
#
# Outputs land in:  $REPO/output/eval_${VARIANT}/{forward,pan_right,yaw_left}/
# Each subfolder has one .mp4 per prompt in demos.txt (20 prompts).

set -e
REPO="$SCRATCH/minWM"
cd "$REPO"

: "${VARIANT:?VARIANT not set. E.g. --export=ALL,VARIANT=baseline_cd}"

CKPT="$REPO/logs/${VARIANT}/checkpoint_model_000500/model.pt"
if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT"
    exit 1
fi

# Stage 2b CD models (both baseline and CF variants) share the same architecture.
# causal_cd_camera.yaml has denoising_step_list -> uses CausalInferencePipeline (4-step).
CONFIG="Wan21/configs/causal_cd_camera.yaml"

module load cuda/12.6
export PYTHONPATH="$REPO/Wan21:$REPO/shared:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export MASTER_ADDR=localhost
export MASTER_PORT=29617
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs/slurm

CONDA_RUN="$HOME/miniforge3/bin/conda run -n minwm --no-capture-output"

echo "=== Inference eval: variant=${VARIANT} ==="
echo "Date:       $(date)"
echo "Job ID:     $SLURM_JOB_ID"
echo "Checkpoint: $CKPT"

# Run inference for 3 canonical trajectories sequentially.
# 4 GPUs via torchrun DP — each GPU handles a subset of 20 prompts.
for TRAJ in "w*19" "d*19" "j*19"; do
    TRAJ_SLUG="${TRAJ//\*/x}"   # w*19 -> wx19 (safe for directory names)
    OUTDIR="$REPO/output/eval_${VARIANT}/${TRAJ_SLUG}"
    mkdir -p "$OUTDIR"

    echo ""
    echo "--- trajectory: $TRAJ -> $OUTDIR ---"

    $CONDA_RUN torchrun \
        --nproc_per_node=4 \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        Wan21/wan_inference.py \
        --config_path "$CONFIG" \
        --checkpoint_path "$CKPT" \
        --data_path Wan21/prompts/demos.txt \
        --output_folder "$OUTDIR" \
        --num_output_frames 20 \
        --trajectory "$TRAJ" \
        --sp_size 1

    echo "Done: $TRAJ"
done

echo ""
echo "=== Inference eval complete: variant=${VARIANT} ==="
echo "Date: $(date)"
echo "Output: $REPO/output/eval_${VARIANT}/"
