#!/bin/bash
#SBATCH --partition=workq
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.out
#SBATCH --error=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.err
#
# Stage 3 DMD run — one job per Stage 2b variant.  Submit with:
#
#   WANDB_KEY=<key> sbatch \
#     --job-name=minwm-s3-baseline \
#     --export=ALL,VARIANT=baseline_cd \
#     slurm/stage3_dmd_run.sh
#
# To chain after Stage 2b (e.g. job 5405330):
#
#   WANDB_KEY=<key> sbatch \
#     --dependency=afterok:5405330 \
#     --job-name=minwm-s3-lam0p1 \
#     --export=ALL,VARIANT=cf_lambda0.1 \
#     slurm/stage3_dmd_run.sh
#
# VARIANT controls both the logdir and the Stage 2b generator_ckpt:
#   GENERATOR_CKPT defaults to $REPO/logs/${VARIANT}/checkpoint_model_000500/model.pt
#   Override by passing GENERATOR_CKPT=/path/to/model.pt in --export.

set -e
REPO="$SCRATCH/minWM"
cd "$REPO"

: "${VARIANT:?VARIANT env var not set. E.g. --export=ALL,VARIANT=cf_lambda1.0}"

GENERATOR_CKPT="${GENERATOR_CKPT:-$REPO/logs/${VARIANT}/checkpoint_model_000500/model.pt}"
BIDIR_CKPT="$REPO/ckpts/Wan21/Action2V/bidirectional/model.pt"
LOGDIR="$REPO/logs/stage3_dmd_${VARIANT}"
mkdir -p logs/slurm "$LOGDIR"

# Download bidirectional checkpoint if missing (used as real_ckpt and fake_ckpt).
if [ ! -f "$BIDIR_CKPT" ]; then
    echo "[setup] Downloading bidirectional checkpoint from MIN-Lab/minWM ..."
    mkdir -p "$(dirname $BIDIR_CKPT)"
    $HOME/miniforge3/bin/conda run -n minwm --no-capture-output \
        huggingface-cli download MIN-Lab/minWM \
            --local-dir "$REPO/ckpts" \
            --include "Wan21/Action2V/bidirectional/*" \
            ${HF_TOKEN:+--token "$HF_TOKEN"}
    echo "[setup] Bidirectional checkpoint saved to $BIDIR_CKPT"
fi

if [ ! -f "$GENERATOR_CKPT" ]; then
    echo "ERROR: generator_ckpt not found: $GENERATOR_CKPT"
    echo "       Ensure Stage 2b completed and checkpoint_model_000500/model.pt exists."
    exit 1
fi

module load cuda/12.6

export PYTHONPATH="$REPO/Wan21:$REPO/shared:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export MAX_JOBS=4
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29616
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Write temp config to shared Lustre — basename becomes the W&B run name.
TMP_CONFIG="$REPO/logs/slurm/stage3_dmd_${VARIANT}_${SLURM_JOB_ID}.yaml"
cp Wan21/configs/causal_forcing_dmd_camera.yaml "$TMP_CONFIG"
sed -i "s|generator_ckpt: .*|generator_ckpt: ${GENERATOR_CKPT}|" "$TMP_CONFIG"
sed -i "s|real_ckpt: .*|real_ckpt: ${BIDIR_CKPT}|" "$TMP_CONFIG"
sed -i "s|fake_ckpt: .*|fake_ckpt: ${BIDIR_CKPT}|" "$TMP_CONFIG"
sed -i "s|wandb_project: .*|wandb_project: minwm_cf_parity|" "$TMP_CONFIG"
sed -i "s|wandb_entity: .*|wandb_entity: rajit906|" "$TMP_CONFIG"
if [ -n "$WANDB_KEY" ]; then
    sed -i "s|wandb_key: .*|wandb_key: ${WANDB_KEY}|" "$TMP_CONFIG"
fi
# Cap at 1000 steps (append if not present)
if ! grep -q "^max_steps:" "$TMP_CONFIG"; then
    echo "max_steps: 1000" >> "$TMP_CONFIG"
fi
trap "rm -f $TMP_CONFIG" EXIT

echo "=== Stage 3 DMD: variant=${VARIANT} ==="
echo "Date:         $(date)"
echo "Nodes:        $SLURM_JOB_NODELIST"
echo "Job ID:       $SLURM_JOB_ID"
echo "generator:    $GENERATOR_CKPT"
echo "bidirectional: $BIDIR_CKPT"
echo "Config:       $TMP_CONFIG"
echo "Logdir:       $LOGDIR"

srun bash -c "
    $HOME/miniforge3/bin/conda run -n minwm --no-capture-output \
    torchrun \
        --nproc_per_node=4 \
        --nnodes=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        Wan21/wan_train.py \
        --config_path $TMP_CONFIG \
        --logdir $LOGDIR \
        --no_visualize \
        --sp_size 1
"

echo "=== Stage 3 DMD variant=${VARIANT} complete: $(date) ==="
