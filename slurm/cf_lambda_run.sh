#!/bin/bash
#SBATCH --partition=workq
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.out
#SBATCH --error=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.err
#
# Parameterized CF lambda sweep.  Submit with:
#   WANDB_KEY=<key> sbatch --job-name=minwm-cf-lam1p0 --export=ALL,LAMBDA_CF=1.0 slurm/cf_lambda_run.sh
#
# LAMBDA_CF must be set via --export; the --job-name is passed on the command
# line because SBATCH directives expand before shell variables are set.

set -e
REPO="$SCRATCH/minWM"
cd "$REPO"

: "${LAMBDA_CF:?LAMBDA_CF env var not set. Use: sbatch --export=ALL,LAMBDA_CF=1.0}"

LOGDIR="$REPO/logs/cf_lambda${LAMBDA_CF}"
mkdir -p logs/slurm "$LOGDIR"

module load cuda/12.6

export PYTHONPATH="$REPO/Wan21:$REPO/shared:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export MAX_JOBS=4
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29615
# GH200 unified memory pool; expandable_segments avoids OOM from sequential
# student + EMA forward passes fragmenting the 96 GB HBM3e allocator.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Write temp config to shared Lustre (NOT /tmp which is node-local on Isambard).
# Config basename becomes the W&B run name: cf_lambda_1.0_5405331
TMP_CONFIG="$REPO/logs/slurm/cf_lambda_${LAMBDA_CF}_${SLURM_JOB_ID}.yaml"
cp Wan21/configs/causal_cf_camera.yaml "$TMP_CONFIG"
sed -i "s|lambda_cf: .*|lambda_cf: ${LAMBDA_CF}|" "$TMP_CONFIG"
sed -i "s|wandb_project: .*|wandb_project: minwm_cf_parity|" "$TMP_CONFIG"
if [ -n "$WANDB_KEY" ]; then
    sed -i "s|wandb_key: .*|wandb_key: ${WANDB_KEY}|" "$TMP_CONFIG"
fi
trap "rm -f $TMP_CONFIG" EXIT

echo "=== CF lambda_cf=${LAMBDA_CF} (max_steps=500) ==="
echo "Date:   $(date)"
echo "Nodes:  $SLURM_JOB_NODELIST"
echo "Job ID: $SLURM_JOB_ID"
echo "Config: $TMP_CONFIG"
echo "Logdir: $LOGDIR"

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
        --sp_size 1
"

echo "=== CF lambda_cf=${LAMBDA_CF} complete: $(date) ==="
