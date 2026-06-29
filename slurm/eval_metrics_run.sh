#!/bin/bash
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.out
#SBATCH --error=/scratch/u6ih/rajit906.u6ih/minWM/logs/slurm/%x-%j.err
#
# Run all evaluation metrics (RotErr/TransDirErr, FVD, VBench) on Stage 2b
# and/or Stage 3 inference outputs.
#
# Submit:
#   sbatch --job-name=minwm-eval-s2b slurm/eval_metrics_run.sh
#
# To evaluate Stage 3 outputs instead:
#   sbatch --job-name=minwm-eval-s3 \
#     --export=ALL,EVAL_ROOT=output/stage3,METRICS_DIR=output/metrics/stage3 \
#     slurm/eval_metrics_run.sh

set -e
REPO="$SCRATCH/minWM"
cd "$REPO"

EVAL_ROOT="${EVAL_ROOT:-$REPO/output}"
METRICS_DIR="${METRICS_DIR:-$REPO/output/metrics/stage2b}"
I3D_CKPT="$REPO/ckpts/i3d_torchscript.pt"

mkdir -p "$METRICS_DIR" logs/slurm

module load cuda/12.6
CONDA_RUN="$HOME/miniforge3/bin/conda run -n minwm --no-capture-output"

export PYTHONPATH="$REPO/Wan21:$REPO/shared:$PYTHONPATH"

echo "=== minWM Evaluation Metrics ==="
echo "Date:       $(date)"
echo "Node:       $(hostname)"
echo "EVAL_ROOT:  $EVAL_ROOT"
echo "METRICS:    $METRICS_DIR"

# ─────────────────────────────────────────────────────────────────────────────
# 0. Install VBench (first run only — installs into minwm env)
# ─────────────────────────────────────────────────────────────────────────────
if ! $CONDA_RUN python -c "import vbench" 2>/dev/null; then
    echo "[setup] Installing vbench ..."
    $CONDA_RUN pip install vbench --quiet
fi

# ─────────────────────────────────────────────────────────────────────────────
# 1. Download I3D checkpoint if missing
# ─────────────────────────────────────────────────────────────────────────────
if [ ! -f "$I3D_CKPT" ]; then
    echo "[setup] Downloading I3D TorchScript checkpoint ..."
    mkdir -p "$(dirname $I3D_CKPT)"
    wget -q -O "$I3D_CKPT" \
        "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt"
    echo "[setup] I3D saved to $I3D_CKPT"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 2. Camera adherence: RotErr + TransDirErr (all variants × trajectories)
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "--- Camera Pose Metrics (RotErr / TransDirErr) ---"
$CONDA_RUN python eval/camera_pose_eval.py \
    --batch \
    --eval_root "$EVAL_ROOT" \
    --output "$METRICS_DIR/camera_pose.json"

# ─────────────────────────────────────────────────────────────────────────────
# 3. FVD (each variant vs baseline_cd)
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "--- FVD (vs baseline_cd) ---"
$CONDA_RUN python eval/fvd_eval.py \
    --batch \
    --ref_variant baseline_cd \
    --eval_root "$EVAL_ROOT" \
    --i3d_ckpt "$I3D_CKPT" \
    --output "$METRICS_DIR/fvd.json"

# ─────────────────────────────────────────────────────────────────────────────
# 4. VBench (per-variant; collects flat list of MP4s from all trajectories)
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "--- VBench ---"
VARIANTS=(baseline_cd cf_lambda0 cf_lambda0.1 cf_lambda1.0 cf_lambda10.0)
for VARIANT in "${VARIANTS[@]}"; do
    VARIANT_DIR="$EVAL_ROOT/eval_${VARIANT}"
    if [ ! -d "$VARIANT_DIR" ]; then
        echo "  SKIP $VARIANT (not found)"
        continue
    fi
    VBENCH_OUT="$METRICS_DIR/vbench_${VARIANT}"
    mkdir -p "$VBENCH_OUT"
    echo "  Running VBench on $VARIANT ..."
    $CONDA_RUN python -m vbench evaluate \
        --videos_path "$VARIANT_DIR" \
        --output_path "$VBENCH_OUT" \
        --dimension subject_consistency \
        --dimension background_consistency \
        --dimension motion_smoothness \
        --dimension dynamic_degree \
        --dimension aesthetic_quality \
        --dimension imaging_quality \
        2>&1 | tee "$VBENCH_OUT/vbench_log.txt" || echo "  WARNING: VBench failed for $VARIANT"
done

# ─────────────────────────────────────────────────────────────────────────────
# 5. Print summary table
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "--- Summary ---"
$CONDA_RUN python - <<'PYEOF'
import json, os, sys

metrics_dir = os.environ.get("METRICS_DIR", "output/metrics/stage2b")

# Camera metrics
cam_path = os.path.join(metrics_dir, "camera_pose.json")
if os.path.isfile(cam_path):
    with open(cam_path) as f:
        cam = json.load(f)
    print("\nCamera Adherence:")
    print(f"  {'Variant':<20} {'RotErr (°)':<14} {'TransDirErr (°)':<18}")
    for variant, trajs in cam.items():
        rot_vals = [v["rot_err_deg_mean"] for v in trajs.values() if v]
        trans_vals = [v["trans_dir_err_deg_mean"] for v in trajs.values() if v and v.get("trans_dir_err_deg_mean") is not None]
        rot = sum(rot_vals)/len(rot_vals) if rot_vals else float("nan")
        trans = sum(trans_vals)/len(trans_vals) if trans_vals else float("nan")
        print(f"  {variant:<20} {rot:<14.2f} {trans:<18.2f}")

# FVD
fvd_path = os.path.join(metrics_dir, "fvd.json")
if os.path.isfile(fvd_path):
    with open(fvd_path) as f:
        fvd = json.load(f)
    print("\nFVD (vs baseline_cd):")
    for variant, result in fvd.items():
        if result:
            print(f"  {variant:<25} FVD={result['fvd']:.1f}  (n_gen={result['n_gen']})")
PYEOF

echo ""
echo "=== Evaluation complete: $(date) ==="
echo "Results in $METRICS_DIR"
