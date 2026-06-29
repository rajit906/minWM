"""
Fréchet Video Distance (FVD) evaluation using a pretrained I3D network.

FVD computes the FID between I3D feature distributions of two video sets:
  - reference set  (baseline_cd, or real training videos)
  - generated set  (the variant under evaluation)

I3D checkpoint (TorchScript): download once with:
  wget -O ckpts/i3d_torchscript.pt \
    https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt

Usage:
  # Compare one variant against baseline_cd
  python eval/fvd_eval.py \\
      --ref_dir   output/eval_baseline_cd \\
      --gen_dir   output/eval_cf_lambda1.0 \\
      --i3d_ckpt  ckpts/i3d_torchscript.pt \\
      --output    output/metrics/fvd_cf_lambda1.0_vs_baseline.json

  # Batch: every variant vs baseline_cd
  python eval/fvd_eval.py --batch \\
      --ref_variant baseline_cd \\
      --i3d_ckpt ckpts/i3d_torchscript.pt \\
      --output output/metrics/fvd_all.json \\
      --eval_root output
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Video loading
# --------------------------------------------------------------------------- #

TARGET_FRAMES = 16          # I3D temporal window
TARGET_SIZE   = (224, 224)  # I3D spatial resolution


def _read_bgr_frames(path: str, max_frames: int) -> list:
    """Read up to max_frames BGR frames, falling back to imageio on cv2 failure."""
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    if len(frames) == 0:
        try:
            import imageio
            vid = imageio.v3.imread(path, plugin="pyav")  # (T, H, W, C) RGB uint8
            frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in vid[:max_frames]]
        except Exception:
            pass
    return frames


def load_video_tensor(path: str, n_frames: int = TARGET_FRAMES) -> torch.Tensor | None:
    """
    Read an MP4 and return a (C, T, H, W) float32 tensor in [-1, 1].
    Resizes to TARGET_SIZE and samples/pads to exactly n_frames.
    Returns None on read failure.
    """
    frames = _read_bgr_frames(path, n_frames * 4)
    if len(frames) < 2:
        return None

    # Sample n_frames uniformly from the full clip
    idxs = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    frames = [frames[i] for i in idxs]

    tensors = []
    for f in frames:
        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f_resized = cv2.resize(f_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        tensors.append(torch.from_numpy(f_resized).float() / 127.5 - 1.0)  # [H, W, C]

    # (T, H, W, C) → (C, T, H, W)
    video = torch.stack(tensors, dim=0).permute(3, 0, 1, 2)
    return video


def load_dir_videos(video_dir: str, n_frames: int = TARGET_FRAMES):
    """Load all MP4s in a directory (and sub-directories) as a list of tensors."""
    tensors = []
    for root, _, files in os.walk(video_dir):
        for fname in sorted(files):
            if not fname.endswith(".mp4"):
                continue
            t = load_video_tensor(os.path.join(root, fname), n_frames)
            if t is not None:
                tensors.append(t)
    return tensors


# --------------------------------------------------------------------------- #
# I3D feature extraction
# --------------------------------------------------------------------------- #

def load_i3d(ckpt_path: str, device: torch.device):
    """Load the TorchScript I3D network."""
    model = torch.jit.load(ckpt_path, map_location=device)
    model.eval()
    return model


@torch.no_grad()
def extract_features(videos: list, model, device: torch.device,
                     batch_size: int = 4) -> np.ndarray:
    """
    Extract I3D features for a list of (C, T, H, W) tensors.
    Returns (N, D) float32 numpy array.
    """
    feats = []
    for i in range(0, len(videos), batch_size):
        batch = torch.stack(videos[i: i + batch_size], dim=0).to(device)
        # I3D expects (B, C, T, H, W); clip/normalize to [-1, 1] already done
        out = model(batch)
        # StyleGAN-V I3D torchscript returns a 400-d logit tensor
        feats.append(out.cpu().float().numpy())
    return np.concatenate(feats, axis=0)


# --------------------------------------------------------------------------- #
# FID / FVD computation
# --------------------------------------------------------------------------- #

def _cov(x: np.ndarray) -> np.ndarray:
    """Unbiased covariance of (N, D) matrix."""
    mean = x.mean(axis=0)
    xc = x - mean
    return (xc.T @ xc) / (len(x) - 1)


def _sqrtm_psd(A: np.ndarray) -> np.ndarray:
    """Matrix square root of a positive-semidefinite matrix via eigendecomposition."""
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 0)
    return (vecs * np.sqrt(vals)) @ vecs.T


def _pca_project(ref: np.ndarray, gen: np.ndarray, max_components: int = 64):
    """
    Project ref and gen into a lower-dimensional PCA space fitted on ref.

    With N_ref ≈ 84 samples and D=400 features, the covariance is rank-deficient.
    PCA reduces to k = min(N_ref - 1, N_gen - 1, D, max_components) components
    so the covariance matrices in Fréchet distance are full-rank.
    """
    k = min(len(ref) - 1, len(gen) - 1, ref.shape[1], max_components)
    if k <= 0:
        return ref, gen
    mu = ref.mean(axis=0)
    ref_c = ref - mu
    # Thin SVD on ref (rows = samples)
    U, S, Vt = np.linalg.svd(ref_c, full_matrices=False)
    components = Vt[:k]           # (k, D)
    return (ref_c @ components.T), ((gen - mu) @ components.T)


def frechet_distance(feats_ref: np.ndarray, feats_gen: np.ndarray,
                     pca_components: int = 64) -> float:
    """
    Fréchet distance between two feature distributions.

    Applies PCA first to avoid rank-deficient covariance matrices when
    n_samples < n_features (typical for small eval sets with 400-d I3D features).
    pca_components: max PCA dims; actual k = min(n_ref-1, n_gen-1, D, pca_components).
    """
    feats_ref, feats_gen = _pca_project(feats_ref, feats_gen, pca_components)

    mu_r, mu_g = feats_ref.mean(0), feats_gen.mean(0)
    sigma_r, sigma_g = _cov(feats_ref), _cov(feats_gen)

    diff = mu_r - mu_g
    sqrt_prod = _sqrtm_psd(sigma_r @ sigma_g)

    # Numerical stability: clamp tiny imaginary residuals
    if np.iscomplexobj(sqrt_prod):
        sqrt_prod = sqrt_prod.real

    fvd = float(diff @ diff + np.trace(sigma_r + sigma_g - 2 * sqrt_prod))
    return fvd


# --------------------------------------------------------------------------- #
# Batch helpers
# --------------------------------------------------------------------------- #

VARIANTS = ["baseline_cd", "cf_lambda0", "cf_lambda0.1", "cf_lambda1.0", "cf_lambda10.0"]


def eval_pair(ref_dir: str, gen_dir: str, i3d_ckpt: str, device: torch.device):
    """Compute FVD between two video directories."""
    print(f"  Loading ref videos from {ref_dir} ...")
    ref_vids = load_dir_videos(ref_dir)
    print(f"  Loading gen videos from {gen_dir} ...")
    gen_vids = load_dir_videos(gen_dir)

    if len(ref_vids) < 2 or len(gen_vids) < 2:
        print(f"  ERROR: need ≥2 videos each; got ref={len(ref_vids)}, gen={len(gen_vids)}")
        return None

    print(f"  Loaded {len(ref_vids)} ref, {len(gen_vids)} gen. Extracting I3D features ...")
    model = load_i3d(i3d_ckpt, device)
    feats_ref = extract_features(ref_vids, model, device)
    feats_gen = extract_features(gen_vids, model, device)

    k = min(len(ref_vids) - 1, len(gen_vids) - 1, feats_ref.shape[1], 64)
    fvd = frechet_distance(feats_ref, feats_gen, pca_components=64)
    print(f"  FVD = {fvd:.2f}  (ref_n={len(ref_vids)}, gen_n={len(gen_vids)}, pca_k={k})")
    return {
        "fvd": fvd,
        "n_ref": len(ref_vids),
        "n_gen": len(gen_vids),
        "pca_k": k,
    }


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir", type=str, default=None,
                        help="Reference video directory (single-pair mode)")
    parser.add_argument("--gen_dir", type=str, default=None,
                        help="Generated video directory (single-pair mode)")
    parser.add_argument("--i3d_ckpt", type=str,
                        default="ckpts/i3d_torchscript.pt",
                        help="Path to TorchScript I3D checkpoint")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to write JSON results")
    parser.add_argument("--batch", action="store_true",
                        help="Evaluate all variants vs --ref_variant")
    parser.add_argument("--ref_variant", type=str, default="baseline_cd",
                        help="Reference variant for batch mode")
    parser.add_argument("--eval_root", type=str, default="output",
                        help="Root directory containing eval_*/ folders (batch mode)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for I3D inference")
    args = parser.parse_args()

    if not os.path.isfile(args.i3d_ckpt):
        print(f"ERROR: I3D checkpoint not found at {args.i3d_ckpt}")
        print("Download it with:")
        print(f"  wget -O {args.i3d_ckpt} https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt")
        sys.exit(1)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    if args.batch:
        ref_dir = os.path.join(args.eval_root, f"eval_{args.ref_variant}")
        results = {}
        for variant in VARIANTS:
            if variant == args.ref_variant:
                continue
            gen_dir = os.path.join(args.eval_root, f"eval_{variant}")
            if not os.path.isdir(gen_dir):
                print(f"  SKIP {variant} (eval dir not found)")
                continue
            print(f"\n=== {variant} vs {args.ref_variant} ===")
            results[variant] = eval_pair(ref_dir, gen_dir, args.i3d_ckpt, device)
    else:
        if not args.ref_dir or not args.gen_dir:
            parser.error("--ref_dir and --gen_dir required without --batch")
        results = eval_pair(args.ref_dir, args.gen_dir, args.i3d_ckpt, device)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
