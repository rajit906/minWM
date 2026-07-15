"""
Camera adherence evaluation: RotErr and TransDirErr.

Estimates per-frame relative camera poses from generated video using
Shi-Tomasi corners + Lucas-Kanade optical flow + Essential Matrix decomposition,
then compares to the commanded poses from the trajectory string.

Metrics (per video, averaged across frame pairs):
  RotErr:      Mean angular error between commanded and estimated relative
               rotations, in degrees.
  TransDirErr: Mean angular error between commanded and estimated translation
               DIRECTIONS (scale-agnostic), in degrees.

Usage:
  python eval/camera_pose_eval.py \\
      --video_dir output/eval_baseline_cd/dx19 \\
      --trajectory "d*19" \\
      --output output/metrics/camera_baseline_cd_dx19.json

  # Batch: all variants × all trajectories
  python eval/camera_pose_eval.py --batch --output output/metrics/camera_all.json
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Commanded trajectory helpers
# --------------------------------------------------------------------------- #

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Wan21"))
from wan_utils.camera_trajectory import parse_trajectory


def commanded_relative_poses(traj_str: str):
    """
    Return commanded relative c2w poses as (T-1, 4, 4) and translations (T-1, 3).
    parse_trajectory gives (T, 4, 4) w2c viewmats.  Convert to c2w and take
    consecutive diffs.
    """
    w2c = parse_trajectory(traj_str)          # (T, 4, 4)
    c2w = np.linalg.inv(w2c)                  # (T, 4, 4)

    R_rels, t_rels = [], []
    for i in range(len(c2w) - 1):
        # Relative pose: how does frame i+1 look from frame i?
        # c2w_{i+1} = c2w_i @ T_rel  =>  T_rel = inv(c2w_i) @ c2w_{i+1}
        T_rel = np.linalg.inv(c2w[i]) @ c2w[i + 1]
        R_rels.append(T_rel[:3, :3])
        t_rels.append(T_rel[:3, 3])

    return np.stack(R_rels), np.stack(t_rels)  # (T-1, 3, 3), (T-1, 3)


# --------------------------------------------------------------------------- #
# Video I/O
# --------------------------------------------------------------------------- #

def read_frames(video_path: str):
    """
    Return list of BGR uint8 frames using PyAV with thread_count=1.
    Single-threaded decoding avoids EAGAIN thread exhaustion on login nodes.
    """
    try:
        import av
        frames = []
        container = av.open(video_path)
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            arr = frame.to_ndarray(format="bgr24")
            frames.append(arr)
        container.close()
        return frames
    except Exception:
        pass

    try:
        import imageio
        vid = imageio.v3.imread(video_path, plugin="pyav")
        return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in vid]
    except Exception:
        pass

    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


# --------------------------------------------------------------------------- #
# Relative pose estimation from two frames
# --------------------------------------------------------------------------- #

# Camera intrinsics (normalized from wan_utils/camera_trajectory.py)
# fx=0.5050505, fy=0.89786756 — default WorldPlayGen / Wan training intrinsics.
# Pixel K is computed once we know frame size.

def _pixel_K(H: int, W: int) -> np.ndarray:
    fx_n, fy_n = 0.5050505, 0.89786756
    return np.array([
        [fx_n * W,       0,    0.5 * W],
        [0,        fy_n * H,  0.5 * H],
        [0,              0,         1],
    ], dtype=np.float64)


def _track_features(frame_i, frame_j):
    """Shi-Tomasi + Lucas-Kanade: returns (p1, p2) matched float64 points or (None, None)."""
    gray_i = cv2.cvtColor(frame_i, cv2.COLOR_BGR2GRAY)
    gray_j = cv2.cvtColor(frame_j, cv2.COLOR_BGR2GRAY)
    pts_i = cv2.goodFeaturesToTrack(
        gray_i, maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7
    )
    if pts_i is None or len(pts_i) < 8:
        return None, None
    pts_j, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_i, gray_j, pts_i, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if pts_j is None:
        return None, None
    good = status.ravel() == 1
    if good.sum() < 8:
        return None, None
    return (pts_i[good].reshape(-1, 2).astype(np.float64),
            pts_j[good].reshape(-1, 2).astype(np.float64))


def estimate_relative_pose(frame_i, frame_j, K, has_translation: bool = True):
    """
    Estimate relative rotation R and translation direction t.

    has_translation=False (pure-rotation trajectory like j*19):
        Uses Homography + decomposeHomographyMat.  Essential Matrix is
        degenerate when t=0 (E=[t]_x R = 0), so this branch avoids that.
        Returns (R, None).

    has_translation=True (d*19, w*19):
        Uses Essential Matrix + recoverPose.
        Returns (R, t_unit) where t_unit uses abs(dot) sign convention.

    Returns (None, None) on failure.
    """
    p1, p2 = _track_features(frame_i, frame_j)
    if p1 is None:
        return None, None

    if not has_translation:
        # Rotation-only: solve via Homography (not degenerate for pure rotation)
        H_mat, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
        if H_mat is None or mask is None or mask.sum() < 6:
            return None, None
        # decomposeHomographyMat returns up to 4 solutions
        n_sols, Rs, Ts, Ns = cv2.decomposeHomographyMat(H_mat, K)
        if n_sols == 0:
            return None, None
        # Among solutions, pick the one with smallest rotation angle
        # (the commanded rotation is small, ~3° per frame).
        best_R = min(Rs, key=lambda r: abs(np.arccos(
            np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
        )))
        return best_R, None
    else:
        # Translation present: Essential Matrix
        E, mask = cv2.findEssentialMat(
            p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
        if E is None or mask is None or mask.sum() < 5:
            return None, None
        _, R, t, _ = cv2.recoverPose(E, p1, p2, K, mask=mask)
        t_unit = t.ravel() / (np.linalg.norm(t) + 1e-9)
        return R, t_unit


# --------------------------------------------------------------------------- #
# Per-video metrics
# --------------------------------------------------------------------------- #

def _rot_err_deg(R_est, R_cmd):
    """Angular distance between two rotation matrices, in degrees."""
    R_diff = R_est @ R_cmd.T
    cos_angle = (np.trace(R_diff) - 1.0) / 2.0
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def _trans_dir_err_deg(t_est, t_cmd):
    """
    Angle between two 3-vectors (scale-agnostic), in degrees, range [0, 90].

    OpenCV recoverPose returns t in camera-2's frame pointing at camera-1
    (opposite sign vs our c2w convention).  We resolve the ambiguity by
    taking abs(cos) — equivalent to min(angle, 180-angle).
    """
    n_est = t_est / (np.linalg.norm(t_est) + 1e-9)
    n_cmd = t_cmd / (np.linalg.norm(t_cmd) + 1e-9)
    cos_angle = float(np.clip(abs(np.dot(n_est, n_cmd)), 0.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def eval_video(video_path: str, traj_str: str):
    """
    Compute RotErr and TransDirErr for a single video.

    Returns dict with rot_err_deg, trans_dir_err_deg, n_frames_used, n_frames_total.
    """
    frames = read_frames(video_path)
    if len(frames) < 2:
        return None

    H, W = frames[0].shape[:2]
    K = _pixel_K(H, W)

    R_cmds, t_cmds = commanded_relative_poses(traj_str)
    n_pairs = min(len(frames) - 1, len(R_cmds))

    # Determine if the trajectory has any translation component
    traj_has_translation = np.any(np.linalg.norm(t_cmds, axis=-1) > 1e-6)

    rot_errs, trans_errs = [], []
    for i in range(n_pairs):
        R_est, t_est = estimate_relative_pose(
            frames[i], frames[i + 1], K,
            has_translation=traj_has_translation,
        )
        if R_est is None:
            continue
        rot_err = _rot_err_deg(R_est, R_cmds[i])
        if not np.isfinite(rot_err):
            continue  # degenerate estimate (e.g. bad homography solution)
        rot_errs.append(rot_err)
        if t_est is not None and np.linalg.norm(t_cmds[i]) > 1e-6:
            trans_err = _trans_dir_err_deg(t_est, t_cmds[i])
            if np.isfinite(trans_err):
                trans_errs.append(trans_err)

    if not rot_errs:
        return None

    return {
        "rot_err_deg": float(np.mean(rot_errs)),
        "trans_dir_err_deg": float(np.mean(trans_errs)) if trans_errs else None,
        "n_frames_used": len(rot_errs),
        "n_frames_total": n_pairs,
    }


# --------------------------------------------------------------------------- #
# Batch mode
# --------------------------------------------------------------------------- #

VARIANTS = ["baseline_cd", "cf_lambda0", "cf_lambda0.1", "cf_lambda1.0", "cf_lambda10.0"]
TRAJECTORIES = {"wx19": "w*19", "dx19": "d*19", "jx19": "j*19"}


def eval_variant_traj(video_dir: str, traj_str: str):
    """Evaluate all MP4s in video_dir against traj_str. Returns aggregated metrics."""
    mp4s = sorted(f for f in os.listdir(video_dir) if f.endswith(".mp4"))
    if not mp4s:
        return None

    all_rot, all_trans = [], []
    per_video = {}
    for mp4 in mp4s:
        path = os.path.join(video_dir, mp4)
        result = eval_video(path, traj_str)
        if result is None or not np.isfinite(result["rot_err_deg"]):
            continue
        all_rot.append(result["rot_err_deg"])
        if result["trans_dir_err_deg"] is not None:
            all_trans.append(result["trans_dir_err_deg"])
        per_video[mp4] = result

    if not all_rot:
        return None

    return {
        "rot_err_deg_mean": float(np.mean(all_rot)),
        "rot_err_deg_std": float(np.std(all_rot)),
        "trans_dir_err_deg_mean": float(np.mean(all_trans)) if all_trans else None,
        "trans_dir_err_deg_std": float(np.std(all_trans)) if all_trans else None,
        "n_videos": len(all_rot),
        "per_video": per_video,
    }


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, default=None,
                        help="Directory of MP4s to evaluate")
    parser.add_argument("--trajectory", type=str, default=None,
                        help="Trajectory string, e.g. 'd*19'")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to write JSON results")
    parser.add_argument("--batch", action="store_true",
                        help="Evaluate all variants × trajectories under output/eval_*/")
    parser.add_argument("--eval_root", type=str, default="output",
                        help="Root directory containing eval_*/ folders (batch mode)")
    parser.add_argument("--single_variant", type=str, default=None,
                        help="Evaluate only this variant (batch mode)")
    parser.add_argument("--dir_prefix", type=str, default="eval",
                        help="Directory prefix: dirs are named {dir_prefix}_{variant}/ (default: eval)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    if args.batch:
        variants_to_run = [args.single_variant] if args.single_variant else VARIANTS
        results = {}
        for variant in variants_to_run:
            results[variant] = {}
            for slug, traj_str in TRAJECTORIES.items():
                video_dir = os.path.join(args.eval_root, f"{args.dir_prefix}_{variant}", slug)
                if not os.path.isdir(video_dir):
                    print(f"  SKIP {variant}/{slug} (not found)")
                    continue
                print(f"  Evaluating {variant}/{slug} ...")
                result = eval_variant_traj(video_dir, traj_str)
                results[variant][slug] = result
                if result:
                    print(f"    RotErr={result['rot_err_deg_mean']:.2f}°  "
                          f"TransDirErr={result.get('trans_dir_err_deg_mean', 'N/A')}°  "
                          f"n={result['n_videos']}")
    else:
        if not args.video_dir or not args.trajectory:
            parser.error("--video_dir and --trajectory required without --batch")
        results = eval_variant_traj(args.video_dir, args.trajectory)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
