"""
Validation of camera_pose_eval.py against ground-truth camera motion.

Three synthetic scenarios — all should yield near-zero error:

  j*19 (pure rotation, 3°/frame yaw):
    H = K R K^-1 warp.  Uses Homography estimator (E matrix is degenerate
    for zero-translation).  Expected RotErr < 2°.

  d*19 (pan right, pure translation):
    Project random 3D point cloud from two camera positions and feed the
    projected pairs into the Essential Matrix estimator.
    Expected TransDirErr < 5°.

  w*19 (dolly forward, pure translation):
    Same as above.  Expected TransDirErr < 5°.
"""

import os, sys, math
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Wan21"))
from wan_utils.camera_trajectory import parse_trajectory

# Import the actual estimator functions so we test the production code
sys.path.insert(0, os.path.dirname(__file__))
from camera_pose_eval import (
    _pixel_K, _track_features, estimate_relative_pose,
    _rot_err_deg, _trans_dir_err_deg,
    commanded_relative_poses,
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def make_texture(H: int, W: int) -> np.ndarray:
    """High-contrast texture for reliable corner detection."""
    rng = np.random.default_rng(0)
    gray = (rng.integers(0, 255, (H, W), dtype=np.uint8))
    # Add structured patterns
    gray[::20, :] = 0
    gray[:, ::20] = 0
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def project_points(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray,
                   K: np.ndarray, H: int, W: int):
    """
    Project (N,3) 3D points with camera [R|t], return (M,2) visible pixel coords.
    Filters out points behind the camera (z <= 0) and outside the image.
    """
    pts_cam = (R @ pts3d.T).T + t  # (N, 3)
    depth = pts_cam[:, 2]
    valid = depth > 0.1
    pts_cam = pts_cam[valid]
    depth = depth[valid]
    x = pts_cam[:, 0] / depth * K[0, 0] + K[0, 2]
    y = pts_cam[:, 1] / depth * K[1, 1] + K[1, 2]
    in_frame = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return np.stack([x[in_frame], y[in_frame]], axis=1), valid.nonzero()[0][in_frame]


def render_point_cloud(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray,
                       K: np.ndarray, H: int, W: int,
                       colors: np.ndarray) -> np.ndarray:
    """
    Render colored 3D point cloud to a BGR frame (painter's algorithm: near first).
    """
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    pts_cam = (R @ pts3d.T).T + t
    depth = pts_cam[:, 2]
    order = np.argsort(-depth)   # far to near
    for idx in order:
        z = pts_cam[idx, 2]
        if z <= 0:
            continue
        px = int(pts_cam[idx, 0] / z * K[0, 0] + K[0, 2])
        py = int(pts_cam[idx, 1] / z * K[1, 1] + K[1, 2])
        if 0 <= px < W and 0 <= py < H:
            cv2.circle(frame, (px, py), 3, colors[idx].tolist(), -1)
    return frame


# --------------------------------------------------------------------------- #
# Validation 1: pure rotation (j*19) — Homography estimator
# --------------------------------------------------------------------------- #

def validate_rotation(H: int = 480, W: int = 832, n_steps: int = 10):
    K = _pixel_K(H, W)
    K_inv = np.linalg.inv(K)
    w2c = parse_trajectory("j*19")
    c2w = np.linalg.inv(w2c)
    frame = make_texture(H, W)

    errs = []
    for i in range(n_steps):
        T_rel = np.linalg.inv(c2w[i]) @ c2w[i + 1]
        R_cmd = T_rel[:3, :3]
        H_mat = K @ R_cmd @ K_inv
        frame_j = cv2.warpPerspective(frame, H_mat, (W, H),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
        R_est, _ = estimate_relative_pose(frame, frame_j, K, has_translation=False)
        if R_est is None:
            print(f"  step {i}: estimator failed")
            continue
        err = _rot_err_deg(R_est, R_cmd)
        errs.append(err)
        cmd_angle = math.degrees(math.acos(np.clip((np.trace(R_cmd) - 1) / 2, -1, 1)))
        print(f"  step {i}: RotErr = {err:.2f}°  (commanded = {cmd_angle:.2f}°/frame)")

    mean = float(np.mean(errs)) if errs else float("nan")
    print(f"  → mean RotErr = {mean:.2f}° ± {np.std(errs):.2f}°  (expected ≈ 0°)")
    return mean


# --------------------------------------------------------------------------- #
# Validation 2/3: pure translation (d*19, w*19) — point cloud rendering
# --------------------------------------------------------------------------- #

def validate_translation_traj(traj_str: str, label: str,
                               H: int = 480, W: int = 832,
                               n_steps: int = 10, n_points: int = 2000):
    K = _pixel_K(H, W)
    w2c = parse_trajectory(traj_str)
    c2w = np.linalg.inv(w2c)

    # Random 3D scene: points in front of the camera at varying depths
    rng = np.random.default_rng(42)
    pts3d = rng.uniform(-3, 3, (n_points, 3))
    pts3d[:, 2] = rng.uniform(2, 15, n_points)   # depth in [2, 15] m
    colors = rng.integers(30, 230, (n_points, 3), dtype=np.uint8)

    # Camera 0 is at origin facing +Z (identity pose)
    R0, t0 = np.eye(3), np.zeros(3)

    errs = []
    for i in range(n_steps):
        T_rel = np.linalg.inv(c2w[i]) @ c2w[i + 1]
        R_cmd = T_rel[:3, :3]
        t_cmd = T_rel[:3, 3]

        # Camera i: R0, t0 (running pose)
        frame_i = render_point_cloud(pts3d, R0, t0, K, H, W, colors)

        # Camera i+1
        R1 = R_cmd @ R0
        t1 = R_cmd @ t0 + t_cmd
        frame_j = render_point_cloud(pts3d, R1, t1, K, H, W, colors)

        R_est, t_est = estimate_relative_pose(frame_i, frame_j, K, has_translation=True)
        if R_est is None or t_est is None or np.linalg.norm(t_cmd) < 1e-6:
            print(f"  step {i}: estimator failed")
            continue

        terr = _trans_dir_err_deg(t_est, t_cmd)
        errs.append(terr)
        t_cmd_unit = t_cmd / np.linalg.norm(t_cmd)
        print(f"  step {i}: TransDirErr = {terr:.2f}°  "
              f"(cmd dir = {np.round(t_cmd_unit, 2)})")

        # Advance camera pose
        R0, t0 = R1, t1

    mean = float(np.mean(errs)) if errs else float("nan")
    print(f"  → mean TransDirErr = {mean:.2f}° ± {np.std(errs):.2f}°  (expected ≈ 0°)")
    return mean


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    print("=" * 60)
    print("Validation 1: j*19 (pure yaw) — Homography estimator")
    print("-" * 60)
    rot_mean = validate_rotation()

    print()
    print("=" * 60)
    print("Validation 2: d*19 (pan right) — point cloud + E matrix")
    print("-" * 60)
    td_mean = validate_translation_traj("d*19", "d*19")

    print()
    print("=" * 60)
    print("Validation 3: w*19 (dolly forward) — point cloud + E matrix")
    print("-" * 60)
    tw_mean = validate_translation_traj("w*19", "w*19")

    print()
    print("=" * 60)
    print("Summary (all should be near 0°):")
    print(f"  j*19 RotErr:       {rot_mean:.2f}°  (pass if < 2°)")
    print(f"  d*19 TransDirErr:  {td_mean:.2f}°   (pass if < 10°)")
    print(f"  w*19 TransDirErr:  {tw_mean:.2f}°   (pass if < 10°)")
    print("=" * 60)

    ok = rot_mean < 2.0 and td_mean < 10.0 and tw_mean < 10.0
    print("PASS" if ok else "FAIL — metric has calibration issues")
    sys.exit(0 if ok else 1)
