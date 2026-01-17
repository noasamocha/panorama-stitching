"""
Viewpoint Mosaic - Horizontal Panorama Stitching
Creates horizontal panorama frames using Lucas-Kanade Optical Flow and alpha blending.
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Any

FRAME_INTERVAL = 1  # Load every N-th frame. Increase for 60fps videos with slow camera movement.


def find_black_borders(frame: np.ndarray, threshold: int = 100) -> Tuple[int, int]:
    """Find black border positions (left, right crop points)."""
    col_sums = frame.sum(axis=(0, 2))
    non_black = np.where(col_sums >= threshold)[0]
    if len(non_black) == 0:
        return 0, frame.shape[1]
    return non_black[0], non_black[-1] + 1


def load_frames(input_frames_path: str) -> List[np.ndarray]:
    """Load frames from directory in format frame_00000.jpg, frame_00001.jpg, etc."""
    frames = []
    frame_idx = 0

    while True:
        frame_path = os.path.join(input_frames_path, f"frame_{frame_idx:05d}.jpg")
        if not os.path.exists(frame_path):
            break
        if frame_idx % FRAME_INTERVAL == 0:
            frame = cv2.imread(frame_path)
            if frame is not None:
                frames.append(frame)
        frame_idx += 1

    if len(frames) == 0:
        return frames

    left, right = find_black_borders(frames[0])
    if left > 0 or right < frames[0].shape[1]:
        frames = [f[:, left:right] for f in frames]

    return frames


def get_transform_between_frames(frame1: np.ndarray, frame2: np.ndarray) -> Dict[str, Any]:
    """Compute transform between two frames using Lucas-Kanade Optical Flow."""
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    feature_params = dict(
        maxCorners=2000, qualityLevel=0.005, minDistance=7,
        blockSize=7, useHarrisDetector=True
    )
    pts1 = cv2.goodFeaturesToTrack(gray1, mask=None, **feature_params)

    if pts1 is None or len(pts1) < 10:
        return {'success': False, 'tx': 0, 'ty': 0, 'inliers': 0}

    lk_params = dict(
        winSize=(31, 31), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.001)
    )
    pts2, status, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, pts1, None, **lk_params)

    good_mask = status.ravel() == 1
    if good_mask.sum() < 10:
        return {'success': False, 'tx': 0, 'ty': 0, 'inliers': 0}

    pts1_good = pts1[good_mask].reshape(-1, 2)
    pts2_good = pts2[good_mask].reshape(-1, 2)

    pts1_back, _, _ = cv2.calcOpticalFlowPyrLK(
        gray2, gray1, pts2_good.reshape(-1, 1, 2), None, **lk_params
    )

    if pts1_back is not None:
        pts1_back = pts1_back.reshape(-1, 2)
        back_error = np.linalg.norm(pts1_good - pts1_back, axis=1)
        consistent_mask = back_error < 1.0
        if consistent_mask.sum() < 10:
            return {'success': False, 'tx': 0, 'ty': 0, 'inliers': 0}
        pts1_good = pts1_good[consistent_mask]
        pts2_good = pts2_good[consistent_mask]

    matrix, inliers = cv2.estimateAffinePartial2D(
        pts1_good.reshape(-1, 1, 2).astype(np.float32),
        pts2_good.reshape(-1, 1, 2).astype(np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=3.0
    )

    if matrix is None or inliers is None:
        translations = pts2_good - pts1_good
        return {'success': True, 'tx': np.median(translations[:, 0]),
                'ty': np.median(translations[:, 1]), 'inliers': len(pts1_good)}

    num_inliers = int(inliers.sum())
    if num_inliers < 5:
        return {'success': False, 'tx': 0, 'ty': 0, 'inliers': num_inliers}

    inlier_mask = inliers.ravel().astype(bool)
    translations = pts2_good[inlier_mask] - pts1_good[inlier_mask]
    return {'success': True, 'tx': np.median(translations[:, 0]),
            'ty': np.median(translations[:, 1]), 'inliers': num_inliers}


def compute_cumulative_transforms(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Compute cumulative transforms for all frames relative to frame 0."""
    transforms = []
    T_cumulative = np.eye(3, dtype=np.float64)
    transforms.append(T_cumulative.copy())

    for i in range(len(frames) - 1):
        result = get_transform_between_frames(frames[i], frames[i + 1])
        if result['success']:
            T_inv = np.array([
                [1, 0, -result['tx']],
                [0, 1, -result['ty']],
                [0, 0, 1]
            ], dtype=np.float64)
            T_cumulative = T_inv @ T_cumulative
        transforms.append(T_cumulative.copy())

    return transforms


def compute_canvas_size(transforms: List[np.ndarray],
                        frame_shape: Tuple[int, int]) -> Tuple[int, int, float, float]:
    """Compute canvas size from transforms by finding bounding box of all frame corners."""
    h, w = frame_shape
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64).T

    all_corners = []
    for T in transforms:
        transformed = T @ corners
        transformed = transformed[:2, :] / transformed[2, :]
        all_corners.append(transformed)

    all_corners = np.hstack(all_corners)
    min_x, max_x = np.min(all_corners[0, :]), np.max(all_corners[0, :])
    min_y, max_y = np.min(all_corners[1, :]), np.max(all_corners[1, :])

    return int(np.ceil(max_y - min_y)), int(np.ceil(max_x - min_x)), -min_x, -min_y


def detect_motion_direction(transforms: List[np.ndarray]) -> str:
    """Detect if camera moves left or right based on cumulative transforms."""
    if len(transforms) < 2:
        return 'right'
    return 'right' if transforms[-1][0, 2] > transforms[0][0, 2] else 'left'


def compute_strip_widths(transforms: List[np.ndarray], frame_width: int = None) -> List[int]:
    """Compute strip width for each frame based on horizontal distance to next frame."""
    n = len(transforms)
    if n == 0:
        return []

    total_movement = abs(transforms[-1][0, 2] - transforms[0][0, 2])

    base_widths = []
    for i in range(n):
        if i < n - 1:
            width = abs(transforms[i+1][0, 2] - transforms[i][0, 2])
        else:
            width = base_widths[-1] if base_widths else 50
        base_widths.append(int(width) + 5)

    avg_base = sum(base_widths) / len(base_widths) if base_widths else 20

    min_strip = 20
    if frame_width is not None and total_movement > 0:
        full_scene = frame_width + total_movement
        target_pano = full_scene * 0.8
        min_strip = max(20, int(target_pano - total_movement))

    return [int(max(avg_base, min_strip))] * n


def create_blend_mask(width: int, height: int, blend_start: int, blend_end: int) -> np.ndarray:
    """Create smooth horizontal blend mask with linear transition."""
    mask = np.zeros((height, width), dtype=np.float32)
    blend_size = blend_end - blend_start
    if blend_size <= 0:
        return mask
    mask[:, blend_end:] = 1.0
    for i in range(blend_size):
        mask[:, blend_start + i] = i / blend_size
    return mask


def alpha_blend(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend two images using alpha blending."""
    if len(mask.shape) == 2:
        mask = np.stack([mask] * 3, axis=2)
    return (1 - mask) * img1 + mask * img2


def build_panorama(frames: List[np.ndarray], transforms: List[np.ndarray],
                   canvas_size: Tuple[int, int], frame_size: Tuple[int, int],
                   offset: int, offset_x: float, offset_y: float,
                   blend_width: int = 50) -> np.ndarray:
    """Build horizontal panorama with alpha blending."""
    canvas_h, canvas_w = canvas_size
    frame_h, frame_w = frame_size

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    strip_widths = compute_strip_widths(transforms, frame_w)

    for frame_idx in range(len(frames)):
        tx = int(transforms[frame_idx][0, 2] + offset_x)
        ty = int(transforms[frame_idx][1, 2] + offset_y)

        strip_width = strip_widths[frame_idx]
        strip_start = max(0, min(offset, frame_w - strip_width))
        strip_end = min(strip_start + strip_width, frame_w)
        actual_width = strip_end - strip_start

        strip = frames[frame_idx][:, strip_start:strip_end].astype(np.float32)

        c_x_start = max(0, tx)
        c_x_end = min(canvas_w, tx + actual_width)
        c_y_start = max(0, ty)
        c_y_end = min(canvas_h, ty + frame_h)

        if c_x_end <= c_x_start or c_y_end <= c_y_start:
            continue

        s_x_start = c_x_start - tx
        s_x_end = s_x_start + (c_x_end - c_x_start)
        s_y_start = c_y_start - ty
        s_y_end = s_y_start + (c_y_end - c_y_start)

        cur_strip = strip[s_y_start:s_y_end, s_x_start:s_x_end]

        if frame_idx == 0:
            canvas[c_y_start:c_y_end, c_x_start:c_x_end] = cur_strip
        else:
            canvas_region = canvas[c_y_start:c_y_end, c_x_start:c_x_end].copy()
            canvas_valid = canvas_region.sum(axis=2) > 0
            strip_valid = cur_strip.sum(axis=2) > 0

            overlap_mask = canvas_valid & strip_valid
            if overlap_mask.any():
                overlap_cols = np.where(overlap_mask.any(axis=0))[0]
                if len(overlap_cols) > 0:
                    blend_start = overlap_cols[0]
                    blend_end = min(overlap_cols[0] + blend_width, overlap_cols[-1] + 1)

                    region_h, region_w = canvas_region.shape[:2]
                    mask = create_blend_mask(region_w, region_h, blend_start, blend_end)

                    combined_canvas = canvas_region.copy()
                    only_strip = strip_valid & ~canvas_valid
                    combined_canvas[only_strip] = cur_strip[only_strip]

                    blended = alpha_blend(combined_canvas, cur_strip, mask)
                    result = combined_canvas.copy()
                    result[overlap_mask] = blended[overlap_mask]
                    result[only_strip] = cur_strip[only_strip]
                    canvas[c_y_start:c_y_end, c_x_start:c_x_end] = result
                else:
                    only_strip = strip_valid & ~canvas_valid
                    canvas[c_y_start:c_y_end, c_x_start:c_x_end][only_strip] = cur_strip[only_strip]
            else:
                canvas[c_y_start:c_y_end, c_x_start:c_x_end][strip_valid] = cur_strip[strip_valid]

    return np.clip(canvas, 0, 255).astype(np.uint8)


def compute_common_crop(images: List[np.ndarray], threshold: int = 10) -> Tuple[int, int, int, int]:
    """Compute common crop region that removes black borders from all images."""
    if not images:
        return (0, 0, 0, 0)

    h, w = images[0].shape[:2]
    top, bottom, left, right = 0, h, 0, w

    for image in images:
        gray = np.mean(image, axis=2) if len(image.shape) == 3 else image

        row_sums = gray.sum(axis=1)
        col_sums = gray.sum(axis=0)

        non_black_rows = np.where(row_sums > threshold * w)[0]
        non_black_cols = np.where(col_sums > threshold * h)[0]

        if len(non_black_rows) > 0:
            top = max(top, non_black_rows[0])
            bottom = min(bottom, non_black_rows[-1] + 1)
        if len(non_black_cols) > 0:
            left = max(left, non_black_cols[0])
            right = min(right, non_black_cols[-1] + 1)

    return (top, bottom, left, right)


def generate_panorama(input_frames_path: str, n_out_frames: int) -> List[Image.Image]:
    """
    Main entry point for ex4.
    :param input_frames_path: path to dir with frames (frame_00000.jpg, frame_00001.jpg, etc.)
    :param n_out_frames: number of generated panorama frames
    :return: list of PIL images
    """
    frames = load_frames(input_frames_path)
    if len(frames) == 0:
        return []

    transforms = compute_cumulative_transforms(frames)

    if detect_motion_direction(transforms) == 'left':
        frames = frames[::-1]
        transforms = compute_cumulative_transforms(frames)

    frame_h, frame_w = frames[0].shape[:2]
    canvas_h, canvas_w, off_x, off_y = compute_canvas_size(transforms, (frame_h, frame_w))
    canvas_size = (canvas_h, canvas_w)
    frame_size = (frame_h, frame_w)

    avg_strip = np.mean(compute_strip_widths(transforms, frame_w))
    max_offset = max(1, int(frame_w - avg_strip))

    output_frames_bgr = []
    for idx in range(n_out_frames):
        progress = idx / (n_out_frames - 1) if n_out_frames > 1 else 0
        offset = int(progress * max_offset)
        pano_bgr = build_panorama(frames, transforms, canvas_size, frame_size, offset, off_x, off_y)
        output_frames_bgr.append(pano_bgr)

    crop_top, crop_bottom, crop_left, crop_right = compute_common_crop(output_frames_bgr)

    output_frames = []
    for pano_bgr in output_frames_bgr:
        pano_cropped = pano_bgr[crop_top:crop_bottom, crop_left:crop_right]
        pano_rgb = cv2.cvtColor(pano_cropped, cv2.COLOR_BGR2RGB)
        output_frames.append(Image.fromarray(pano_rgb))

    # Save output for testing (remove this later)
    if len(output_frames) > 0:
        h, w = np.array(output_frames[0]).shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter('panorama_output.mp4', fourcc, 10, (w, h))
        for pil_frame in output_frames:
            frame_bgr = cv2.cvtColor(np.array(pil_frame), cv2.COLOR_RGB2BGR)
            video_writer.write(frame_bgr)
        video_writer.release()
        output_frames[len(output_frames)//2].save('panorama_output.jpg')

    return output_frames


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ex4.py <frames_dir> [n_frames] [frame_interval]")
        sys.exit(1)

    frames_dir = sys.argv[1]
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 60

    if len(sys.argv) > 3:
        FRAME_INTERVAL = int(sys.argv[3])

    print(f"Processing {frames_dir} (interval={FRAME_INTERVAL})...")
    result = generate_panorama(frames_dir, n_frames)
    print(f"Done! Generated {len(result)} frames of size {result[0].size}")