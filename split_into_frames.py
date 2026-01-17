import os
import cv2

def extract_frames_from_video(video_path: str, output_dir: str) -> int:
    """
    Extract frames from a video file and save them as JPG images.

    Args:
        video_path: Path to the input video file
        output_dir: Directory where frames will be saved

    Returns:
        Number of frames extracted

    Raises:
        ValueError: If video cannot be opened
        OSError: If output directory cannot be created
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Open video file
    video_capture = cv2.VideoCapture(video_path)

    if not video_capture.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    # Get video properties
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)

    print(f"Extracting frames from video: {video_path}")
    print(f"  Total frames: {total_frames}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Output directory: {output_dir}")

    frame_count = 0

    while True:
        # Read next frame
        success, frame = video_capture.read()

        if not success:
            break

        # Create filename with 5-digit zero-padded number
        frame_filename = os.path.join(output_dir, f"frame_{frame_count:05d}.jpg")

        # Save frame as JPG
        cv2.imwrite(frame_filename, frame)

        frame_count += 1

        # Print progress every 50 frames
        if frame_count % 50 == 0:
            print(f"  Extracted {frame_count} frames...")

    # Release video capture
    video_capture.release()

    print(f"Extraction complete! Saved {frame_count} frames to {output_dir}")

    return frame_count

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract frames from a video file")
    parser.add_argument("video_path", help="Path to the input video file")
    parser.add_argument("output_dir", help="Directory where frames will be saved")
    args = parser.parse_args()

    extract_frames_from_video(args.video_path, args.output_dir)