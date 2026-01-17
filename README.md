# Viewpoint Mosaic - Horizontal Panorama Stitching

Creates horizontal panorama frames from video using Lucas-Kanade Optical Flow and alpha blending.

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

### 1. Extract frames from video

```bash
python split_into_frames.py
```

Edit the script to specify your video path and output directory.

### 2. Generate panorama

```bash
python ex4.py <frames_dir> [n_frames] [frame_interval]
```

- `frames_dir`: Directory containing frames (frame_00000.jpg, frame_00001.jpg, etc.)
- `n_frames`: Number of output panorama frames (default: 60)
- `frame_interval`: Load every N-th frame (default: 1)

## Output

- `panorama_output.mp4`: Video of the panorama animation
- `panorama_output.jpg`: Middle frame of the panorama
