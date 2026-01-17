# Stereo Mosaicing - Panorama Stitching

Implementation of the Stereo Mosaicing algorithm for Image Processing course (67829).

Takes a video scanning a scene (left-to-right camera motion) and generates a sequence of panorama frames with changing viewpoints.

## Algorithm

1. **Frame Loading**: Load video frames, detect and crop black borders
2. **Motion Estimation**: Compute rigid transformations between consecutive frames using Lucas-Kanade Optical Flow with backward consistency check
3. **Cumulative Transforms**: Chain transformations to align all frames to a common reference
4. **Panorama Construction**: Build panoramas by blending vertical strips from each frame using alpha blending
5. **Viewpoint Animation**: Generate n output frames by shifting the strip extraction position

## Requirements

```bash
pip install -r requirements.txt
```

## API

```python
def generate_panorama(input_frames_path: str, n_out_frames: int) -> List[PIL.Image]:
    """
    Main entry point for ex4.
    :param input_frames_path: path to dir with frames (frame_00000.jpg, frame_00001.jpg, etc.)
    :param n_out_frames: number of generated panorama frames
    :return: list of PIL images
    """
```

## Usage

### 1. Extract frames from video

```bash
python split_into_frames.py <video_path> <output_dir>
```

### 2. Generate panorama

```bash
python ex4.py <frames_dir> [n_frames] [frame_interval]
```

- `frames_dir`: Directory containing frames (frame_00000.jpg, frame_00001.jpg, etc.)
- `n_frames`: Number of output panorama frames (default: 60)
- `frame_interval`: Load every N-th frame, useful for high fps videos (default: 1)
