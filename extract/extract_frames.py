"""
Extract frames from source videos (e.g. Ghanaian videos).

Supports CLI options for detection pipeline: use --output-dir to write to
a detection-specific folder (e.g. ./data/ghana_detection/feature) so
detection data stays separate from segmentation.
"""
import argparse
import cv2
import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

EXTRACTED_IMAGES_PATH = "./data/ghana/feature"
SAMPLING_INTERVAL = 10
MAX_FRAMES = 500
# Output size (width, height) to match other dataset image sizes
FRAME_SIZE = (960, 720)


def extract_frames(file_path, interval, max_frames=None, output_dir=None):
    """
    Read a video and save every `interval`-th frame as resized images.

    Args:
        file_path: Path to video file.
        interval: Save every Nth frame.
        max_frames: Max number of frames to read (None = no cap).
        output_dir: Directory to save frames; if None, uses EXTRACTED_IMAGES_PATH.

    Returns:
        Message string on failure (e.g. path does not exist), or None on success.
    """
    out = output_dir if output_dir is not None else EXTRACTED_IMAGES_PATH
    os.makedirs(out, exist_ok=True)
    capture = cv2.VideoCapture(file_path)
    frame_count = 0

    if not capture.isOpened():
        return f"Path does not exist {file_path}"

    while True:
        ret, frame = capture.read()
        if max_frames is not None and frame_count >= max_frames:
            break
        if not ret:
            print("Could not read frame")
            break

        if frame_count % interval == 0:
            resized = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
            image_path = os.path.join(
                out, f"ghana_extracted_frame_{random.randint(1, 1000)}_{frame_count:04d}.jpg"
            )
            cv2.imwrite(image_path, resized)

        frame_count += 1
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract frames from Ghanaian (or other) source videos."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for frames (default: ./data/ghana/feature). "
             "Use e.g. ./data/ghana_detection/feature for detection pipeline.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=SAMPLING_INTERVAL,
        help="Save every Nth frame (default: %(default)s).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Max frames to read per video (default: interval * 500).",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="./ghana_source_videos",
        help="Directory containing video files (default: ./ghana_source_videos).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or EXTRACTED_IMAGES_PATH
    max_frames = args.max_frames
    if max_frames is None:
        max_frames = MAX_FRAMES * args.interval

    root_path = args.video_dir
    if not os.path.isdir(root_path):
        print(f"Video directory does not exist: {root_path}")
        raise SystemExit(1)

    for name in sorted(os.listdir(root_path)):
        video_path = os.path.join(root_path, name)
        if not os.path.isfile(video_path):
            continue
        err = extract_frames(
            video_path,
            args.interval,
            max_frames=max_frames,
            output_dir=output_dir,
        )
        if err:
            print(err)
        else:
            print(f"Frames extracted successfully from {video_path}")
    print("Done.")
