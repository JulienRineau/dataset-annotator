#!/usr/bin/env python3
"""
Visualize annotations by overlaying VLM descriptions on video frames.

Creates a video with annotation text synchronized to the corresponding segments,
allowing manual verification of the VLM's understanding.

Usage:
    python scripts/visualize_annotations.py --annotations outputs/zero_shot_test/all_annotations.jsonl --episodes 0 1 2
    python scripts/visualize_annotations.py --annotations outputs/zero_shot_test/all_annotations.jsonl --output verification.mp4
"""

import argparse
import json
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.dataset import DatasetLoader
from annotator.boundary_detector import BoundaryDetector, Segment
from annotator.config import BoundaryConfig
from annotator.utils import get_logger, setup_logging

# Try to import PyAV for AV1 codec support
try:
    import av
    HAS_PYAV = True
except ImportError:
    HAS_PYAV = False


def load_annotations(annotations_path: Path) -> dict[int, list[dict]]:
    """Load annotations and group by episode."""
    annotations_by_episode = defaultdict(list)

    with open(annotations_path) as f:
        for line in f:
            ann = json.loads(line)
            ep_idx = ann.get("episode_idx", 0)
            annotations_by_episode[ep_idx].append(ann)

    return dict(annotations_by_episode)


def get_annotation_for_frame(
    frame_idx: int,
    annotations: list[dict],
    segments: list[Segment],
) -> str | None:
    """Get the annotation text for a given frame."""
    # Find which segment this frame belongs to
    for seg_idx, segment in enumerate(segments):
        if segment.start_frame <= frame_idx <= segment.end_frame:
            # Find annotations for this segment
            for ann in annotations:
                if ann.get("segment_idx") == seg_idx:
                    desc = ann.get("description", "")
                    # Clean up the description
                    desc = desc.replace("addCriterion\n", "").replace("addCriterion", "")
                    return desc.strip()
    return None


def wrap_text(text: str, max_width: int = 80) -> list[str]:
    """Wrap text to fit within max width."""
    if not text:
        return []
    return textwrap.wrap(text, width=max_width)


def draw_text_with_background(
    frame: np.ndarray,
    lines: list[str],
    position: str = "bottom",
    font_scale: float = 0.6,
    thickness: int = 1,
    padding: int = 10,
    bg_alpha: float = 0.7,
) -> np.ndarray:
    """Draw text with semi-transparent background."""
    if not lines:
        return frame

    frame = frame.copy()
    h, w = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Calculate text dimensions
    line_heights = []
    line_widths = []
    for line in lines:
        (text_w, text_h), baseline = cv2.getTextSize(line, font, font_scale, thickness)
        line_heights.append(text_h + baseline + 5)
        line_widths.append(text_w)

    total_height = sum(line_heights) + 2 * padding
    max_width = max(line_widths) + 2 * padding

    # Position the text box
    if position == "bottom":
        box_y = h - total_height - 10
        box_x = (w - max_width) // 2
    else:  # top
        box_y = 10
        box_x = (w - max_width) // 2

    # Ensure box is within frame
    box_x = max(5, min(box_x, w - max_width - 5))
    box_y = max(5, min(box_y, h - total_height - 5))

    # Draw semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (box_x, box_y),
        (box_x + max_width, box_y + total_height),
        (0, 0, 0),
        -1
    )
    frame = cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0)

    # Draw text
    y_offset = box_y + padding + line_heights[0] - 5
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (box_x + padding, y_offset),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )
        if i + 1 < len(line_heights):
            y_offset += line_heights[i + 1]

    return frame


def draw_segment_info(
    frame: np.ndarray,
    frame_idx: int,
    segment: Segment | None,
    segment_idx: int | None,
    episode_idx: int,
) -> np.ndarray:
    """Draw segment metadata at the top of the frame."""
    frame = frame.copy()
    h, w = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    # Episode and frame info
    info_text = f"Episode {episode_idx} | Frame {frame_idx}"
    if segment is not None and segment_idx is not None:
        info_text += f" | Segment {segment_idx} ({segment.start_frame}-{segment.end_frame})"

    # Draw background
    (text_w, text_h), _ = cv2.getTextSize(info_text, font, font_scale, thickness)
    cv2.rectangle(frame, (5, 5), (text_w + 15, text_h + 15), (0, 0, 0), -1)

    # Draw text
    cv2.putText(frame, info_text, (10, text_h + 10), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

    return frame


def read_video_frames_pyav(video_path: Path) -> list[np.ndarray]:
    """Read all frames from video using PyAV."""
    frames = []
    container = av.open(str(video_path))

    for frame in container.decode(video=0):
        img = frame.to_ndarray(format='bgr24')
        frames.append(img)

    container.close()
    return frames


def create_annotated_video(
    dataset_path: Path,
    annotations_by_episode: dict[int, list[dict]],
    episode_indices: list[int],
    output_path: Path,
    camera: str = "cam_ego",
    fps: int = 30,
    max_frames_per_episode: int | None = None,
):
    """Create annotated video for specified episodes."""
    logger = get_logger()

    # Initialize dataset and boundary detector
    dataset = DatasetLoader(dataset_path, camera=camera)
    boundary_detector = BoundaryDetector(BoundaryConfig())

    # Get video dimensions from first frame
    first_episode = dataset.get_episode(episode_indices[0])
    video_path = get_video_path(dataset_path, first_episode, camera)

    if video_path is None:
        logger.error("Could not find video file")
        return

    # Read first frame to get dimensions
    if HAS_PYAV:
        container = av.open(str(video_path))
        for frame in container.decode(video=0):
            first_frame = frame.to_ndarray(format='bgr24')
            break
        container.close()
    else:
        cap = cv2.VideoCapture(str(video_path))
        ret, first_frame = cap.read()
        cap.release()

    h, w = first_frame.shape[:2]

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    logger.info(f"Creating annotated video: {output_path}")
    logger.info(f"Resolution: {w}x{h}, FPS: {fps}")

    total_frames_written = 0

    for ep_idx in episode_indices:
        logger.info(f"Processing episode {ep_idx}...")

        try:
            episode = dataset.get_episode(ep_idx)
            segments = boundary_detector.detect(episode)
            annotations = annotations_by_episode.get(ep_idx, [])

            video_path = get_video_path(dataset_path, episode, camera)
            if video_path is None:
                logger.warning(f"No video for episode {ep_idx}, skipping")
                continue

            # Read all frames
            if HAS_PYAV:
                frames = read_video_frames_pyav(video_path)
            else:
                frames = []
                cap = cv2.VideoCapture(str(video_path))
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                cap.release()

            logger.info(f"  Read {len(frames)} frames, {len(segments)} segments, {len(annotations)} annotations")

            # Limit frames if specified
            if max_frames_per_episode:
                frames = frames[:max_frames_per_episode]

            # Process each frame
            for frame_idx, frame in enumerate(frames):
                # Find current segment
                current_segment = None
                current_segment_idx = None
                for seg_idx, segment in enumerate(segments):
                    if segment.start_frame <= frame_idx <= segment.end_frame:
                        current_segment = segment
                        current_segment_idx = seg_idx
                        break

                # Get annotation for this frame
                annotation_text = get_annotation_for_frame(frame_idx, annotations, segments)

                # Draw segment info at top
                frame = draw_segment_info(frame, frame_idx, current_segment, current_segment_idx, ep_idx)

                # Draw annotation at bottom
                if annotation_text:
                    lines = wrap_text(annotation_text, max_width=70)
                    frame = draw_text_with_background(frame, lines, position="bottom")

                out.write(frame)
                total_frames_written += 1

            # Add separator frames between episodes
            separator = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(
                separator,
                f"End of Episode {ep_idx}",
                (w // 2 - 150, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            for _ in range(fps):  # 1 second separator
                out.write(separator)
                total_frames_written += 1

        except Exception as e:
            logger.error(f"Error processing episode {ep_idx}: {e}")
            continue

    out.release()
    logger.info(f"Video saved: {output_path}")
    logger.info(f"Total frames: {total_frames_written}, Duration: {total_frames_written/fps:.1f}s")


def get_video_path(dataset_path: Path, episode, camera: str) -> Path | None:
    """Get video path for an episode."""
    videos_dir = dataset_path / "videos"

    # LeRobot format
    camera_dir = videos_dir / f"observation.images.{camera}"
    if not camera_dir.exists():
        camera_dir = videos_dir / camera
        if not camera_dir.exists():
            return None

    chunk_dir = camera_dir / f"chunk-{episode.chunk_index:03d}"
    if not chunk_dir.exists():
        return None

    # Try patterns
    patterns = [
        f"episode_{episode.episode_index:06d}.mp4",
        f"episode_{episode.episode_index:05d}.mp4",
        f"episode_{episode.episode_index}.mp4",
        f"file-{episode.file_index:03d}.mp4",
    ]

    for pattern in patterns:
        video_path = chunk_dir / pattern
        if video_path.exists():
            return video_path

    return None


def main():
    parser = argparse.ArgumentParser(description="Visualize annotations on video")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("outputs/zero_shot_test/all_annotations.jsonl"),
        help="Path to annotations JSONL file",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("human_10h"),
        help="Path to dataset",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Episode indices to visualize",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/annotation_verification.mp4"),
        help="Output video path",
    )
    parser.add_argument(
        "--camera",
        default="cam_ego",
        help="Camera to use",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output video FPS",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames per episode (for quick preview)",
    )

    args = parser.parse_args()

    setup_logging(level="INFO", use_rich=True)
    logger = get_logger()

    # Load annotations
    if not args.annotations.exists():
        logger.error(f"Annotations file not found: {args.annotations}")
        sys.exit(1)

    logger.info(f"Loading annotations from {args.annotations}")
    annotations_by_episode = load_annotations(args.annotations)
    logger.info(f"Found annotations for {len(annotations_by_episode)} episodes")

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Create annotated video
    create_annotated_video(
        dataset_path=args.dataset,
        annotations_by_episode=annotations_by_episode,
        episode_indices=args.episodes,
        output_path=args.output,
        camera=args.camera,
        fps=args.fps,
        max_frames_per_episode=args.max_frames,
    )


if __name__ == "__main__":
    main()
