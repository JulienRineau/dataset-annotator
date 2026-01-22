"""
Adaptive frame sampling from detected segments.

For each detected segment, this module samples representative frames
to send to the VLM for annotation. The sampling strategy balances
coverage with inference efficiency.
"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .boundary_detector import Segment
from .config import FrameSamplingConfig
from .dataset import Episode
from .utils import get_logger

# Try to import PyAV for AV1 codec support
try:
    import av
    HAS_PYAV = True
except ImportError:
    HAS_PYAV = False

# Try to import decord for efficient video reading (backup for non-AV1)
try:
    import decord
    decord.bridge.set_bridge("native")
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False


@dataclass
class SampledFrame:
    """A sampled frame with all associated context."""

    episode_idx: int
    segment_idx: int
    frame_idx: int
    timestamp: float
    position_in_segment: Literal["start", "middle", "end"]
    image: np.ndarray  # HWC BGR format
    proprioception: dict  # Gripper states, poses at this frame
    segment: Segment  # Reference to the parent segment

    @property
    def image_rgb(self) -> np.ndarray:
        """Get image in RGB format."""
        return cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)

    def __repr__(self) -> str:
        return (
            f"SampledFrame(episode={self.episode_idx}, segment={self.segment_idx}, "
            f"frame={self.frame_idx}, position={self.position_in_segment})"
        )


class FrameSampler:
    """
    Sample representative frames from each detected segment.

    Sampling Strategy:
    - Short segments (<1s): sample start + end frames (2 frames)
    - Long segments (>=1s): sample start + middle + end frames (3 frames)

    This reduces total VLM inferences from 10.8M (all frames) to ~100k-150k
    (just representative frames), a 70-100x reduction.

    Example:
        sampler = FrameSampler(dataset_path, camera="cam_ego")
        frames = sampler.sample_segment(episode, segment, segment_idx=0)
    """

    def __init__(
        self,
        dataset_path: str | Path,
        camera: str = "cam_ego",
        config: FrameSamplingConfig | None = None,
        max_cached_readers: int = 10,
    ):
        """
        Initialize the frame sampler.

        Args:
            dataset_path: Path to the dataset root
            camera: Camera name to sample from
            config: Frame sampling configuration
            max_cached_readers: Maximum number of video readers to cache (LRU eviction)
        """
        self.dataset_path = Path(dataset_path)
        self.camera = camera
        self.config = config or FrameSamplingConfig()
        self.logger = get_logger()

        # Video reader cache with LRU eviction
        self._max_cached_readers = max_cached_readers
        self._video_readers: OrderedDict[Path, any] = OrderedDict()

    def sample_segment(
        self,
        episode: Episode,
        segment: Segment,
        segment_idx: int,
    ) -> list[SampledFrame]:
        """
        Sample representative frames from a segment.

        Args:
            episode: Episode containing the segment
            segment: Segment to sample from
            segment_idx: Index of this segment within the episode

        Returns:
            List of SampledFrame objects (2-3 frames typically)
        """
        # Determine frame indices to sample based on segment duration
        if segment.duration < self.config.short_segment_threshold:
            # Short segment: start + end
            sample_indices = [segment.start_frame, segment.end_frame]
            positions = ["start", "end"]
        else:
            # Long segment: start + middle + end
            mid_frame = (segment.start_frame + segment.end_frame) // 2
            sample_indices = [segment.start_frame, mid_frame, segment.end_frame]
            positions = ["start", "middle", "end"]

        # Ensure indices are within bounds
        sample_indices = [
            max(0, min(idx, episode.num_frames - 1))
            for idx in sample_indices
        ]

        # Get video path
        video_path = self._get_video_path(episode)

        if video_path is None:
            self.logger.warning(
                f"No video found for episode {episode.episode_index}, "
                f"using placeholder frames"
            )
            return self._create_placeholder_frames(
                episode, segment, segment_idx, sample_indices, positions
            )

        # Sample frames from video
        samples = []
        for frame_idx, position in zip(sample_indices, positions):
            image = self._read_frame(video_path, frame_idx, episode)

            if image is None:
                self.logger.warning(
                    f"Failed to read frame {frame_idx} from {video_path}"
                )
                continue

            # Extract proprioception at this frame
            proprio = self._extract_proprioception(episode, frame_idx)

            samples.append(SampledFrame(
                episode_idx=episode.episode_index,
                segment_idx=segment_idx,
                frame_idx=frame_idx,
                timestamp=episode.timestamps[frame_idx],
                position_in_segment=position,
                image=image,
                proprioception=proprio,
                segment=segment,
            ))

        return samples

    def sample_episode(
        self,
        episode: Episode,
        segments: list[Segment],
    ) -> list[SampledFrame]:
        """
        Sample frames from all segments of an episode.

        Uses batch video reading for efficiency - reads all needed frames
        in a single forward pass through the video file.

        Args:
            episode: Episode to sample from
            segments: List of detected segments

        Returns:
            List of all sampled frames
        """
        if not segments:
            return []

        # Get video path
        video_path = self._get_video_path(episode)

        if video_path is None:
            self.logger.warning(
                f"No video found for episode {episode.episode_index}, "
                f"using placeholder frames"
            )
            return self.sample_episode_metadata_only(episode, segments)

        # Collect all frame indices and their metadata
        frame_requests = []  # List of (frame_idx, segment_idx, position, segment)

        for seg_idx, segment in enumerate(segments):
            if segment.duration < self.config.short_segment_threshold:
                sample_indices = [segment.start_frame, segment.end_frame]
                positions = ["start", "end"]
            else:
                mid_frame = (segment.start_frame + segment.end_frame) // 2
                sample_indices = [segment.start_frame, mid_frame, segment.end_frame]
                positions = ["start", "middle", "end"]

            # Ensure indices are within bounds
            sample_indices = [
                max(0, min(idx, episode.num_frames - 1))
                for idx in sample_indices
            ]

            for frame_idx, position in zip(sample_indices, positions):
                frame_requests.append((frame_idx, seg_idx, position, segment))

        # Batch read all frames in single pass (PyAV only)
        all_frame_indices = [req[0] for req in frame_requests]

        if HAS_PYAV:
            frames_dict = self._read_frames_batch_pyav(video_path, all_frame_indices)
        else:
            # Fallback to individual reads for other backends
            frames_dict = {}
            for idx in set(all_frame_indices):
                frame = self._read_frame(video_path, idx, episode)
                if frame is not None:
                    frames_dict[idx] = frame

        # Build SampledFrame objects
        all_samples = []
        for frame_idx, seg_idx, position, segment in frame_requests:
            image = frames_dict.get(frame_idx)

            if image is None:
                self.logger.warning(f"Failed to read frame {frame_idx} from {video_path}")
                continue

            proprio = self._extract_proprioception(episode, frame_idx)

            all_samples.append(SampledFrame(
                episode_idx=episode.episode_index,
                segment_idx=seg_idx,
                frame_idx=frame_idx,
                timestamp=episode.timestamps[frame_idx],
                position_in_segment=position,
                image=image,
                proprioception=proprio,
                segment=segment,
            ))

        return all_samples

    def sample_episode_metadata_only(
        self,
        episode: Episode,
        segments: list[Segment],
    ) -> list[SampledFrame]:
        """
        Sample frame metadata without reading video (for fast dry-runs).

        This creates placeholder frames with all metadata but skips the
        expensive video decoding step, making dry-runs 60x+ faster.

        Args:
            episode: Episode to sample from
            segments: List of detected segments

        Returns:
            List of SampledFrame objects with placeholder images
        """
        all_samples = []

        for seg_idx, segment in enumerate(segments):
            # Determine frame indices based on segment duration
            if segment.duration < self.config.short_segment_threshold:
                sample_indices = [segment.start_frame, segment.end_frame]
                positions = ["start", "end"]
            else:
                mid_frame = (segment.start_frame + segment.end_frame) // 2
                sample_indices = [segment.start_frame, mid_frame, segment.end_frame]
                positions = ["start", "middle", "end"]

            # Ensure indices are within bounds
            sample_indices = [
                max(0, min(idx, episode.num_frames - 1))
                for idx in sample_indices
            ]

            # Create placeholder frames with metadata only
            samples = self._create_placeholder_frames(
                episode, segment, seg_idx, sample_indices, positions
            )
            all_samples.extend(samples)

        return all_samples

    def _get_video_path(self, episode: Episode) -> Path | None:
        """
        Get the video file path for an episode.

        Args:
            episode: Episode to get video for

        Returns:
            Path to video file or None if not found
        """
        # First check episode's stored video paths
        if self.camera in episode.video_paths:
            path = episode.video_paths[self.camera]
            if path.exists():
                return path

        # Try to find video file
        videos_dir = self.dataset_path / "videos"

        # LeRobot format: observation.images.{camera}
        camera_dir = videos_dir / f"observation.images.{self.camera}"
        if not camera_dir.exists():
            # Try without prefix
            camera_dir = videos_dir / self.camera
            if not camera_dir.exists():
                return None

        # Look in the episode's chunk directory
        chunk_dir = camera_dir / f"chunk-{episode.chunk_index:03d}"
        if not chunk_dir.exists():
            return None

        # Try various naming patterns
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

        # List available files for debugging
        available = list(chunk_dir.glob("*.mp4"))[:5]
        self.logger.debug(
            f"Video not found for episode {episode.episode_index}. "
            f"Available files in {chunk_dir}: {available}"
        )

        return None

    def _read_frame(
        self,
        video_path: Path,
        frame_idx: int,
        episode: Episode,
    ) -> np.ndarray | None:
        """
        Read a single frame from a video file.

        Args:
            video_path: Path to the video file
            frame_idx: Index of the frame to read
            episode: Episode (for context about frame range)

        Returns:
            Frame as BGR numpy array or None on failure
        """
        try:
            # Try PyAV first (best AV1 support)
            if HAS_PYAV:
                return self._read_frame_pyav(video_path, frame_idx)
            elif HAS_DECORD:
                return self._read_frame_decord(video_path, frame_idx)
            else:
                return self._read_frame_opencv(video_path, frame_idx)
        except Exception as e:
            self.logger.error(f"Error reading frame {frame_idx} from {video_path}: {e}")
            return None

    def _read_frames_batch_pyav(self, video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
        """
        Read multiple frames in a single forward pass (much faster than individual reads).

        Args:
            video_path: Path to video file
            frame_indices: List of frame indices to read

        Returns:
            Dictionary mapping frame_idx -> BGR numpy array
        """
        if not frame_indices:
            return {}

        # Sort indices for single forward pass
        sorted_indices = sorted(set(frame_indices))
        target_set = set(sorted_indices)
        max_idx = sorted_indices[-1]

        frames = {}

        try:
            container = av.open(str(video_path))

            for i, frame in enumerate(container.decode(video=0)):
                if i in target_set:
                    frames[i] = frame.to_ndarray(format='bgr24')
                    target_set.remove(i)

                    # Early exit if we have all frames
                    if not target_set:
                        break

                # Safety: don't decode beyond what we need
                if i > max_idx:
                    break

            container.close()

        except Exception as e:
            self.logger.error(f"Error batch reading frames from {video_path}: {e}")

        return frames

    def _read_frame_pyav(self, video_path: Path, frame_idx: int) -> np.ndarray | None:
        """Read frame using PyAV (supports AV1 codec)."""
        # Check cache and manage LRU
        if video_path in self._video_readers:
            # Move to end (most recently used)
            self._video_readers.move_to_end(video_path)
        else:
            # Evict oldest if at capacity
            while len(self._video_readers) >= self._max_cached_readers:
                oldest_path, oldest_reader = self._video_readers.popitem(last=False)
                try:
                    if isinstance(oldest_reader, dict) and "container" in oldest_reader:
                        oldest_reader["container"].close()
                    self.logger.debug(f"Evicted video reader for {oldest_path}")
                except Exception:
                    pass

            # Open new reader
            try:
                container = av.open(str(video_path))
                stream = container.streams.video[0]
                # Store container and frame count
                self._video_readers[video_path] = {
                    "container": container,
                    "stream": stream,
                    "frame_count": stream.frames or 0,
                    "current_frame": -1,
                }
            except Exception as e:
                self.logger.error(f"Failed to open video {video_path}: {e}")
                return None

        reader = self._video_readers[video_path]
        container = reader["container"]
        stream = reader["stream"]

        # For random access, we need to seek
        # PyAV seek is by timestamp, so convert frame to timestamp
        try:
            # Reset container for new seek
            container.seek(0)

            # Decode frames until we reach the target
            for i, frame in enumerate(container.decode(video=0)):
                if i == frame_idx:
                    img = frame.to_ndarray(format='bgr24')  # BGR for consistency
                    return img
                if i > frame_idx:
                    break

            self.logger.warning(f"Frame {frame_idx} not found in {video_path}")
            return None

        except Exception as e:
            self.logger.error(f"Error seeking to frame {frame_idx}: {e}")
            return None

    def _read_frame_decord(self, video_path: Path, frame_idx: int) -> np.ndarray | None:
        """Read frame using decord (efficient random access, limited codec support)."""
        # Check cache and manage LRU
        if video_path in self._video_readers:
            # Move to end (most recently used)
            self._video_readers.move_to_end(video_path)
        else:
            # Evict oldest if at capacity
            while len(self._video_readers) >= self._max_cached_readers:
                oldest_path, _ = self._video_readers.popitem(last=False)
                self.logger.debug(f"Evicted video reader for {oldest_path}")

            # Open new reader
            try:
                self._video_readers[video_path] = decord.VideoReader(
                    str(video_path),
                    ctx=decord.cpu(0),
                )
            except Exception as e:
                self.logger.error(f"Failed to open video {video_path}: {e}")
                return None

        reader = self._video_readers[video_path]

        # Ensure frame index is within bounds
        if frame_idx >= len(reader):
            self.logger.warning(
                f"Frame {frame_idx} out of range for video with {len(reader)} frames"
            )
            frame_idx = len(reader) - 1

        frame = reader[frame_idx].asnumpy()  # RGB HWC
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def _read_frame_opencv(self, video_path: Path, frame_idx: int) -> np.ndarray | None:
        """Read frame using OpenCV (fallback method)."""
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            self.logger.error(f"Failed to open video {video_path}")
            return None

        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return None

        return frame  # Already BGR

    def _extract_proprioception(self, episode: Episode, frame_idx: int) -> dict:
        """
        Extract proprioception data at a specific frame.

        Args:
            episode: Episode data
            frame_idx: Frame index

        Returns:
            Dictionary with gripper states and poses
        """
        # Ensure frame index is within bounds
        frame_idx = max(0, min(frame_idx, episode.num_frames - 1))

        return {
            "left_gripper": float(episode.gripper_widths[frame_idx, 0]),
            "right_gripper": float(episode.gripper_widths[frame_idx, 1]),
            "left_pose": episode.left_fingertip_poses[frame_idx].tolist(),
            "right_pose": episode.right_fingertip_poses[frame_idx].tolist(),
            "timestamp": float(episode.timestamps[frame_idx]),
        }

    def _create_placeholder_frames(
        self,
        episode: Episode,
        segment: Segment,
        segment_idx: int,
        sample_indices: list[int],
        positions: list[str],
    ) -> list[SampledFrame]:
        """
        Create placeholder frames when video is not available.

        Args:
            episode: Episode data
            segment: Segment being sampled
            segment_idx: Segment index
            sample_indices: Frame indices to sample
            positions: Position labels for each frame

        Returns:
            List of SampledFrame objects with placeholder images
        """
        samples = []

        # Create a simple placeholder image
        placeholder = np.zeros((256, 256, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "No Video",
            (50, 128),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        for frame_idx, position in zip(sample_indices, positions):
            proprio = self._extract_proprioception(episode, frame_idx)

            samples.append(SampledFrame(
                episode_idx=episode.episode_index,
                segment_idx=segment_idx,
                frame_idx=frame_idx,
                timestamp=episode.timestamps[frame_idx],
                position_in_segment=position,
                image=placeholder.copy(),
                proprioception=proprio,
                segment=segment,
            ))

        return samples

    def close(self) -> None:
        """Release all video readers."""
        for path, reader in self._video_readers.items():
            if isinstance(reader, dict) and "container" in reader:
                # PyAV container
                try:
                    reader["container"].close()
                except Exception:
                    pass
        self._video_readers.clear()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()


def estimate_total_samples(
    num_episodes: int,
    avg_segments_per_episode: float = 15,
    config: FrameSamplingConfig | None = None,
) -> dict:
    """
    Estimate total number of frames to be sampled.

    Args:
        num_episodes: Total number of episodes
        avg_segments_per_episode: Expected average segments per episode
        config: Frame sampling configuration

    Returns:
        Dictionary with sample count estimates
    """
    config = config or FrameSamplingConfig()

    # Assume 60% short segments, 40% long segments
    short_ratio = 0.6
    long_ratio = 0.4

    total_segments = num_episodes * avg_segments_per_episode
    short_segments = total_segments * short_ratio
    long_segments = total_segments * long_ratio

    short_frames = short_segments * config.frames_per_short_segment
    long_frames = long_segments * config.frames_per_long_segment

    total_frames = short_frames + long_frames

    return {
        "num_episodes": num_episodes,
        "avg_segments_per_episode": avg_segments_per_episode,
        "estimated_total_segments": int(total_segments),
        "estimated_short_segments": int(short_segments),
        "estimated_long_segments": int(long_segments),
        "estimated_total_samples": int(total_frames),
        "frames_per_short_segment": config.frames_per_short_segment,
        "frames_per_long_segment": config.frames_per_long_segment,
    }
