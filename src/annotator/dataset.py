"""
Efficient dataset loading for the annotation pipeline.

The dataset has 184 parquet files organized in chunks, with ~59K rows each.
This module provides efficient episode-wise iteration without loading all data into memory.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .utils import get_logger


@dataclass
class Episode:
    """Represents a single folding episode with all associated data."""

    episode_index: int
    frame_indices: np.ndarray  # Global frame indices, shape: (N,)
    timestamps: np.ndarray  # Seconds since episode start, shape: (N,)
    gripper_widths: np.ndarray  # Shape: (N, 2) - [left, right]
    left_fingertip_poses: np.ndarray  # Shape: (N, 7) - [tx,ty,tz,qx,qy,qz,qw]
    right_fingertip_poses: np.ndarray  # Shape: (N, 7)
    video_paths: dict[str, Path]  # Camera name -> video path
    chunk_index: int  # Which chunk this episode is from
    file_index: int  # Which file within the chunk

    @property
    def num_frames(self) -> int:
        """Number of frames in this episode."""
        return len(self.frame_indices)

    @property
    def duration(self) -> float:
        """Duration of episode in seconds."""
        if len(self.timestamps) < 2:
            return 0.0
        return self.timestamps[-1] - self.timestamps[0]

    def __repr__(self) -> str:
        return (
            f"Episode(index={self.episode_index}, frames={self.num_frames}, "
            f"duration={self.duration:.2f}s)"
        )


class DatasetLoader:
    """
    Lazy episode iterator for the t-shirt folding dataset.

    The dataset is stored in LeRobot format with:
    - meta/info.json: Dataset metadata
    - meta/episodes/: Episode metadata parquet files
    - data/: Proprioception data parquet files
    - videos/: MP4 video files organized by camera

    Strategy:
    1. Load episode metadata once from meta/episodes/
    2. Build episode -> chunk/file mapping
    3. Yield episodes on-demand with proprioception data
    4. Video frames loaded only when needed (via FrameSampler)
    """

    # Proprioception column mappings
    # Data format: gripper_width is (2,) array [left, right]
    #              fingertip_pose is (7,) array [tx, ty, tz, qx, qy, qz, qw]
    GRIPPER_COLUMN = "gripper_width"  # Array column with [left, right]
    LEFT_POSE_COLUMN = "left_fingertip_pose"  # Array column with 7 values
    RIGHT_POSE_COLUMN = "right_fingertip_pose"  # Array column with 7 values

    def __init__(self, dataset_path: str | Path, camera: str = "cam_ego"):
        """
        Initialize the dataset loader.

        Args:
            dataset_path: Path to the dataset root directory
            camera: Primary camera name for video paths
        """
        self.dataset_path = Path(dataset_path)
        self.camera = camera
        self.logger = get_logger()

        # Load metadata
        self._load_metadata()
        self._build_episode_mapping()

    def _load_metadata(self) -> None:
        """Load dataset metadata from info.json."""
        info_path = self.dataset_path / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Dataset info.json not found at {info_path}")

        with open(info_path) as f:
            self.info = json.load(f)

        self.fps = self.info.get("fps", 30)
        self.total_episodes = self.info.get("total_episodes", 0)
        self.total_frames = self.info.get("total_frames", 0)
        self.chunk_size = self.info.get("chunks_size", 1000)

        self.logger.info(
            f"Loaded dataset: {self.total_episodes} episodes, "
            f"{self.total_frames} frames, {self.fps} fps"
        )

    def _build_episode_mapping(self) -> None:
        """Build mapping from episode index to chunk/file location."""
        self.episode_mapping: dict[int, dict] = {}

        # Load episode metadata parquet files
        episodes_dir = self.dataset_path / "meta" / "episodes"
        if not episodes_dir.exists():
            # Fall back to computing from data chunks
            self._build_mapping_from_data()
            return

        for chunk_dir in sorted(episodes_dir.iterdir()):
            if not chunk_dir.is_dir() or not chunk_dir.name.startswith("chunk-"):
                continue

            for parquet_file in sorted(chunk_dir.glob("*.parquet")):
                table = pq.read_table(parquet_file)
                df = table.to_pandas()

                for _, row in df.iterrows():
                    ep_idx = row["episode_index"]
                    # Read chunk/file indices from the metadata columns
                    chunk_idx = row.get("data/chunk_index", row.get("chunk_index", 0))
                    file_idx = row.get("data/file_index", row.get("file_index", 0))
                    self.episode_mapping[ep_idx] = {
                        "chunk_index": int(chunk_idx),
                        "file_index": int(file_idx),
                        "episode_data_index_from": row.get("dataset_from_index", 0),
                        "episode_data_index_to": row.get("dataset_to_index", 0),
                    }

        self.logger.info(f"Built mapping for {len(self.episode_mapping)} episodes")

    def _build_mapping_from_data(self) -> None:
        """Build episode mapping by scanning data parquet files."""
        self.logger.info("Building episode mapping from data files...")

        data_dir = self.dataset_path / "data"
        current_episode = -1

        for chunk_dir in sorted(data_dir.iterdir()):
            if not chunk_dir.is_dir() or not chunk_dir.name.startswith("chunk-"):
                continue

            chunk_idx = int(chunk_dir.name.split("-")[1])

            for parquet_file in sorted(chunk_dir.glob("*.parquet")):
                file_idx = int(parquet_file.stem.split("-")[1])
                table = pq.read_table(parquet_file, columns=["episode_index"])
                episode_indices = table["episode_index"].to_numpy()

                unique_episodes = np.unique(episode_indices)
                for ep_idx in unique_episodes:
                    if ep_idx not in self.episode_mapping:
                        mask = episode_indices == ep_idx
                        indices = np.where(mask)[0]
                        self.episode_mapping[ep_idx] = {
                            "chunk_index": chunk_idx,
                            "file_index": file_idx,
                            "local_start": int(indices[0]),
                            "local_end": int(indices[-1]) + 1,
                        }

        self.logger.info(f"Built mapping for {len(self.episode_mapping)} episodes")

    def __len__(self) -> int:
        """Return total number of episodes."""
        return len(self.episode_mapping)

    def __iter__(self) -> Iterator[Episode]:
        """Iterate through all episodes."""
        for episode_idx in sorted(self.episode_mapping.keys()):
            yield self.get_episode(episode_idx)

    def get_episode(self, episode_idx: int) -> Episode:
        """
        Get a specific episode by index.

        Args:
            episode_idx: Episode index

        Returns:
            Episode object with all proprioception data
        """
        if episode_idx not in self.episode_mapping:
            raise ValueError(f"Episode {episode_idx} not found in dataset")

        mapping = self.episode_mapping[episode_idx]
        chunk_idx = mapping["chunk_index"]
        file_idx = mapping["file_index"]

        # Load the parquet file containing this episode
        parquet_path = (
            self.dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.parquet"
        )

        # Read only the rows for this episode
        df = pq.read_table(parquet_path).to_pandas()
        episode_df = df[df["episode_index"] == episode_idx].reset_index(drop=True)

        # Extract proprioception data
        frame_indices = episode_df["frame_index"].to_numpy()
        timestamps = episode_df["timestamp"].to_numpy()

        # Gripper widths - stored as (N,) of arrays, each array is [left, right]
        gripper_arrays = episode_df[self.GRIPPER_COLUMN].to_numpy()
        gripper_widths = np.stack(gripper_arrays)  # Shape: (N, 2)

        # Fingertip poses - stored as (N,) of arrays, each array is [tx,ty,tz,qx,qy,qz,qw]
        left_pose_arrays = episode_df[self.LEFT_POSE_COLUMN].to_numpy()
        right_pose_arrays = episode_df[self.RIGHT_POSE_COLUMN].to_numpy()

        left_fingertip_poses = np.stack(left_pose_arrays)  # Shape: (N, 7)
        right_fingertip_poses = np.stack(right_pose_arrays)  # Shape: (N, 7)

        # Video paths
        video_paths = self._get_video_paths(episode_idx, chunk_idx)

        return Episode(
            episode_index=episode_idx,
            frame_indices=frame_indices,
            timestamps=timestamps,
            gripper_widths=gripper_widths,
            left_fingertip_poses=left_fingertip_poses,
            right_fingertip_poses=right_fingertip_poses,
            video_paths=video_paths,
            chunk_index=chunk_idx,
            file_index=file_idx,
        )

    def _get_column_safe(self, df: pd.DataFrame, column: str) -> np.ndarray:
        """Get column values, returning zeros if column doesn't exist."""
        if column in df.columns:
            return df[column].to_numpy()
        else:
            # Try alternative column naming patterns
            alt_patterns = [
                column.replace(".", "_"),
                column.split(".")[-1],
            ]
            for alt in alt_patterns:
                if alt in df.columns:
                    return df[alt].to_numpy()

            self.logger.warning(f"Column {column} not found, using zeros")
            return np.zeros(len(df))

    def _get_video_paths(self, episode_idx: int, chunk_idx: int) -> dict[str, Path]:
        """Get video file paths for an episode."""
        video_paths = {}

        # LeRobot video naming: videos/observation.images.{camera}/chunk-{chunk}/episode_{episode}.mp4
        videos_dir = self.dataset_path / "videos"

        if not videos_dir.exists():
            return video_paths

        for camera_dir in videos_dir.iterdir():
            if not camera_dir.is_dir():
                continue

            camera_name = camera_dir.name.replace("observation.images.", "")

            # Check for video in the chunk directory
            chunk_video_dir = camera_dir / f"chunk-{chunk_idx:03d}"
            if chunk_video_dir.exists():
                # Try different naming patterns
                patterns = [
                    f"episode_{episode_idx:06d}.mp4",
                    f"episode_{episode_idx:05d}.mp4",
                    f"episode_{episode_idx}.mp4",
                    f"file-{episode_idx % 1000:03d}.mp4",
                ]

                for pattern in patterns:
                    video_path = chunk_video_dir / pattern
                    if video_path.exists():
                        video_paths[camera_name] = video_path
                        break

        return video_paths

    def get_episode_range(
        self, start: int, end: int
    ) -> Iterator[Episode]:
        """
        Get episodes in a specific index range.

        Args:
            start: Start episode index (inclusive)
            end: End episode index (exclusive)

        Yields:
            Episode objects in the range
        """
        for episode_idx in range(start, end):
            if episode_idx in self.episode_mapping:
                yield self.get_episode(episode_idx)

    def validate(self) -> dict:
        """
        Validate dataset integrity.

        Returns:
            Dictionary with validation results
        """
        results = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "stats": {
                "episodes": len(self.episode_mapping),
                "expected_episodes": self.total_episodes,
            },
        }

        # Check episode count
        if len(self.episode_mapping) != self.total_episodes:
            results["warnings"].append(
                f"Episode count mismatch: found {len(self.episode_mapping)}, "
                f"expected {self.total_episodes}"
            )

        # Spot check some episodes
        sample_indices = [0, len(self.episode_mapping) // 2, len(self.episode_mapping) - 1]
        for idx in sample_indices:
            try:
                episode = self.get_episode(idx)
                if episode.num_frames == 0:
                    results["errors"].append(f"Episode {idx} has no frames")
                    results["valid"] = False
            except Exception as e:
                results["errors"].append(f"Failed to load episode {idx}: {e}")
                results["valid"] = False

        return results


def validate_dataset(dataset_path: str | Path) -> dict:
    """
    Comprehensive dataset validation.

    Args:
        dataset_path: Path to dataset root

    Returns:
        Validation report dictionary
    """
    dataset_path = Path(dataset_path)
    report = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {},
    }

    # Check required directories
    required_dirs = ["meta", "data"]
    for dir_name in required_dirs:
        dir_path = dataset_path / dir_name
        if not dir_path.exists():
            report["errors"].append(f"Required directory missing: {dir_name}")
            report["valid"] = False

    # Check info.json
    info_path = dataset_path / "meta" / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
            report["stats"]["total_episodes"] = info.get("total_episodes", "unknown")
            report["stats"]["total_frames"] = info.get("total_frames", "unknown")
            report["stats"]["fps"] = info.get("fps", "unknown")
    else:
        report["errors"].append("meta/info.json not found")
        report["valid"] = False

    # Count parquet files
    data_dir = dataset_path / "data"
    if data_dir.exists():
        parquet_files = list(data_dir.rglob("*.parquet"))
        report["stats"]["parquet_files"] = len(parquet_files)

    # Check videos
    videos_dir = dataset_path / "videos"
    if videos_dir.exists():
        video_files = list(videos_dir.rglob("*.mp4"))
        report["stats"]["video_files"] = len(video_files)
    else:
        report["warnings"].append("videos/ directory not found")

    return report
