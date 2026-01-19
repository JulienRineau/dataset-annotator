"""
Output annotation storage and export.

This module handles writing annotations to various formats:
- Parquet (primary format for efficiency)
- JSONL (for debugging and human inspection)
- LeRobot-compatible format (for downstream training)
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .boundary_detector import Segment
from .config import OutputConfig
from .prompts import create_segment_label
from .utils import NumpyEncoder, ensure_dir, get_logger


@dataclass
class SegmentAnnotation:
    """Complete annotation for a single segment."""

    episode_index: int
    segment_index: int
    start_frame: int
    end_frame: int
    start_timestamp: float
    end_timestamp: float
    duration: float

    # VLM annotations (aggregated from sampled frames)
    primary_label: str
    label_confidence: str
    description: str

    # Raw frame annotations
    frame_annotations: list[dict] = field(default_factory=list)

    # Boundary detection metadata
    boundary_type: str = ""
    boundary_sources: list[str] = field(default_factory=list)

    # Proprioception summary
    left_gripper_start: float = 0.0
    left_gripper_end: float = 0.0
    right_gripper_start: float = 0.0
    right_gripper_end: float = 0.0

    @classmethod
    def from_segment_and_annotations(
        cls,
        episode_index: int,
        segment: Segment,
        segment_index: int,
        frame_annotations: list[dict],
    ) -> "SegmentAnnotation":
        """
        Create a SegmentAnnotation from a segment and frame annotations.

        Args:
            episode_index: Episode index
            segment: Segment object
            segment_index: Index of segment within episode
            frame_annotations: List of frame-level annotations

        Returns:
            SegmentAnnotation instance
        """
        # Aggregate frame annotations into segment label
        segment_label = create_segment_label(frame_annotations)

        # Extract proprioception summary from frame annotations
        left_grippers = [
            a.get("proprioception", {}).get("left_gripper", 0)
            for a in frame_annotations
        ]
        right_grippers = [
            a.get("proprioception", {}).get("right_gripper", 0)
            for a in frame_annotations
        ]

        return cls(
            episode_index=episode_index,
            segment_index=segment_index,
            start_frame=segment.start_frame,
            end_frame=segment.end_frame,
            start_timestamp=segment.start_timestamp,
            end_timestamp=segment.end_timestamp,
            duration=segment.duration,
            primary_label=segment_label["primary_label"],
            label_confidence=segment_label["confidence"],
            description=segment_label.get("description", ""),
            frame_annotations=frame_annotations,
            boundary_type=segment.boundary_type,
            boundary_sources=segment.boundary_sources,
            left_gripper_start=left_grippers[0] if left_grippers else 0,
            left_gripper_end=left_grippers[-1] if left_grippers else 0,
            right_gripper_start=right_grippers[0] if right_grippers else 0,
            right_gripper_end=right_grippers[-1] if right_grippers else 0,
        )


class AnnotationWriter:
    """
    Write annotations to various output formats.

    Supports:
    - Parquet: Primary format for efficient storage and querying
    - JSONL: Human-readable format for debugging
    - Checkpointing: Periodic saves during long runs

    Example:
        writer = AnnotationWriter(output_path, config)
        writer.add_annotations(annotations)
        writer.flush()
    """

    def __init__(
        self,
        output_path: str | Path,
        config: OutputConfig | None = None,
    ):
        """
        Initialize the annotation writer.

        Args:
            output_path: Base output directory
            config: Output configuration
        """
        self.output_path = ensure_dir(output_path)
        self.config = config or OutputConfig()
        self.logger = get_logger()

        # Buffered annotations
        self._buffer: list[SegmentAnnotation] = []
        self._episodes_processed = 0

        # Create output subdirectories
        self.boundaries_path = ensure_dir(self.output_path / "boundaries")
        self.annotations_path = ensure_dir(self.output_path / "annotations")
        self.final_path = ensure_dir(self.output_path / "final")

    def add_annotation(self, annotation: SegmentAnnotation) -> None:
        """
        Add a single annotation to the buffer.

        Args:
            annotation: SegmentAnnotation to add
        """
        self._buffer.append(annotation)

    def add_annotations(self, annotations: list[SegmentAnnotation]) -> None:
        """
        Add multiple annotations to the buffer.

        Args:
            annotations: List of SegmentAnnotation objects
        """
        self._buffer.extend(annotations)

        # Track episodes
        episode_indices = set(a.episode_index for a in annotations)
        self._episodes_processed = max(
            self._episodes_processed,
            max(episode_indices) + 1 if episode_indices else 0,
        )

        # Auto-checkpoint
        if len(self._buffer) >= self.config.checkpoint_interval * 10:
            self.checkpoint()

    def checkpoint(self, suffix: str = "") -> None:
        """
        Save current buffer to checkpoint files.

        Args:
            suffix: Optional suffix for checkpoint files
        """
        if not self._buffer:
            return

        checkpoint_name = f"checkpoint_{self._episodes_processed:06d}"
        if suffix:
            checkpoint_name += f"_{suffix}"

        # Save to parquet
        self._write_parquet(
            self._buffer,
            self.annotations_path / f"{checkpoint_name}.parquet",
        )

        # Optionally save to JSONL
        if self.config.save_jsonl:
            self._write_jsonl(
                self._buffer,
                self.annotations_path / f"{checkpoint_name}.jsonl",
            )

        self.logger.info(
            f"Checkpoint saved: {len(self._buffer)} annotations "
            f"from {self._episodes_processed} episodes"
        )

        # Clear buffer
        self._buffer.clear()

    def flush(self) -> None:
        """
        Flush remaining buffer and finalize output.
        """
        if self._buffer:
            self.checkpoint(suffix="final")

    def _write_parquet(
        self,
        annotations: list[SegmentAnnotation],
        output_path: Path,
    ) -> None:
        """
        Write annotations to Parquet file.

        Args:
            annotations: List of annotations
            output_path: Output file path
        """
        # Convert to records
        records = []
        for ann in annotations:
            record = {
                "episode_index": ann.episode_index,
                "segment_index": ann.segment_index,
                "start_frame": ann.start_frame,
                "end_frame": ann.end_frame,
                "start_timestamp": ann.start_timestamp,
                "end_timestamp": ann.end_timestamp,
                "duration": ann.duration,
                "primary_label": ann.primary_label,
                "label_confidence": ann.label_confidence,
                "description": ann.description,
                "boundary_type": ann.boundary_type,
                "boundary_sources": json.dumps(ann.boundary_sources),
                "left_gripper_start": ann.left_gripper_start,
                "left_gripper_end": ann.left_gripper_end,
                "right_gripper_start": ann.right_gripper_start,
                "right_gripper_end": ann.right_gripper_end,
                "frame_annotations": json.dumps(ann.frame_annotations, cls=NumpyEncoder),
            }
            records.append(record)

        # Create DataFrame and write
        df = pd.DataFrame(records)
        table = pa.Table.from_pandas(df)
        pq.write_table(table, output_path)

    def _write_jsonl(
        self,
        annotations: list[SegmentAnnotation],
        output_path: Path,
    ) -> None:
        """
        Write annotations to JSONL file.

        Args:
            annotations: List of annotations
            output_path: Output file path
        """
        with open(output_path, "w") as f:
            for ann in annotations:
                record = asdict(ann)
                f.write(json.dumps(record, cls=NumpyEncoder) + "\n")

    def get_statistics(self) -> dict:
        """
        Get statistics about written annotations.

        Returns:
            Dictionary with statistics
        """
        # Collect all parquet files
        parquet_files = list(self.annotations_path.glob("*.parquet"))

        if not parquet_files:
            return {
                "total_annotations": len(self._buffer),
                "episodes_processed": self._episodes_processed,
                "files_written": 0,
            }

        # Read and combine for statistics
        dfs = [pq.read_table(f).to_pandas() for f in parquet_files]
        combined = pd.concat(dfs, ignore_index=True)

        return {
            "total_annotations": len(combined) + len(self._buffer),
            "episodes_processed": combined["episode_index"].nunique(),
            "files_written": len(parquet_files),
            "label_distribution": combined["primary_label"].value_counts().to_dict(),
            "avg_duration": combined["duration"].mean(),
            "confidence_distribution": combined["label_confidence"].value_counts().to_dict(),
        }


def merge_checkpoint_files(
    checkpoints_dir: str | Path,
    output_path: str | Path,
    format: str = "parquet",
) -> Path:
    """
    Merge multiple checkpoint files into a single output file.

    Args:
        checkpoints_dir: Directory containing checkpoint files
        output_path: Output file path
        format: Output format ("parquet" or "jsonl")

    Returns:
        Path to merged output file
    """
    checkpoints_dir = Path(checkpoints_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger = get_logger()

    # Collect all checkpoint files
    parquet_files = sorted(checkpoints_dir.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoints_dir}")

    logger.info(f"Merging {len(parquet_files)} checkpoint files")

    # Read and combine
    tables = [pq.read_table(f) for f in parquet_files]
    combined = pa.concat_tables(tables)

    # Write output
    if format == "parquet":
        pq.write_table(combined, output_path)
    else:
        df = combined.to_pandas()
        df.to_json(output_path, orient="records", lines=True)

    logger.info(f"Merged output written to {output_path}")

    return output_path


def load_annotations(path: str | Path) -> pd.DataFrame:
    """
    Load annotations from Parquet or JSONL file.

    Args:
        path: Path to annotation file

    Returns:
        DataFrame with annotations
    """
    path = Path(path)

    if path.suffix == ".parquet":
        return pq.read_table(path).to_pandas()
    elif path.suffix in [".jsonl", ".json"]:
        return pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def export_to_lerobot_format(
    annotations_path: str | Path,
    original_dataset_path: str | Path,
    output_path: str | Path,
) -> None:
    """
    Export annotations to LeRobot-compatible format.

    This adds annotation columns to the original dataset parquet files:
    - segment_index: Which segment this frame belongs to
    - segment_label: Primary label for this segment
    - segment_description: Description for this segment

    Args:
        annotations_path: Path to merged annotations file
        original_dataset_path: Path to original LeRobot dataset
        output_path: Output directory for annotated dataset
    """
    logger = get_logger()
    annotations_path = Path(annotations_path)
    original_dataset_path = Path(original_dataset_path)
    output_path = ensure_dir(output_path)

    # Load annotations
    annotations_df = load_annotations(annotations_path)

    logger.info(f"Loaded {len(annotations_df)} segment annotations")

    # Build frame -> segment mapping
    frame_to_segment = {}

    for _, row in annotations_df.iterrows():
        episode_idx = row["episode_index"]
        segment_idx = row["segment_index"]
        primary_label = row["primary_label"]
        description = row.get("description", "")

        for frame_idx in range(row["start_frame"], row["end_frame"] + 1):
            key = (episode_idx, frame_idx)
            frame_to_segment[key] = {
                "segment_index": segment_idx,
                "segment_label": primary_label,
                "segment_description": description,
            }

    logger.info(f"Built mapping for {len(frame_to_segment)} frames")

    # Copy and annotate data files
    data_dir = original_dataset_path / "data"
    output_data_dir = ensure_dir(output_path / "data")

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue

        output_chunk_dir = ensure_dir(output_data_dir / chunk_dir.name)

        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            # Read original data
            df = pq.read_table(parquet_file).to_pandas()

            # Add annotation columns
            df["segment_index"] = df.apply(
                lambda row: frame_to_segment.get(
                    (row["episode_index"], row["frame_index"]),
                    {},
                ).get("segment_index", -1),
                axis=1,
            )
            df["segment_label"] = df.apply(
                lambda row: frame_to_segment.get(
                    (row["episode_index"], row["frame_index"]),
                    {},
                ).get("segment_label", "UNKNOWN"),
                axis=1,
            )
            df["segment_description"] = df.apply(
                lambda row: frame_to_segment.get(
                    (row["episode_index"], row["frame_index"]),
                    {},
                ).get("segment_description", ""),
                axis=1,
            )

            # Write annotated data
            output_file = output_chunk_dir / parquet_file.name
            table = pa.Table.from_pandas(df)
            pq.write_table(table, output_file)

    # Copy metadata files
    import shutil

    meta_dir = original_dataset_path / "meta"
    if meta_dir.exists():
        output_meta_dir = output_path / "meta"
        if output_meta_dir.exists():
            shutil.rmtree(output_meta_dir)
        shutil.copytree(meta_dir, output_meta_dir)

        # Update info.json with new columns
        info_path = output_meta_dir / "info.json"
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)

            # Add annotation column info
            info["annotation_columns"] = [
                "segment_index",
                "segment_label",
                "segment_description",
            ]
            info["annotation_source"] = str(annotations_path)

            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)

    # Create symlinks to videos
    videos_dir = original_dataset_path / "videos"
    if videos_dir.exists():
        output_videos = output_path / "videos"
        if not output_videos.exists():
            output_videos.symlink_to(videos_dir.absolute())

    logger.info(f"LeRobot-format dataset exported to {output_path}")
