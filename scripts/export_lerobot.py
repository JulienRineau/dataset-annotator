#!/usr/bin/env python3
"""
Export annotations to LeRobot-compatible format.

This script merges annotations with the original dataset to create
a new annotated dataset in LeRobot format.

Usage:
    python scripts/export_lerobot.py \\
        --annotations outputs/final/annotations.parquet \\
        --dataset data/human_folds_v30_256 \\
        --output outputs/annotated_dataset
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.output_writer import (
    export_to_lerobot_format,
    load_annotations,
    merge_checkpoint_files,
)
from annotator.utils import ensure_dir, get_logger, setup_logging


def create_frame_mapping(annotations_df: pd.DataFrame) -> dict:
    """
    Create a mapping from (episode_index, frame_index) to segment annotation.

    Args:
        annotations_df: DataFrame with segment annotations

    Returns:
        Dictionary mapping (episode_idx, frame_idx) -> annotation dict
    """
    mapping = {}

    for _, row in annotations_df.iterrows():
        episode_idx = row["episode_index"]
        start_frame = row["start_frame"]
        end_frame = row["end_frame"]
        segment_idx = row["segment_index"]
        primary_label = row["primary_label"]
        description = row.get("description", "")
        confidence = row.get("label_confidence", "medium")

        for frame_idx in range(start_frame, end_frame + 1):
            mapping[(episode_idx, frame_idx)] = {
                "segment_index": segment_idx,
                "segment_label": primary_label,
                "segment_description": description,
                "segment_confidence": confidence,
            }

    return mapping


def export_dataset(
    annotations_path: Path,
    dataset_path: Path,
    output_path: Path,
    include_videos: bool = True,
) -> None:
    """
    Export annotated dataset in LeRobot format.

    Args:
        annotations_path: Path to annotations file
        dataset_path: Path to original dataset
        output_path: Output directory
        include_videos: Whether to include video symlinks
    """
    setup_logging(level="INFO")
    logger = get_logger()

    # Load annotations
    logger.info(f"Loading annotations from {annotations_path}")
    annotations_df = load_annotations(annotations_path)
    logger.info(f"Loaded {len(annotations_df)} segment annotations")

    # Create frame mapping
    logger.info("Building frame-to-segment mapping...")
    frame_mapping = create_frame_mapping(annotations_df)
    logger.info(f"Mapped {len(frame_mapping)} frames")

    # Create output directory
    output_path = ensure_dir(output_path)
    output_data = ensure_dir(output_path / "data")

    # Process data files
    data_dir = dataset_path / "data"
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    logger.info("Processing data files...")
    files_processed = 0

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir() or not chunk_dir.name.startswith("chunk"):
            continue

        output_chunk = ensure_dir(output_data / chunk_dir.name)

        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            # Read original data
            df = pq.read_table(parquet_file).to_pandas()

            # Add annotation columns
            def get_annotation(row, field):
                key = (row["episode_index"], row["frame_index"])
                return frame_mapping.get(key, {}).get(field, None)

            df["segment_index"] = df.apply(
                lambda row: get_annotation(row, "segment_index"),
                axis=1,
            ).fillna(-1).astype(int)

            df["segment_label"] = df.apply(
                lambda row: get_annotation(row, "segment_label"),
                axis=1,
            ).fillna("UNKNOWN")

            df["segment_description"] = df.apply(
                lambda row: get_annotation(row, "segment_description"),
                axis=1,
            ).fillna("")

            df["segment_confidence"] = df.apply(
                lambda row: get_annotation(row, "segment_confidence"),
                axis=1,
            ).fillna("low")

            # Write annotated data
            output_file = output_chunk / parquet_file.name
            table = pa.Table.from_pandas(df)
            pq.write_table(table, output_file)

            files_processed += 1

    logger.info(f"Processed {files_processed} parquet files")

    # Copy metadata
    meta_dir = dataset_path / "meta"
    if meta_dir.exists():
        logger.info("Copying metadata...")
        output_meta = output_path / "meta"
        if output_meta.exists():
            shutil.rmtree(output_meta)
        shutil.copytree(meta_dir, output_meta)

        # Update info.json
        info_path = output_meta / "info.json"
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)

            info["annotation_columns"] = [
                "segment_index",
                "segment_label",
                "segment_description",
                "segment_confidence",
            ]
            info["annotation_source"] = str(annotations_path.absolute())
            info["annotation_stats"] = {
                "total_segments": len(annotations_df),
                "total_episodes": int(annotations_df["episode_index"].nunique()),
                "unique_labels": int(annotations_df["primary_label"].nunique()),
            }

            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)

    # Handle videos
    videos_dir = dataset_path / "videos"
    output_videos = output_path / "videos"

    if videos_dir.exists():
        if include_videos:
            logger.info("Creating video symlinks...")
            if output_videos.exists():
                if output_videos.is_symlink():
                    output_videos.unlink()
                else:
                    shutil.rmtree(output_videos)
            output_videos.symlink_to(videos_dir.absolute())
        else:
            logger.info("Skipping videos (use --include-videos to include)")

    # Save segment-level annotations separately
    segments_path = output_path / "segment_annotations.parquet"
    annotations_df.to_parquet(segments_path)
    logger.info(f"Saved segment annotations to {segments_path}")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Export Complete")
    logger.info("=" * 60)
    logger.info(f"Output directory: {output_path}")
    logger.info(f"Data files: {files_processed}")
    logger.info(f"Segments: {len(annotations_df)}")
    logger.info(f"Frames annotated: {len(frame_mapping)}")

    # Print label distribution
    label_dist = annotations_df["primary_label"].value_counts()
    logger.info("\nLabel distribution:")
    for label, count in label_dist.head(10).items():
        logger.info(f"  {label}: {count}")


def main():
    parser = argparse.ArgumentParser(
        description="Export annotations to LeRobot format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic export
    python scripts/export_lerobot.py \\
        --annotations outputs/annotations/merged.parquet \\
        --dataset data/human_folds_v30_256 \\
        --output outputs/annotated_dataset

    # Export from checkpoint directory
    python scripts/export_lerobot.py \\
        --annotations outputs/annotations/ \\
        --dataset data/human_folds_v30_256 \\
        --output outputs/annotated_dataset \\
        --merge-checkpoints

    # Without video symlinks (saves space)
    python scripts/export_lerobot.py \\
        --annotations outputs/annotations/merged.parquet \\
        --dataset data/human_folds_v30_256 \\
        --output outputs/annotated_dataset \\
        --no-videos
        """,
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to annotations (parquet file or checkpoint directory)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to original LeRobot dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for annotated dataset",
    )
    parser.add_argument(
        "--merge-checkpoints",
        action="store_true",
        help="Merge checkpoint files before export",
    )
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="Don't include video symlinks in output",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.dataset.exists():
        print(f"ERROR: Dataset not found: {args.dataset}")
        sys.exit(1)

    # Handle annotations path
    annotations_path = args.annotations
    if annotations_path.is_dir():
        if args.merge_checkpoints:
            merged_path = annotations_path / "merged_annotations.parquet"
            print(f"Merging checkpoints to {merged_path}...")
            merge_checkpoint_files(annotations_path, merged_path)
            annotations_path = merged_path
        else:
            # Look for existing merged file or first parquet
            merged = annotations_path / "merged_annotations.parquet"
            if merged.exists():
                annotations_path = merged
            else:
                parquet_files = sorted(annotations_path.glob("*.parquet"))
                if parquet_files:
                    annotations_path = parquet_files[0]
                    print(f"Using first checkpoint: {annotations_path}")
                else:
                    print(f"ERROR: No parquet files found in {annotations_path}")
                    sys.exit(1)

    if not annotations_path.exists():
        print(f"ERROR: Annotations not found: {annotations_path}")
        sys.exit(1)

    # Run export
    export_dataset(
        annotations_path=annotations_path,
        dataset_path=args.dataset,
        output_path=args.output,
        include_videos=not args.no_videos,
    )


if __name__ == "__main__":
    main()
