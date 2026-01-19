#!/usr/bin/env python3
"""
Setup script to copy or symlink the source dataset.

Usage:
    python scripts/setup_dataset.py --source /path/to/data [--symlink]

The script will:
1. Validate source dataset exists and has expected structure
2. Create symlink or copy to data/ directory
3. Verify target dataset integrity
"""

import argparse
import json
import shutil
import sys
from pathlib import Path


def validate_source_dataset(source_path: Path) -> dict:
    """
    Validate that the source dataset has the expected LeRobot structure.

    Args:
        source_path: Path to source dataset

    Returns:
        Dictionary with validation results and dataset info
    """
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "info": {},
    }

    # Check source exists
    if not source_path.exists():
        results["errors"].append(f"Source path does not exist: {source_path}")
        results["valid"] = False
        return results

    # Check required directories
    required_dirs = ["meta", "data"]
    for dir_name in required_dirs:
        dir_path = source_path / dir_name
        if not dir_path.exists():
            results["errors"].append(f"Required directory missing: {dir_name}")
            results["valid"] = False

    # Check info.json
    info_path = source_path / "meta" / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
            results["info"] = info
            results["info"]["total_episodes"] = info.get("total_episodes", "unknown")
            results["info"]["total_frames"] = info.get("total_frames", "unknown")
    else:
        results["errors"].append("meta/info.json not found")
        results["valid"] = False

    # Check for data files
    data_dir = source_path / "data"
    if data_dir.exists():
        parquet_files = list(data_dir.rglob("*.parquet"))
        results["info"]["parquet_files"] = len(parquet_files)
        if len(parquet_files) == 0:
            results["errors"].append("No parquet files found in data/")
            results["valid"] = False
    else:
        results["info"]["parquet_files"] = 0

    # Check for videos (optional)
    videos_dir = source_path / "videos"
    if videos_dir.exists():
        video_files = list(videos_dir.rglob("*.mp4"))
        results["info"]["video_files"] = len(video_files)
    else:
        results["warnings"].append("videos/ directory not found")
        results["info"]["video_files"] = 0

    return results


def setup_symlink(source_path: Path, target_path: Path) -> None:
    """
    Create a symlink from target to source.

    Args:
        source_path: Source dataset path
        target_path: Target symlink path
    """
    # Remove existing symlink or directory
    if target_path.exists() or target_path.is_symlink():
        if target_path.is_symlink():
            target_path.unlink()
        else:
            print(f"WARNING: Target path exists and is not a symlink: {target_path}")
            response = input("Remove and replace? [y/N]: ")
            if response.lower() != "y":
                print("Aborting")
                sys.exit(1)
            shutil.rmtree(target_path)

    # Create parent directories
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Create symlink
    target_path.symlink_to(source_path.absolute())
    print(f"✓ Created symlink: {target_path} -> {source_path.absolute()}")


def setup_copy(source_path: Path, target_path: Path) -> None:
    """
    Copy dataset from source to target.

    Args:
        source_path: Source dataset path
        target_path: Target copy path
    """
    # Check if target exists
    if target_path.exists():
        print(f"WARNING: Target path exists: {target_path}")
        response = input("Remove and replace? [y/N]: ")
        if response.lower() != "y":
            print("Aborting")
            sys.exit(1)
        shutil.rmtree(target_path)

    # Create parent directories
    target_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Copying dataset from {source_path} to {target_path}...")
    print("This may take a while for large datasets...")

    # Use rsync if available for better progress
    import subprocess

    try:
        result = subprocess.run(
            [
                "rsync",
                "-av",
                "--progress",
                "--human-readable",
                str(source_path) + "/",
                str(target_path) + "/",
            ],
            check=True,
        )
        print(f"✓ Dataset copied successfully")
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fall back to shutil
        print("rsync not available, using Python copy (slower)...")
        shutil.copytree(source_path, target_path)
        print(f"✓ Dataset copied successfully")


def main():
    parser = argparse.ArgumentParser(
        description="Setup dataset for annotation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Create symlink (recommended for local development)
    python scripts/setup_dataset.py --source /path/to/human_folds_v30_256 --symlink

    # Copy dataset
    python scripts/setup_dataset.py --source /path/to/human_folds_v30_256

    # Validate only
    python scripts/setup_dataset.py --source /path/to/human_folds_v30_256 --validate-only
        """,
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to source dataset",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data/human_folds_v30_256"),
        help="Target path for dataset (default: data/human_folds_v30_256)",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Create symlink instead of copying",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate source dataset, don't setup",
    )

    args = parser.parse_args()

    print(f"Validating source dataset: {args.source}")
    print()

    # Validate source
    validation = validate_source_dataset(args.source)

    # Print validation results
    if validation["info"]:
        print("Dataset Information:")
        print(f"  Total episodes: {validation['info'].get('total_episodes', 'unknown')}")
        print(f"  Total frames: {validation['info'].get('total_frames', 'unknown')}")
        print(f"  Parquet files: {validation['info'].get('parquet_files', 0)}")
        print(f"  Video files: {validation['info'].get('video_files', 0)}")
        print()

    if validation["errors"]:
        print("Errors:")
        for error in validation["errors"]:
            print(f"  ✗ {error}")
        print()

    if validation["warnings"]:
        print("Warnings:")
        for warning in validation["warnings"]:
            print(f"  ⚠ {warning}")
        print()

    if not validation["valid"]:
        print("Dataset validation FAILED")
        sys.exit(1)

    print("Dataset validation PASSED")

    if args.validate_only:
        return

    print()

    # Setup dataset
    if args.symlink:
        setup_symlink(args.source, args.target)
    else:
        setup_copy(args.source, args.target)

    # Verify target
    print()
    print("Verifying target dataset...")
    target_validation = validate_source_dataset(args.target)

    if target_validation["valid"]:
        print("✓ Target dataset verified successfully")
    else:
        print("✗ Target dataset verification failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
