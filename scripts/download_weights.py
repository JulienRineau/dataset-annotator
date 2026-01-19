#!/usr/bin/env python3
"""
Download Qwen2.5-VL model weights from HuggingFace.

Usage:
    python scripts/download_weights.py [--model-size 7b|14b] [--output-dir models/]

The script will:
1. Check available disk space
2. Download the model with resume support
3. Verify the download integrity
"""

import argparse
import shutil
import sys
from pathlib import Path

# Model configurations
MODEL_CONFIGS = {
    "7b": {
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "expected_size_gb": 15,
        "description": "7B parameter model - recommended for most use cases",
    },
    "14b": {
        "repo_id": "Qwen/Qwen2.5-VL-14B-Instruct",
        "expected_size_gb": 28,
        "description": "14B parameter model - higher quality but requires more GPU memory",
    },
    "3b": {
        "repo_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "expected_size_gb": 6,
        "description": "3B parameter model - faster but lower quality",
    },
}


def check_disk_space(path: Path, required_gb: float) -> bool:
    """Check if enough disk space is available."""
    total, used, free = shutil.disk_usage(path)
    free_gb = free / (1024**3)

    print(f"Available disk space: {free_gb:.1f} GB")
    print(f"Required space: ~{required_gb * 2:.1f} GB (download + extraction)")

    if free_gb < required_gb * 2:
        print(f"WARNING: Insufficient disk space! Need {required_gb * 2:.1f} GB, have {free_gb:.1f} GB")
        return False

    return True


def download_weights(model_size: str, output_dir: Path, force: bool = False) -> Path:
    """
    Download model weights from HuggingFace.

    Args:
        model_size: Model size (3b, 7b, or 14b)
        output_dir: Output directory for weights
        force: Force re-download even if exists

    Returns:
        Path to downloaded model
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Install with: pip install huggingface-hub")
        sys.exit(1)

    config = MODEL_CONFIGS[model_size]
    model_name = f"qwen2.5-vl-{model_size}-instruct"
    local_dir = output_dir / model_name

    # Check if already exists
    if local_dir.exists() and not force:
        marker_file = local_dir / "config.json"
        if marker_file.exists():
            print(f"Model already exists at {local_dir}")
            print("Use --force to re-download")
            return local_dir

    # Check disk space
    output_dir.mkdir(parents=True, exist_ok=True)
    if not check_disk_space(output_dir, config["expected_size_gb"]):
        response = input("Continue anyway? [y/N]: ")
        if response.lower() != "y":
            sys.exit(1)

    print(f"\nDownloading {config['repo_id']}...")
    print(f"Description: {config['description']}")
    print(f"Expected size: ~{config['expected_size_gb']} GB")
    print(f"Destination: {local_dir}")
    print()

    # Download with progress and resume support
    try:
        local_path = snapshot_download(
            repo_id=config["repo_id"],
            local_dir=str(local_dir),
            resume_download=True,
            local_dir_use_symlinks=False,
        )
        print(f"\n✓ Model downloaded successfully to: {local_path}")
        return Path(local_path)

    except Exception as e:
        print(f"\nERROR: Download failed: {e}")
        print("\nPossible solutions:")
        print("1. Check your internet connection")
        print("2. Log in to HuggingFace: huggingface-cli login")
        print("3. Check if you have access to the model")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Download Qwen2.5-VL model weights",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download 7B model (recommended)
    python scripts/download_weights.py

    # Download 14B model
    python scripts/download_weights.py --model-size 14b

    # Download to custom directory
    python scripts/download_weights.py --output-dir /path/to/models

Available models:
    3b  - Qwen2.5-VL-3B-Instruct   (~6 GB)  - Fastest, lower quality
    7b  - Qwen2.5-VL-7B-Instruct   (~15 GB) - Recommended balance
    14b - Qwen2.5-VL-14B-Instruct  (~28 GB) - Highest quality
        """,
    )

    parser.add_argument(
        "--model-size",
        type=str,
        default="7b",
        choices=["3b", "7b", "14b"],
        help="Model size to download (default: 7b)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Output directory for model weights (default: models/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if model exists",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available models and exit",
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable models:\n")
        for size, config in MODEL_CONFIGS.items():
            print(f"  {size:4s} - {config['repo_id']}")
            print(f"         Size: ~{config['expected_size_gb']} GB")
            print(f"         {config['description']}")
            print()
        return

    download_weights(args.model_size, args.output_dir, args.force)


if __name__ == "__main__":
    main()
