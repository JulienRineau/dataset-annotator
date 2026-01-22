#!/usr/bin/env python3
"""
Main pipeline orchestration script.

This script runs the complete annotation pipeline:
1. Load dataset
2. Detect boundaries
3. Sample frames
4. Run VLM inference
5. Write annotations

Supports both single-GPU and multi-GPU (torchrun) execution.

Usage:
    # Single GPU
    python scripts/run_pipeline.py --config configs/default.yaml

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=8 scripts/run_pipeline.py --config configs/default.yaml

    # Process specific episode range
    python scripts/run_pipeline.py --config configs/default.yaml --start-episode 0 --end-episode 100
"""

import argparse
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.boundary_detector import BoundaryDetector
from annotator.config import PipelineConfig
from annotator.dataset import DatasetLoader, validate_dataset
from annotator.frame_sampler import FrameSampler, estimate_total_samples
from annotator.output_writer import AnnotationWriter, SegmentAnnotation, merge_checkpoint_files
from annotator.prompts import create_segment_label
from annotator.utils import create_progress_bar, format_duration, get_logger, setup_logging
from annotator.vlm_inference import create_inference_engine


def get_distributed_info():
    """Get distributed training info if running with torchrun."""
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return {
                "rank": dist.get_rank(),
                "world_size": dist.get_world_size(),
                "is_distributed": True,
            }
    except ImportError:
        pass
    except RuntimeError:
        pass

    return {
        "rank": 0,
        "world_size": 1,
        "is_distributed": False,
    }


def init_distributed():
    """Initialize distributed training if running with torchrun."""
    import os

    # Only attempt distributed init if RANK env var is set (torchrun sets this)
    if "RANK" not in os.environ:
        return False

    try:
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
            return True
    except ImportError:
        # torch.distributed not available
        return False
    except (RuntimeError, ValueError) as e:
        # Distributed init failed
        get_logger().debug(f"Distributed init failed: {e}")
        return False
    return False


def run_pipeline(
    config: PipelineConfig,
    start_episode: int | None = None,
    end_episode: int | None = None,
    use_mock_vlm: bool = False,
    dry_run: bool = False,
    skip_video: bool = False,
):
    """
    Run the annotation pipeline.

    Args:
        config: Pipeline configuration
        start_episode: Start episode index (optional, for distributed)
        end_episode: End episode index (optional, for distributed)
        use_mock_vlm: Use mock VLM for testing
        dry_run: Run without VLM inference (boundary detection only)
        skip_video: Skip video frame reading (for fast dry-runs)
    """
    # Initialize distributed if running with torchrun
    init_distributed()
    dist_info = get_distributed_info()

    # Setup logging
    log_suffix = f"_rank{dist_info['rank']}" if dist_info["is_distributed"] else ""
    setup_logging(
        level="INFO",
        log_file=Path(config.output.path) / f"pipeline{log_suffix}.log",
        use_rich=dist_info["rank"] == 0,
    )
    logger = get_logger()

    if dist_info["rank"] == 0:
        logger.info("=" * 60)
        logger.info("T-Shirt Folding Annotation Pipeline")
        logger.info("=" * 60)

    # Load and validate dataset
    dataset_path = Path(config.dataset.path)
    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        logger.error("Run: python scripts/setup_dataset.py --source /path/to/data")
        sys.exit(1)

    logger.info(f"Loading dataset from {dataset_path}")
    dataset = DatasetLoader(dataset_path, camera=config.dataset.camera)

    total_episodes = len(dataset)
    logger.info(f"Total episodes in dataset: {total_episodes}")

    # Calculate episode range for this worker
    if start_episode is None:
        if dist_info["is_distributed"]:
            # Distribute episodes across workers
            episodes_per_worker = total_episodes // dist_info["world_size"]
            start_episode = dist_info["rank"] * episodes_per_worker
            end_episode = start_episode + episodes_per_worker
            if dist_info["rank"] == dist_info["world_size"] - 1:
                end_episode = total_episodes  # Last worker takes remainder
        else:
            start_episode = 0
            end_episode = total_episodes

    logger.info(f"Processing episodes {start_episode} to {end_episode}")

    # Initialize components
    logger.info("Initializing boundary detector...")
    boundary_detector = BoundaryDetector(config.boundary)

    logger.info("Initializing frame sampler...")
    frame_sampler = FrameSampler(
        dataset_path,
        camera=config.dataset.camera,
        config=config.frame_sampling,
    )

    # Initialize VLM (or mock)
    if not dry_run:
        logger.info("Initializing VLM inference engine...")
        model_path = Path(config.model.path)
        if not model_path.exists() and not use_mock_vlm:
            logger.error(f"Model not found at {model_path}")
            logger.error("Run: python scripts/download_weights.py")
            sys.exit(1)

        vlm_engine = create_inference_engine(
            model_path=model_path,
            model_config=config.model,
            inference_config=config.inference,
            use_mock=use_mock_vlm,
        )

    # Initialize output writer
    output_path = Path(config.output.path)
    if dist_info["is_distributed"]:
        output_path = output_path / f"rank_{dist_info['rank']}"

    writer = AnnotationWriter(output_path, config.output)

    # Estimate work
    estimate = estimate_total_samples(
        end_episode - start_episode,
        avg_segments_per_episode=15,
        config=config.frame_sampling,
    )
    logger.info(f"Estimated segments: {estimate['estimated_total_segments']}")
    logger.info(f"Estimated VLM inferences: {estimate['estimated_total_samples']}")

    # Main processing loop
    start_time = time.time()
    total_segments = 0
    total_frames = 0

    with create_progress_bar("Processing episodes") as progress:
        task = progress.add_task(
            "[cyan]Processing",
            total=end_episode - start_episode,
        )

        for episode_idx in range(start_episode, end_episode):
            try:
                # Load episode
                episode = dataset.get_episode(episode_idx)

                # Detect boundaries
                segments = boundary_detector.detect(episode)
                total_segments += len(segments)

                # Sample frames (skip video reading if requested for fast dry-runs)
                if skip_video:
                    # Create minimal frame metadata without video decoding
                    sampled_frames = frame_sampler.sample_episode_metadata_only(episode, segments)
                else:
                    sampled_frames = frame_sampler.sample_episode(episode, segments)
                total_frames += len(sampled_frames)

                # Run VLM inference (unless dry run)
                if not dry_run and sampled_frames:
                    frame_annotations = vlm_engine.annotate_frames(sampled_frames)
                else:
                    # Create placeholder annotations for dry run
                    frame_annotations = [
                        {
                            "episode_idx": f.episode_idx,
                            "segment_idx": f.segment_idx,
                            "frame_idx": f.frame_idx,
                            "timestamp": f.timestamp,
                            "position_in_segment": f.position_in_segment,
                            "segment_start": f.segment.start_frame,
                            "segment_end": f.segment.end_frame,
                            "proprioception": f.proprioception,
                            "category": "UNKNOWN",
                            "description": "Dry run - no VLM inference",
                            "confidence": "low",
                        }
                        for f in sampled_frames
                    ]

                # Create segment annotations
                segment_annotations = []
                for seg_idx, segment in enumerate(segments):
                    seg_frame_anns = [
                        a for a in frame_annotations if a.get("segment_idx") == seg_idx
                    ]

                    seg_annotation = SegmentAnnotation.from_segment_and_annotations(
                        episode_index=episode_idx,
                        segment=segment,
                        segment_index=seg_idx,
                        frame_annotations=seg_frame_anns,
                    )
                    segment_annotations.append(seg_annotation)

                # Write annotations
                writer.add_annotations(segment_annotations)

                # Update progress
                progress.update(task, advance=1)

            except (FileNotFoundError, IOError) as e:
                logger.error(f"Episode {episode_idx}: File access error - {e}")
                continue
            except (ValueError, KeyError) as e:
                logger.error(f"Episode {episode_idx}: Data format error - {e}")
                continue
            except RuntimeError as e:
                # Catch CUDA/PyTorch errors
                error_str = str(e).lower()
                if "cuda" in error_str or "out of memory" in error_str:
                    logger.error(f"Episode {episode_idx}: GPU error - {e}")
                    # Attempt recovery
                    try:
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    continue
                raise  # Re-raise unexpected RuntimeErrors
            except Exception as e:
                # Log unexpected errors but still continue
                logger.error(f"Episode {episode_idx}: Unexpected error ({type(e).__name__}) - {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue

    # Flush remaining annotations
    writer.flush()

    # Finalize
    elapsed = time.time() - start_time
    episodes_processed = end_episode - start_episode

    logger.info("=" * 60)
    logger.info("Pipeline Complete")
    logger.info("=" * 60)
    logger.info(f"Episodes processed: {episodes_processed}")
    logger.info(f"Total segments: {total_segments}")
    logger.info(f"Total frames sampled: {total_frames}")
    logger.info(f"Elapsed time: {format_duration(elapsed)}")
    logger.info(f"Rate: {episodes_processed / elapsed:.2f} episodes/sec")
    logger.info(f"Output: {output_path}")

    # Print statistics
    stats = writer.get_statistics()
    if "label_distribution" in stats:
        logger.info("\nLabel distribution:")
        for label, count in sorted(
            stats["label_distribution"].items(), key=lambda x: -x[1]
        ):
            logger.info(f"  {label}: {count}")

    # Cleanup
    frame_sampler.close()

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Run the T-Shirt Folding Annotation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run with default config
    python scripts/run_pipeline.py --config configs/default.yaml

    # Run on specific episode range
    python scripts/run_pipeline.py --config configs/default.yaml \\
        --start-episode 0 --end-episode 100

    # Dry run (no VLM inference)
    python scripts/run_pipeline.py --config configs/default.yaml --dry-run

    # Use mock VLM for testing
    python scripts/run_pipeline.py --config configs/default.yaml --mock-vlm

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=8 scripts/run_pipeline.py --config configs/default.yaml
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to configuration file",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=None,
        help="Start episode index (default: auto for distributed)",
    )
    parser.add_argument(
        "--end-episode",
        type=int,
        default=None,
        help="End episode index (default: auto for distributed)",
    )
    parser.add_argument(
        "--mock-vlm",
        action="store_true",
        help="Use mock VLM for testing (no GPU required)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without VLM inference (boundary detection only)",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip video frame reading (for fast dry-runs, implies --dry-run)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output path from config",
    )

    args = parser.parse_args()

    # Load config
    if not args.config.exists():
        print(f"ERROR: Config file not found: {args.config}")
        sys.exit(1)

    config = PipelineConfig.from_yaml(args.config)

    # Override output path if specified
    if args.output:
        config.output.path = str(args.output)

    # --skip-video implies --dry-run
    dry_run = args.dry_run or args.skip_video

    # Run pipeline
    run_pipeline(
        config=config,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
        use_mock_vlm=args.mock_vlm,
        dry_run=dry_run,
        skip_video=args.skip_video,
    )


if __name__ == "__main__":
    main()
