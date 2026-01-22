#!/usr/bin/env python3
"""
Zero-shot vocabulary discovery for t-shirt folding actions.

This script runs the VLM in zero-shot mode to discover what actions
naturally appear in the dataset, before defining a fixed taxonomy.

Usage:
    python scripts/run_zero_shot_discovery.py --episodes 50
    python scripts/run_zero_shot_discovery.py --episodes 100 --analyze-only
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.boundary_detector import BoundaryDetector
from annotator.config import PipelineConfig
from annotator.dataset import DatasetLoader
from annotator.frame_sampler import FrameSampler
from annotator.utils import get_logger, setup_logging
from annotator.vlm_inference import create_inference_engine


def run_discovery(
    config: PipelineConfig,
    num_episodes: int = 50,
    output_dir: Path = Path("outputs/zero_shot_discovery"),
):
    """
    Run zero-shot discovery on a sample of episodes.

    Args:
        config: Pipeline configuration
        num_episodes: Number of episodes to process
        output_dir: Directory to save results
    """
    setup_logging(level="INFO", use_rich=True)
    logger = get_logger()

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Zero-Shot Vocabulary Discovery")
    logger.info("=" * 60)

    # Load dataset
    dataset_path = Path(config.dataset.path)
    logger.info(f"Loading dataset from {dataset_path}")
    dataset = DatasetLoader(dataset_path, camera=config.dataset.camera)
    logger.info(f"Total episodes: {len(dataset)}")

    # Initialize components
    logger.info("Initializing boundary detector...")
    boundary_detector = BoundaryDetector(config.boundary)

    logger.info("Initializing frame sampler...")
    frame_sampler = FrameSampler(
        dataset_path,
        camera=config.dataset.camera,
        config=config.frame_sampling,
    )

    logger.info("Initializing VLM inference engine...")
    vlm_engine = create_inference_engine(
        model_path=Path(config.model.path),
        model_config=config.model,
        inference_config=config.inference,
    )

    # Process episodes
    all_annotations = []
    episodes_to_process = min(num_episodes, len(dataset))

    logger.info(f"Processing {episodes_to_process} episodes...")

    for ep_idx in range(episodes_to_process):
        logger.info(f"Episode {ep_idx + 1}/{episodes_to_process}")

        try:
            # Load episode
            episode = dataset.get_episode(ep_idx)

            # Detect boundaries
            segments = boundary_detector.detect(episode)
            logger.info(f"  Detected {len(segments)} segments")

            # Sample frames
            sampled_frames = frame_sampler.sample_episode(episode, segments)
            logger.info(f"  Sampled {len(sampled_frames)} frames")

            if not sampled_frames:
                continue

            # Run VLM inference
            annotations = vlm_engine.annotate_frames(sampled_frames)

            # Add episode context
            for ann in annotations:
                ann["episode_idx"] = ep_idx
                ann["episode_duration"] = episode.timestamps[-1] - episode.timestamps[0]

            all_annotations.extend(annotations)

            # Save checkpoint every 10 episodes
            if (ep_idx + 1) % 10 == 0:
                checkpoint_path = output_dir / f"checkpoint_ep{ep_idx + 1}.jsonl"
                with open(checkpoint_path, "w") as f:
                    for ann in all_annotations:
                        f.write(json.dumps(ann, default=str) + "\n")
                logger.info(f"  Checkpoint saved: {checkpoint_path}")

        except Exception as e:
            logger.error(f"  Error processing episode {ep_idx}: {e}")
            continue

    # Save final results
    final_path = output_dir / "all_annotations.jsonl"
    with open(final_path, "w") as f:
        for ann in all_annotations:
            f.write(json.dumps(ann, default=str) + "\n")

    logger.info(f"Saved {len(all_annotations)} annotations to {final_path}")

    # Cleanup
    frame_sampler.close()

    return all_annotations


def analyze_annotations(annotations: list[dict], output_dir: Path):
    """
    Analyze zero-shot annotations to extract vocabulary patterns.

    Args:
        annotations: List of annotation dictionaries
        output_dir: Directory to save analysis
    """
    logger = get_logger()

    logger.info("=" * 60)
    logger.info("Analyzing Discovered Vocabulary")
    logger.info("=" * 60)

    # Extract descriptions
    descriptions = [a.get("description", "") for a in annotations if a.get("description")]

    logger.info(f"Total annotations: {len(annotations)}")
    logger.info(f"Annotations with descriptions: {len(descriptions)}")

    # Count action types detected
    action_types = Counter(a.get("action_type", "unknown") for a in annotations)
    logger.info("\nAction Types Detected:")
    for action, count in action_types.most_common():
        logger.info(f"  {action}: {count} ({100*count/len(annotations):.1f}%)")

    # Count shirt regions
    regions = Counter(a.get("shirt_region", "unknown") for a in annotations)
    logger.info("\nShirt Regions Mentioned:")
    for region, count in regions.most_common():
        logger.info(f"  {region}: {count} ({100*count/len(annotations):.1f}%)")

    # Count hands involved
    hands_patterns = Counter()
    for a in annotations:
        hands = tuple(sorted(a.get("hands_involved", [])))
        hands_patterns[hands] += 1

    logger.info("\nHands Involved Patterns:")
    for hands, count in hands_patterns.most_common():
        hands_str = ", ".join(hands) if hands else "none"
        logger.info(f"  {hands_str}: {count} ({100*count/len(annotations):.1f}%)")

    # Extract common words/phrases from descriptions
    word_counts = Counter()
    for desc in descriptions:
        words = desc.lower().split()
        for word in words:
            # Filter out common words
            if len(word) > 3 and word not in {"the", "and", "with", "from", "this", "that", "being"}:
                word_counts[word] += 1

    logger.info("\nMost Common Words in Descriptions:")
    for word, count in word_counts.most_common(30):
        logger.info(f"  {word}: {count}")

    # Sample descriptions for manual review
    logger.info("\n" + "=" * 60)
    logger.info("Sample Descriptions (for manual review):")
    logger.info("=" * 60)

    import random
    sample = random.sample(descriptions, min(20, len(descriptions)))
    for i, desc in enumerate(sample, 1):
        logger.info(f"{i}. {desc}")

    # Save analysis
    analysis = {
        "total_annotations": len(annotations),
        "action_types": dict(action_types),
        "shirt_regions": dict(regions),
        "hands_patterns": {str(k): v for k, v in hands_patterns.items()},
        "common_words": dict(word_counts.most_common(50)),
        "sample_descriptions": sample,
    }

    analysis_path = output_dir / "vocabulary_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)

    logger.info(f"\nAnalysis saved to {analysis_path}")

    # Generate suggested taxonomy
    logger.info("\n" + "=" * 60)
    logger.info("Suggested Taxonomy (based on patterns):")
    logger.info("=" * 60)

    # Combine action types and regions into categories
    suggested_categories = set()

    for action in action_types.keys():
        if action != "unknown":
            for region in regions.keys():
                if region != "unknown" and action in ["grasp", "fold"]:
                    suggested_categories.add(f"{action.upper()}_{region.upper()}")
            if action not in ["grasp"]:
                suggested_categories.add(action.upper())

    # Add bimanual if both hands common
    if ("left", "right") in hands_patterns:
        suggested_categories.add("BIMANUAL_MANIPULATION")

    logger.info("Suggested categories:")
    for cat in sorted(suggested_categories):
        logger.info(f"  - {cat}")

    return analysis


def load_annotations(output_dir: Path) -> list[dict]:
    """Load annotations from JSONL file."""
    annotations = []
    jsonl_path = output_dir / "all_annotations.jsonl"

    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                annotations.append(json.loads(line))

    return annotations


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot vocabulary discovery for t-shirt folding"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/zero_shot_discovery.yaml"),
        help="Path to configuration file",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of episodes to process",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/zero_shot_discovery"),
        help="Output directory",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Only run analysis on existing annotations",
    )

    args = parser.parse_args()

    setup_logging(level="INFO", use_rich=True)

    if args.analyze_only:
        # Load existing annotations and analyze
        annotations = load_annotations(args.output)
        if not annotations:
            print(f"No annotations found in {args.output}")
            sys.exit(1)
        analyze_annotations(annotations, args.output)
    else:
        # Run full discovery
        config = PipelineConfig.from_yaml(args.config)
        config.output.path = str(args.output)

        annotations = run_discovery(
            config=config,
            num_episodes=args.episodes,
            output_dir=args.output,
        )

        if annotations:
            analyze_annotations(annotations, args.output)


if __name__ == "__main__":
    main()
