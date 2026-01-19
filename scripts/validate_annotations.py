#!/usr/bin/env python3
"""
Validate annotation quality and generate quality report.

Usage:
    python scripts/validate_annotations.py --annotations outputs/annotations/

The script performs:
1. Coverage validation (all frames covered by segments)
2. Label distribution analysis
3. Segment duration analysis
4. Confidence level analysis
5. Temporal consistency checks
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.output_writer import load_annotations, merge_checkpoint_files
from annotator.prompts import ACTION_CATEGORIES


def validate_coverage(annotations_df: pd.DataFrame) -> dict:
    """
    Validate that all episodes have complete segment coverage.

    Returns:
        Dictionary with coverage validation results
    """
    results = {
        "passed": True,
        "gaps": [],
        "overlaps": [],
        "episodes_checked": 0,
    }

    for episode_idx in annotations_df["episode_index"].unique():
        episode_df = annotations_df[annotations_df["episode_index"] == episode_idx]
        episode_df = episode_df.sort_values("start_frame")

        results["episodes_checked"] += 1

        prev_end = 0
        for _, row in episode_df.iterrows():
            start = row["start_frame"]
            end = row["end_frame"]

            # Check for gap
            if start > prev_end + 1:
                results["gaps"].append({
                    "episode": episode_idx,
                    "gap_start": prev_end,
                    "gap_end": start,
                    "gap_frames": start - prev_end - 1,
                })
                results["passed"] = False

            # Check for overlap
            if start < prev_end:
                results["overlaps"].append({
                    "episode": episode_idx,
                    "overlap_start": start,
                    "overlap_end": prev_end,
                    "overlap_frames": prev_end - start,
                })
                results["passed"] = False

            prev_end = end

    results["gap_count"] = len(results["gaps"])
    results["overlap_count"] = len(results["overlaps"])

    return results


def validate_label_distribution(annotations_df: pd.DataFrame) -> dict:
    """
    Validate label distribution isn't degenerate.

    Returns:
        Dictionary with label distribution analysis
    """
    label_counts = annotations_df["primary_label"].value_counts()
    total = len(annotations_df)

    results = {
        "passed": True,
        "distribution": label_counts.to_dict(),
        "total_segments": total,
        "unique_labels": len(label_counts),
        "warnings": [],
    }

    # Check for dominant label
    max_pct = label_counts.iloc[0] / total if total > 0 else 0
    results["max_label_percentage"] = max_pct

    if max_pct > 0.5:
        results["warnings"].append(
            f"Label '{label_counts.index[0]}' dominates with {max_pct:.1%} of segments"
        )
        results["passed"] = False

    # Check for missing expected categories
    expected_categories = set(ACTION_CATEGORIES)
    found_categories = set(label_counts.index)
    missing = expected_categories - found_categories

    if missing:
        results["warnings"].append(
            f"Missing categories: {missing}"
        )

    # Check for unknown categories
    unknown = found_categories - expected_categories - {"UNKNOWN", "CUSTOM"}
    if unknown:
        results["warnings"].append(
            f"Unknown categories found: {unknown}"
        )

    return results


def validate_segment_durations(annotations_df: pd.DataFrame) -> dict:
    """
    Validate segment durations are reasonable.

    Returns:
        Dictionary with duration analysis
    """
    durations = annotations_df["duration"].values

    results = {
        "passed": True,
        "mean_duration": float(np.mean(durations)),
        "std_duration": float(np.std(durations)),
        "min_duration": float(np.min(durations)),
        "max_duration": float(np.max(durations)),
        "median_duration": float(np.median(durations)),
        "warnings": [],
    }

    # Check for very short segments
    very_short = (durations < 0.3).sum()
    if very_short > 0:
        pct = very_short / len(durations)
        results["very_short_segments"] = int(very_short)
        if pct > 0.1:
            results["warnings"].append(
                f"{pct:.1%} of segments are very short (<0.3s)"
            )

    # Check for very long segments
    very_long = (durations > 5.0).sum()
    if very_long > 0:
        pct = very_long / len(durations)
        results["very_long_segments"] = int(very_long)
        if pct > 0.1:
            results["warnings"].append(
                f"{pct:.1%} of segments are very long (>5s)"
            )
            results["passed"] = False

    return results


def validate_confidence_levels(annotations_df: pd.DataFrame) -> dict:
    """
    Validate confidence levels aren't all low.

    Returns:
        Dictionary with confidence analysis
    """
    confidence_counts = annotations_df["label_confidence"].value_counts()
    total = len(annotations_df)

    results = {
        "passed": True,
        "distribution": confidence_counts.to_dict(),
        "warnings": [],
    }

    # Calculate percentages
    for conf in ["high", "medium", "low"]:
        count = confidence_counts.get(conf, 0)
        results[f"{conf}_percentage"] = count / total if total > 0 else 0

    # Check for too many low confidence
    low_pct = results.get("low_percentage", 0)
    if low_pct > 0.5:
        results["warnings"].append(
            f"{low_pct:.1%} of annotations have low confidence"
        )
        results["passed"] = False

    return results


def validate_temporal_consistency(annotations_df: pd.DataFrame) -> dict:
    """
    Check for temporal consistency within episodes.

    Returns:
        Dictionary with temporal consistency analysis
    """
    results = {
        "passed": True,
        "inconsistencies": [],
        "warnings": [],
    }

    # Check for rapid label switching
    rapid_switches = 0

    for episode_idx in annotations_df["episode_index"].unique():
        episode_df = annotations_df[annotations_df["episode_index"] == episode_idx]
        episode_df = episode_df.sort_values("start_frame")

        labels = episode_df["primary_label"].tolist()

        # Count switches
        for i in range(1, len(labels) - 1):
            # A-B-A pattern in quick succession
            if labels[i - 1] == labels[i + 1] and labels[i] != labels[i - 1]:
                durations = episode_df["duration"].tolist()
                if durations[i] < 0.5:  # Very short middle segment
                    rapid_switches += 1

    results["rapid_switches"] = rapid_switches
    if rapid_switches > len(annotations_df) * 0.05:
        results["warnings"].append(
            f"Found {rapid_switches} rapid label switches (A-B-A patterns)"
        )

    return results


def generate_report(annotations_df: pd.DataFrame) -> dict:
    """
    Generate a complete validation report.

    Returns:
        Dictionary with full validation report
    """
    report = {
        "summary": {
            "total_segments": len(annotations_df),
            "total_episodes": annotations_df["episode_index"].nunique(),
            "passed": True,
        },
        "coverage": validate_coverage(annotations_df),
        "label_distribution": validate_label_distribution(annotations_df),
        "segment_durations": validate_segment_durations(annotations_df),
        "confidence_levels": validate_confidence_levels(annotations_df),
        "temporal_consistency": validate_temporal_consistency(annotations_df),
    }

    # Aggregate pass/fail
    all_passed = all([
        report["coverage"]["passed"],
        report["label_distribution"]["passed"],
        report["segment_durations"]["passed"],
        report["confidence_levels"]["passed"],
        report["temporal_consistency"]["passed"],
    ])
    report["summary"]["passed"] = all_passed

    # Collect all warnings
    all_warnings = []
    for section in ["coverage", "label_distribution", "segment_durations",
                    "confidence_levels", "temporal_consistency"]:
        all_warnings.extend(report[section].get("warnings", []))
    report["summary"]["warnings"] = all_warnings

    return report


def print_report(report: dict) -> None:
    """Print formatted validation report."""
    print("\n" + "=" * 60)
    print("ANNOTATION VALIDATION REPORT")
    print("=" * 60)

    summary = report["summary"]
    print(f"\nTotal Segments: {summary['total_segments']}")
    print(f"Total Episodes: {summary['total_episodes']}")
    print(f"Overall Status: {'✓ PASSED' if summary['passed'] else '✗ FAILED'}")

    if summary["warnings"]:
        print(f"\nWarnings ({len(summary['warnings'])}):")
        for warning in summary["warnings"]:
            print(f"  ⚠ {warning}")

    # Coverage
    print("\n--- Coverage Analysis ---")
    coverage = report["coverage"]
    print(f"Episodes Checked: {coverage['episodes_checked']}")
    print(f"Gaps Found: {coverage['gap_count']}")
    print(f"Overlaps Found: {coverage['overlap_count']}")
    print(f"Status: {'✓ PASSED' if coverage['passed'] else '✗ FAILED'}")

    # Label Distribution
    print("\n--- Label Distribution ---")
    label_dist = report["label_distribution"]
    print(f"Unique Labels: {label_dist['unique_labels']}")
    print(f"Max Label Percentage: {label_dist['max_label_percentage']:.1%}")
    print("\nTop 10 Labels:")
    sorted_dist = sorted(label_dist["distribution"].items(), key=lambda x: -x[1])[:10]
    for label, count in sorted_dist:
        pct = count / label_dist["total_segments"]
        print(f"  {label}: {count} ({pct:.1%})")

    # Segment Durations
    print("\n--- Segment Duration Analysis ---")
    durations = report["segment_durations"]
    print(f"Mean Duration: {durations['mean_duration']:.2f}s")
    print(f"Std Duration: {durations['std_duration']:.2f}s")
    print(f"Min Duration: {durations['min_duration']:.2f}s")
    print(f"Max Duration: {durations['max_duration']:.2f}s")

    # Confidence Levels
    print("\n--- Confidence Analysis ---")
    confidence = report["confidence_levels"]
    for level in ["high", "medium", "low"]:
        pct = confidence.get(f"{level}_percentage", 0)
        print(f"  {level.capitalize()}: {pct:.1%}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Validate annotation quality",
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to annotations (parquet file or directory with checkpoints)",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Optional path to save JSON report",
    )
    parser.add_argument(
        "--merge-checkpoints",
        action="store_true",
        help="Merge checkpoint files before validation",
    )

    args = parser.parse_args()

    # Load annotations
    if args.annotations.is_dir():
        if args.merge_checkpoints:
            merged_path = args.annotations / "merged_annotations.parquet"
            print(f"Merging checkpoints to {merged_path}...")
            merge_checkpoint_files(args.annotations, merged_path)
            annotations_df = load_annotations(merged_path)
        else:
            # Load all parquet files
            parquet_files = list(args.annotations.glob("*.parquet"))
            if not parquet_files:
                print(f"ERROR: No parquet files found in {args.annotations}")
                sys.exit(1)

            dfs = [load_annotations(f) for f in parquet_files]
            annotations_df = pd.concat(dfs, ignore_index=True)
    else:
        annotations_df = load_annotations(args.annotations)

    print(f"Loaded {len(annotations_df)} annotations")

    # Generate and print report
    report = generate_report(annotations_df)
    print_report(report)

    # Save report if requested
    if args.output_report:
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(args.output_report, "w") as f:
            json.dump(report, f, indent=2, default=convert_numpy)
        print(f"\nReport saved to {args.output_report}")

    # Exit with appropriate code
    sys.exit(0 if report["summary"]["passed"] else 1)


if __name__ == "__main__":
    main()
