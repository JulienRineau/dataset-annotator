#!/usr/bin/env python3
"""
Profile pipeline performance to identify bottlenecks.

This script times each component separately to understand where
time is being spent in the annotation pipeline.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.dataset import DatasetLoader
from annotator.boundary_detector import BoundaryDetector
from annotator.frame_sampler import FrameSampler
from annotator.config import BoundaryConfig, FrameSamplingConfig


def profile_episode(loader, detector, sampler, episode_idx: int, full_video: bool = False) -> dict:
    """Profile a single episode and return timing breakdown."""
    results = {"episode_idx": episode_idx}

    # Time episode loading
    t0 = time.perf_counter()
    episode = loader.get_episode(episode_idx)
    results["load_time"] = time.perf_counter() - t0
    results["num_frames"] = episode.num_frames
    results["duration"] = episode.timestamps[-1] - episode.timestamps[0]

    # Time boundary detection
    t0 = time.perf_counter()
    segments = detector.detect(episode)
    results["detect_time"] = time.perf_counter() - t0
    results["num_segments"] = len(segments)

    # Time metadata-only sampling (no video)
    t0 = time.perf_counter()
    frames_meta = sampler.sample_episode_metadata_only(episode, segments)
    results["sample_meta_time"] = time.perf_counter() - t0
    results["num_sample_frames"] = len(frames_meta)

    # Time full batch video sampling (optimized single pass)
    if full_video:
        t0 = time.perf_counter()
        frames_video = sampler.sample_episode(episode, segments)
        results["sample_video_batch_time"] = time.perf_counter() - t0
        results["video_frames_read"] = len(frames_video)
    else:
        results["sample_video_batch_time"] = 0
        results["video_frames_read"] = 0

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Profile pipeline performance")
    parser.add_argument("--dataset", default="human_10h", help="Dataset path")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to profile")
    parser.add_argument("--camera", default="cam_ego", help="Camera to use")
    parser.add_argument("--full-video", action="store_true", help="Profile full video decode (batch)")
    args = parser.parse_args()

    print(f"Profiling pipeline performance")
    print(f"Dataset: {args.dataset}")
    print(f"Episodes: {args.episodes}")
    print(f"Full video: {args.full_video}")
    print("=" * 60)

    # Initialize components
    loader = DatasetLoader(args.dataset, camera=args.camera)
    detector = BoundaryDetector(BoundaryConfig())
    sampler = FrameSampler(args.dataset, camera=args.camera, config=FrameSamplingConfig())

    print(f"Total episodes in dataset: {len(loader)}")
    print()

    # Profile multiple episodes
    all_results = []
    for i in range(min(args.episodes, len(loader))):
        print(f"Profiling episode {i}...")
        results = profile_episode(loader, detector, sampler, i, full_video=args.full_video)
        all_results.append(results)

        print(f"  Episode duration: {results['duration']:.2f}s ({results['num_frames']} frames)")
        print(f"  Load time: {results['load_time']*1000:.1f}ms")
        print(f"  Boundary detection: {results['detect_time']*1000:.1f}ms → {results['num_segments']} segments")
        print(f"  Metadata sampling: {results['sample_meta_time']*1000:.1f}ms → {results['num_sample_frames']} frames")
        if results['sample_video_batch_time'] > 0:
            print(f"  Video batch decode: {results['sample_video_batch_time']*1000:.1f}ms → {results['video_frames_read']} frames")
        print()

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    avg_load = sum(r['load_time'] for r in all_results) / len(all_results)
    avg_detect = sum(r['detect_time'] for r in all_results) / len(all_results)
    avg_meta = sum(r['sample_meta_time'] for r in all_results) / len(all_results)
    avg_video_batch = sum(r['sample_video_batch_time'] for r in all_results) / len(all_results)
    avg_segments = sum(r['num_segments'] for r in all_results) / len(all_results)
    avg_frames = sum(r['num_sample_frames'] for r in all_results) / len(all_results)

    print(f"Average per episode:")
    print(f"  Load: {avg_load*1000:.1f}ms")
    print(f"  Boundary detection: {avg_detect*1000:.1f}ms")
    print(f"  Metadata sampling: {avg_meta*1000:.1f}ms")
    print(f"  Segments: {avg_segments:.1f}")
    print(f"  Frames to sample: {avg_frames:.1f}")

    if avg_video_batch > 0:
        print(f"  Video batch decode: {avg_video_batch*1000:.1f}ms")
        total_with_video = avg_load + avg_detect + avg_video_batch
        total_no_video = avg_load + avg_detect + avg_meta
        print()
        print(f"Total time with video: {total_with_video*1000:.1f}ms/episode")
        print(f"Total time no video: {total_no_video*1000:.1f}ms/episode")
        print(f"Throughput with video: {1/total_with_video:.1f} episodes/sec")

    # Cleanup
    sampler.close()


if __name__ == "__main__":
    main()
