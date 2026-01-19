"""
Proprioception-based boundary detection for action segmentation.

This module detects action boundaries (segment transitions) from robot proprioception
data including gripper states and fingertip poses. The algorithm combines:
1. Gripper state change detection (open/close transitions)
2. Motion changepoint detection using jerk analysis
3. Duration-based constraints (min/max segment length)
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .config import BoundaryConfig
from .dataset import Episode
from .utils import angular_difference, get_logger


@dataclass
class Segment:
    """Represents a detected action segment."""

    start_frame: int
    end_frame: int
    start_timestamp: float
    end_timestamp: float
    boundary_type: Literal["gripper", "motion", "forced_split", "episode_boundary"]
    boundary_sources: list[str]  # Which detection methods triggered this boundary

    @property
    def duration(self) -> float:
        """Segment duration in seconds."""
        return self.end_timestamp - self.start_timestamp

    @property
    def num_frames(self) -> int:
        """Number of frames in segment."""
        return self.end_frame - self.start_frame

    def __repr__(self) -> str:
        return (
            f"Segment(frames=[{self.start_frame}, {self.end_frame}], "
            f"duration={self.duration:.2f}s, type={self.boundary_type})"
        )


class BoundaryDetector:
    """
    Detect action boundaries from proprioception data.

    The detector uses a multi-signal approach:
    1. Gripper state changes (binary open/closed with hysteresis)
    2. Motion jerk peaks (high-frequency motion changes)
    3. Duration constraints (enforce min/max segment lengths)

    Example:
        detector = BoundaryDetector(BoundaryConfig())
        segments = detector.detect(episode)
    """

    def __init__(self, config: BoundaryConfig):
        """
        Initialize the boundary detector.

        Args:
            config: Boundary detection configuration
        """
        self.config = config
        self.logger = get_logger()

    def detect(self, episode: Episode) -> list[Segment]:
        """
        Detect segment boundaries for an episode.

        Args:
            episode: Episode with proprioception data

        Returns:
            List of Segment objects representing detected action segments
        """
        if episode.num_frames < 2:
            self.logger.warning(f"Episode {episode.episode_index} has too few frames")
            return [
                Segment(
                    start_frame=0,
                    end_frame=episode.num_frames,
                    start_timestamp=episode.timestamps[0] if len(episode.timestamps) > 0 else 0,
                    end_timestamp=episode.timestamps[-1] if len(episode.timestamps) > 0 else 0,
                    boundary_type="episode_boundary",
                    boundary_sources=["episode_boundary"],
                )
            ]

        # Step 1: Detect gripper state changes
        gripper_boundaries = self._detect_gripper_changes(episode)

        # Step 2: Detect motion changepoints
        motion_boundaries = self._detect_motion_changepoints(episode)

        # Step 3: Merge all boundaries
        all_boundaries = self._merge_boundaries(
            gripper_boundaries, motion_boundaries, episode
        )

        # Step 4: Apply duration constraints and create segments
        segments = self._apply_duration_constraints(all_boundaries, episode)

        return segments

    def _detect_gripper_changes(self, episode: Episode) -> list[dict]:
        """
        Detect frames where gripper state changes (open<->closed).

        Uses hysteresis to avoid flickering:
        - Open: width > gripper_open_threshold
        - Closed: width < gripper_close_threshold
        - In between: maintain previous state

        Args:
            episode: Episode with gripper width data

        Returns:
            List of boundary dicts with frame index and metadata
        """
        boundaries = []
        timestamps = episode.timestamps

        for hand_idx, hand_name in enumerate(["left", "right"]):
            widths = episode.gripper_widths[:, hand_idx]

            # Determine state at each frame with hysteresis
            states = np.zeros(len(widths), dtype=int)  # 0=unknown, 1=open, -1=closed
            current_state = 0

            # Initialize state from first frame
            if widths[0] > self.config.gripper_open_threshold:
                current_state = 1
            elif widths[0] < self.config.gripper_close_threshold:
                current_state = -1

            for i, w in enumerate(widths):
                if w > self.config.gripper_open_threshold:
                    current_state = 1  # Open
                elif w < self.config.gripper_close_threshold:
                    current_state = -1  # Closed
                states[i] = current_state

            # Find state transitions
            state_diff = np.diff(states)
            change_indices = np.where(state_diff != 0)[0] + 1

            # Apply cooldown (minimum time between changes)
            filtered_indices = []
            last_time = -np.inf

            for idx in change_indices:
                if timestamps[idx] - last_time > self.config.gripper_change_cooldown:
                    filtered_indices.append(idx)
                    last_time = timestamps[idx]

                    # Determine transition type
                    if state_diff[idx - 1] > 0:
                        transition = "close_to_open"
                    else:
                        transition = "open_to_close"

                    boundaries.append({
                        "frame": idx,
                        "source": "gripper",
                        "hand": hand_name,
                        "transition": transition,
                        "confidence": 1.0,
                    })

        return boundaries

    def _detect_motion_changepoints(self, episode: Episode) -> list[dict]:
        """
        Detect motion boundaries using jerk-based changepoint detection.

        Algorithm:
        1. Compute position derivatives (velocity, acceleration, jerk)
        2. Smooth derivatives with Gaussian filter
        3. Find peaks in jerk magnitude

        Args:
            episode: Episode with fingertip pose data

        Returns:
            List of boundary dicts with frame index and metadata
        """
        boundaries = []
        timestamps = episode.timestamps

        # Compute dt for derivatives (avoid division by zero)
        dt = np.diff(timestamps)
        dt = np.maximum(dt, 1e-6)

        for hand_name, hand_poses in [
            ("left", episode.left_fingertip_poses),
            ("right", episode.right_fingertip_poses),
        ]:
            # Extract position (first 3 components)
            positions = hand_poses[:, :3]

            if len(positions) < 4:
                continue

            # Compute velocity
            velocity = np.diff(positions, axis=0) / dt[:, None]
            velocity = gaussian_filter1d(velocity, self.config.smoothing_sigma, axis=0)

            if len(velocity) < 3:
                continue

            # Compute acceleration
            dt_vel = dt[:-1]
            acceleration = np.diff(velocity, axis=0) / dt_vel[:, None]
            acceleration = gaussian_filter1d(acceleration, self.config.smoothing_sigma, axis=0)

            if len(acceleration) < 2:
                continue

            # Compute jerk
            dt_acc = dt_vel[:-1]
            jerk = np.diff(acceleration, axis=0) / dt_acc[:, None]
            jerk = gaussian_filter1d(jerk, self.config.smoothing_sigma, axis=0)

            # Jerk magnitude
            jerk_magnitude = np.linalg.norm(jerk, axis=1)

            # Find peaks
            min_distance = int(self.config.min_segment_duration * episode.num_frames / episode.duration)
            min_distance = max(min_distance, 5)  # At least 5 frames apart

            peaks, properties = find_peaks(
                jerk_magnitude,
                prominence=self.config.jerk_peak_prominence,
                distance=min_distance,
            )

            # Map back to original frame indices (offset by 3 due to derivatives)
            for peak in peaks:
                frame_idx = peak + 3
                if frame_idx < episode.num_frames:
                    boundaries.append({
                        "frame": frame_idx,
                        "source": "motion",
                        "hand": hand_name,
                        "jerk_magnitude": float(jerk_magnitude[peak]),
                        "confidence": min(1.0, jerk_magnitude[peak] / (self.config.jerk_peak_prominence * 2)),
                    })

            # Also detect rotation changes
            quaternions = hand_poses[:, 3:7]
            if quaternions.shape[0] > 1:
                angular_changes = angular_difference(quaternions[:-1], quaternions[1:])
                angular_changes_deg = np.degrees(angular_changes)

                # Find significant rotation changes
                rotation_mask = angular_changes_deg > self.config.rotation_threshold_deg
                rotation_indices = np.where(rotation_mask)[0] + 1

                for idx in rotation_indices:
                    if idx < episode.num_frames:
                        boundaries.append({
                            "frame": int(idx),
                            "source": "rotation",
                            "hand": hand_name,
                            "rotation_deg": float(angular_changes_deg[idx - 1]),
                            "confidence": min(1.0, angular_changes_deg[idx - 1] / (self.config.rotation_threshold_deg * 2)),
                        })

        return boundaries

    def _merge_boundaries(
        self,
        gripper_boundaries: list[dict],
        motion_boundaries: list[dict],
        episode: Episode,
    ) -> list[dict]:
        """
        Merge boundaries from different detection methods.

        Args:
            gripper_boundaries: Boundaries from gripper detection
            motion_boundaries: Boundaries from motion detection
            episode: Episode data

        Returns:
            Merged list of boundary dicts
        """
        all_boundaries = gripper_boundaries + motion_boundaries

        if not all_boundaries:
            return []

        # Sort by frame index
        all_boundaries.sort(key=lambda x: x["frame"])

        # Merge boundaries that are very close together
        min_gap = max(5, int(0.1 * episode.num_frames / episode.duration))  # ~100ms
        merged = []
        current_group = [all_boundaries[0]]

        for boundary in all_boundaries[1:]:
            if boundary["frame"] - current_group[-1]["frame"] <= min_gap:
                current_group.append(boundary)
            else:
                # Merge current group
                merged.append(self._merge_boundary_group(current_group))
                current_group = [boundary]

        # Don't forget last group
        merged.append(self._merge_boundary_group(current_group))

        return merged

    def _merge_boundary_group(self, group: list[dict]) -> dict:
        """Merge a group of nearby boundaries into one."""
        if len(group) == 1:
            return group[0]

        # Use the frame with highest confidence, prioritizing gripper
        gripper_boundaries = [b for b in group if b["source"] == "gripper"]
        if gripper_boundaries:
            best = max(gripper_boundaries, key=lambda x: x.get("confidence", 0.5))
        else:
            best = max(group, key=lambda x: x.get("confidence", 0.5))

        # Record all sources that contributed
        sources = list(set(b["source"] for b in group))

        return {
            **best,
            "merged_from": len(group),
            "all_sources": sources,
        }

    def _apply_duration_constraints(
        self,
        boundaries: list[dict],
        episode: Episode,
    ) -> list[Segment]:
        """
        Convert boundary frame indices to segments with duration constraints.

        - Merge segments shorter than min_segment_duration
        - Split segments longer than max_segment_duration

        Args:
            boundaries: List of merged boundary dicts
            episode: Episode data

        Returns:
            List of Segment objects
        """
        timestamps = episode.timestamps
        fps = episode.num_frames / episode.duration if episode.duration > 0 else 30

        # Add episode start and end as boundaries
        boundary_frames = [0] + [b["frame"] for b in boundaries] + [episode.num_frames - 1]
        boundary_frames = sorted(set(boundary_frames))

        # Build boundary info lookup
        boundary_info = {b["frame"]: b for b in boundaries}

        # Create initial segments
        raw_segments = []
        for i in range(len(boundary_frames) - 1):
            start = boundary_frames[i]
            end = boundary_frames[i + 1]

            # Determine boundary type
            if end in boundary_info:
                info = boundary_info[end]
                btype = info.get("source", "unknown")
                sources = info.get("all_sources", [info.get("source", "unknown")])
            else:
                btype = "episode_boundary"
                sources = ["episode_boundary"]

            raw_segments.append({
                "start": start,
                "end": end,
                "type": btype,
                "sources": sources,
            })

        # Split long segments
        split_segments = []
        for seg in raw_segments:
            duration = timestamps[seg["end"]] - timestamps[seg["start"]]

            if duration > self.config.max_segment_duration:
                # Split into sub-segments
                num_splits = int(np.ceil(duration / self.config.max_segment_duration))
                split_size = (seg["end"] - seg["start"]) // num_splits

                for j in range(num_splits):
                    seg_start = seg["start"] + j * split_size
                    seg_end = seg["start"] + (j + 1) * split_size if j < num_splits - 1 else seg["end"]

                    split_segments.append({
                        "start": seg_start,
                        "end": seg_end,
                        "type": "forced_split" if j > 0 else seg["type"],
                        "sources": ["forced_split"] if j > 0 else seg["sources"],
                    })
            else:
                split_segments.append(seg)

        # Merge short segments
        merged_segments = []
        i = 0
        while i < len(split_segments):
            current = split_segments[i]
            duration = timestamps[current["end"]] - timestamps[current["start"]]

            # If segment is too short and there's a next segment, merge
            while duration < self.config.min_segment_duration and i + 1 < len(split_segments):
                next_seg = split_segments[i + 1]
                current = {
                    "start": current["start"],
                    "end": next_seg["end"],
                    "type": next_seg["type"],
                    "sources": list(set(current["sources"] + next_seg["sources"])),
                }
                duration = timestamps[current["end"]] - timestamps[current["start"]]
                i += 1

            merged_segments.append(current)
            i += 1

        # Convert to Segment objects
        segments = []
        for seg in merged_segments:
            segments.append(Segment(
                start_frame=seg["start"],
                end_frame=seg["end"],
                start_timestamp=timestamps[seg["start"]],
                end_timestamp=timestamps[seg["end"]],
                boundary_type=seg["type"],
                boundary_sources=seg["sources"],
            ))

        return segments

    def get_detection_stats(self, episode: Episode, segments: list[Segment]) -> dict:
        """
        Get statistics about the boundary detection for an episode.

        Args:
            episode: Episode that was processed
            segments: Detected segments

        Returns:
            Dictionary with detection statistics
        """
        durations = [s.duration for s in segments]
        types = [s.boundary_type for s in segments]

        return {
            "episode_index": episode.episode_index,
            "episode_duration": episode.duration,
            "num_segments": len(segments),
            "avg_segment_duration": np.mean(durations) if durations else 0,
            "min_segment_duration": np.min(durations) if durations else 0,
            "max_segment_duration": np.max(durations) if durations else 0,
            "boundary_types": {
                "gripper": types.count("gripper"),
                "motion": types.count("motion"),
                "rotation": types.count("rotation"),
                "forced_split": types.count("forced_split"),
                "episode_boundary": types.count("episode_boundary"),
            },
        }
