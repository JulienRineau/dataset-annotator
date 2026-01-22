"""
Shared pytest fixtures for boundary detection tests.
"""

import numpy as np
import pytest
from pathlib import Path

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.config import BoundaryConfig
from annotator.dataset import Episode


@pytest.fixture
def default_config():
    """Default boundary detection configuration."""
    return BoundaryConfig()


@pytest.fixture
def mock_episode():
    """
    Create a mock episode with predictable proprioception data.

    100 frames at 30 fps = ~3.3 seconds.
    """
    n_frames = 100
    return Episode(
        episode_index=0,
        frame_indices=np.arange(n_frames),
        timestamps=np.linspace(0, 3.3, n_frames),
        gripper_widths=np.zeros((n_frames, 2)),  # Will be customized per test
        left_fingertip_poses=np.zeros((n_frames, 7)),
        right_fingertip_poses=np.zeros((n_frames, 7)),
        video_paths={},
        chunk_index=0,
        file_index=0,
    )


@pytest.fixture
def long_episode():
    """
    Create a longer mock episode for duration constraint tests.

    300 frames at 30 fps = 10 seconds.
    """
    n_frames = 300
    return Episode(
        episode_index=1,
        frame_indices=np.arange(n_frames),
        timestamps=np.linspace(0, 10.0, n_frames),
        gripper_widths=np.ones((n_frames, 2)) * 0.05,  # Always open
        left_fingertip_poses=np.zeros((n_frames, 7)),
        right_fingertip_poses=np.zeros((n_frames, 7)),
        video_paths={},
        chunk_index=0,
        file_index=1,
    )


@pytest.fixture
def short_episode():
    """
    Create a very short episode (single frame).
    """
    return Episode(
        episode_index=2,
        frame_indices=np.array([0]),
        timestamps=np.array([0.0]),
        gripper_widths=np.array([[0.05, 0.05]]),
        left_fingertip_poses=np.zeros((1, 7)),
        right_fingertip_poses=np.zeros((1, 7)),
        video_paths={},
        chunk_index=0,
        file_index=2,
    )


@pytest.fixture
def empty_episode():
    """
    Create an empty episode (no frames).
    """
    return Episode(
        episode_index=3,
        frame_indices=np.array([]),
        timestamps=np.array([]),
        gripper_widths=np.empty((0, 2)),
        left_fingertip_poses=np.empty((0, 7)),
        right_fingertip_poses=np.empty((0, 7)),
        video_paths={},
        chunk_index=0,
        file_index=3,
    )
