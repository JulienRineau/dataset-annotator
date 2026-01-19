"""
Configuration dataclasses for the annotation pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class BoundaryConfig:
    """Configuration for boundary detection."""

    # Gripper thresholds (meters)
    gripper_open_threshold: float = 0.04
    gripper_close_threshold: float = 0.02
    gripper_change_cooldown: float = 0.3

    # Motion thresholds
    position_velocity_threshold: float = 0.03
    jerk_peak_prominence: float = 0.5
    rotation_threshold_deg: float = 15.0

    # Segment duration constraints (seconds)
    min_segment_duration: float = 0.5
    max_segment_duration: float = 2.0

    # Smoothing
    smoothing_sigma: float = 3.0

    @classmethod
    def from_dict(cls, data: dict) -> "BoundaryConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class FrameSamplingConfig:
    """Configuration for frame sampling."""

    short_segment_threshold: float = 1.0
    frames_per_short_segment: int = 2
    frames_per_long_segment: int = 3

    @classmethod
    def from_dict(cls, data: dict) -> "FrameSamplingConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ModelConfig:
    """Configuration for VLM model."""

    path: str = "models/qwen2.5-vl-7b-instruct"
    repo_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    device_map: str = "auto"
    dtype: str = "bfloat16"
    max_new_tokens: int = 256
    use_flash_attention: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class InferenceConfig:
    """Configuration for VLM inference."""

    batch_size: int = 8
    prompt_mode: Literal["zero_shot", "guided"] = "guided"
    num_workers: int = 4
    prefetch_factor: int = 2

    @classmethod
    def from_dict(cls, data: dict) -> "InferenceConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class DatasetConfig:
    """Configuration for dataset."""

    path: str = "data/human_folds_v30_256"
    camera: str = "cam_ego"
    fps: int = 30

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class OutputConfig:
    """Configuration for output."""

    path: str = "outputs/"
    format: Literal["parquet", "jsonl"] = "parquet"
    save_jsonl: bool = True
    checkpoint_interval: int = 100

    @classmethod
    def from_dict(cls, data: dict) -> "OutputConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ParallelConfig:
    """Configuration for parallelization."""

    num_gpus: int = 8
    backend: str = "nccl"
    episodes_per_checkpoint: int = 500

    @classmethod
    def from_dict(cls, data: dict) -> "ParallelConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    frame_sampling: FrameSamplingConfig = field(default_factory=FrameSamplingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls(
            dataset=DatasetConfig.from_dict(data.get("dataset", {})),
            model=ModelConfig.from_dict(data.get("model", {})),
            boundary=BoundaryConfig.from_dict(data.get("boundary_detection", {})),
            frame_sampling=FrameSamplingConfig.from_dict(data.get("frame_sampling", {})),
            inference=InferenceConfig.from_dict(data.get("inference", {})),
            output=OutputConfig.from_dict(data.get("output", {})),
            parallel=ParallelConfig.from_dict(data.get("parallelization", {})),
        )

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        data = {
            "dataset": {
                "path": self.dataset.path,
                "camera": self.dataset.camera,
                "fps": self.dataset.fps,
            },
            "model": {
                "path": self.model.path,
                "repo_id": self.model.repo_id,
                "device_map": self.model.device_map,
                "dtype": self.model.dtype,
                "max_new_tokens": self.model.max_new_tokens,
                "use_flash_attention": self.model.use_flash_attention,
            },
            "boundary_detection": {
                "gripper_open_threshold": self.boundary.gripper_open_threshold,
                "gripper_close_threshold": self.boundary.gripper_close_threshold,
                "gripper_change_cooldown": self.boundary.gripper_change_cooldown,
                "position_velocity_threshold": self.boundary.position_velocity_threshold,
                "jerk_peak_prominence": self.boundary.jerk_peak_prominence,
                "rotation_threshold_deg": self.boundary.rotation_threshold_deg,
                "min_segment_duration": self.boundary.min_segment_duration,
                "max_segment_duration": self.boundary.max_segment_duration,
                "smoothing_sigma": self.boundary.smoothing_sigma,
            },
            "frame_sampling": {
                "short_segment_threshold": self.frame_sampling.short_segment_threshold,
                "frames_per_short_segment": self.frame_sampling.frames_per_short_segment,
                "frames_per_long_segment": self.frame_sampling.frames_per_long_segment,
            },
            "inference": {
                "batch_size": self.inference.batch_size,
                "prompt_mode": self.inference.prompt_mode,
                "num_workers": self.inference.num_workers,
                "prefetch_factor": self.inference.prefetch_factor,
            },
            "output": {
                "path": self.output.path,
                "format": self.output.format,
                "save_jsonl": self.output.save_jsonl,
                "checkpoint_interval": self.output.checkpoint_interval,
            },
            "parallelization": {
                "num_gpus": self.parallel.num_gpus,
                "backend": self.parallel.backend,
                "episodes_per_checkpoint": self.parallel.episodes_per_checkpoint,
            },
        }

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
