"""
T-Shirt Folding Annotation Pipeline

Automatic subtask annotation for bimanual manipulation demonstrations
using proprioception-based boundary detection and VLM semantic labeling.
"""

__version__ = "0.1.0"

from .config import PipelineConfig, BoundaryConfig, InferenceConfig
from .dataset import DatasetLoader, Episode
from .boundary_detector import BoundaryDetector
from .frame_sampler import FrameSampler, SampledFrame
from .vlm_inference import VLMInferenceEngine
from .output_writer import AnnotationWriter, SegmentAnnotation

__all__ = [
    "PipelineConfig",
    "BoundaryConfig",
    "InferenceConfig",
    "DatasetLoader",
    "Episode",
    "BoundaryDetector",
    "FrameSampler",
    "SampledFrame",
    "VLMInferenceEngine",
    "AnnotationWriter",
    "SegmentAnnotation",
]
