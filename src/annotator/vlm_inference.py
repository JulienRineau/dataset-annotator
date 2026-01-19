"""
VLM inference engine with multi-GPU support.

This module provides efficient batch inference using Qwen2.5-VL
with optimizations for H100 GPUs including:
- BF16 precision
- Flash Attention 2
- Automatic device mapping
- Batched inference
"""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image

from .config import InferenceConfig, ModelConfig
from .frame_sampler import SampledFrame
from .prompts import PromptBuilder, parse_guided_response, parse_zero_shot_response
from .utils import get_logger


class VLMInferenceEngine:
    """
    Qwen2.5-VL inference engine optimized for multi-GPU H100.

    Key optimizations:
    - BF16 precision (native H100 support)
    - Flash Attention 2
    - Automatic device mapping across GPUs
    - Batched inference for throughput

    Example:
        engine = VLMInferenceEngine("models/qwen2.5-vl-7b-instruct")
        responses = engine.inference_batch(frames, prompts)
    """

    def __init__(
        self,
        model_path: str | Path,
        model_config: ModelConfig | None = None,
        inference_config: InferenceConfig | None = None,
    ):
        """
        Initialize the VLM inference engine.

        Args:
            model_path: Path to the model weights
            model_config: Model configuration
            inference_config: Inference configuration
        """
        self.model_path = Path(model_path)
        self.model_config = model_config or ModelConfig()
        self.inference_config = inference_config or InferenceConfig()
        self.logger = get_logger()

        self._model = None
        self._processor = None
        self._prompt_builder = None

        # Lazy loading - don't load model until needed
        self._loaded = False

    def load(self) -> None:
        """Load the model and processor."""
        if self._loaded:
            return

        self.logger.info(f"Loading model from {self.model_path}")

        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError:
            raise ImportError(
                "transformers package required. Install with: pip install transformers>=4.45.0"
            )

        # Determine torch dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.model_config.dtype, torch.bfloat16)

        # Determine attention implementation
        attn_impl = "flash_attention_2" if self.model_config.use_flash_attention else "sdpa"

        # Check if flash attention is available
        if attn_impl == "flash_attention_2":
            try:
                import flash_attn  # noqa
            except ImportError:
                self.logger.warning(
                    "flash_attn not available, falling back to SDPA attention"
                )
                attn_impl = "sdpa"

        # Load model
        self.logger.info(f"Loading model with dtype={torch_dtype}, attention={attn_impl}")

        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(self.model_path),
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
            device_map=self.model_config.device_map,
            low_cpu_mem_usage=True,
        )

        # Load processor with resolution control
        # Target ~400-600 tokens per image for efficiency
        self._processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            min_pixels=256 * 28 * 28,  # ~196K pixels
            max_pixels=512 * 28 * 28,  # ~400K pixels (conservative)
        )

        # Initialize prompt builder
        self._prompt_builder = PromptBuilder(mode=self.inference_config.prompt_mode)

        self._loaded = True
        self.logger.info("Model loaded successfully")

    def inference_single(
        self,
        frame: SampledFrame,
        prompt: str | None = None,
    ) -> dict:
        """
        Run inference on a single frame.

        Args:
            frame: SampledFrame to annotate
            prompt: Optional custom prompt (uses default if not provided)

        Returns:
            Parsed annotation dictionary
        """
        self.load()

        if prompt is None:
            prompt = self._prompt_builder.build(frame)

        # Prepare image
        image = Image.fromarray(frame.image_rgb)

        # Build messages
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]

        # Apply chat template
        text = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Process inputs
        inputs = self._processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        # Generate
        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.model_config.max_new_tokens,
                do_sample=False,  # Deterministic
            )

        # Decode (trim input tokens)
        generated_ids_trimmed = generated_ids[:, inputs["input_ids"].shape[1]:]
        response = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
        )[0]

        # Parse response
        if self.inference_config.prompt_mode == "guided":
            return parse_guided_response(response)
        else:
            return parse_zero_shot_response(response)

    def inference_batch(
        self,
        frames: list[SampledFrame],
        prompts: list[str] | None = None,
    ) -> list[dict]:
        """
        Run batched VLM inference on multiple frames.

        Args:
            frames: List of SampledFrame objects
            prompts: Optional list of custom prompts (one per frame)

        Returns:
            List of parsed annotation dictionaries
        """
        self.load()

        if not frames:
            return []

        # Build prompts if not provided
        if prompts is None:
            prompts = self._prompt_builder.build_batch(frames)

        # Process in sub-batches if needed
        batch_size = self.inference_config.batch_size
        results = []

        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i : i + batch_size]
            batch_prompts = prompts[i : i + batch_size]

            batch_results = self._inference_batch_internal(batch_frames, batch_prompts)
            results.extend(batch_results)

        return results

    def _inference_batch_internal(
        self,
        frames: list[SampledFrame],
        prompts: list[str],
    ) -> list[dict]:
        """
        Internal batch inference implementation.

        Args:
            frames: Batch of frames
            prompts: Batch of prompts

        Returns:
            List of parsed annotations
        """
        # Prepare images
        images = [Image.fromarray(f.image_rgb) for f in frames]

        # Build message format for each sample
        messages_batch = []
        for image, prompt in zip(images, prompts):
            messages_batch.append([{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }])

        # Apply chat template to all
        texts = [
            self._processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_batch
        ]

        # Process inputs
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, _ = process_vision_info(messages_batch)
        except ImportError:
            # Fallback without qwen_vl_utils
            image_inputs = images

        inputs = self._processor(
            text=texts,
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        # Generate
        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.model_config.max_new_tokens,
                do_sample=False,
            )

        # Decode (trim input tokens)
        generated_ids_trimmed = [
            out[len(inp) :] for inp, out in zip(inputs["input_ids"], generated_ids)
        ]

        responses = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
        )

        # Parse responses
        results = []
        parser = (
            parse_guided_response
            if self.inference_config.prompt_mode == "guided"
            else parse_zero_shot_response
        )

        for response in responses:
            results.append(parser(response))

        return results

    def annotate_frames(
        self,
        frames: list[SampledFrame],
    ) -> list[dict]:
        """
        Annotate a list of frames with full metadata.

        This is a convenience method that combines inference with
        metadata preservation.

        Args:
            frames: List of SampledFrame objects

        Returns:
            List of annotation dictionaries with frame metadata
        """
        # Run inference
        annotations = self.inference_batch(frames)

        # Merge with frame metadata
        results = []
        for frame, annotation in zip(frames, annotations):
            results.append({
                "episode_idx": frame.episode_idx,
                "segment_idx": frame.segment_idx,
                "frame_idx": frame.frame_idx,
                "timestamp": frame.timestamp,
                "position_in_segment": frame.position_in_segment,
                "segment_start": frame.segment.start_frame,
                "segment_end": frame.segment.end_frame,
                "proprioception": frame.proprioception,
                **annotation,
            })

        return results

    @property
    def device(self) -> torch.device:
        """Get the model's device."""
        if self._model is None:
            return torch.device("cpu")
        return next(self._model.parameters()).device

    def __repr__(self) -> str:
        return (
            f"VLMInferenceEngine(model={self.model_path}, "
            f"loaded={self._loaded}, "
            f"batch_size={self.inference_config.batch_size})"
        )


class MockVLMEngine:
    """
    Mock VLM engine for testing without GPU.

    Returns deterministic mock responses based on proprioception data.
    """

    def __init__(self, *args, **kwargs):
        self.logger = get_logger()
        self._prompt_builder = PromptBuilder(mode="guided")

    def load(self) -> None:
        pass

    def inference_single(self, frame: SampledFrame, prompt: str | None = None) -> dict:
        """Generate mock annotation based on proprioception."""
        proprio = frame.proprioception

        # Determine action based on gripper states
        left_open = proprio["left_gripper"] > 0.03
        right_open = proprio["right_gripper"] > 0.03

        if not left_open and not right_open:
            category = "BIMANUAL_FOLD"
        elif not left_open:
            category = "GRAB_LEFT_SLEEVE"
        elif not right_open:
            category = "GRAB_RIGHT_SLEEVE"
        else:
            category = "TRANSITION"

        return {
            "category": category,
            "description": f"Mock annotation: {category}",
            "confidence": "medium",
            "raw_response": f"CATEGORY: {category}\nDESCRIPTION: Mock\nCONFIDENCE: medium",
        }

    def inference_batch(
        self,
        frames: list[SampledFrame],
        prompts: list[str] | None = None,
    ) -> list[dict]:
        """Batch mock inference."""
        return [self.inference_single(f) for f in frames]

    def annotate_frames(self, frames: list[SampledFrame]) -> list[dict]:
        """Annotate with mock responses."""
        annotations = self.inference_batch(frames)

        results = []
        for frame, annotation in zip(frames, annotations):
            results.append({
                "episode_idx": frame.episode_idx,
                "segment_idx": frame.segment_idx,
                "frame_idx": frame.frame_idx,
                "timestamp": frame.timestamp,
                "position_in_segment": frame.position_in_segment,
                "segment_start": frame.segment.start_frame,
                "segment_end": frame.segment.end_frame,
                "proprioception": frame.proprioception,
                **annotation,
            })

        return results


def create_inference_engine(
    model_path: str | Path,
    model_config: ModelConfig | None = None,
    inference_config: InferenceConfig | None = None,
    use_mock: bool = False,
) -> VLMInferenceEngine | MockVLMEngine:
    """
    Factory function to create an inference engine.

    Args:
        model_path: Path to the model weights
        model_config: Model configuration
        inference_config: Inference configuration
        use_mock: If True, return a mock engine for testing

    Returns:
        VLMInferenceEngine or MockVLMEngine instance
    """
    if use_mock:
        return MockVLMEngine()

    return VLMInferenceEngine(
        model_path=model_path,
        model_config=model_config,
        inference_config=inference_config,
    )
