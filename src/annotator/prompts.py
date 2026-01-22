"""
Prompt templates and construction for VLM inference.

This module provides prompt templates for both zero-shot discovery
and taxonomy-guided classification of manipulation actions.
"""

from pathlib import Path
from typing import Literal

from .frame_sampler import SampledFrame


# Default prompt templates
ZERO_SHOT_PROMPT = """Write a short action label for this t-shirt folding frame.

Gripper states: Left={ls}, Right={rs}

Rules:
- Use 3-6 words maximum
- Be affirmative (no "maybe", "likely", "or")
- Start with action verb (grabbing, folding, flattening, releasing, holding, placing)
- Include what is being manipulated (sleeve, collar, hem, body, t-shirt)
- Mention which hand(s) only if relevant

Examples:
- grabbing left sleeve
- folding right side inward
- flattening center
- releasing t-shirt
- holding collar with both hands
- picking up t-shirt from table

Label:"""


GUIDED_PROMPT = """### Task ###
Classify the manipulation action in this t-shirt folding frame.

### Categories ###
- GRAB_LEFT_SLEEVE: Grasping the left sleeve of the shirt
- GRAB_RIGHT_SLEEVE: Grasping the right sleeve of the shirt
- GRAB_COLLAR: Grasping the collar/neckline area
- GRAB_HEM: Grasping the bottom hem
- GRAB_BODY: Grasping the main body of the shirt
- FLATTEN: Smoothing or flattening the fabric
- FOLD_HORIZONTAL: Folding the shirt horizontally (side to side)
- FOLD_VERTICAL: Folding the shirt vertically (top to bottom)
- FOLD_SLEEVE: Folding a sleeve inward
- ADJUST: Minor adjustments to fabric position
- RELEASE: Releasing a grip on the fabric
- TRANSITION: Moving between actions (no manipulation)
- BIMANUAL_FOLD: Both hands coordinating on a fold
- OTHER: Action not in above categories

### Proprioception Data ###
Left gripper: position=[{lx:.3f}, {ly:.3f}, {lz:.3f}]m, width={lw:.3f}m, state={ls}
Right gripper: position=[{rx:.3f}, {ry:.3f}, {rz:.3f}]m, width={rw:.3f}m, state={rs}

### Response Format ###
CATEGORY: <category_name>
DESCRIPTION: <brief description of what's happening>
CONFIDENCE: <high/medium/low>

### Response ###"""


# Action category definitions
ACTION_CATEGORIES = [
    "GRAB_LEFT_SLEEVE",
    "GRAB_RIGHT_SLEEVE",
    "GRAB_COLLAR",
    "GRAB_HEM",
    "GRAB_BODY",
    "FLATTEN",
    "FOLD_HORIZONTAL",
    "FOLD_VERTICAL",
    "FOLD_SLEEVE",
    "ADJUST",
    "RELEASE",
    "TRANSITION",
    "BIMANUAL_FOLD",
    "OTHER",
]


class PromptBuilder:
    """
    Build prompts for VLM inference.

    Supports both zero-shot discovery prompts (for open-ended annotation)
    and taxonomy-guided prompts (for classification into predefined categories).

    Example:
        builder = PromptBuilder(mode="guided")
        prompt = builder.build(frame)
    """

    def __init__(
        self,
        mode: Literal["zero_shot", "guided"] = "guided",
        custom_template: str | None = None,
        custom_categories: list[str] | None = None,
        gripper_threshold: float = 0.03,
    ):
        """
        Initialize the prompt builder.

        Args:
            mode: "zero_shot" for open-ended discovery, "guided" for classification
            custom_template: Optional custom prompt template
            custom_categories: Optional custom action categories (for guided mode)
            gripper_threshold: Threshold for determining gripper open/closed state
        """
        self.mode = mode
        self.gripper_threshold = gripper_threshold

        # Set template
        if custom_template:
            self.template = custom_template
        elif mode == "zero_shot":
            self.template = ZERO_SHOT_PROMPT
        else:
            self.template = GUIDED_PROMPT

        # Set categories for guided mode
        self.categories = custom_categories or ACTION_CATEGORIES

    @classmethod
    def from_file(
        cls,
        template_path: str | Path,
        mode: Literal["zero_shot", "guided"] = "guided",
        **kwargs,
    ) -> "PromptBuilder":
        """
        Create a PromptBuilder from a template file.

        Args:
            template_path: Path to the prompt template file
            mode: Prompt mode
            **kwargs: Additional arguments passed to __init__

        Returns:
            Configured PromptBuilder instance
        """
        with open(template_path) as f:
            template = f.read()

        return cls(mode=mode, custom_template=template, **kwargs)

    def build(self, frame: SampledFrame) -> str:
        """
        Build a prompt for a sampled frame.

        Args:
            frame: SampledFrame with proprioception data

        Returns:
            Formatted prompt string
        """
        proprio = frame.proprioception

        # Determine gripper states
        left_state = "open" if proprio["left_gripper"] > self.gripper_threshold else "closed"
        right_state = "open" if proprio["right_gripper"] > self.gripper_threshold else "closed"

        # Extract positions from pose arrays
        left_pose = proprio["left_pose"]
        right_pose = proprio["right_pose"]

        lx, ly, lz = left_pose[0], left_pose[1], left_pose[2]
        rx, ry, rz = right_pose[0], right_pose[1], right_pose[2]

        return self.template.format(
            lx=lx,
            ly=ly,
            lz=lz,
            lw=proprio["left_gripper"],
            ls=left_state,
            rx=rx,
            ry=ry,
            rz=rz,
            rw=proprio["right_gripper"],
            rs=right_state,
        )

    def build_batch(self, frames: list[SampledFrame]) -> list[str]:
        """
        Build prompts for multiple frames.

        Args:
            frames: List of SampledFrame objects

        Returns:
            List of formatted prompt strings
        """
        return [self.build(frame) for frame in frames]


def parse_guided_response(response: str) -> dict:
    """
    Parse a VLM response from guided mode.

    Expected format:
        CATEGORY: <category_name>
        DESCRIPTION: <brief description>
        CONFIDENCE: <high/medium/low>

    Args:
        response: Raw VLM response text

    Returns:
        Dictionary with parsed fields (category, description, confidence)
    """
    parsed = {
        "category": "OTHER",
        "description": "",
        "confidence": "low",
        "raw_response": response,
    }

    lines = response.strip().split("\n")

    for line in lines:
        line = line.strip()

        if line.upper().startswith("CATEGORY:"):
            value = line.split(":", 1)[1].strip()
            # Normalize category name
            value = value.upper().replace(" ", "_")
            if value in ACTION_CATEGORIES:
                parsed["category"] = value
            else:
                # Try to match partial
                for cat in ACTION_CATEGORIES:
                    if cat in value or value in cat:
                        parsed["category"] = cat
                        break

        elif line.upper().startswith("DESCRIPTION:"):
            parsed["description"] = line.split(":", 1)[1].strip()

        elif line.upper().startswith("CONFIDENCE:"):
            value = line.split(":", 1)[1].strip().lower()
            if value in ["high", "medium", "low"]:
                parsed["confidence"] = value

    return parsed


def clean_vlm_response(response: str) -> str:
    """
    Clean up common VLM artifacts and hallucinations.

    Args:
        response: Raw VLM response

    Returns:
        Cleaned response string
    """
    import re

    # Remove known model artifacts (order matters - longer patterns first)
    artifacts = [
        "addCriterioning", "addcriterioning",
        "addCriterion", "addcriterion",
        "Criterioning", "criterioning",
        "Criterion", "criterion",
    ]
    cleaned = response
    for artifact in artifacts:
        cleaned = cleaned.replace(artifact, "").strip()

    # Remove leading "ing" left over from "addCriterioning" → ""
    cleaned = re.sub(r'^ing\s+', '', cleaned)
    cleaned = re.sub(r'^ing$', '', cleaned)

    # Remove extra whitespace
    cleaned = " ".join(cleaned.split())

    # If cleaning removed everything, return a default
    if not cleaned or len(cleaned) < 3:
        return "unknown action"

    return cleaned


def parse_zero_shot_response(response: str) -> dict:
    """
    Parse a VLM response from zero-shot mode.

    For zero-shot mode, we preserve the free-form description
    and attempt to extract key elements.

    Args:
        response: Raw VLM response text

    Returns:
        Dictionary with parsed elements
    """
    response = response.strip()

    # Clean up VLM artifacts
    cleaned_response = clean_vlm_response(response)

    # Attempt to extract structured elements from free-form text
    parsed = {
        "description": cleaned_response,
        "hands_involved": [],
        "action_type": "unknown",
        "shirt_region": "unknown",
        "raw_response": response,
    }

    response_lower = cleaned_response.lower()

    # Detect hands involved
    if "left" in response_lower and ("hand" in response_lower or "gripper" in response_lower):
        parsed["hands_involved"].append("left")
    if "right" in response_lower and ("hand" in response_lower or "gripper" in response_lower):
        parsed["hands_involved"].append("right")
    if "both" in response_lower:
        parsed["hands_involved"] = ["left", "right"]

    # Detect action type
    action_keywords = {
        "grasping": "grasp",
        "grabbing": "grasp",
        "holding": "hold",
        "releasing": "release",
        "folding": "fold",
        "flattening": "flatten",
        "smoothing": "flatten",
        "adjusting": "adjust",
        "positioning": "adjust",
        "moving": "transition",
        "transitioning": "transition",
    }

    for keyword, action in action_keywords.items():
        if keyword in response_lower:
            parsed["action_type"] = action
            break

    # Detect shirt region
    region_keywords = {
        "sleeve": "sleeve",
        "collar": "collar",
        "neckline": "collar",
        "hem": "hem",
        "bottom": "hem",
        "center": "body",
        "body": "body",
        "middle": "body",
    }

    for keyword, region in region_keywords.items():
        if keyword in response_lower:
            parsed["shirt_region"] = region
            break

    return parsed


def create_segment_label(frame_annotations: list[dict]) -> dict:
    """
    Aggregate frame-level annotations into a segment-level label.

    When multiple frames are annotated within a segment, this function
    determines the most appropriate label for the entire segment.

    Args:
        frame_annotations: List of parsed annotations for frames in the segment

    Returns:
        Dictionary with aggregated segment annotation
    """
    if not frame_annotations:
        return {
            "primary_label": "UNKNOWN",
            "confidence": "low",
            "description": "",
            "frame_count": 0,
        }

    # For guided mode: find most common category
    categories = [a.get("category", "OTHER") for a in frame_annotations if "category" in a]

    if categories:
        # Count occurrences
        from collections import Counter
        category_counts = Counter(categories)
        primary_label = category_counts.most_common(1)[0][0]

        # Aggregate confidence
        confidences = [a.get("confidence", "low") for a in frame_annotations]
        confidence_values = {"high": 3, "medium": 2, "low": 1}
        avg_confidence = sum(confidence_values.get(c, 1) for c in confidences) / len(confidences)

        if avg_confidence >= 2.5:
            aggregated_confidence = "high"
        elif avg_confidence >= 1.5:
            aggregated_confidence = "medium"
        else:
            aggregated_confidence = "low"

        # Get representative description
        descriptions = [a.get("description", "") for a in frame_annotations if a.get("description")]
        description = descriptions[0] if descriptions else ""

        return {
            "primary_label": primary_label,
            "confidence": aggregated_confidence,
            "description": description,
            "frame_count": len(frame_annotations),
            "label_distribution": dict(category_counts),
        }

    # For zero-shot mode: combine descriptions
    descriptions = [a.get("description", "") for a in frame_annotations]

    return {
        "primary_label": "CUSTOM",
        "confidence": "medium",
        "description": " | ".join(filter(None, descriptions)),
        "frame_count": len(frame_annotations),
    }
