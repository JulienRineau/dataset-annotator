# T-Shirt Folding Annotation Pipeline

Automatic subtask annotation for bimanual manipulation demonstrations using a hybrid proprioception-based boundary detection + VLM semantic labeling approach.

## Overview

This pipeline automatically segments and labels subtasks in a 100-hour t-shirt folding dataset:

- **Dataset**: 5,454 episodes, 10.8M frames, 51.4 GB
- **Target**: ~100k-150k VLM inferences (vs 10.8M if processing all frames)
- **Hardware**: 8x H100 GPUs
- **Estimated Runtime**: 2-3 hours

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Annotation Pipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │   Dataset    │───▶│   Boundary   │───▶│    Frame     │      │
│  │   Loader     │    │   Detector   │    │   Sampler    │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
│         │                   │                   │               │
│         │            Proprioception       2-3 frames           │
│         │           (gripper + pose)      per segment          │
│         ▼                   │                   │               │
│  ┌──────────────┐          │                   │               │
│  │    Videos    │──────────┼───────────────────▼               │
│  │   (frames)   │          │            ┌──────────────┐       │
│  └──────────────┘          │            │     VLM      │       │
│                            │            │  (Qwen2.5)   │       │
│                            │            └──────────────┘       │
│                            │                   │               │
│                            │            Semantic labels        │
│                            ▼                   │               │
│                     ┌──────────────┐          │               │
│                     │   Output     │◀─────────┘               │
│                     │   Writer     │                           │
│                     └──────────────┘                           │
│                            │                                    │
│                     Parquet + JSONL                            │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Installation

```bash
# Clone and install
cd /home/ubuntu/Texas/tshirt-fold-annotator
pip install -e .

# For development
pip install -e ".[dev]"
```

### 2. Download Model Weights

```bash
# Download Qwen2.5-VL-7B (recommended)
python scripts/download_weights.py --model-size 7b

# Or 14B for higher quality (requires more GPU memory)
python scripts/download_weights.py --model-size 14b
```

### 3. Setup Dataset

```bash
# Create symlink to existing dataset (recommended)
python scripts/setup_dataset.py \
    --source /path/to/human_folds_v30_256 \
    --symlink

# Or copy dataset
python scripts/setup_dataset.py \
    --source /path/to/human_folds_v30_256
```

### 4. Run Pipeline

```bash
# Single GPU (for testing)
python scripts/run_pipeline.py --config configs/default.yaml

# Multi-GPU (8x H100)
torchrun --nproc_per_node=8 scripts/run_pipeline.py --config configs/default.yaml

# Dry run (boundary detection only, no VLM)
python scripts/run_pipeline.py --config configs/default.yaml --dry-run

# Process specific episode range
python scripts/run_pipeline.py --config configs/default.yaml \
    --start-episode 0 --end-episode 100
```

### 5. Validate and Export

```bash
# Validate annotation quality
python scripts/validate_annotations.py \
    --annotations outputs/annotations/ \
    --merge-checkpoints

# Export to LeRobot format
python scripts/export_lerobot.py \
    --annotations outputs/annotations/merged_annotations.parquet \
    --dataset data/human_folds_v30_256 \
    --output outputs/annotated_dataset
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 1x A100 40GB | 8x H100 80GB |
| GPU Memory | 40 GB | 80 GB per GPU |
| RAM | 32 GB | 64+ GB |
| Disk | 100 GB | 200 GB |

### Memory Budget (per H100, 80GB)

- Model weights: ~18 GB (7B in BF16)
- KV cache: ~10-20 GB
- Activations: ~5-10 GB
- Headroom: ~30 GB available

## Configuration

The pipeline is configured via YAML files. See `configs/default.yaml` for all options.

### Key Configuration Options

```yaml
# Boundary detection thresholds
boundary_detection:
  gripper_open_threshold: 0.04    # 4cm - gripper "open"
  gripper_close_threshold: 0.02   # 2cm - gripper "closed"
  min_segment_duration: 0.5       # 500ms minimum
  max_segment_duration: 2.0       # 2s maximum

# Inference settings
inference:
  batch_size: 8                   # Per GPU
  prompt_mode: guided             # 'zero_shot' or 'guided'
```

### Tuning Boundary Detection

Use the Jupyter notebook to tune thresholds:

```bash
jupyter notebook notebooks/02_tune_thresholds.ipynb
```

## Action Categories

The guided prompt mode classifies actions into these categories:

| Category | Description |
|----------|-------------|
| `GRAB_LEFT_SLEEVE` | Grasping the left sleeve |
| `GRAB_RIGHT_SLEEVE` | Grasping the right sleeve |
| `GRAB_COLLAR` | Grasping the collar/neckline |
| `GRAB_HEM` | Grasping the bottom hem |
| `GRAB_BODY` | Grasping the main body |
| `FLATTEN` | Smoothing or flattening fabric |
| `FOLD_HORIZONTAL` | Folding side to side |
| `FOLD_VERTICAL` | Folding top to bottom |
| `FOLD_SLEEVE` | Folding a sleeve inward |
| `ADJUST` | Minor position adjustments |
| `RELEASE` | Releasing grip on fabric |
| `TRANSITION` | Moving between actions |
| `BIMANUAL_FOLD` | Both hands coordinating |
| `OTHER` | Uncategorized action |

## Output Format

### Segment Annotations (Parquet)

```python
# Load annotations
import pandas as pd
annotations = pd.read_parquet("outputs/annotations/merged.parquet")

# Columns:
# - episode_index: int
# - segment_index: int
# - start_frame, end_frame: int
# - start_timestamp, end_timestamp: float
# - duration: float
# - primary_label: str
# - label_confidence: str ('high', 'medium', 'low')
# - description: str
# - boundary_type: str
# - frame_annotations: JSON string
```

### LeRobot Format

After export, the annotated dataset includes additional columns:

```python
# New columns in data parquet files:
# - segment_index: int
# - segment_label: str
# - segment_description: str
# - segment_confidence: str
```

## Project Structure

```
tshirt-fold-annotator/
├── configs/                # Configuration files
│   ├── default.yaml        # Default pipeline config
│   ├── thresholds.yaml     # Boundary detection thresholds
│   └── prompts/            # Prompt templates
├── scripts/                # Executable scripts
│   ├── download_weights.py # Download model weights
│   ├── setup_dataset.py    # Setup dataset
│   ├── run_pipeline.py     # Main orchestration
│   ├── validate_annotations.py
│   └── export_lerobot.py
├── src/annotator/          # Core modules
│   ├── config.py           # Configuration dataclasses
│   ├── dataset.py          # Dataset loading
│   ├── boundary_detector.py # Boundary detection
│   ├── frame_sampler.py    # Frame sampling
│   ├── vlm_inference.py    # VLM inference
│   ├── prompts.py          # Prompt construction
│   └── output_writer.py    # Output storage
├── notebooks/              # Jupyter notebooks
├── data/                   # Dataset (gitignored)
├── models/                 # Model weights (gitignored)
└── outputs/                # Pipeline outputs
```

## Performance

### Expected Throughput (8x H100)

| Component | Time per Episode | Total Time (5,454 episodes) |
|-----------|------------------|----------------------------|
| Boundary Detection | ~10ms | ~1 min |
| Frame Sampling | ~50ms | ~5 min |
| VLM Inference | ~500ms | ~45 min |
| **Total** | | **~1 hour** |

Conservative estimate with overhead: **2-3 hours**

### Efficiency Gains

- **Frame reduction**: 10.8M → ~100k-150k (70-100x reduction)
- **Parallel processing**: 8x GPU speedup
- **Batch inference**: 8 frames per batch
- **Video caching**: Efficient random access with decord

## Troubleshooting

### Common Issues

**Out of GPU memory**
```bash
# Reduce batch size in config
inference:
  batch_size: 4  # Reduce from 8
```

**Model not found**
```bash
# Ensure weights are downloaded
python scripts/download_weights.py --model-size 7b
```

**Dataset validation fails**
```bash
# Check dataset structure
python scripts/setup_dataset.py --source /path/to/data --validate-only
```

**Slow video loading**
```bash
# Ensure decord is installed for efficient video reading
pip install decord
```

## Contributing

1. Install development dependencies: `pip install -e ".[dev]"`
2. Run tests: `pytest`
3. Format code: `black src/ scripts/`
4. Lint: `ruff check src/ scripts/`

## License

MIT License
