"""
Command-line interface for the annotation pipeline.
"""

import sys
from pathlib import Path

import typer

app = typer.Typer(
    name="annotate",
    help="T-Shirt Folding Annotation Pipeline CLI",
    add_completion=False,
)


@app.command()
def run(
    config: Path = typer.Option(
        Path("configs/default.yaml"),
        "--config",
        "-c",
        help="Path to configuration file",
    ),
    start_episode: int = typer.Option(
        None,
        "--start",
        "-s",
        help="Start episode index",
    ),
    end_episode: int = typer.Option(
        None,
        "--end",
        "-e",
        help="End episode index",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run without VLM inference",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Use mock VLM for testing",
    ),
):
    """Run the annotation pipeline."""
    from .config import PipelineConfig

    # Import run_pipeline from scripts
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
    from run_pipeline import run_pipeline

    if not config.exists():
        typer.echo(f"Error: Config file not found: {config}", err=True)
        raise typer.Exit(1)

    pipeline_config = PipelineConfig.from_yaml(config)

    run_pipeline(
        config=pipeline_config,
        start_episode=start_episode,
        end_episode=end_episode,
        use_mock_vlm=mock,
        dry_run=dry_run,
    )


@app.command()
def validate(
    annotations: Path = typer.Argument(..., help="Path to annotations"),
    output: Path = typer.Option(
        None,
        "--output",
        "-o",
        help="Output report path",
    ),
    merge: bool = typer.Option(
        False,
        "--merge",
        help="Merge checkpoint files",
    ),
):
    """Validate annotation quality."""
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
    from validate_annotations import main as validate_main

    # Construct args
    import argparse
    args = argparse.Namespace(
        annotations=annotations,
        output_report=output,
        merge_checkpoints=merge,
    )

    # Run validation
    sys.argv = ["validate", str(annotations)]
    if output:
        sys.argv.extend(["--output-report", str(output)])
    if merge:
        sys.argv.append("--merge-checkpoints")

    validate_main()


@app.command()
def export(
    annotations: Path = typer.Argument(..., help="Path to annotations"),
    dataset: Path = typer.Argument(..., help="Path to original dataset"),
    output: Path = typer.Argument(..., help="Output directory"),
    merge: bool = typer.Option(
        False,
        "--merge",
        help="Merge checkpoint files",
    ),
    no_videos: bool = typer.Option(
        False,
        "--no-videos",
        help="Skip video symlinks",
    ),
):
    """Export to LeRobot format."""
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
    from export_lerobot import export_dataset, merge_checkpoint_files

    if annotations.is_dir() and merge:
        merged_path = annotations / "merged_annotations.parquet"
        merge_checkpoint_files(annotations, merged_path)
        annotations = merged_path

    export_dataset(
        annotations_path=annotations,
        dataset_path=dataset,
        output_path=output,
        include_videos=not no_videos,
    )


@app.command()
def download(
    model_size: str = typer.Option(
        "7b",
        "--model-size",
        "-m",
        help="Model size (3b, 7b, or 14b)",
    ),
    output_dir: Path = typer.Option(
        Path("models"),
        "--output-dir",
        "-o",
        help="Output directory",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Force re-download",
    ),
):
    """Download model weights."""
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
    from download_weights import download_weights

    download_weights(model_size, output_dir, force)


def main():
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    main()
