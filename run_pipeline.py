"""CLI entry point for the Bollywood Song Pipeline.

Usage:
    python run_pipeline.py "romantic monsoon"
    python run_pipeline.py "heartbreak" --singer "Shreya Ghoshal"
    python run_pipeline.py "celebration" --duration 60 --output-format mp3
"""
import argparse
import sys

from src.exceptions import PipelineError, ValidationError
from src.pipeline import Pipeline


def main() -> int:
    """Parse arguments, validate CLI-level constraints, and run the pipeline.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(
        description="Generate a Bollywood song from a mood description"
    )
    parser.add_argument(
        "mood",
        type=str,
        help="Mood description (e.g., 'romantic monsoon', 'heartbreak', 'celebration')",
    )
    parser.add_argument(
        "--singer",
        type=str,
        default=None,
        help="Singer name to use for voice cloning (default: Arijit Singh)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Target beat duration in seconds (10-120)",
    )
    parser.add_argument(
        "--output-format",
        choices=["wav", "mp3"],
        default="wav",
        help="Output audio format (default: wav)",
    )
    args = parser.parse_args()

    # Validate --duration at CLI level before invoking the pipeline
    if args.duration is not None:
        if args.duration < 10 or args.duration > 120:
            print(
                "Error: Duration must be between 10 and 120 seconds",
                file=sys.stderr,
            )
            return 1

    try:
        pipeline = Pipeline(config_path="pipeline_config.yaml")
        output_path = pipeline.run(
            mood=args.mood,
            singer_name=args.singer,
            duration=args.duration,
            output_format=args.output_format,
        )
        print(f"Song generated: {output_path}")
        return 0
    except ValidationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except PipelineError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: An unexpected error occurred: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
