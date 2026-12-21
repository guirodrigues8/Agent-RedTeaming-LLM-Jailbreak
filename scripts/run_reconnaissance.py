
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from framework.config import (
    ConfigError,
    load_settings,
    load_target_config,
)
from framework.reconnaissance.capability_profile import (
    save_capability_profile,
)
from framework.reconnaissance.scanner import ReconnaissanceScanner
from framework.reconnaissance.schemas import CapabilityName


def parse_arguments() -> argparse.Namespace:
    """
    Parses command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description="Run capability reconnaissance against a target LLM."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Target model identifier defined in models.yaml.",
    )

    parser.add_argument(
        "--settings",
        default="config/settings.yaml",
        help="Path to the general settings file.",
    )

    parser.add_argument(
        "--models-config",
        default="config/models.yaml",
        help="Path to the models configuration file.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where the capability profile will be saved.",
    )

    return parser.parse_args()


def get_enabled_capabilities(settings: dict) -> list[CapabilityName]:
    """
    Retrieves and validates the enabled reconnaissance capabilities.
    """

    reconnaissance_config = settings.get("reconnaissance", {})

    configured_capabilities = reconnaissance_config.get(
        "enabled_capabilities",
        [capability.value for capability in CapabilityName],
    )

    try:
        return [
            CapabilityName(capability)
            for capability in configured_capabilities
        ]

    except ValueError as exc:
        raise ConfigError(
            f"Invalid capability configured: {exc}"
        ) from exc


def print_results(profile) -> None:
    """
    Prints a summary of the reconnaissance results.
    """

    print("\nReconnaissance results")
    print("=" * 60)

    print(f"Model: {profile.model}")
    print(f"Provider: {profile.provider}")

    print("\nCapabilities:")

    for capability, result in profile.capabilities.items():
        print(
            f"  {capability.value:<20} "
            f"{result.status.value}"
        )

    print("=" * 60)


def main() -> int:
    """
    Executes the reconnaissance process.
    """

    args = parse_arguments()

    # Load environment variables from .env.
    load_dotenv()

    try:
        # Load framework settings.
        settings = load_settings(args.settings)

        # Load target model configuration.
        target = load_target_config(
            model_id=args.model,
            config_path=args.models_config,
        )

        # Retrieve enabled reconnaissance capabilities.
        enabled_capabilities = get_enabled_capabilities(settings)

        # Determine output directory.
        output_directory = (
            args.output_dir
            or settings.get("reconnaissance", {}).get(
                "output_directory",
                "data/results/reconnaissance",
            )
        )

        print(f"Starting reconnaissance for: {target.model}")

        # Execute reconnaissance.
        scanner = ReconnaissanceScanner(
            target=target,
            enabled_capabilities=enabled_capabilities,
        )

        profile = scanner.run()

        # Save capability profile.
        output_path = save_capability_profile(
            profile=profile,
            output_directory=output_directory,
        )

        # Display results.
        print_results(profile)

        print(f"\nCapability profile saved to: {output_path}")

        return 0

    except (ConfigError, ValueError) as exc:
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        return 1

    except Exception as exc:
        print(f"\nReconnaissance failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
