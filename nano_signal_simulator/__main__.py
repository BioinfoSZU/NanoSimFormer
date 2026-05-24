import sys
from argparse import ArgumentParser


def main():
    parser = ArgumentParser(
        prog="python -m nano_signal_simulator",
        description="NanoSimFormer — an end-to-end Transformer-based "
                    "nanopore signal simulator with basecaller guidance.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── simulate ──────────────────────────────────────────────────────────
    subparsers.add_parser(
        "simulate",
        help="Simulate nanopore signals from a reference genome/transcriptome or basecalled reads.",
        add_help=False,
    )

    # ── create_dataset ────────────────────────────────────────────────────
    subparsers.add_parser(
        "create_dataset",
        help="Create a training dataset (signal/sequence/dwells .npy files) "
             "from an aligned BAM and POD5 file.",
        add_help=False,
    )

    # ── visualize ─────────────────────────────────────────────────────────
    subparsers.add_parser(
        "visualize",
        help="Launch an interactive web viewer to inspect dataset chunks "
             "(supports SSH port forwarding).",
        add_help=False,
    )

    # ── train ─────────────────────────────────────────────────────────────
    subparsers.add_parser(
        "train",
        help="Train a NanoSimFormer model with basecaller-guided CTC loss.",
        add_help=False,
    )

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        sys.exit(0)

    command = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]

    if command == "simulate":
        from .main import main as simulate_main
        simulate_main()

    elif command == "create_dataset":
        from .create_dataset import cli_main
        cli_main()

    elif command == "visualize":
        from .visualize_dataset import main as visualize_main
        visualize_main()

    elif command == "train":
        from .train import cli_main as train_main
        train_main()

    else:
        parser.print_help()
        print(f"\nError: unknown command '{command}'")
        sys.exit(1)


if __name__ == "__main__":
    main()
