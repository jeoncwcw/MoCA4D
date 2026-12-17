"""MoCA4D command line interface."""

import argparse
import importlib
import sys

COMMANDS = {
    "weights": ("weights", "Set up DA3 or verify the two MoCA4D branches"),
    "prepare": ("prepare", "Prepare a prompted clip from images, video or a recording"),
    "convert": ("datasets", "Convert a dataset to prompted clips and a manifest"),
    "cache": ("cache", "Cache frozen DA3 features"),
    "train": ("training", "Train the observation or motion branch"),
    "infer": ("inference", "Track prompted 3D boxes using RGB or a cache"),
    "evaluate": ("evaluation", "Score predictions or run a benchmark manifest"),
    "render": ("render", "Project the estimated boxes onto a video or contact sheet"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in COMMANDS:
        module, _ = COMMANDS[args[0]]
        return importlib.import_module(f".{module}", "moca4d").main(args[1:])
    parser = argparse.ArgumentParser(prog="moca4d", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    parser.parse_args(args)


if __name__ == "__main__":
    main()
