"""Command line flags built from the run configuration dataclasses."""

from __future__ import annotations

import argparse
import dataclasses
import typing
from collections.abc import Callable
from pathlib import Path

from ipg_box_jenkins.config import OUTPUT_LOG, RunConfig


def parse_bool(text: str) -> bool:
    """Parse ``true/false/1/0/yes/no`` into a bool.

    Args:
        text: Flag value.

    Returns:
        Parsed boolean.

    Raises:
        argparse.ArgumentTypeError: If the text is not a recognised boolean.
    """
    lowered = text.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def build_converter(annotation: object) -> Callable[[str], object]:
    """Return a function that converts a flag string to a config field's type.

    Args:
        annotation: Resolved type hint of the field.

    Returns:
        Converter; tuples are given as comma-separated values (``1,3,6,12``).
    """
    if typing.get_origin(annotation) is tuple:
        item_type = typing.get_args(annotation)[0]
        return lambda text: tuple(item_type(part) for part in text.split(",") if part)
    if annotation is bool:
        return parse_bool
    return typing.cast(Callable[[str], object], annotation)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one flag per config field.

    Returns:
        Configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ipg_box_jenkins", description="Reproduce the article's numbers and figures."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="use the current FRED vintage instead of the snapshot; results go to live/",
    )
    parser.add_argument(
        "--output-log",
        type=Path,
        default=None,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    for section in dataclasses.fields(RunConfig):
        section_config = getattr(RunConfig(), section.name)
        hints = typing.get_type_hints(type(section_config))
        group = parser.add_argument_group(section.name)
        for field in dataclasses.fields(section_config):
            default = getattr(section_config, field.name)
            shown = ",".join(map(str, default)) if isinstance(default, tuple) else default
            group.add_argument(
                f"--{section.name}-{field.name}".replace("_", "-"),
                dest=f"{section.name}__{field.name}",
                type=build_converter(hints[field.name]),
                default=None,
                metavar=type(default).__name__.upper(),
                help=f"default: {shown}",
            )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    """Apply command line overrides to the default ``RunConfig``.

    Args:
        args: Parsed arguments from ``build_parser``.

    Returns:
        Frozen run configuration.
    """
    defaults = RunConfig()
    sections = {}
    for section in dataclasses.fields(RunConfig):
        section_config = getattr(defaults, section.name)
        overrides = {
            field.name: value
            for field in dataclasses.fields(section_config)
            if (value := getattr(args, f"{section.name}__{field.name}")) is not None
        }
        sections[section.name] = dataclasses.replace(section_config, **overrides)
    return RunConfig(**sections)
