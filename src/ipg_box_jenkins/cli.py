"""Command line entry point: reproduce the article's numbers and figures.

Run ``python -m ipg_box_jenkins``. Every config field is a flag named
``--<section>-<field>`` (for example ``--benchmark-last-origin 2016-12-01``).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path

from ipg_box_jenkins import plotting, reporting
from ipg_box_jenkins.config import (
    OUTPUT_LOG,
    REPO_ROOT,
    SNAPSHOT_DATE,
    OutputConfig,
    RunConfig,
)
from ipg_box_jenkins.data import fetch_live, load_snapshot
from ipg_box_jenkins.options import build_config, build_parser
from ipg_box_jenkins.run import run_article

LIVE_DIR = REPO_ROOT / "live"  # git-ignored results of --live runs

logger = logging.getLogger(__name__)


def redirect_live_output(config: RunConfig) -> RunConfig:
    """Send the figures of a ``--live`` run to ``live/`` unless a directory was chosen.

    Args:
        config: Run settings.

    Returns:
        Run settings that leave the committed figures untouched.
    """
    if config.output.figures_dir != OutputConfig().figures_dir:
        return config
    output = dataclasses.replace(config.output, figures_dir=LIVE_DIR / "figures")
    return dataclasses.replace(config, output=output)


def choose_output_log(requested: Path | None, live: bool) -> Path:
    """Return the log file of a run.

    Args:
        requested: Value of ``--output-log``, or None.
        live: Whether the run uses live FRED data.

    Returns:
        Log file path.
    """
    if requested is not None:
        return requested
    return LIVE_DIR / OUTPUT_LOG.name if live else OUTPUT_LOG


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and run the article.

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    args = build_parser().parse_args(argv)
    config = build_config(args)
    file_handler = reporting.configure_logging(choose_output_log(args.output_log, args.live))
    try:
        plotting.apply_style()
        if args.live:
            config = redirect_live_output(config)
            series_by_short = fetch_live(config.data)
            reporting.log_series(series_by_short, "FRED, current vintage")
        else:
            series_by_short = load_snapshot(config.data.snapshot_path)
            reporting.log_series(series_by_short, f"FRED snapshot of {SNAPSHOT_DATE}")
        run_article(series_by_short, config)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
