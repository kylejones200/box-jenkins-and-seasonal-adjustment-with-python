"""Tests for CLI flag parsing into the frozen run config."""

import logging
from pathlib import Path

from ipg_box_jenkins import cli, options, reporting
from ipg_box_jenkins.config import OUTPUT_LOG, REPO_ROOT, RunConfig


def test_defaults_are_article_values() -> None:
    config = options.build_config(options.build_parser().parse_args([]))
    assert config == RunConfig()
    assert config.benchmark.horizons_months == (1, 3, 6, 12)


def test_overrides_parse_each_type() -> None:
    args = options.build_parser().parse_args(
        [
            "--benchmark-horizons-months",
            "1,2",
            "--benchmark-last-origin",
            "2016-12-01",
            "--output-figures-dir",
            "out",
            "--output-show",
            "false",
        ]
    )
    config = options.build_config(args)
    assert config.benchmark.horizons_months == (1, 2)
    assert config.benchmark.last_origin == "2016-12-01"
    assert config.output.figures_dir == Path("out")
    assert config.output.show is False


def test_live_run_leaves_committed_results_alone() -> None:
    config = cli.redirect_live_output(RunConfig())
    assert config.output.figures_dir == REPO_ROOT / "live" / "figures"
    assert cli.choose_output_log(None, live=True) == REPO_ROOT / "live" / "output.log"
    assert cli.choose_output_log(None, live=False) == OUTPUT_LOG


def test_output_log_receives_reported_lines(tmp_path) -> None:
    output_log = tmp_path / "logs" / "output.log"
    handler = reporting.configure_logging(output_log)
    try:
        logging.getLogger("ipg_box_jenkins").info("a result")
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    assert output_log.read_text(encoding="utf-8") == "a result\n"


def test_logged_paths_are_relative() -> None:
    assert reporting.format_path(REPO_ROOT / "figures" / "a.png") == "figures/a.png"
    assert reporting.format_path(Path("/elsewhere/a.png")) == "a.png"
