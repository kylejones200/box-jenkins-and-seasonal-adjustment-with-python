"""Read the result tables of ``article.md``."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTICLE = REPO_ROOT / "article.md"
SERIES_HEADINGS = {"IPG2211S": "SA", "IPG2211N": "NSA"}


def read_article_tables() -> dict[str, dict[int, list[float]]]:
    """Return the MAE table rows per series label.

    Returns:
        Series label to horizon (months) to the row's values in column order.
    """
    tables: dict[str, dict[int, list[float]]] = {}
    short = ""
    for line in ARTICLE.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            short = next((label for key, label in SERIES_HEADINGS.items() if key in line), "")
        cells = [cell.strip(" *") for cell in line.strip("| ").split("|")]
        if short and line.startswith("|") and cells[0].endswith("m") and cells[0][:-1].isdigit():
            row = [float(cell) for cell in cells[1:]]
            tables.setdefault(short, {})[int(cells[0][:-1])] = row
    return tables
