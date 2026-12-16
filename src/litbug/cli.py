"""Command-line interface for litbug."""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Sequence

from litbug.bib import parse_bib_file
from litbug.matcher import match_entries
from litbug.report import (
    summarize_results,
    write_csv_report,
    write_html_report,
)
from litbug.scimago import (
    ScimagoDataset,
    ScimagoDownloadError,
    detect_csv_year,
    ensure_scimago_csv,
    import_scimago_csv,
    load_scimago_dataframe,
    validate_scimago_csv,
)


def _build_check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug",
        description=(
            "Check a BibTeX (.bib) file against SCImago Journal Rankings "
            "using Polars and generate CSV + HTML reports.\n\n"
            "Subcommands:\n"
            "  litbug <file.bib>       Analyze a BibTeX file (default)\n"
            "  litbug update           Check/download latest SCImago CSV\n"
            "  litbug import <csv>     Import a browser-downloaded SCImago CSV"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "bib_file",
        type=pathlib.Path,
        help="Path to the input BibTeX (.bib) file.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Directory for generated CSV and HTML reports (default: '.').",
    )
    parser.add_argument(
        "--csv-out",
        type=pathlib.Path,
        default=None,
        help="Explicit output path for the CSV report.",
    )
    parser.add_argument(
        "--html-out",
        type=pathlib.Path,
        default=None,
        help="Explicit output path for the HTML report.",
    )
    parser.add_argument(
        "--min-quartile",
        choices=["Q1", "Q2", "Q3", "Q4"],
        default="Q1",
        help=(
            "Minimum acceptable SCImago quartile. Entries worse than this "
            "quartile or unranked are marked low_quality=1 (default: Q1)."
        ),
    )
    parser.add_argument(
        "--no-low-quality",
        action="store_true",
        help="Omit the binary low_quality column from CSV and HTML reports.",
    )
    parser.add_argument(
        "--flag-preprints",
        action="store_true",
        help=(
            "Mark preprints/unpublished entries as low_quality=1 "
            "(excluded by default)."
        ),
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Use a specific SCImago ranking year instead of auto-detecting.",
    )
    parser.add_argument(
        "--scimago-csv",
        type=pathlib.Path,
        default=None,
        help="Use a local SCImago CSV file directly without downloading.",
    )
    parser.add_argument(
        "--force-update",
        action="store_true",
        help="Force checking/redownloading SCImago CSV data.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached SCImago CSV only; do not make network requests.",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Override the SCImago cache directory.",
    )
    return parser


def _build_update_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug update",
        description="Check for and download the latest SCImago CSV.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Download a specific SCImago year.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force redownload even if already cached/checked today.",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Override the SCImago cache directory.",
    )
    return parser


def _build_import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug import",
        description="Validate and cache a local SCImago CSV file.",
    )
    parser.add_argument(
        "csv_file",
        type=pathlib.Path,
        help="Path to a SCImago CSV downloaded from scimagojr.com.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help=(
            "Ranking year (auto-detected from CSV header/filename if omitted)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Override the SCImago cache directory.",
    )
    return parser


def _resolve_local_scimago(csv_path: pathlib.Path) -> ScimagoDataset:
    if not csv_path.exists():
        raise FileNotFoundError(f"SCImago CSV not found: {csv_path}")
    raw = csv_path.read_bytes()
    is_valid, detected_year, reason = validate_scimago_csv(raw)
    if not is_valid:
        raise ScimagoDownloadError(
            f"Invalid SCImago CSV '{csv_path}': {reason}"
        )
    first_line = raw.splitlines()[0].decode("utf-8", errors="replace")
    year = detected_year or detect_csv_year(first_line)
    return ScimagoDataset(year=year, path=csv_path, source="local")


def _run_update(args: Sequence[str]) -> int:
    parsed = _build_update_parser().parse_args(args)
    dataset = ensure_scimago_csv(
        cache_dir=parsed.cache_dir,
        year=parsed.year,
        force_update=parsed.force,
    )
    if dataset.warning:
        print(f"Warning: {dataset.warning}", file=sys.stderr)
    print(
        f"SCImago {dataset.year} CSV ready ({dataset.source}): {dataset.path}"
    )
    return 0


def _run_import(args: Sequence[str]) -> int:
    parsed = _build_import_parser().parse_args(args)
    dataset = import_scimago_csv(
        source_path=parsed.csv_file,
        cache_dir=parsed.cache_dir,
        year=parsed.year,
    )
    print(f"Imported SCImago {dataset.year} CSV into cache: {dataset.path}")
    return 0


def _run_check(args: Sequence[str]) -> int:
    parsed = _build_check_parser().parse_args(args)

    if parsed.scimago_csv is not None:
        dataset = _resolve_local_scimago(parsed.scimago_csv)
    else:
        dataset = ensure_scimago_csv(
            cache_dir=parsed.cache_dir,
            year=parsed.year,
            force_update=parsed.force_update,
            offline=parsed.offline,
        )

    if dataset.warning:
        print(f"Warning: {dataset.warning}", file=sys.stderr)

    entries = parse_bib_file(parsed.bib_file)
    scimago_df = load_scimago_dataframe(dataset.path)

    include_low_quality = not parsed.no_low_quality
    results_df = match_entries(
        entries=entries,
        scimago_df=scimago_df,
        min_quartile=parsed.min_quartile,
        include_low_quality=include_low_quality,
        flag_preprints=parsed.flag_preprints,
    )

    stem = parsed.bib_file.stem
    csv_out = parsed.csv_out or (parsed.output_dir / f"{stem}_report.csv")
    html_out = parsed.html_out or (parsed.output_dir / f"{stem}_report.html")

    write_csv_report(results_df, csv_out)
    write_html_report(
        df=results_df,
        output_path=html_out,
        bib_name=parsed.bib_file.name,
        scimago_year=dataset.year,
        min_quartile=parsed.min_quartile,
        flag_preprints=parsed.flag_preprints,
    )

    summary = summarize_results(results_df)
    print(
        f"litbug analyzed {summary['total']} entries using SCImago "
        f"{dataset.year or 'local'} ({dataset.source})"
    )
    print(
        f"  Q1: {summary['Q1']} | Q2: {summary['Q2']} | "
        f"Q3: {summary['Q3']} | Q4: {summary['Q4']} | "
        f"Preprints: {summary['preprints']} | "
        f"Unranked: {summary['unranked']} | "
        f"Not Found: {summary['not_found']}"
    )
    if include_low_quality:
        preprint_note = (
            "including preprints"
            if parsed.flag_preprints
            else "excluding preprints"
        )
        print(
            f"  Low quality (> {parsed.min_quartile}, {preprint_note}): "
            f"{summary['low_quality']} / {summary['total']}"
        )
    print(f"  CSV report:  {csv_out}")
    print(f"  HTML report: {html_out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``litbug``.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success, 1 on error).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "update":
            return _run_update(args[1:])
        if args and args[0] == "import":
            return _run_import(args[1:])
        return _run_check(args)
    except (FileNotFoundError, ScimagoDownloadError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
