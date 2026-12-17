"""Command-line interface for litbug."""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Sequence

import polars as pl

from litbug.bib import parse_bib_file
from litbug.citations import (
    enrich_entries_with_citations,
    fetch_paper_citations,
)
from litbug.matcher import match_entries, match_entries_openalex_jufo
from litbug.openalex_jufo import (
    SourceDownloadError,
    ensure_abbreviations_parquet,
    ensure_jufo_parquet,
    ensure_openalex_parquet,
)
from litbug.report import (
    summarize_results,
    write_csv_report,
    write_html_report,
)
from litbug.scimago import (
    ScimagoDownloadError,
    ensure_scimago_csv,
    import_scimago_csv,
    load_scimago_dataframe,
    resolve_local_scimago_csv,
)


def _build_check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug",
        description=(
            "Check a BibTeX (.bib) file against OpenAlex + JUFO journal "
            "rankings (auto-downloaded, zero setup) or an optional SCImago "
            "CSV, and generate CSV + HTML reports.\n\n"
            "Subcommands:\n"
            "  litbug <file.bib>       Analyze a BibTeX file (default)\n"
            "  litbug update           Download/refresh cached ranking data\n"
            "  litbug import <csv>     Import a local SCImago CSV into cache"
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
        "--source",
        choices=["openalex-jufo", "scimago"],
        default=None,
        help=(
            "Ranking backend to use (default: openalex-jufo; automatically "
            "switches to scimago when --scimago-csv or --year is set)."
        ),
    )
    parser.add_argument(
        "--min-quartile",
        choices=["Q1", "Q2", "Q3", "Q4"],
        default="Q1",
        help=(
            "Minimum acceptable journal quartile. Entries worse than this "
            "quartile or unranked are marked low_quality=1 (default: Q1)."
        ),
    )
    parser.add_argument(
        "--min-jufo-level",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help=(
            "Optional minimum JUFO level (1=Basic, 2=Leading, 3=Top) in "
            "OpenAlex+JUFO mode. JUFO Level 0 is always flagged low_quality=1."
        ),
    )
    parser.add_argument(
        "--no-low-quality",
        action="store_true",
        help="Omit the binary low_quality column from CSV and HTML reports.",
    )
    parser.add_argument(
        "--no-citations",
        action="store_true",
        help="Skip fetching per-paper citation counts from Crossref.",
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
        "--scimago-csv",
        type=pathlib.Path,
        default=None,
        help="Use a local SCImago CSV file instead of OpenAlex + JUFO.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Use a specific SCImago ranking year (implies --source scimago).",
    )
    parser.add_argument(
        "--force-update",
        action="store_true",
        help="Force checking/redownloading cached ranking data.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached ranking data only; do not make network requests.",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Override the local cache directory.",
    )
    return parser


def _build_update_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug update",
        description="Download or refresh cached journal ranking datasets.",
    )
    parser.add_argument(
        "--source",
        choices=["openalex-jufo", "scimago"],
        default="openalex-jufo",
        help="Which dataset backend to update (default: openalex-jufo).",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Specific SCImago year (only used with --source scimago).",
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
        help="Override the local cache directory.",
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
        help="Override the local cache directory.",
    )
    return parser


def _run_update(args: Sequence[str]) -> int:
    parsed = _build_update_parser().parse_args(args)
    if parsed.source == "scimago" or parsed.year is not None:
        dataset = ensure_scimago_csv(
            cache_dir=parsed.cache_dir,
            year=parsed.year,
            force_update=parsed.force,
        )
        if dataset.warning:
            print(f"Warning: {dataset.warning}", file=sys.stderr)
        print(
            f"SCImago {dataset.year} CSV ready ({dataset.source}): "
            f"{dataset.path}"
        )
        return 0

    oa_source = ensure_openalex_parquet(
        cache_dir=parsed.cache_dir,
        force_update=parsed.force,
    )
    jufo_source = ensure_jufo_parquet(
        cache_dir=parsed.cache_dir,
        force_update=parsed.force,
    )
    abbr_source = ensure_abbreviations_parquet(
        cache_dir=parsed.cache_dir,
        force_update=parsed.force,
    )
    for src in (oa_source, jufo_source, abbr_source):
        if src is not None and src.warning:
            print(f"Warning: {src.warning}", file=sys.stderr)
    print(
        f"OpenAlex ({oa_source.version}, {oa_source.source}): {oa_source.path}"
    )
    print(
        f"JUFO ({jufo_source.version}, {jufo_source.source}): "
        f"{jufo_source.path}"
    )
    if abbr_source is not None:
        print(
            f"Abbreviations ({abbr_source.version}, {abbr_source.source}): "
            f"{abbr_source.path}"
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
    use_scimago = (
        parsed.source == "scimago"
        or parsed.scimago_csv is not None
        or parsed.year is not None
    )

    parse_result = parse_bib_file(parsed.bib_file)
    if parse_result.failed_lines:
        lines_text = ", ".join(str(line) for line in parse_result.failed_lines)
        count = len(parse_result.failed_lines)
        noun = "entry" if count == 1 else "entries"
        print(
            f"Warning: skipped {count} malformed BibTeX {noun} "
            f"(line(s): {lines_text}).",
            file=sys.stderr,
        )

    entries = parse_result.entries
    if not parsed.no_citations:
        citation_map, cite_warning = fetch_paper_citations(
            entries=entries,
            cache_dir=parsed.cache_dir,
            offline=parsed.offline,
            force_update=parsed.force_update,
        )
        if cite_warning:
            print(f"Warning: {cite_warning}", file=sys.stderr)
        entries = enrich_entries_with_citations(entries, citation_map)

    include_low_quality = not parsed.no_low_quality
    scimago_year: int | None = None

    abbr_source = ensure_abbreviations_parquet(
        cache_dir=parsed.cache_dir,
        force_update=parsed.force_update,
        offline=parsed.offline or parsed.scimago_csv is not None,
    )
    if abbr_source is not None and abbr_source.warning:
        print(f"Warning: {abbr_source.warning}", file=sys.stderr)
    abbreviations_df = (
        pl.read_parquet(abbr_source.path) if abbr_source is not None else None
    )

    if use_scimago:
        if parsed.scimago_csv is not None:
            dataset = resolve_local_scimago_csv(
                parsed.scimago_csv, year=parsed.year
            )
        else:
            dataset = ensure_scimago_csv(
                cache_dir=parsed.cache_dir,
                year=parsed.year,
                force_update=parsed.force_update,
                offline=parsed.offline,
            )
        if dataset.warning:
            print(f"Warning: {dataset.warning}", file=sys.stderr)

        scimago_year = dataset.year
        dataset_label = f"SCImago {dataset.year or 'local'} ({dataset.source})"
        scimago_df = load_scimago_dataframe(dataset.path)
        results_df = match_entries(
            entries=entries,
            scimago_df=scimago_df,
            min_quartile=parsed.min_quartile,
            include_low_quality=include_low_quality,
            flag_preprints=parsed.flag_preprints,
            abbreviations_df=abbreviations_df,
        )
    else:
        oa_source = ensure_openalex_parquet(
            cache_dir=parsed.cache_dir,
            force_update=parsed.force_update,
            offline=parsed.offline,
        )
        jufo_source = ensure_jufo_parquet(
            cache_dir=parsed.cache_dir,
            force_update=parsed.force_update,
            offline=parsed.offline,
        )
        for src in (oa_source, jufo_source):
            if src.warning:
                print(f"Warning: {src.warning}", file=sys.stderr)

        dataset_label = f"OpenAlex ({oa_source.version}) + JUFO"
        oa_df = pl.read_parquet(oa_source.path)
        jufo_df = pl.read_parquet(jufo_source.path)
        results_df = match_entries_openalex_jufo(
            entries=entries,
            openalex_df=oa_df,
            jufo_df=jufo_df,
            min_quartile=parsed.min_quartile,
            min_jufo_level=parsed.min_jufo_level,
            include_low_quality=include_low_quality,
            flag_preprints=parsed.flag_preprints,
            abbreviations_df=abbreviations_df,
        )

    summary = summarize_results(results_df)
    stem = parsed.bib_file.stem
    csv_out = parsed.csv_out or (parsed.output_dir / f"{stem}_report.csv")
    html_out = parsed.html_out or (parsed.output_dir / f"{stem}_report.html")

    write_csv_report(results_df, csv_out)
    write_html_report(
        df=results_df,
        output_path=html_out,
        bib_name=parsed.bib_file.name,
        scimago_year=scimago_year,
        min_quartile=parsed.min_quartile,
        flag_preprints=parsed.flag_preprints,
        summary=summary,
        failed_lines=parse_result.failed_lines,
        dataset_label=dataset_label,
        min_jufo_level=parsed.min_jufo_level,
    )

    print(f"litbug analyzed {summary['total']} entries using {dataset_label}")
    if use_scimago:
        print(
            f"  Q1: {summary['Q1']} | Q2: {summary['Q2']} | "
            f"Q3: {summary['Q3']} | Q4: {summary['Q4']} | "
            f"Preprints: {summary['preprints']} | "
            f"Unranked: {summary['unranked']} | "
            f"Not Found: {summary['not_found']}"
        )
    else:
        print(
            f"  Q1: {summary['Q1']} | Q2: {summary['Q2']} | "
            f"Q3: {summary['Q3']} | Q4: {summary['Q4']} | "
            f"JUFO L2/L3: {summary['jufo_top']} | "
            f"JUFO L0: {summary['jufo_flagged']} | "
            f"Preprints: {summary['preprints']} | "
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
    except (
        OSError,
        ScimagoDownloadError,
        SourceDownloadError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
