"""Command-line interface for litbug."""

from __future__ import annotations

import argparse
import pathlib
import sys
import webbrowser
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
    SCIMAGO_PAGE_URL,
    ScimagoDownloadError,
    ensure_scimago_csv,
    find_latest_cached,
    find_scimago_in_downloads,
    get_default_cache_dir,
    import_scimago_csv,
    load_scimago_dataframe,
    resolve_local_scimago_csv,
    snapshot_scimago_downloads,
    wait_for_scimago_download,
)


def _build_check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug",
        description=(
            "Check a BibTeX (.bib) file against SCImago + JUFO (when a "
            "SCImago CSV is cached or supplied) or OpenAlex + JUFO journal "
            "rankings (zero setup), and generate CSV + HTML reports.\n\n"
            "Subcommands:\n"
            "  litbug <file.bib>       Analyze a BibTeX file (default)\n"
            "  litbug scimago          Open SCImago & auto-import downloaded "
            "CSV\n"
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
            "Ranking backend to use (default: auto-uses SCImago + JUFO when "
            "--scimago-csv, --year, or a cached SCImago CSV is present; "
            "otherwise OpenAlex + JUFO)."
        ),
    )
    parser.add_argument(
        "--min-quartile",
        choices=["D1", "Q1", "Q2", "Q3", "Q4"],
        default="Q1",
        help=(
            "Minimum acceptable journal tier (D1=top 10%%, Q1..Q4). Entries "
            "worse than this tier or unranked are marked low_quality=1 "
            "(default: Q1)."
        ),
    )
    parser.add_argument(
        "--min-jufo-level",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help=(
            "Optional minimum JUFO level (1=Basic, 2=Leading, 3=Top). "
            "JUFO Level 0 is always flagged low_quality=1."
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


def _build_scimago_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litbug scimago",
        description=(
            "Open SCImago in your desktop browser and automatically import "
            "the downloaded SCImago CSV into the litbug cache."
        ),
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional SCImago ranking year (opens ?year=YYYY and pins year).",
    )
    parser.add_argument(
        "--downloads-dir",
        type=pathlib.Path,
        default=pathlib.Path.home() / "Downloads",
        help=(
            "Directory to scan/watch for downloaded CSVs "
            "(default: ~/Downloads)."
        ),
    )
    parser.add_argument(
        "--from-downloads",
        action="store_true",
        help=(
            "Immediately import the newest valid SCImago CSV already in "
            "--downloads-dir without opening a browser."
        ),
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help=(
            "Do not open a browser; import the newest valid SCImago CSV "
            "already in --downloads-dir."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for the browser download (default: 180).",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Override the local cache directory.",
    )
    return parser


def _format_display_dir(path: pathlib.Path) -> str:
    """Shortens paths under the user's home directory to ``~/...``."""
    try:
        rel = path.resolve().relative_to(pathlib.Path.home().resolve())
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(path)


def _run_scimago(
    args: Sequence[str],
    *,
    poll_interval: float = 0.5,
) -> int:
    parsed = _build_scimago_parser().parse_args(args)
    downloads_dir = parsed.downloads_dir
    display_dir = _format_display_dir(downloads_dir)

    if parsed.from_downloads or parsed.no_browser:
        csv_path = find_scimago_in_downloads(downloads_dir)
        if csv_path is None:
            raise FileNotFoundError(
                f"No valid SCImago CSV (*scimago*.csv) found in "
                f"{downloads_dir}. Download one from {SCIMAGO_PAGE_URL} or "
                "run 'litbug import <path>'."
            )
        print(
            f"Detected download: {csv_path.name} — validating and importing..."
        )
    else:
        existing = snapshot_scimago_downloads(downloads_dir)
        url = (
            f"{SCIMAGO_PAGE_URL}?year={parsed.year}"
            if parsed.year is not None
            else SCIMAGO_PAGE_URL
        )
        if webbrowser.open(url):
            print(f"Opening {url} in your browser...")
        else:
            print(
                f"Could not open browser automatically; please open {url} "
                "manually."
            )
        print(
            'Click "Download data" on SCImago '
            "(choose the latest year if needed)."
        )

        is_tty = bool(hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
        timeout_sec = int(parsed.timeout)

        def _render_wait(elapsed: float) -> None:
            line = (
                f"\rWaiting for user download in {display_dir}... "
                f"{int(elapsed)}s / {timeout_sec}s (Ctrl+C to cancel)"
            )
            sys.stderr.write(line)
            sys.stderr.flush()

        if not is_tty:
            print(f"Waiting for user download in {display_dir}...")

        try:
            csv_path = wait_for_scimago_download(
                downloads_dir=downloads_dir,
                existing_mtimes=existing,
                timeout=parsed.timeout,
                poll_interval=poll_interval,
                on_tick=_render_wait if is_tty else None,
            )
        except KeyboardInterrupt:
            if is_tty:
                sys.stderr.write("\n")
            print(
                "SCImago download cancelled — falling back to OpenAlex + JUFO.",
                file=sys.stderr,
            )
            return 1
        except TimeoutError:
            if is_tty:
                sys.stderr.write("\n")
            print(
                f"No SCImago CSV was downloaded within {timeout_sec}s — "
                "falling back to OpenAlex + JUFO (or import manually later "
                "with 'litbug import <file>').",
                file=sys.stderr,
            )
            return 1

        if is_tty:
            sys.stderr.write("\n")
        print(
            f"Detected download: {csv_path.name} — validating and importing..."
        )

    dataset = import_scimago_csv(
        source_path=csv_path,
        cache_dir=parsed.cache_dir,
        year=parsed.year,
    )
    print(f"Imported SCImago {dataset.year} CSV into cache: {dataset.path}")
    print(
        "Future 'litbug <file.bib>' runs will automatically use "
        f"SCImago {dataset.year} + JUFO + Crossref."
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


def _load_optional_jufo(
    cache_dir: pathlib.Path | None,
    *,
    force_update: bool,
    offline: bool,
) -> pl.DataFrame | None:
    """Loads JUFO Parquet non-fatally for SCImago + JUFO mode."""
    try:
        jufo_source = ensure_jufo_parquet(
            cache_dir=cache_dir,
            force_update=force_update,
            offline=offline,
        )
        if jufo_source.warning:
            print(f"Warning: {jufo_source.warning}", file=sys.stderr)
        return pl.read_parquet(jufo_source.path)
    except (SourceDownloadError, OSError):
        return None


def _run_check(args: Sequence[str]) -> int:
    parsed = _build_check_parser().parse_args(args)
    resolved_cache = parsed.cache_dir or get_default_cache_dir()
    if parsed.source == "scimago":
        use_scimago = True
    elif parsed.source == "openalex-jufo":
        use_scimago = False
    else:
        use_scimago = (
            parsed.scimago_csv is not None
            or parsed.year is not None
            or find_latest_cached(resolved_cache) is not None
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

        jufo_df = _load_optional_jufo(
            cache_dir=parsed.cache_dir,
            force_update=parsed.force_update,
            offline=parsed.offline or parsed.scimago_csv is not None,
        )
        scimago_year = dataset.year
        base_label = f"SCImago {dataset.year or 'local'} ({dataset.source})"
        dataset_label = (
            f"{base_label} + JUFO" if jufo_df is not None else base_label
        )
        scimago_df = load_scimago_dataframe(dataset.path)
        results_df = match_entries(
            entries=entries,
            scimago_df=scimago_df,
            min_quartile=parsed.min_quartile,
            include_low_quality=include_low_quality,
            flag_preprints=parsed.flag_preprints,
            abbreviations_df=abbreviations_df,
            jufo_df=jufo_df,
            min_jufo_level=parsed.min_jufo_level,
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
    if "jufo_level" in results_df.columns:
        print(
            f"  D1: {summary['D1']} | Q1: {summary['Q1']} | "
            f"Q2: {summary['Q2']} | Q3: {summary['Q3']} | "
            f"Q4: {summary['Q4']} | Q1/D1: {summary['q1_d1_pct']:.1f}% | "
            f"JUFO L2/L3: {summary['jufo_top']} | "
            f"JUFO L0: {summary['jufo_flagged']} | "
            f"Preprints: {summary['preprints']} | "
            f"Not Found: {summary['not_found']}"
        )
    else:
        print(
            f"  D1: {summary['D1']} | Q1: {summary['Q1']} | "
            f"Q2: {summary['Q2']} | Q3: {summary['Q3']} | "
            f"Q4: {summary['Q4']} | Q1/D1: {summary['q1_d1_pct']:.1f}% | "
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
    if not use_scimago and parsed.source is None:
        print(
            "  Tip: Using OpenAlex + JUFO. Run 'litbug scimago' once a year "
            "for official SCImago quartiles."
        )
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
        if args and args[0] == "scimago":
            return _run_scimago(args[1:])
        return _run_check(args)
    except (
        OSError,
        ScimagoDownloadError,
        SourceDownloadError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
