"""SCImago Journal Rank CSV fetching, caching, and Polars loading."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import re
import urllib.error
import urllib.request
from collections.abc import Callable

import polars as pl

SCIMAGO_URL_TEMPLATE = (
    "https://www.scimagojr.com/journalrank.php?year={year}&out=xls"
)
DEFAULT_USER_AGENT = "litbug/0.1.0"
LOOKBACK_YEARS = 3
METADATA_FILENAME = "metadata.json"

_YEAR_HEADER_RE = re.compile(r"Total Docs\.\s*\((\d{4})\)")
_YEAR_FILENAME_RE = re.compile(r"(19\d{2}|20\d{2})")


class ScimagoDownloadError(RuntimeError):
    """Raised when SCImago CSV data cannot be downloaded or validated."""


@dataclasses.dataclass(frozen=True)
class ScimagoDataset:
    """Resolved SCImago dataset on disk.

    Attributes:
        year: Ranking year represented by the CSV.
        path: Filesystem path to the CSV file.
        source: Where the file came from ("cache", "downloaded", or "local").
        warning: Optional non-fatal warning message (for example, fallback to
            cache when an update check was blocked).
    """

    year: int | None
    path: pathlib.Path
    source: str
    warning: str | None = None


def get_default_cache_dir() -> pathlib.Path:
    """Returns the default cache directory for downloaded SCImago CSVs."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return pathlib.Path(xdg_cache) / "litbug"
    return pathlib.Path.home() / ".cache" / "litbug"


def detect_csv_year(header_line: str) -> int | None:
    """Extracts the ranking year from a SCImago CSV header line if present.

    Args:
        header_line: First line of the SCImago CSV file.

    Returns:
        The 4-digit year found in a ``Total Docs. (YYYY)`` column, or None.
    """
    match = _YEAR_HEADER_RE.search(header_line)
    if match:
        return int(match.group(1))
    return None


def validate_scimago_csv(raw_bytes: bytes) -> tuple[bool, int | None, str]:
    """Validates that raw bytes look like a SCImago semicolon-delimited CSV.

    Args:
        raw_bytes: Downloaded or local file bytes.

    Returns:
        A tuple ``(is_valid, detected_year, error_reason)``.
    """
    if not raw_bytes or len(raw_bytes) < 20:
        return False, None, "Response is empty or too short to be a CSV."

    first_line = raw_bytes.splitlines()[0].decode("utf-8", errors="replace")
    first_line = first_line.lstrip("\ufeff").strip()
    lower_line = first_line.lower()
    if (
        lower_line.startswith("<!doctype")
        or lower_line.startswith("<html")
        or "<html" in lower_line
    ):
        return (
            False,
            None,
            "Received an HTML page instead of a SCImago CSV "
            "(the site may be presenting a bot challenge).",
        )

    columns = [col.strip().strip('"') for col in first_line.split(";")]
    if "Title" not in columns or "SJR" not in columns:
        return (
            False,
            None,
            "CSV header is missing required SCImago columns ('Title', 'SJR').",
        )

    return True, detect_csv_year(first_line), ""


def download_scimago_csv(year: int, timeout: float = 30.0) -> bytes:
    """Downloads a SCImago Journal Rank CSV for the given year.

    Args:
        year: Target SCImago ranking year.
        timeout: HTTP timeout in seconds.

    Returns:
        Raw bytes of the HTTP response body.

    Raises:
        ScimagoDownloadError: If the HTTP request fails or is blocked.
    """
    url = SCIMAGO_URL_TEMPLATE.format(year=year)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 403 and exc.headers.get("cf-mitigated"):
            raise ScimagoDownloadError(
                f"SCImago returned HTTP 403 (Cloudflare challenge) for {url}. "
                "Download the CSV manually in your browser and pass it via "
                "'--scimago-csv <file>' or cache it with "
                "'litbug import <file>'."
            ) from exc
        raise ScimagoDownloadError(
            f"HTTP {exc.code} while downloading {url}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise ScimagoDownloadError(
            f"Network error while downloading {url}: {exc.reason}"
        ) from exc


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache_csv_path(cache_dir: pathlib.Path, year: int) -> pathlib.Path:
    return cache_dir / f"scimago_{year}.csv"


def _load_metadata(cache_dir: pathlib.Path) -> dict[str, object]:
    meta_path = cache_dir / METADATA_FILENAME
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_metadata(
    cache_dir: pathlib.Path,
    latest_year: int,
    last_checked: str,
    sha256: str,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / METADATA_FILENAME
    payload = {
        "latest_year": latest_year,
        "last_checked": last_checked,
        "sha256": sha256,
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def find_latest_cached(
    cache_dir: pathlib.Path,
) -> tuple[int, pathlib.Path] | None:
    """Finds the newest cached ``scimago_<year>.csv`` file in ``cache_dir``.

    Args:
        cache_dir: Directory containing cached SCImago CSV files.

    Returns:
        ``(year, path)`` for the newest cached file, or None if none exist.
    """
    if not cache_dir.exists():
        return None

    candidates: list[tuple[int, pathlib.Path]] = []
    for path in cache_dir.glob("scimago_*.csv"):
        match = re.fullmatch(r"scimago_(\d{4})\.csv", path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0]


def import_scimago_csv(
    source_path: pathlib.Path,
    cache_dir: pathlib.Path | None = None,
    year: int | None = None,
) -> ScimagoDataset:
    """Validates and copies a local SCImago CSV into the litbug cache.

    Args:
        source_path: Path to the downloaded SCImago CSV file.
        cache_dir: Cache directory override (defaults to standard cache dir).
        year: Explicit ranking year. If omitted, inferred from the CSV header
            or filename.

    Returns:
        The cached ``ScimagoDataset``.

    Raises:
        FileNotFoundError: If ``source_path`` does not exist.
        ScimagoDownloadError: If the file is not a valid SCImago CSV or the
            year cannot be determined.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"SCImago CSV not found: {source_path}")

    raw_bytes = source_path.read_bytes()
    is_valid, detected_year, error_reason = validate_scimago_csv(raw_bytes)
    if not is_valid:
        raise ScimagoDownloadError(
            f"Invalid SCImago CSV '{source_path}': {error_reason}"
        )

    resolved_year = year or detected_year
    if resolved_year is None:
        filename_match = _YEAR_FILENAME_RE.search(source_path.name)
        if filename_match:
            resolved_year = int(filename_match.group(1))
    if resolved_year is None:
        raise ScimagoDownloadError(
            "Could not infer the SCImago ranking year from the CSV header or "
            "filename. Please specify '--year YYYY'."
        )

    target_dir = cache_dir or get_default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = _cache_csv_path(target_dir, resolved_year)
    dest_path.write_bytes(raw_bytes)
    _save_metadata(
        cache_dir=target_dir,
        latest_year=resolved_year,
        last_checked=datetime.date.today().isoformat(),
        sha256=_sha256_bytes(raw_bytes),
    )
    return ScimagoDataset(year=resolved_year, path=dest_path, source="cache")


def ensure_scimago_csv(
    cache_dir: pathlib.Path | None = None,
    year: int | None = None,
    force_update: bool = False,
    offline: bool = False,
    today: datetime.date | None = None,
    fetcher: Callable[[int], bytes] | None = None,
) -> ScimagoDataset:
    """Ensures an up-to-date SCImago CSV is available in the local cache.

    Checks whether a newer SCImago year is available than what is currently
    cached and downloads it if so. When ``year`` is explicitly provided, fetches
    that specific year (using the cached copy unless ``force_update`` is True).

    Args:
        cache_dir: Cache directory override.
        year: Optional specific ranking year to use.
        force_update: Re-check/redownload even if already checked today.
        offline: Never perform network requests; use cached data only.
        today: Current date override (useful for deterministic testing).
        fetcher: Download callable override accepting ``year`` and returning
            raw CSV bytes.

    Returns:
        A ``ScimagoDataset`` pointing to the resolved CSV file.

    Raises:
        ScimagoDownloadError: If no usable CSV is available locally or remotely.
    """
    resolved_cache = cache_dir or get_default_cache_dir()
    resolved_today = today or datetime.date.today()
    fetch_fn = fetcher or download_scimago_csv

    if year is not None:
        cached_path = _cache_csv_path(resolved_cache, year)
        if cached_path.exists() and not force_update:
            return ScimagoDataset(year=year, path=cached_path, source="cache")
        if offline:
            raise ScimagoDownloadError(
                f"SCImago {year} CSV is not cached at {cached_path} and "
                "--offline was set."
            )
        raw_bytes = fetch_fn(year)
        is_valid, detected_year, reason = validate_scimago_csv(raw_bytes)
        if not is_valid:
            raise ScimagoDownloadError(
                f"Downloaded data for year {year} is invalid: {reason}"
            )
        if detected_year is not None and detected_year != year:
            raise ScimagoDownloadError(
                f"Requested SCImago year {year}, but server returned data for "
                f"{detected_year}."
            )
        resolved_cache.mkdir(parents=True, exist_ok=True)
        cached_path.write_bytes(raw_bytes)
        _save_metadata(
            cache_dir=resolved_cache,
            latest_year=year,
            last_checked=resolved_today.isoformat(),
            sha256=_sha256_bytes(raw_bytes),
        )
        return ScimagoDataset(year=year, path=cached_path, source="downloaded")

    cached = find_latest_cached(resolved_cache)
    metadata = _load_metadata(resolved_cache)
    cached_year = cached[0] if cached else None
    cached_path = cached[1] if cached else None

    if offline:
        if cached_path is not None:
            return ScimagoDataset(
                year=cached_year, path=cached_path, source="cache"
            )
        raise ScimagoDownloadError(
            "No cached SCImago CSV found and --offline was set. Provide a file "
            "with '--scimago-csv' or run 'litbug import <file>'."
        )

    # Skip network check if we already have this year's CSV or checked today.
    already_current = (
        cached_year is not None and cached_year >= resolved_today.year
    )
    checked_today = metadata.get("last_checked") == resolved_today.isoformat()
    if (
        cached_path is not None
        and not force_update
        and (already_current or checked_today)
    ):
        return ScimagoDataset(
            year=cached_year, path=cached_path, source="cache"
        )

    cached_hash = (
        _sha256_bytes(cached_path.read_bytes()) if cached_path else None
    )

    min_year = (
        cached_year + 1
        if cached_year is not None and not force_update
        else resolved_today.year - LOOKBACK_YEARS
    )
    candidate_years = list(range(resolved_today.year, min_year - 1, -1))

    last_error: str | None = None
    for candidate_year in candidate_years:
        try:
            raw_bytes = fetch_fn(candidate_year)
        except ScimagoDownloadError as exc:
            last_error = str(exc)
            continue

        is_valid, detected_year, reason = validate_scimago_csv(raw_bytes)
        if not is_valid:
            last_error = reason
            continue

        actual_year = detected_year or candidate_year
        new_hash = _sha256_bytes(raw_bytes)
        if (
            cached_year is not None
            and not force_update
            and (actual_year <= cached_year or new_hash == cached_hash)
        ):
            continue

        resolved_cache.mkdir(parents=True, exist_ok=True)
        dest_path = _cache_csv_path(resolved_cache, actual_year)
        dest_path.write_bytes(raw_bytes)
        _save_metadata(
            cache_dir=resolved_cache,
            latest_year=actual_year,
            last_checked=resolved_today.isoformat(),
            sha256=new_hash,
        )
        return ScimagoDataset(
            year=actual_year, path=dest_path, source="downloaded"
        )

    if cached_path is not None and cached_year is not None:
        _save_metadata(
            cache_dir=resolved_cache,
            latest_year=cached_year,
            last_checked=resolved_today.isoformat(),
            sha256=cached_hash or "",
        )
        warning = (
            f"Could not check/download a newer SCImago CSV ({last_error}); "
            f"using cached {cached_year} data."
            if last_error
            else None
        )
        return ScimagoDataset(
            year=cached_year,
            path=cached_path,
            source="cache",
            warning=warning,
        )

    raise ScimagoDownloadError(
        last_error
        or "Could not download a valid SCImago CSV for recent years. "
        "Download one manually from https://www.scimagojr.com/journalrank.php "
        "and pass it with '--scimago-csv <file>' or 'litbug import <file>'."
    )


def load_scimago_dataframe(csv_path: pathlib.Path) -> pl.DataFrame:
    """Loads a SCImago CSV into a normalized Polars DataFrame.

    SCImago exports use ';' as the field delimiter and ',' as the decimal
    separator.

    Args:
        csv_path: Path to the SCImago CSV file.

    Returns:
        A Polars DataFrame with normalized columns: ``scimago_rank``,
        ``scimago_title``, ``scimago_type``, ``scimago_issn_raw``, ``sjr``,
        ``sjr_quartile``, ``h_index``, ``publisher``, and ``country``.
    """
    raw_df = pl.read_csv(
        csv_path,
        separator=";",
        decimal_comma=True,
        encoding="utf8-lossy",
        truncate_ragged_lines=True,
        schema_overrides={
            "Title": pl.String,
            "Issn": pl.String,
            "SJR": pl.String,
            "SJR Best Quartile": pl.String,
            "Type": pl.String,
            "Publisher": pl.String,
            "Country": pl.String,
        },
    )

    columns = set(raw_df.columns)

    def _opt_str(col_name: str, alias: str) -> pl.Expr:
        if col_name in columns:
            return (
                pl.col(col_name).cast(pl.String).str.strip_chars().alias(alias)
            )
        return pl.lit(None, dtype=pl.String).alias(alias)

    def _opt_int(col_name: str, alias: str) -> pl.Expr:
        if col_name in columns:
            return pl.col(col_name).cast(pl.Int64, strict=False).alias(alias)
        return pl.lit(None, dtype=pl.Int64).alias(alias)

    sjr_expr = (
        pl.col("SJR")
        .cast(pl.String)
        .str.strip_chars()
        .str.replace(",", ".", literal=True)
        .cast(pl.Float64, strict=False)
        .alias("sjr")
    )

    quartile_expr = (
        pl.when(
            pl.col("SJR Best Quartile")
            .cast(pl.String)
            .str.strip_chars()
            .is_in(["Q1", "Q2", "Q3", "Q4"])
        )
        .then(pl.col("SJR Best Quartile").cast(pl.String).str.strip_chars())
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("sjr_quartile")
    )

    return raw_df.select(
        [
            _opt_int("Rank", "scimago_rank"),
            _opt_str("Title", "scimago_title"),
            _opt_str("Type", "scimago_type"),
            _opt_str("Issn", "scimago_issn_raw"),
            sjr_expr,
            quartile_expr,
            _opt_int("H index", "h_index"),
            _opt_str("Publisher", "publisher"),
            _opt_str("Country", "country"),
        ]
    )
