"""SCImago Journal Rank CSV fetching, caching, and Polars loading."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable

import polars as pl

SCIMAGO_PAGE_URL = "https://www.scimagojr.com/journalrank.php"
SCIMAGO_URL_TEMPLATE = (
    "https://www.scimagojr.com/journalrank.php?year={year}&out=xls"
)
DEFAULT_USER_AGENT = "litbug/0.1.0"
LOOKBACK_YEARS = 3
METADATA_FILENAME = "metadata.json"

_PARTIAL_DOWNLOAD_SUFFIXES = (".crdownload", ".part", ".tmp")
_YEAR_HEADER_RE = re.compile(r"Total Docs\.\s*\((\d{4})\)")
_YEAR_FILENAME_RE = re.compile(r"(19\d{2}|20\d{2})")


class ScimagoDownloadError(RuntimeError):
    """Raised when SCImago CSV data cannot be downloaded or validated.

    Attributes:
        retryable: Whether trying an older year may still succeed.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        """Initializes the download error.

        Args:
            message: Human-readable explanation of the failure.
            retryable: False for site-wide errors (like HTTP 403 or network
                outages) where probing older years is pointless.
        """
        super().__init__(message)
        self.retryable = retryable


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


def _infer_filename_year(path: pathlib.Path) -> int | None:
    match = _YEAR_FILENAME_RE.search(path.name)
    return int(match.group(1)) if match else None


def validate_scimago_csv(raw_bytes: bytes) -> tuple[bool, int | None, str]:
    """Validates that raw bytes look like a SCImago semicolon-delimited CSV.

    Args:
        raw_bytes: Downloaded or local file bytes (or at least the first line).

    Returns:
        A tuple ``(is_valid, detected_year, error_reason)``.
    """
    if not raw_bytes or len(raw_bytes) < 10:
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
        if (
            exc.code == 403
            and exc.headers is not None
            and exc.headers.get("cf-mitigated")
        ):
            raise ScimagoDownloadError(
                f"SCImago returned HTTP 403 (Cloudflare challenge) for {url}. "
                "Download the CSV manually in your browser and pass it via "
                "'--scimago-csv <file>' or cache it with "
                "'litbug import <file>'.",
                retryable=False,
            ) from exc
        raise ScimagoDownloadError(
            f"HTTP {exc.code} while downloading {url}: {exc.reason}",
            retryable=exc.code == 404,
        ) from exc
    except urllib.error.URLError as exc:
        raise ScimagoDownloadError(
            f"Network error while downloading {url}: {exc.reason}",
            retryable=False,
        ) from exc


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache_csv_path(cache_dir: pathlib.Path, year: int) -> pathlib.Path:
    return cache_dir / f"scimago_{year}.csv"


def _atomic_write_bytes(dest_path: pathlib.Path, data: bytes) -> None:
    """Writes bytes via a temporary file and atomic ``os.replace``."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(data)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_cached_csv(
    cache_dir: pathlib.Path, year: int, raw_bytes: bytes
) -> pathlib.Path:
    dest_path = _cache_csv_path(cache_dir, year)
    _atomic_write_bytes(dest_path, raw_bytes)
    return dest_path


def _load_last_checked(cache_dir: pathlib.Path) -> str | None:
    meta_path = cache_dir / METADATA_FILENAME
    if not meta_path.exists():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("last_checked") if isinstance(payload, dict) else None
    return str(value) if value else None


def _save_last_checked(cache_dir: pathlib.Path, last_checked: str) -> None:
    meta_path = cache_dir / METADATA_FILENAME
    payload = json.dumps({"last_checked": last_checked}, indent=2).encode(
        "utf-8"
    )
    _atomic_write_bytes(meta_path, payload)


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


def resolve_local_scimago_csv(
    csv_path: pathlib.Path,
    year: int | None = None,
) -> ScimagoDataset:
    """Validates a local SCImago CSV file and infers its ranking year.

    Reads only the header line so large local CSVs are not copied into RAM
    twice before Polars loads them.

    Args:
        csv_path: Path to the local SCImago CSV file.
        year: Optional explicit ranking year override.

    Returns:
        A ``ScimagoDataset`` with ``source="local"``.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        IsADirectoryError: If ``csv_path`` points to a directory.
        ScimagoDownloadError: If the file header is not a valid SCImago CSV.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"SCImago CSV not found: {csv_path}")
    if csv_path.is_dir():
        raise IsADirectoryError(
            f"Expected a CSV file, got directory: {csv_path}"
        )

    with csv_path.open("rb") as handle:
        header_bytes = handle.readline()

    is_valid, detected_year, reason = validate_scimago_csv(header_bytes)
    if not is_valid:
        raise ScimagoDownloadError(
            f"Invalid SCImago CSV '{csv_path}': {reason}"
        )

    resolved_year = year or detected_year or _infer_filename_year(csv_path)
    return ScimagoDataset(year=resolved_year, path=csv_path, source="local")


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
    local_dataset = resolve_local_scimago_csv(source_path, year=year)
    if local_dataset.year is None:
        raise ScimagoDownloadError(
            "Could not infer the SCImago ranking year from the CSV header or "
            "filename. Please specify '--year YYYY'."
        )

    target_dir = cache_dir or get_default_cache_dir()
    dest_path = _write_cached_csv(
        target_dir, local_dataset.year, source_path.read_bytes()
    )
    _save_last_checked(target_dir, datetime.date.today().isoformat())
    return ScimagoDataset(
        year=local_dataset.year, path=dest_path, source="cache"
    )


def _iter_scimago_candidates(
    downloads_dir: pathlib.Path,
) -> list[pathlib.Path]:
    """Lists ``*scimago*.csv`` files in ``downloads_dir``, newest first."""
    if not downloads_dir.exists() or not downloads_dir.is_dir():
        return []

    candidates: list[tuple[float, pathlib.Path]] = []
    for path in downloads_dir.iterdir():
        lower_name = path.name.lower()
        if lower_name.endswith(_PARTIAL_DOWNLOAD_SUFFIXES):
            continue
        if "scimago" not in lower_name or not lower_name.endswith(".csv"):
            continue
        try:
            if not path.is_file():
                continue
            mtime = path.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, path))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in candidates]


def _is_valid_scimago_file(path: pathlib.Path) -> bool:
    """Checks whether ``path`` has a valid SCImago CSV header."""
    try:
        with path.open("rb") as handle:
            header_bytes = handle.readline()
    except OSError:
        return False
    is_valid, _, _ = validate_scimago_csv(header_bytes)
    return is_valid


def snapshot_scimago_downloads(
    downloads_dir: pathlib.Path,
) -> dict[pathlib.Path, float]:
    """Captures modification times of existing SCImago CSVs in a directory.

    Args:
        downloads_dir: Directory to snapshot (typically ``~/Downloads``).

    Returns:
        Mapping of existing candidate CSV paths to their ``st_mtime`` values.
    """
    snapshot: dict[pathlib.Path, float] = {}
    for path in _iter_scimago_candidates(downloads_dir):
        try:
            snapshot[path] = path.stat().st_mtime
        except OSError:
            continue
    return snapshot


def find_scimago_in_downloads(
    downloads_dir: pathlib.Path,
) -> pathlib.Path | None:
    """Finds the newest valid SCImago CSV file in ``downloads_dir``.

    Skips partial browser downloads (``.crdownload``, ``.part``, ``.tmp``) and
    validates each candidate's header with ``validate_scimago_csv``.

    Args:
        downloads_dir: Directory to scan for downloaded SCImago CSVs.

    Returns:
        Path to the newest valid SCImago CSV, or None if none was found.
    """
    for path in _iter_scimago_candidates(downloads_dir):
        if _is_valid_scimago_file(path):
            return path
    return None


def wait_for_scimago_download(
    downloads_dir: pathlib.Path,
    existing_mtimes: dict[pathlib.Path, float],
    timeout: float = 180.0,
    poll_interval: float = 0.5,
    on_tick: Callable[[float], None] | None = None,
) -> pathlib.Path:
    """Polls ``downloads_dir`` until a new or updated valid SCImago CSV arrives.

    Waits until a candidate file is non-empty, passes ``validate_scimago_csv``,
    and its file size remains unchanged across two consecutive poll intervals.

    Args:
        downloads_dir: Directory to watch for browser downloads.
        existing_mtimes: Baseline snapshot from ``snapshot_scimago_downloads``.
        timeout: Maximum seconds to wait before raising ``TimeoutError``.
        poll_interval: Seconds to sleep between directory polls.
        on_tick: Optional callback invoked with elapsed seconds on each poll.

    Returns:
        Path to the newly downloaded, complete SCImago CSV file.

    Raises:
        TimeoutError: If no valid new/updated CSV finishes before ``timeout``.
    """
    start = time.monotonic()
    deadline = start + max(0.0, timeout)
    seen_sizes: dict[pathlib.Path, int] = {}

    while True:
        if on_tick is not None:
            on_tick(time.monotonic() - start)

        for path in _iter_scimago_candidates(downloads_dir):
            try:
                stat = path.stat()
            except OSError:
                continue
            prev_mtime = existing_mtimes.get(path)
            if prev_mtime is not None and stat.st_mtime <= prev_mtime:
                continue
            if stat.st_size <= 0:
                continue
            if seen_sizes.get(path) == stat.st_size and _is_valid_scimago_file(
                path
            ):
                return path
            seen_sizes[path] = stat.st_size

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"No SCImago CSV was downloaded within {int(timeout)}s."
            )
        time.sleep(min(poll_interval, remaining))


def _ensure_pinned_year(
    cache_dir: pathlib.Path,
    year: int,
    force_update: bool,
    offline: bool,
    fetch_fn: Callable[[int], bytes],
) -> ScimagoDataset:
    """Resolves a pinned SCImago year without touching update metadata."""
    cached_path = _cache_csv_path(cache_dir, year)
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
    dest_path = _write_cached_csv(cache_dir, year, raw_bytes)
    return ScimagoDataset(year=year, path=dest_path, source="downloaded")


def _ensure_latest_year(
    cache_dir: pathlib.Path,
    force_update: bool,
    offline: bool,
    today: datetime.date,
    fetch_fn: Callable[[int], bytes],
) -> ScimagoDataset:
    """Checks for a newer SCImago CSV than cached and downloads if available."""
    cached = find_latest_cached(cache_dir)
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

    already_current = cached_year is not None and cached_year >= today.year
    checked_today = _load_last_checked(cache_dir) == today.isoformat()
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

    lookback_floor = today.year - LOOKBACK_YEARS
    min_year = (
        max(cached_year + 1, lookback_floor)
        if cached_year is not None and not force_update
        else lookback_floor
    )
    candidate_years = list(range(today.year, min_year - 1, -1))

    last_error: str | None = None
    for candidate_year in candidate_years:
        try:
            raw_bytes = fetch_fn(candidate_year)
        except ScimagoDownloadError as exc:
            last_error = str(exc)
            if not exc.retryable:
                break
            continue

        is_valid, detected_year, reason = validate_scimago_csv(raw_bytes)
        if not is_valid:
            last_error = reason
            if "HTML" in reason:
                break
            continue

        actual_year = detected_year or candidate_year
        new_hash = _sha256_bytes(raw_bytes)
        if (
            cached_year is not None
            and not force_update
            and (actual_year <= cached_year or new_hash == cached_hash)
        ):
            continue

        dest_path = _write_cached_csv(cache_dir, actual_year, raw_bytes)
        _save_last_checked(cache_dir, today.isoformat())
        return ScimagoDataset(
            year=actual_year, path=dest_path, source="downloaded"
        )

    if cached_path is not None and cached_year is not None:
        _save_last_checked(cache_dir, today.isoformat())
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
        return _ensure_pinned_year(
            cache_dir=resolved_cache,
            year=year,
            force_update=force_update,
            offline=offline,
            fetch_fn=fetch_fn,
        )
    return _ensure_latest_year(
        cache_dir=resolved_cache,
        force_update=force_update,
        offline=offline,
        today=resolved_today,
        fetch_fn=fetch_fn,
    )


def load_scimago_dataframe(csv_path: pathlib.Path) -> pl.DataFrame:
    """Loads a SCImago CSV into a normalized Polars DataFrame.

    SCImago exports use ';' as the field delimiter and ',' as the decimal
    separator. When the optional ``Categories`` column is present, journals in
    the top 10% (``rank / count <= 0.10``) by SJR within any category are
    promoted to ``sjr_quartile = "D1"``.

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
            "Categories": pl.String,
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

    if "SJR Best Quartile" in columns:
        quartile_col = pl.col("SJR Best Quartile").cast(pl.String).str
        quartile_expr = (
            pl.when(
                quartile_col.strip_chars().is_in(["D1", "Q1", "Q2", "Q3", "Q4"])
            )
            .then(quartile_col.strip_chars())
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("sjr_quartile")
        )
    else:
        quartile_expr = pl.lit(None, dtype=pl.String).alias("sjr_quartile")

    output_cols = [
        "scimago_rank",
        "scimago_title",
        "scimago_type",
        "scimago_issn_raw",
        "sjr",
        "sjr_quartile",
        "h_index",
        "publisher",
        "country",
    ]
    select_exprs = [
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
    if "Categories" in columns:
        select_exprs.append(_opt_str("Categories", "_categories"))

    df = raw_df.select(select_exprs)

    if "Categories" not in columns or df.height == 0:
        return df.select(output_cols)

    indexed = df.with_row_index("_row_idx")
    cat_ranks = (
        indexed.filter(
            pl.col("sjr").is_not_null()
            & pl.col("_categories").is_not_null()
            & (pl.col("_categories") != "")
        )
        .select(["_row_idx", "sjr", "_categories"])
        .with_columns(pl.col("_categories").str.split(";").alias("_cat"))
        .explode("_cat")
        .with_columns(
            pl.col("_cat")
            .str.replace(r"\s*\(Q[1-4]\)\s*$", "")
            .str.strip_chars()
            .alias("_cat")
        )
        .filter(pl.col("_cat") != "")
        .unique(subset=["_row_idx", "_cat"], keep="first")
        .with_columns(
            [
                pl.col("sjr")
                .rank(method="min", descending=True)
                .over("_cat")
                .cast(pl.Int64)
                .alias("_cat_rank"),
                pl.len().over("_cat").cast(pl.Int64).alias("_cat_count"),
            ]
        )
    )
    d1_rows = (
        cat_ranks.filter(
            (pl.col("_cat_count") >= 10)
            & (pl.col("_cat_rank") * 10 <= pl.col("_cat_count"))
        )
        .select(["_row_idx"])
        .unique()
        .with_columns(pl.lit(True).alias("_is_d1"))
    )

    if d1_rows.height == 0:
        return df.select(output_cols)

    return (
        indexed.join(d1_rows, on="_row_idx", how="left")
        .with_columns(
            pl.when(pl.col("_is_d1").fill_null(False))
            .then(pl.lit("D1"))
            .otherwise(pl.col("sjr_quartile"))
            .alias("sjr_quartile")
        )
        .select(output_cols)
    )
