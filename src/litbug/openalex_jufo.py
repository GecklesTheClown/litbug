"""OpenAlex Parquet and JUFO Publication Forum downloaders and caches."""

from __future__ import annotations

import concurrent.futures
import csv
import dataclasses
import datetime
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable

import polars as pl

from litbug.scimago import DEFAULT_USER_AGENT, get_default_cache_dir

OPENALEX_MANIFEST_URL = (
    "https://openalex.s3.amazonaws.com/data/parquet/sources/manifest.json"
)
OPENALEX_S3_PREFIX = "s3://openalex/"
OPENALEX_HTTPS_PREFIX = "https://openalex.s3.amazonaws.com/"

JUFO_BULK_URL = "https://jufo-rest.csc.fi/v1.1/massa.json.zip"
MEDLINE_JOURNALS_URL = "https://ftp.ncbi.nih.gov/pubmed/J_Medline.txt"
JABREF_ABBRV_URL = (
    "https://raw.githubusercontent.com/JabRef/abbrv.jabref.org/main/"
    "journals/journal_abbreviations_general.csv"
)

OPENALEX_CACHE_FILE = "openalex_sources.parquet"
OPENALEX_SCHEMA_VERSION = "6"
JUFO_CACHE_FILE = "jufo_channels.parquet"
ABBREVIATIONS_CACHE_FILE = "journal_abbreviations.parquet"
SOURCES_META_FILE = "sources_metadata.json"

_OPENALEX_PARQUET_COLUMNS: list[str] = [
    "id",
    "display_name",
    "alternate_titles",
    "issn_l",
    "issn",
    "type",
    "is_core",
    "is_in_doaj",
    "is_preprint_repository",
    "host_organization_name",
    "country_code",
    "works_count",
    "cited_by_count",
    "summary_stats",
    "topics",
]

_ISSN_CLEAN_RE = re.compile(r"[^0-9X]")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MIN_WORKS_FOR_QUARTILE = 20
_RANKED_SOURCE_TYPES = ("journal", "book series", "conference")


def _normalize_abbr_key(value: str | None) -> str:
    """Normalizes a journal title or abbreviation key for lookup."""
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    text = ascii_text.lower().replace("&", " and ")
    text = _NON_ALNUM_RE.sub(" ", text).strip()
    if text.startswith("the "):
        text = text[4:].strip()
    return text


class SourceDownloadError(RuntimeError):
    """Raised when OpenAlex or JUFO data cannot be downloaded or cached."""


@dataclasses.dataclass(frozen=True)
class CachedSource:
    """Metadata for a cached OpenAlex or JUFO Parquet dataset.

    Attributes:
        path: Filesystem path to the local Parquet file.
        version: Snapshot date (OpenAlex) or ETag/date (JUFO).
        source: Either ``"cache"`` or ``"downloaded"``.
        warning: Optional non-fatal warning when falling back to cache.
    """

    path: pathlib.Path
    version: str
    source: str
    warning: str | None = None


def _atomic_write_file(
    dest_path: pathlib.Path,
    writer: Callable[[pathlib.Path], None],
) -> None:
    """Writes to a temporary sibling file and atomically swaps it into place."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
        writer(tmp_path)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_meta(cache_dir: pathlib.Path) -> dict[str, str]:
    meta_path = cache_dir / SOURCES_META_FILE
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if v is not None}


def _save_meta(cache_dir: pathlib.Path, updates: dict[str, str]) -> None:
    current = _load_meta(cache_dir)
    current.update(updates)
    payload = json.dumps(current, indent=2).encode("utf-8")
    _atomic_write_file(
        cache_dir / SOURCES_META_FILE,
        lambda path: path.write_bytes(payload),
    )


_CHUNK_SIZE = 65536


class _ProgressBar:
    """Minimal zero-dependency terminal progress bar rendered on stderr."""

    def __init__(
        self,
        label: str,
        total: int | None = None,
        *,
        unit: str = "B",
        enabled: bool = True,
        stream: io.TextIOBase | None = None,
        width: int = 24,
    ) -> None:
        self._label = label
        self._total = total if (total is not None and total > 0) else None
        self._unit = unit
        self._enabled = enabled
        self._stream = stream if stream is not None else sys.stderr
        self._width = width
        self._is_tty = bool(
            enabled
            and hasattr(self._stream, "isatty")
            and self._stream.isatty()
        )
        self._current = 0
        self._extra_bytes = 0
        self._last_draw = 0.0
        self._finished = False
        if self._is_tty:
            self._stream.write(self._format_line())
            self._stream.flush()

    def _format_line(self) -> str:
        if self._unit == "B":
            cur_mb = self._current / 1_000_000
            if self._total is not None:
                tot_mb = self._total / 1_000_000
                ratio = min(1.0, self._current / self._total)
                filled = int(round(ratio * self._width))
                bar = "█" * filled + "░" * (self._width - filled)
                pct = int(round(ratio * 100))
                return (
                    f"{self._label:<22} [{bar}] "
                    f"{cur_mb:4.1f}/{tot_mb:.1f} MB ({pct:3d}%)"
                )
            return f"{self._label:<22} {cur_mb:4.1f} MB"

        if self._total is not None:
            ratio = min(1.0, self._current / self._total)
            filled = int(round(ratio * self._width))
            bar = "█" * filled + "░" * (self._width - filled)
            pct = int(round(ratio * 100))
            digits = len(str(self._total))
            mb_note = (
                f"  {self._extra_bytes / 1_000_000:5.1f} MB"
                if self._extra_bytes > 0
                else ""
            )
            return (
                f"{self._label:<22} [{bar}] "
                f"{self._current:>{digits}d}/{self._total} {self._unit} "
                f"({pct:3d}%){mb_note}"
            )
        return f"{self._label:<22} {self._current} {self._unit}"

    def update(self, delta: int = 1, *, extra_bytes: int = 0) -> None:
        """Advances the progress counter and redraws if on a TTY."""
        self._current += delta
        self._extra_bytes += extra_bytes
        if not self._is_tty:
            return
        now = time.monotonic()
        if (
            self._total is None or self._current < self._total
        ) and now - self._last_draw < 0.05:
            return
        self._last_draw = now
        self._stream.write(f"\r{self._format_line()}")
        self._stream.flush()

    def finish(self) -> None:
        """Writes the final completed line and newline."""
        if not self._enabled or self._finished:
            return
        self._finished = True
        prefix = "\r" if self._is_tty else ""
        self._stream.write(f"{prefix}{self._format_line()}\n")
        self._stream.flush()


def _http_get(
    url: str,
    timeout: float = 60.0,
    progress_label: str | None = None,
    show_progress: bool = False,
) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(
        url, headers={"User-Agent": DEFAULT_USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
            if not show_progress or not progress_label:
                return response.read(), headers

            raw_len = headers.get("content-length")
            total = int(raw_len) if raw_len and raw_len.isdigit() else None
            bar = _ProgressBar(
                progress_label, total=total, unit="B", enabled=True
            )
            chunks: list[bytes] = []
            while True:
                chunk = response.read(_CHUNK_SIZE)
                if not chunk:
                    break
                chunks.append(chunk)
                bar.update(len(chunk))
            bar.finish()
            return b"".join(chunks), headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SourceDownloadError(f"Failed to download {url}: {exc}") from exc


def _http_head(url: str, timeout: float = 20.0) -> dict[str, str]:
    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {k.lower(): v for k, v in response.headers.items()}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SourceDownloadError(f"Failed to check {url}: {exc}") from exc


def _clean_issn_token(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _ISSN_CLEAN_RE.sub("", str(raw).upper())
    return cleaned if len(cleaned) == 8 else None


def _project_openalex_part(raw_parquet: bytes) -> pl.DataFrame:
    """Reads one OpenAlex Parquet part and extracts compact journal columns."""
    raw_df = pl.read_parquet(
        io.BytesIO(raw_parquet), columns=_OPENALEX_PARQUET_COLUMNS
    )
    sorted_topics = pl.col("topics").list.eval(
        pl.element().sort_by(
            pl.element().struct.field("count"), descending=True
        )
    )
    return raw_df.select(
        [
            pl.col("id").cast(pl.String).alias("openalex_id"),
            pl.col("display_name")
            .cast(pl.String)
            .str.strip_chars()
            .alias("oa_title"),
            pl.col("alternate_titles")
            .fill_null(pl.lit([], dtype=pl.List(pl.String)))
            .alias("oa_alt_titles"),
            pl.col("issn_l").cast(pl.String).alias("oa_issn_l"),
            pl.col("issn")
            .fill_null(pl.lit([], dtype=pl.List(pl.String)))
            .alias("oa_issns_raw"),
            pl.col("type").cast(pl.String).alias("oa_type"),
            pl.col("is_core")
            .fill_null(False)
            .cast(pl.Boolean)
            .alias("is_core"),
            pl.col("is_in_doaj")
            .fill_null(False)
            .cast(pl.Boolean)
            .alias("is_in_doaj"),
            pl.col("is_preprint_repository")
            .fill_null(False)
            .cast(pl.Boolean)
            .alias("is_preprint_repo"),
            pl.col("host_organization_name")
            .cast(pl.String)
            .alias("oa_publisher"),
            pl.col("country_code").cast(pl.String).alias("oa_country"),
            pl.col("works_count")
            .fill_null(0)
            .cast(pl.Int64)
            .alias("works_count"),
            pl.col("cited_by_count")
            .fill_null(0)
            .cast(pl.Int64)
            .alias("cited_by_count"),
            pl.col("summary_stats")
            .struct.field("2yr_mean_citedness")
            .cast(pl.Float64)
            .alias("two_yr_impact"),
            pl.col("summary_stats")
            .struct.field("h_index")
            .cast(pl.Int64)
            .alias("h_index"),
            sorted_topics.list.first()
            .struct.field("subfield")
            .struct.field("display_name")
            .cast(pl.String)
            .alias("oa_field"),
            sorted_topics.list.eval(
                pl.element()
                .struct.field("subfield")
                .struct.field("display_name")
                .cast(pl.String)
            )
            .list.drop_nulls()
            .list.unique(maintain_order=True)
            .list.slice(0, 3)
            .alias("oa_subfields"),
        ]
    )


def compute_openalex_quartiles(sources_df: pl.DataFrame) -> pl.DataFrame:
    """Computes best D1/Q1–Q4 tier across OpenAlex's 252 ASJC subfields.

    Mirrors SCImago's ``SJR Best Quartile`` methodology with first-class top
    10% (``D1``) detection: each active journal, book series, or conference
    (``works_count >= 20`` and positive ``two_yr_impact``) is evaluated across
    its top 3 subfields by article count. Subfield D1/Q1/Q2/Q3 thresholds
    (90th/75th/50th/25th percentiles) are anchored to CWTS ``is_core`` venues
    (matching Scopus's ~25k–30k core journal universe) so low-visibility
    bulletins do not inflate tiers, falling back to all eligible venues for
    tiny subfields with fewer than 4 core journals.

    Args:
        sources_df: Projected OpenAlex sources DataFrame.

    Returns:
        DataFrame with normalized ``oa_issns`` list and best ``oa_quartile``.
    """
    drop_cols = [
        c
        for c in ("oa_issn_l", "oa_issns_raw", "oa_subfields")
        if c in sources_df.columns
    ]
    if sources_df.height == 0:
        return sources_df.with_columns(
            [
                pl.lit([], dtype=pl.List(pl.String)).alias("oa_issns"),
                pl.lit(None, dtype=pl.String).alias("oa_quartile"),
            ]
        ).drop(drop_cols)

    norm_issns: list[list[str]] = []
    issn_l_col = sources_df.get_column("oa_issn_l").to_list()
    issn_list_col = sources_df.get_column("oa_issns_raw").to_list()
    for issn_l, issn_list in zip(issn_l_col, issn_list_col, strict=True):
        seen: list[str] = []
        candidates = [issn_l, *(issn_list or [])]
        for token in candidates:
            cleaned = _clean_issn_token(token)
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        norm_issns.append(seen)

    df = sources_df.with_row_index("_src_idx").with_columns(
        pl.Series("oa_issns", norm_issns, dtype=pl.List(pl.String))
    )

    if "oa_subfields" not in df.columns:
        df = df.with_columns(
            pl.when(pl.col("oa_field").is_not_null())
            .then(pl.concat_list([pl.col("oa_field")]))
            .otherwise(pl.lit([], dtype=pl.List(pl.String)))
            .alias("oa_subfields")
        )

    eligible_pairs = (
        df.filter(
            pl.col("oa_type").is_in(list(_RANKED_SOURCE_TYPES))
            & (pl.col("works_count") >= _MIN_WORKS_FOR_QUARTILE)
            & pl.col("two_yr_impact").is_not_null()
            & (pl.col("two_yr_impact") > 0.0)
        )
        .select(["_src_idx", "two_yr_impact", "is_core", "oa_subfields"])
        .explode("oa_subfields")
        .filter(
            pl.col("oa_subfields").is_not_null()
            & (pl.col("oa_subfields") != "")
        )
        .with_row_index("_pair_order")
    )

    if eligible_pairs.height == 0:
        return df.with_columns(
            pl.lit(None, dtype=pl.String).alias("oa_quartile")
        ).drop(["_src_idx", *drop_cols])

    # Compute undiluted subfield cutoffs from each journal's PRIMARY (#1)
    # subfield only so multi-subfield journals do not drag down cutoffs of
    # secondary categories (e.g., Cancer Research).
    primary_core = df.filter(
        pl.col("is_core")
        & pl.col("oa_type").is_in(list(_RANKED_SOURCE_TYPES))
        & (pl.col("works_count") >= _MIN_WORKS_FOR_QUARTILE)
        & pl.col("two_yr_impact").is_not_null()
        & (pl.col("two_yr_impact") > 0.0)
        & pl.col("oa_field").is_not_null()
        & (pl.col("oa_field") != "")
    )
    core_cuts = primary_core.group_by("oa_field").agg(
        [
            pl.len().alias("_core_n"),
            pl.col("two_yr_impact")
            .quantile(0.90, interpolation="linear")
            .alias("_c_d1"),
            pl.col("two_yr_impact")
            .quantile(0.75, interpolation="linear")
            .alias("_c_q1"),
            pl.col("two_yr_impact")
            .quantile(0.50, interpolation="linear")
            .alias("_c_q2"),
            pl.col("two_yr_impact")
            .quantile(0.25, interpolation="linear")
            .alias("_c_q3"),
        ]
    )
    all_cuts = eligible_pairs.group_by("oa_subfields").agg(
        [
            pl.col("two_yr_impact")
            .quantile(0.90, interpolation="linear")
            .alias("_a_d1"),
            pl.col("two_yr_impact")
            .quantile(0.75, interpolation="linear")
            .alias("_a_q1"),
            pl.col("two_yr_impact")
            .quantile(0.50, interpolation="linear")
            .alias("_a_q2"),
            pl.col("two_yr_impact")
            .quantile(0.25, interpolation="linear")
            .alias("_a_q3"),
        ]
    )
    cutoffs = all_cuts.join(
        core_cuts,
        left_on="oa_subfields",
        right_on="oa_field",
        how="left",
    ).select(
        [
            "oa_subfields",
            pl.when(pl.col("_core_n").fill_null(0) >= 4)
            .then(pl.col("_c_d1"))
            .otherwise(pl.col("_a_d1"))
            .alias("_d1_cut"),
            pl.when(pl.col("_core_n").fill_null(0) >= 4)
            .then(pl.col("_c_q1"))
            .otherwise(pl.col("_a_q1"))
            .alias("_q1_cut"),
            pl.when(pl.col("_core_n").fill_null(0) >= 4)
            .then(pl.col("_c_q2"))
            .otherwise(pl.col("_a_q2"))
            .alias("_q2_cut"),
            pl.when(pl.col("_core_n").fill_null(0) >= 4)
            .then(pl.col("_c_q3"))
            .otherwise(pl.col("_a_q3"))
            .alias("_q3_cut"),
        ]
    )

    scored = eligible_pairs.join(cutoffs, on="oa_subfields", how="left")
    q_rank_expr = (
        pl.when(pl.col("two_yr_impact") >= pl.col("_d1_cut"))
        .then(pl.lit(0, dtype=pl.Int8))
        .when(pl.col("two_yr_impact") >= pl.col("_q1_cut"))
        .then(pl.lit(1, dtype=pl.Int8))
        .when(pl.col("two_yr_impact") >= pl.col("_q2_cut"))
        .then(pl.lit(2, dtype=pl.Int8))
        .when(pl.col("two_yr_impact") >= pl.col("_q3_cut"))
        .then(pl.lit(3, dtype=pl.Int8))
        .otherwise(pl.lit(4, dtype=pl.Int8))
    )

    best_per_source = (
        scored.with_columns(q_rank_expr.alias("_q_num"))
        .sort(by=["_src_idx", "_q_num", "_pair_order"])
        .unique(subset=["_src_idx"], keep="first")
        .with_columns(
            pl.col("_q_num")
            .replace_strict(
                {0: "D1", 1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"},
                return_dtype=pl.String,
            )
            .alias("oa_quartile")
        )
        .select(
            [
                "_src_idx",
                "oa_quartile",
                pl.col("oa_subfields").alias("_best_subfield"),
            ]
        )
    )

    merged = df.join(best_per_source, on="_src_idx", how="left").with_columns(
        pl.coalesce([pl.col("_best_subfield"), pl.col("oa_field")]).alias(
            "oa_field"
        )
    )

    final_drops = [
        c
        for c in (
            "_src_idx",
            "_best_subfield",
            "oa_issn_l",
            "oa_issns_raw",
            "oa_subfields",
        )
        if c in merged.columns
    ]
    return merged.drop(final_drops)


def ensure_openalex_parquet(
    cache_dir: pathlib.Path | None = None,
    force_update: bool = False,
    offline: bool = False,
    today: datetime.date | None = None,
    fetcher: Callable[[str], tuple[bytes, dict[str, str]]] | None = None,
    max_workers: int = 8,
    show_progress: bool = True,
) -> CachedSource:
    """Ensures a local, up-to-date OpenAlex sources Parquet cache exists.

    Checks OpenAlex's S3 manifest at most once per day (unless ``force_update``
    is set) and rebuilds the local Parquet cache only when a newer snapshot date
    is published.

    Args:
        cache_dir: Cache directory override.
        force_update: Re-check and re-download even if checked today.
        offline: Use cached Parquet only without network access.
        today: Optional date override for deterministic tests.
        fetcher: Optional HTTP GET override ``(url) -> (bytes, headers)``.
        max_workers: Parallel download threads for Parquet parts.
        show_progress: Emit brief download status lines to stderr.

    Returns:
        ``CachedSource`` pointing to the local OpenAlex Parquet file.

    Raises:
        SourceDownloadError: If no cache exists and downloading fails.
    """
    resolved_cache = cache_dir or get_default_cache_dir()
    resolved_today = today or datetime.date.today()
    get_fn = fetcher or _http_get
    cache_path = resolved_cache / OPENALEX_CACHE_FILE
    meta = _load_meta(resolved_cache)
    cached_date = meta.get("openalex_date", "unknown")

    if offline:
        if cache_path.exists():
            return CachedSource(
                path=cache_path, version=cached_date, source="cache"
            )
        raise SourceDownloadError(
            "No cached OpenAlex sources found and --offline was set. "
            "Run 'litbug update' while online first."
        )

    checked_today = (
        meta.get("openalex_last_checked") == resolved_today.isoformat()
    )
    schema_current = meta.get("openalex_schema") == OPENALEX_SCHEMA_VERSION
    if (
        cache_path.exists()
        and not force_update
        and checked_today
        and schema_current
    ):
        return CachedSource(
            path=cache_path, version=cached_date, source="cache"
        )

    try:
        manifest_bytes, _ = get_fn(OPENALEX_MANIFEST_URL)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        remote_date = str(manifest.get("date") or "unknown")
        file_entries = manifest.get("files") or []
    except (SourceDownloadError, json.JSONDecodeError, UnicodeDecodeError) as e:
        if cache_path.exists():
            _save_meta(
                resolved_cache,
                {"openalex_last_checked": resolved_today.isoformat()},
            )
            return CachedSource(
                path=cache_path,
                version=cached_date,
                source="cache",
                warning=(
                    f"Could not check OpenAlex updates ({e}); "
                    f"using cached {cached_date} snapshot."
                ),
            )
        raise SourceDownloadError(
            f"Could not fetch OpenAlex manifest: {e}"
        ) from e

    if (
        cache_path.exists()
        and not force_update
        and schema_current
        and remote_date == cached_date
    ):
        _save_meta(
            resolved_cache,
            {"openalex_last_checked": resolved_today.isoformat()},
        )
        return CachedSource(
            path=cache_path, version=cached_date, source="cache"
        )

    urls = [
        str(entry["url"]).replace(OPENALEX_S3_PREFIX, OPENALEX_HTTPS_PREFIX)
        for entry in file_entries
        if isinstance(entry, dict) and entry.get("url")
    ]
    if not urls:
        raise SourceDownloadError(
            "OpenAlex manifest contained no Parquet URLs."
        )

    bar = _ProgressBar(
        f"OpenAlex ({remote_date})",
        total=len(urls),
        unit="parts",
        enabled=show_progress,
    )

    def _download_and_project(url: str) -> tuple[pl.DataFrame, int]:
        raw, _ = get_fn(url)
        return _project_openalex_part(raw), len(raw)

    try:
        parts: list[pl.DataFrame] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(max_workers, len(urls)))
        ) as pool:
            futures = [pool.submit(_download_and_project, url) for url in urls]
            for fut in concurrent.futures.as_completed(futures):
                part_df, byte_count = fut.result()
                parts.append(part_df)
                bar.update(1, extra_bytes=byte_count)
        bar.finish()
        combined = pl.concat(parts, how="vertical_relaxed")
        enriched = compute_openalex_quartiles(combined)
        _atomic_write_file(
            cache_path,
            lambda path: enriched.write_parquet(path, compression="zstd"),
        )
        _save_meta(
            resolved_cache,
            {
                "openalex_date": remote_date,
                "openalex_schema": OPENALEX_SCHEMA_VERSION,
                "openalex_last_checked": resolved_today.isoformat(),
            },
        )
        return CachedSource(
            path=cache_path, version=remote_date, source="downloaded"
        )
    except Exception as exc:
        if cache_path.exists():
            return CachedSource(
                path=cache_path,
                version=cached_date,
                source="cache",
                warning=(
                    f"OpenAlex download failed ({exc}); "
                    f"using cached {cached_date} snapshot."
                ),
            )
        raise SourceDownloadError(
            f"Failed to download OpenAlex sources snapshot: {exc}"
        ) from exc


def parse_jufo_zip_bytes(zip_bytes: bytes) -> pl.DataFrame:
    """Parses JUFO ``massa.json.zip`` bytes into a compact Polars DataFrame.

    Args:
        zip_bytes: Raw bytes of ``massa.json.zip``.

    Returns:
        Normalized JUFO Polars DataFrame with columns ``jufo_id``,
        ``jufo_name``, ``jufo_alt_titles``, ``jufo_issns``, ``jufo_level``,
        ``norway_level``, ``jufo_type``, ``jufo_country``, and
        ``jufo_publisher``.

    Raises:
        SourceDownloadError: If the zip archive or JSON payload is invalid.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            names = [n for n in archive.namelist() if n.endswith(".json")]
            if not names:
                raise SourceDownloadError("JUFO zip contained no JSON file.")
            records = json.loads(archive.read(names[0]).decode("utf-8"))
    except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError) as e:
        raise SourceDownloadError(f"Invalid JUFO zip payload: {e}") from e

    if not isinstance(records, list):
        raise SourceDownloadError("Expected a JSON list in JUFO massa.json.")

    schema = {
        "jufo_id": pl.String,
        "jufo_name": pl.String,
        "jufo_alt_titles": pl.List(pl.String),
        "jufo_issns": pl.List(pl.String),
        "jufo_level": pl.Int8,
        "norway_level": pl.Int8,
        "jufo_type": pl.String,
        "jufo_country": pl.String,
        "jufo_publisher": pl.String,
    }
    if not records:
        return pl.DataFrame(schema=schema)

    def _parse_level(raw: object) -> int | None:
        text = str(raw or "").strip()
        if text in ("0", "1", "2", "3"):
            return int(text)
        return None

    rows: list[dict[str, object]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        issns: list[str] = []
        for key in ("ISSNL", "ISSN1", "ISSN2"):
            cleaned = _clean_issn_token(item.get(key))
            if cleaned and cleaned not in issns:
                issns.append(cleaned)

        alt_titles: list[str] = []
        abbr = str(item.get("Abbreviation") or "").strip()
        if abbr:
            alt_titles.append(abbr)
        other_raw = str(item.get("Other_Title") or "")
        for part in other_raw.split(";"):
            cleaned_part = part.strip()
            if cleaned_part and cleaned_part not in alt_titles:
                alt_titles.append(cleaned_part)

        rows.append(
            {
                "jufo_id": str(item.get("Jufo_ID") or "").strip(),
                "jufo_name": str(item.get("Name") or "").strip(),
                "jufo_alt_titles": alt_titles,
                "jufo_issns": issns,
                "jufo_level": _parse_level(item.get("Level")),
                "norway_level": _parse_level(item.get("Norway_Level")),
                "jufo_type": str(item.get("Type") or "").strip(),
                "jufo_country": str(item.get("Country") or "").strip(),
                "jufo_publisher": str(item.get("Publisher") or "").strip(),
            }
        )

    return pl.DataFrame(rows, schema=schema)


def ensure_jufo_parquet(
    cache_dir: pathlib.Path | None = None,
    force_update: bool = False,
    offline: bool = False,
    today: datetime.date | None = None,
    fetcher: Callable[[str], tuple[bytes, dict[str, str]]] | None = None,
    head_fetcher: Callable[[str], dict[str, str]] | None = None,
    show_progress: bool = True,
) -> CachedSource:
    """Ensures a local, up-to-date JUFO Publication Forum Parquet cache exists.

    Checks ``ETag`` / ``Last-Modified`` via HTTP HEAD at most once per day
    (unless ``force_update`` is set) and re-downloads ``massa.json.zip`` only
    when the remote version changes.

    Args:
        cache_dir: Cache directory override.
        force_update: Re-download even if checked today.
        offline: Use cached Parquet only without network access.
        today: Optional date override for deterministic tests.
        fetcher: Optional HTTP GET override ``(url) -> (bytes, headers)``.
        head_fetcher: Optional HTTP HEAD override ``(url) -> headers``.
        show_progress: Emit brief download status lines to stderr.

    Returns:
        ``CachedSource`` pointing to the local JUFO Parquet file.

    Raises:
        SourceDownloadError: If no cache exists and downloading fails.
    """
    resolved_cache = cache_dir or get_default_cache_dir()
    resolved_today = today or datetime.date.today()
    get_fn = fetcher or _http_get
    head_fn = head_fetcher or _http_head
    cache_path = resolved_cache / JUFO_CACHE_FILE
    meta = _load_meta(resolved_cache)
    cached_etag = meta.get("jufo_etag", "")
    cached_version = meta.get("jufo_updated", "unknown")

    if offline:
        if cache_path.exists():
            return CachedSource(
                path=cache_path, version=cached_version, source="cache"
            )
        raise SourceDownloadError(
            "No cached JUFO dataset found and --offline was set. "
            "Run 'litbug update' while online first."
        )

    checked_today = meta.get("jufo_last_checked") == resolved_today.isoformat()
    if cache_path.exists() and not force_update and checked_today:
        return CachedSource(
            path=cache_path, version=cached_version, source="cache"
        )

    if cache_path.exists() and not force_update:
        try:
            head_headers = head_fn(JUFO_BULK_URL)
            remote_etag = head_headers.get("etag", "")
            if remote_etag and remote_etag == cached_etag:
                _save_meta(
                    resolved_cache,
                    {"jufo_last_checked": resolved_today.isoformat()},
                )
                return CachedSource(
                    path=cache_path, version=cached_version, source="cache"
                )
        except SourceDownloadError as exc:
            _save_meta(
                resolved_cache,
                {"jufo_last_checked": resolved_today.isoformat()},
            )
            return CachedSource(
                path=cache_path,
                version=cached_version,
                source="cache",
                warning=(
                    f"Could not check JUFO updates ({exc}); "
                    f"using cached {cached_version} data."
                ),
            )

    try:
        if fetcher is None:
            zip_bytes, headers = _http_get(
                JUFO_BULK_URL,
                progress_label="JUFO dataset",
                show_progress=show_progress,
            )
        else:
            zip_bytes, headers = get_fn(JUFO_BULK_URL)
        jufo_df = parse_jufo_zip_bytes(zip_bytes)
        _atomic_write_file(
            cache_path,
            lambda path: jufo_df.write_parquet(path, compression="zstd"),
        )
        version_label = (
            headers.get("last-modified") or resolved_today.isoformat()
        )
        _save_meta(
            resolved_cache,
            {
                "jufo_etag": headers.get("etag", ""),
                "jufo_updated": version_label,
                "jufo_last_checked": resolved_today.isoformat(),
            },
        )
        return CachedSource(
            path=cache_path, version=version_label, source="downloaded"
        )
    except SourceDownloadError as exc:
        if cache_path.exists():
            return CachedSource(
                path=cache_path,
                version=cached_version,
                source="cache",
                warning=(
                    f"JUFO download failed ({exc}); "
                    f"using cached {cached_version} data."
                ),
            )
        raise


def parse_abbreviations_sources(
    medline_bytes: bytes | None = None,
    jabref_bytes: bytes | None = None,
) -> pl.DataFrame:
    """Builds a deduplicated journal-abbreviation lookup DataFrame.

    Combines NCBI's ``J_Medline.txt`` (mapping Medline/ISO-4 abbreviations to
    full titles and ISSNs) with JabRef's general journal abbreviation CSV.

    Args:
        medline_bytes: Raw bytes of ``J_Medline.txt``.
        jabref_bytes: Raw bytes of ``journal_abbreviations_general.csv``.

    Returns:
        Polars DataFrame with columns ``norm_abbr``, ``norm_full_title``, and
        ``abbr_issns``.
    """
    schema = {
        "norm_abbr": pl.String,
        "norm_full_title": pl.String,
        "abbr_issns": pl.List(pl.String),
    }
    by_abbr: dict[str, tuple[str, list[str]]] = {}

    if medline_bytes:
        text = medline_bytes.decode("utf-8", errors="replace")
        for block in text.split("--------------------------------"):
            fields: dict[str, str] = {}
            for line in block.splitlines():
                if ": " in line:
                    key, val = line.split(": ", 1)
                    fields[key.strip()] = val.strip()
            if not fields:
                continue
            full_norm = _normalize_abbr_key(fields.get("JournalTitle", ""))
            issns: list[str] = []
            for issn_key in ("ISSN (Print)", "ISSN (Online)"):
                cleaned = _clean_issn_token(fields.get(issn_key))
                if cleaned and cleaned not in issns:
                    issns.append(cleaned)
            if not full_norm and not issns:
                continue

            for abbr_key in ("MedAbbr", "IsoAbbr"):
                norm_abbr = _normalize_abbr_key(fields.get(abbr_key, ""))
                if not norm_abbr:
                    continue
                if norm_abbr not in by_abbr:
                    by_abbr[norm_abbr] = (full_norm, list(issns))
                else:
                    existing_title, existing_issns = by_abbr[norm_abbr]
                    merged_issns = list(existing_issns)
                    for token in issns:
                        if token not in merged_issns:
                            merged_issns.append(token)
                    by_abbr[norm_abbr] = (
                        existing_title or full_norm,
                        merged_issns,
                    )

    if jabref_bytes:
        text = jabref_bytes.decode("utf-8", errors="replace")
        for row in csv.reader(io.StringIO(text)):
            if len(row) < 2:
                continue
            full_norm = _normalize_abbr_key(row[0])
            norm_abbr = _normalize_abbr_key(row[1])
            if not full_norm or not norm_abbr or norm_abbr == full_norm:
                continue
            if norm_abbr not in by_abbr:
                by_abbr[norm_abbr] = (full_norm, [])

    if not by_abbr:
        return pl.DataFrame(schema=schema)

    rows = [
        {
            "norm_abbr": abbr,
            "norm_full_title": full_title,
            "abbr_issns": issns,
        }
        for abbr, (full_title, issns) in by_abbr.items()
    ]
    return pl.DataFrame(rows, schema=schema)


def ensure_abbreviations_parquet(
    cache_dir: pathlib.Path | None = None,
    force_update: bool = False,
    offline: bool = False,
    today: datetime.date | None = None,
    fetcher: Callable[[str], tuple[bytes, dict[str, str]]] | None = None,
    head_fetcher: Callable[[str], dict[str, str]] | None = None,
    show_progress: bool = True,
) -> CachedSource | None:
    """Ensures a local NLM Medline + JabRef journal abbreviation Parquet cache.

    Non-fatal when offline with no cache (returns None so matching still works
    without abbreviation expansion).

    Args:
        cache_dir: Cache directory override.
        force_update: Re-download even if already checked today.
        offline: Use cached Parquet only without network requests.
        today: Optional date override for deterministic tests.
        fetcher: Optional HTTP GET override.
        head_fetcher: Optional HTTP HEAD override.
        show_progress: Emit brief status lines to stderr.

    Returns:
        ``CachedSource`` pointing to the abbreviations Parquet, or None if
        unavailable offline or download failed without a prior cache.
    """
    resolved_cache = cache_dir or get_default_cache_dir()
    resolved_today = today or datetime.date.today()
    get_fn = fetcher or _http_get
    head_fn = head_fetcher or _http_head
    cache_path = resolved_cache / ABBREVIATIONS_CACHE_FILE
    meta = _load_meta(resolved_cache)
    cached_version = meta.get("abbrv_updated", "unknown")

    if offline:
        if cache_path.exists():
            return CachedSource(
                path=cache_path, version=cached_version, source="cache"
            )
        return None

    checked_today = meta.get("abbrv_last_checked") == resolved_today.isoformat()
    if cache_path.exists() and not force_update and checked_today:
        return CachedSource(
            path=cache_path, version=cached_version, source="cache"
        )

    if cache_path.exists() and not force_update:
        try:
            head_headers = head_fn(MEDLINE_JOURNALS_URL)
            remote_lm = head_headers.get("last-modified", "")
            if remote_lm and remote_lm == cached_version:
                _save_meta(
                    resolved_cache,
                    {"abbrv_last_checked": resolved_today.isoformat()},
                )
                return CachedSource(
                    path=cache_path, version=cached_version, source="cache"
                )
        except SourceDownloadError:
            _save_meta(
                resolved_cache,
                {"abbrv_last_checked": resolved_today.isoformat()},
            )
            return CachedSource(
                path=cache_path, version=cached_version, source="cache"
            )

    medline_bytes: bytes | None = None
    jabref_bytes: bytes | None = None
    version_label = resolved_today.isoformat()
    errors: list[str] = []

    try:
        if fetcher is None:
            medline_bytes, med_headers = _http_get(
                MEDLINE_JOURNALS_URL,
                progress_label="NLM Medline",
                show_progress=show_progress,
            )
        else:
            medline_bytes, med_headers = get_fn(MEDLINE_JOURNALS_URL)
        version_label = med_headers.get("last-modified") or version_label
    except SourceDownloadError as exc:
        errors.append(str(exc))

    try:
        if fetcher is None:
            jabref_bytes, _ = _http_get(
                JABREF_ABBRV_URL,
                progress_label="JabRef abbreviations",
                show_progress=show_progress,
            )
        else:
            jabref_bytes, _ = get_fn(JABREF_ABBRV_URL)
    except SourceDownloadError as exc:
        errors.append(str(exc))

    if medline_bytes is None and jabref_bytes is None:
        if cache_path.exists():
            return CachedSource(
                path=cache_path,
                version=cached_version,
                source="cache",
                warning=(
                    "Could not refresh journal abbreviations "
                    f"({'; '.join(errors)}); using cached data."
                ),
            )
        return None

    abbr_df = parse_abbreviations_sources(
        medline_bytes=medline_bytes,
        jabref_bytes=jabref_bytes,
    )
    _atomic_write_file(
        cache_path,
        lambda path: abbr_df.write_parquet(path, compression="zstd"),
    )
    _save_meta(
        resolved_cache,
        {
            "abbrv_updated": version_label,
            "abbrv_last_checked": resolved_today.isoformat(),
        },
    )
    return CachedSource(
        path=cache_path, version=version_label, source="downloaded"
    )
