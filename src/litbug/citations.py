"""Batch paper citation count lookup and caching via the Crossref REST API."""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from litbug.bib import BibEntry
from litbug.openalex_jufo import (
    _atomic_write_file,
    _clean_issn_token,
    _ProgressBar,
)
from litbug.scimago import get_default_cache_dir

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
CROSSREF_USER_AGENT = "litbug/0.1.0 (https://github.com/GecklesTheClown/litbug)"
CITATIONS_CACHE_FILE = "paper_citations.json"
CACHE_TTL_DAYS = 7
BATCH_SIZE = 40

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE
)


@dataclasses.dataclass(frozen=True)
class PaperCitationInfo:
    """Citation count and optional ISSNs resolved for a single DOI.

    Attributes:
        citations: Number of citing works reported by Crossref, or None.
        issns: Normalized 8-character ISSNs returned by Crossref for the work.
    """

    citations: int | None
    issns: tuple[str, ...] = ()


def normalize_doi(raw_doi: str | None) -> str:
    """Normalizes a raw BibTeX DOI string to a bare lowercase DOI.

    Args:
        raw_doi: Raw DOI value (e.g. ``https://doi.org/10.1099/mgen.0.000393``
            or ``DOI: 10.1099/mgen.0.000393``).

    Returns:
        Lowercase bare DOI string, or empty string if missing.
    """
    if not raw_doi:
        return ""
    cleaned = _DOI_PREFIX_RE.sub("", raw_doi.strip()).strip().lstrip("/")
    return cleaned.lower()


def _load_citations_cache(
    cache_dir: pathlib.Path,
) -> dict[str, dict[str, object]]:
    cache_path = cache_dir / CITATIONS_CACHE_FILE
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_citations_cache(
    cache_dir: pathlib.Path,
    cache: dict[str, dict[str, object]],
) -> None:
    payload = json.dumps(cache, indent=2).encode("utf-8")
    _atomic_write_file(
        cache_dir / CITATIONS_CACHE_FILE,
        lambda path: path.write_bytes(payload),
    )


def _is_fresh(entry: dict[str, object], today: datetime.date) -> bool:
    fetched_raw = entry.get("fetched")
    if not isinstance(fetched_raw, str):
        return False
    try:
        fetched_date = datetime.date.fromisoformat(fetched_raw)
    except ValueError:
        return False
    return (today - fetched_date).days < CACHE_TTL_DAYS


def _fetch_crossref_batch(dois: list[str], timeout: float = 30.0) -> bytes:
    """Queries Crossref for up to ``BATCH_SIZE`` DOIs in a single request."""
    filter_value = ",".join(f"doi:{doi}" for doi in dois)
    params = urllib.parse.urlencode(
        {
            "filter": filter_value,
            "select": "DOI,is-referenced-by-count,ISSN",
            "rows": str(max(len(dois), 20)),
        }
    )
    url = f"{CROSSREF_WORKS_URL}?{params}"
    request = urllib.request.Request(
        url, headers={"User-Agent": CROSSREF_USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_paper_citations(
    entries: list[BibEntry],
    cache_dir: pathlib.Path | None = None,
    offline: bool = False,
    force_update: bool = False,
    today: datetime.date | None = None,
    batch_fetcher: Callable[[list[str]], bytes] | None = None,
    show_progress: bool = True,
) -> tuple[dict[str, PaperCitationInfo], str | None]:
    """Resolves per-paper citation counts and ISSNs from Crossref by DOI.

    Results are cached locally in ``paper_citations.json`` for 7 days so
    repeated runs on the same bibliography are instant. Network errors are
    non-fatal and return a warning string alongside any cached/partial results.

    Args:
        entries: Parsed BibTeX entries.
        cache_dir: Optional cache directory override.
        offline: Use cached citation counts only; skip Crossref requests.
        force_update: Re-fetch DOIs even if cached within the last 7 days.
        today: Optional date override for deterministic tests.
        batch_fetcher: Optional callable ``(dois) -> raw JSON bytes`` for tests.
        show_progress: Render a stderr progress bar while querying Crossref.

    Returns:
        Tuple ``(by_doi, warning)`` mapping normalized lowercase DOIs to
        ``PaperCitationInfo``, plus an optional warning if any batch failed.
    """
    resolved_cache = cache_dir or get_default_cache_dir()
    resolved_today = today or datetime.date.today()
    fetch_fn = batch_fetcher or _fetch_crossref_batch

    unique_dois: list[str] = []
    for entry in entries:
        doi = normalize_doi(entry.doi)
        if doi and doi not in unique_dois:
            unique_dois.append(doi)

    if not unique_dois:
        return {}, None

    cache = _load_citations_cache(resolved_cache)
    to_fetch: list[str] = []
    if not offline:
        for doi in unique_dois:
            cached_item = cache.get(doi)
            if (
                force_update
                or not isinstance(cached_item, dict)
                or not _is_fresh(cached_item, resolved_today)
            ):
                to_fetch.append(doi)

    warning: str | None = None
    cache_dirty = False

    if to_fetch:
        batches = [
            to_fetch[i : i + BATCH_SIZE]
            for i in range(0, len(to_fetch), BATCH_SIZE)
        ]
        bar = _ProgressBar(
            "Paper citations",
            total=len(to_fetch),
            unit="DOIs",
            enabled=show_progress,
        )
        today_str = resolved_today.isoformat()
        for batch in batches:
            try:
                raw = fetch_fn(batch)
                payload = json.loads(raw.decode("utf-8"))
                items = payload.get("message", {}).get("items", [])
                seen_in_batch: set[str] = set()
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    item_doi = normalize_doi(str(item.get("DOI") or ""))
                    if not item_doi:
                        continue
                    seen_in_batch.add(item_doi)
                    raw_count = item.get("is-referenced-by-count")
                    count = (
                        int(raw_count)
                        if isinstance(raw_count, int)
                        and not isinstance(raw_count, bool)
                        else None
                    )
                    issns: list[str] = []
                    for raw_issn in item.get("ISSN") or []:
                        cleaned = _clean_issn_token(str(raw_issn))
                        if cleaned and cleaned not in issns:
                            issns.append(cleaned)
                    cache[item_doi] = {
                        "citations": count,
                        "issns": issns,
                        "fetched": today_str,
                    }
                    cache_dirty = True
                # Cache negative hits too so unknown DOIs aren't re-queried.
                for missing_doi in batch:
                    if missing_doi not in seen_in_batch:
                        cache[missing_doi] = {
                            "citations": None,
                            "issns": [],
                            "fetched": today_str,
                        }
                        cache_dirty = True
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ) as exc:
                warning = (
                    f"Could not fetch some paper citation counts from "
                    f"Crossref ({exc})."
                )
            bar.update(len(batch))
        bar.finish()

    if cache_dirty:
        _save_citations_cache(resolved_cache, cache)

    results: dict[str, PaperCitationInfo] = {}
    for doi in unique_dois:
        cached_item = cache.get(doi)
        if not isinstance(cached_item, dict):
            continue
        raw_count = cached_item.get("citations")
        count = int(raw_count) if isinstance(raw_count, int) else None
        raw_issns = cached_item.get("issns")
        issns = (
            tuple(str(token) for token in raw_issns if token)
            if isinstance(raw_issns, list)
            else ()
        )
        results[doi] = PaperCitationInfo(citations=count, issns=issns)

    return results, warning


def enrich_entries_with_citations(
    entries: list[BibEntry],
    citation_map: dict[str, PaperCitationInfo],
) -> list[BibEntry]:
    """Attaches Crossref citation counts and fallback ISSNs to ``BibEntry``s.

    Args:
        entries: Parsed BibTeX entries.
        citation_map: Mapping of normalized lowercase DOIs to
            ``PaperCitationInfo``.

    Returns:
        New list of ``BibEntry`` records with ``citations`` populated and
        missing ISSNs supplemented from Crossref when available.
    """
    if not citation_map:
        return entries

    enriched: list[BibEntry] = []
    for entry in entries:
        doi = normalize_doi(entry.doi)
        info = citation_map.get(doi) if doi else None
        if info is None:
            enriched.append(entry)
            continue
        merged_issns = entry.issns or info.issns
        enriched.append(
            dataclasses.replace(
                entry,
                citations=info.citations,
                issns=merged_issns,
            )
        )
    return enriched
