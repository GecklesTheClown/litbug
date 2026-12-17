"""BibTeX parsing, LaTeX text cleanup, and preprint detection."""

from __future__ import annotations

import dataclasses
import pathlib
import re

import bibtexparser
from pylatexenc.latex2text import LatexNodes2Text

_LATEX_CONVERTER = LatexNodes2Text()
_WHITESPACE_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_ISSN_TOKEN_RE = re.compile(r"\b(\d{4})-?(\d{3}[\dXx])\b")
_HAL_ID_RE = re.compile(r"\bhal-\d+", re.IGNORECASE)

# Known preprint servers keyed by lowercase substring -> display label.
_PREPRINT_SERVERS: tuple[tuple[str, str], ...] = (
    ("arxiv", "arXiv"),
    ("biorxiv", "bioRxiv"),
    ("medrxiv", "medRxiv"),
    ("chemrxiv", "ChemRxiv"),
    ("psyarxiv", "PsyArXiv"),
    ("socarxiv", "SocArXiv"),
    ("eartharxiv", "EarthArXiv"),
    ("engrxiv", "engrXiv"),
    ("techrxiv", "TechRxiv"),
    ("ssrn", "SSRN"),
    ("research square", "Research Square"),
    ("researchsquare", "Research Square"),
    ("osf preprints", "OSF Preprints"),
    ("osf.io", "OSF Preprints"),
    ("preprints.org", "Preprints.org"),
    ("authorea", "Authorea"),
    ("hal.science", "HAL"),
    ("hal.archives-ouvertes.fr", "HAL"),
)

_PREPRINT_DOI_PREFIXES: tuple[tuple[str, str], ...] = (
    ("10.48550/arxiv", "arXiv"),
    ("10.2139/ssrn", "SSRN"),
    ("10.26434/chemrxiv", "ChemRxiv"),
    ("10.21203/rs.3.rs-", "Research Square"),
    ("10.31234/osf.io", "PsyArXiv"),
    ("10.31219/osf.io", "OSF Preprints"),
    ("10.20944/preprints", "Preprints.org"),
    ("10.36227/techrxiv", "TechRxiv"),
)

_PREPRINT_KEYWORDS: tuple[str, ...] = (
    "preprint",
    "working paper",
    "submitted to",
    "under review",
    "manuscript in preparation",
    "unpublished manuscript",
)


@dataclasses.dataclass(frozen=True)
class BibEntry:
    """Normalized representation of a single BibTeX bibliography entry.

    Attributes:
        row_id: Zero-based index preserving input `.bib` order.
        cite_key: BibTeX citation key.
        entry_type: Lowercase BibTeX entry type (e.g. ``article``, ``misc``).
        title: Cleaned publication title.
        authors: Cleaned author or editor list.
        year: Extracted 4-digit publication year string, if present.
        venue: Cleaned journal or booktitle name.
        issns: Normalized 8-character uppercase ISSNs without hyphens.
        doi: Raw DOI string if present.
        url: URL string if present.
        is_preprint: True if the entry is detected as a preprint or unpublished
            work.
        preprint_source: Label of the preprint server or status if applicable.
        citations: Optional per-paper citation count resolved via Crossref.
    """

    row_id: int
    cite_key: str
    entry_type: str
    title: str
    authors: str
    year: str
    venue: str
    issns: tuple[str, ...]
    doi: str
    url: str
    is_preprint: bool
    preprint_source: str | None
    citations: int | None = None


@dataclasses.dataclass(frozen=True)
class BibParseResult:
    """Result of parsing a BibTeX document.

    Attributes:
        entries: Successfully parsed entries in document order.
        failed_lines: 1-based starting line numbers of malformed BibTeX blocks
            that ``bibtexparser`` could not parse.
    """

    entries: list[BibEntry]
    failed_lines: tuple[int, ...] = ()


def clean_latex_text(value: str | None) -> str:
    """Converts common LaTeX escapes/braces to plain Unicode text.

    Args:
        value: Raw BibTeX field string.

    Returns:
        Cleaned, whitespace-collapsed plain text.
    """
    if not value:
        return ""
    try:
        cleaned = _LATEX_CONVERTER.latex_to_text(value)
    except Exception:
        cleaned = value.replace("{", "").replace("}", "")
    cleaned = cleaned.replace("{", "").replace("}", "")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def extract_issns(raw_issn: str) -> tuple[str, ...]:
    """Extracts normalized 8-character ISSNs (no hyphens) from a raw string.

    Args:
        raw_issn: Raw ISSN field text, possibly containing multiple ISSNs.

    Returns:
        Deduplicated tuple of normalized ISSNs (e.g. ``('00280836',)``).
    """
    if not raw_issn:
        return ()
    seen: list[str] = []
    for part1, part2 in _ISSN_TOKEN_RE.findall(raw_issn):
        token = f"{part1}{part2}".upper()
        if token not in seen:
            seen.append(token)
    return tuple(seen)


def _match_preprint_server(text: str) -> str | None:
    lower = text.lower()
    for needle, label in _PREPRINT_SERVERS:
        if needle in lower:
            return label
    if _HAL_ID_RE.search(text):
        return "HAL"
    return None


def _has_preprint_keyword(text: str) -> bool:
    lower = text.lower()
    return any(keyword in lower for keyword in _PREPRINT_KEYWORDS)


def detect_preprint(
    entry_type: str,
    venue: str,
    doi: str,
    url: str,
    eprint: str,
    archive_prefix: str,
    note: str,
    howpublished: str,
) -> tuple[bool, str | None]:
    """Checks whether a BibTeX entry represents a preprint or unpublished work.

    Published articles that also carry an ``eprint`` field alongside a regular
    peer-reviewed journal are not marked as preprints.

    Args:
        entry_type: Lowercase BibTeX entry type.
        venue: Cleaned journal/journaltitle/booktitle string.
        doi: DOI string.
        url: URL string.
        eprint: ``eprint`` field string.
        archive_prefix: ``archiveprefix`` or ``eprinttype`` field string.
        note: ``note`` or ``pubstate`` field string.
        howpublished: ``howpublished`` field string.

    Returns:
        ``(is_preprint, preprint_source)``.
    """
    venue_server = _match_preprint_server(venue)
    if venue_server:
        return True, venue_server
    if _has_preprint_keyword(venue):
        return True, "Preprint"

    doi_lower = doi.lower().strip()
    for prefix, label in _PREPRINT_DOI_PREFIXES:
        if prefix in doi_lower:
            return True, label

    # Cold Spring Harbor uses 10.1101/ for both bioRxiv/medRxiv and journals.
    if "10.1101/" in doi_lower and not venue:
        return True, "bioRxiv/medRxiv"

    # If the entry has an explicit published venue (not a preprint server),
    # treat it as published even if eprint metadata is retained.
    has_published_venue = bool(venue) and entry_type != "unpublished"

    if entry_type == "unpublished":
        server = (
            _match_preprint_server(archive_prefix)
            or _match_preprint_server(url)
            or _match_preprint_server(note)
        )
        return True, server or "Unpublished"

    if not has_published_venue:
        for candidate in (archive_prefix, url, howpublished, note):
            server = _match_preprint_server(candidate)
            if server:
                return True, server
        if eprint:
            return True, archive_prefix.strip() or "Preprint"
        if _has_preprint_keyword(note) or _has_preprint_keyword(howpublished):
            return True, "Preprint"

    return False, None


def _extract_year(fields: dict[str, str]) -> str:
    for key in ("year", "date"):
        raw = fields.get(key, "")
        match = _YEAR_RE.search(raw)
        if match:
            return match.group(1)
    return ""


def parse_bib_string(content: str) -> BibParseResult:
    """Parses BibTeX content from a string into a ``BibParseResult``.

    Args:
        content: Raw BibTeX document text.

    Returns:
        ``BibParseResult`` with parsed ``BibEntry`` records and 1-based line
        numbers of any malformed blocks that failed to parse.
    """
    library = bibtexparser.parse_string(content)
    entries: list[BibEntry] = []

    for idx, entry in enumerate(library.entries):
        fields = {field.key.lower(): str(field.value) for field in entry.fields}
        entry_type = entry.entry_type.lower()
        title = clean_latex_text(fields.get("title"))
        authors = clean_latex_text(fields.get("author") or fields.get("editor"))
        year = _extract_year(fields)

        raw_venue = (
            fields.get("journal")
            or fields.get("journaltitle")
            or fields.get("booktitle")
            or ""
        )
        venue = clean_latex_text(raw_venue)
        issns = extract_issns(fields.get("issn", ""))
        doi = fields.get("doi", "").strip()
        url = fields.get("url", "").strip()
        eprint = fields.get("eprint", "").strip()
        archive_prefix = (
            fields.get("archiveprefix") or fields.get("eprinttype") or ""
        ).strip()
        note = clean_latex_text(
            fields.get("note") or fields.get("pubstate") or ""
        )
        howpublished = clean_latex_text(fields.get("howpublished", ""))

        is_preprint, preprint_source = detect_preprint(
            entry_type=entry_type,
            venue=venue,
            doi=doi,
            url=url,
            eprint=eprint,
            archive_prefix=archive_prefix,
            note=note,
            howpublished=howpublished,
        )

        entries.append(
            BibEntry(
                row_id=idx,
                cite_key=entry.key,
                entry_type=entry_type,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                issns=issns,
                doi=doi,
                url=url,
                is_preprint=is_preprint,
                preprint_source=preprint_source,
            )
        )

    failed_lines = tuple(
        block.start_line + 1 for block in library.failed_blocks
    )
    return BibParseResult(entries=entries, failed_lines=failed_lines)


def parse_bib_file(bib_path: pathlib.Path) -> BibParseResult:
    """Reads and parses a ``.bib`` file into a ``BibParseResult``.

    Args:
        bib_path: Path to the BibTeX file.

    Returns:
        ``BibParseResult`` containing parsed entries and any failed block lines.

    Raises:
        FileNotFoundError: If ``bib_path`` does not exist.
        IsADirectoryError: If ``bib_path`` is a directory.
    """
    if not bib_path.exists():
        raise FileNotFoundError(f"BibTeX file not found: {bib_path}")
    if bib_path.is_dir():
        raise IsADirectoryError(
            f"Expected a BibTeX file, got directory: {bib_path}"
        )
    content = bib_path.read_text(encoding="utf-8", errors="replace")
    return parse_bib_string(content)
