"""Polars-based matching of BibTeX entries against SCImago Journal Rankings."""

from __future__ import annotations

import re
import unicodedata

import polars as pl

from litbug.bib import BibEntry

QUARTILE_RANK: dict[str, int] = {
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4,
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TRAILING_PARENS_RE = re.compile(r"\s*\([^)]*\)\s*$")
_ISSN_CLEAN_RE = re.compile(r"[^0-9X]")


def normalize_journal_name(name: str | None) -> str:
    """Normalizes a journal title for resilient exact matching.

    Lowercases text, strips accents, expands ``&`` to ``and``, removes a
    leading ``the``, and collapses punctuation to single spaces.

    Args:
        name: Raw journal title.

    Returns:
        Normalized journal string (empty string if input is empty/None).
    """
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    text = ascii_text.lower().replace("&", " and ")
    text = _NON_ALNUM_RE.sub(" ", text).strip()
    if text.startswith("the "):
        text = text[4:].strip()
    return text


def normalize_journal_without_parens(name: str | None) -> str:
    """Normalizes a journal title after removing a trailing parenthetical tag.

    Useful for BibTeX venues like ``Nature (London)``.

    Args:
        name: Raw journal title.

    Returns:
        Normalized journal string without trailing parenthetical suffix.
    """
    if not name:
        return ""
    stripped = _TRAILING_PARENS_RE.sub("", name)
    return normalize_journal_name(stripped)


def _rank_scimago_rows(scimago_df: pl.DataFrame) -> pl.DataFrame:
    """Adds helper sort keys and normalized titles to the SCImago DataFrame."""
    quartile_order = (
        pl.col("sjr_quartile")
        .replace_strict(QUARTILE_RANK, default=99, return_dtype=pl.Int32)
        .alias("_quartile_order")
    )
    norm_titles = [
        normalize_journal_name(val)
        for val in scimago_df.get_column("scimago_title").to_list()
    ]
    return scimago_df.with_columns(
        [
            quartile_order,
            pl.Series("norm_title", norm_titles, dtype=pl.String),
        ]
    ).sort(
        by=["_quartile_order", "sjr", "h_index"],
        descending=[False, True, True],
        nulls_last=True,
    )


def _build_issn_lookup(ranked_scimago: pl.DataFrame) -> pl.DataFrame:
    """Explodes SCImago comma-separated ISSNs into a deduplicated lookup."""
    issn_lists: list[list[str]] = []
    for raw in ranked_scimago.get_column("scimago_issn_raw").to_list():
        if not raw:
            issn_lists.append([])
            continue
        tokens: list[str] = []
        for part in str(raw).split(","):
            cleaned = _ISSN_CLEAN_RE.sub("", part.upper())
            if len(cleaned) == 8:
                tokens.append(cleaned)
        issn_lists.append(tokens)

    return (
        ranked_scimago.with_columns(
            pl.Series("match_issn", issn_lists, dtype=pl.List(pl.String))
        )
        .explode("match_issn")
        .filter(pl.col("match_issn").is_not_null())
        .unique(subset=["match_issn"], keep="first")
        .select(
            [
                "match_issn",
                "scimago_title",
                "scimago_rank",
                "sjr",
                "sjr_quartile",
                "h_index",
                "scimago_type",
                "publisher",
                "country",
            ]
        )
    )


def _build_title_lookup(ranked_scimago: pl.DataFrame) -> pl.DataFrame:
    """Builds a deduplicated normalized-title lookup table from SCImago."""
    return (
        ranked_scimago.filter(pl.col("norm_title") != "")
        .unique(subset=["norm_title"], keep="first")
        .select(
            [
                "norm_title",
                "scimago_title",
                "scimago_rank",
                "sjr",
                "sjr_quartile",
                "h_index",
                "scimago_type",
                "publisher",
                "country",
            ]
        )
    )


def _entries_to_dataframe(entries: list[BibEntry]) -> pl.DataFrame:
    """Converts parsed ``BibEntry`` records into a Polars DataFrame."""
    schema = {
        "row_id": pl.Int64,
        "cite_key": pl.String,
        "entry_type": pl.String,
        "title": pl.String,
        "authors": pl.String,
        "year": pl.String,
        "venue": pl.String,
        "issn": pl.String,
        "issn_list": pl.List(pl.String),
        "doi": pl.String,
        "url": pl.String,
        "is_preprint": pl.Int8,
        "preprint_source": pl.String,
        "norm_venue": pl.String,
        "norm_venue_no_parens": pl.String,
    }
    if not entries:
        return pl.DataFrame(schema=schema)

    rows = [
        {
            "row_id": entry.row_id,
            "cite_key": entry.cite_key,
            "entry_type": entry.entry_type,
            "title": entry.title,
            "authors": entry.authors,
            "year": entry.year,
            "venue": entry.venue,
            "issn": ", ".join(entry.issns),
            "issn_list": list(entry.issns),
            "doi": entry.doi,
            "url": entry.url,
            "is_preprint": 1 if entry.is_preprint else 0,
            "preprint_source": entry.preprint_source,
            "norm_venue": normalize_journal_name(entry.venue),
            "norm_venue_no_parens": normalize_journal_without_parens(
                entry.venue
            ),
        }
        for entry in entries
    ]
    return pl.DataFrame(rows, schema=schema)


def match_entries(
    entries: list[BibEntry],
    scimago_df: pl.DataFrame,
    min_quartile: str = "Q1",
    include_low_quality: bool = True,
    flag_preprints: bool = False,
) -> pl.DataFrame:
    """Matches BibTeX entries against SCImago rankings using Polars.

    Matching runs in priority order for non-preprint entries:
    1. Exact normalized 8-digit ISSN match.
    2. Exact normalized journal title match.
    3. Exact normalized journal title match after stripping trailing
       parenthetical qualifiers (e.g. ``Nature (London)``).

    Args:
        entries: Parsed BibTeX entries.
        scimago_df: Normalized SCImago DataFrame from
            ``load_scimago_dataframe``.
        min_quartile: Highest quartile rank considered acceptable (``Q1``,
            ``Q2``, ``Q3``, or ``Q4``). Any non-preprint entry worse than this
            quartile or unranked is flagged ``low_quality = 1``. Defaults to
            ``Q1`` (anything greater than Q1 is flagged low-quality).
        include_low_quality: Whether to include the binary ``low_quality``
            column in the output DataFrame.
        flag_preprints: If True, preprints are also flagged ``low_quality = 1``.
            By default preprints are excluded (``low_quality = 0``).

    Returns:
        A Polars DataFrame containing bibliography metadata, SCImago metrics,
        match provenance, status, preprint indicators, and optional binary
        ``low_quality`` flag (0 or 1).

    Raises:
        ValueError: If ``min_quartile`` is not one of Q1..Q4.
    """
    quartile_key = min_quartile.upper()
    if quartile_key not in QUARTILE_RANK:
        raise ValueError(
            f"Invalid min_quartile '{min_quartile}'. "
            "Expected Q1, Q2, Q3, or Q4."
        )
    max_allowed_rank = QUARTILE_RANK[quartile_key]

    bib_df = _entries_to_dataframe(entries)
    ranked_scimago = _rank_scimago_rows(scimago_df)
    issn_lookup = _build_issn_lookup(ranked_scimago)
    title_lookup = _build_title_lookup(ranked_scimago)

    match_cols = [
        "scimago_title",
        "scimago_rank",
        "sjr",
        "sjr_quartile",
        "h_index",
        "scimago_type",
        "publisher",
        "country",
    ]
    empty_match_schema = {
        "row_id": pl.Int64,
        "scimago_title": pl.String,
        "scimago_rank": pl.Int64,
        "sjr": pl.Float64,
        "sjr_quartile": pl.String,
        "h_index": pl.Int64,
        "scimago_type": pl.String,
        "publisher": pl.String,
        "country": pl.String,
        "match_method": pl.String,
    }

    non_preprints = bib_df.filter(pl.col("is_preprint") == 0)

    # Pass 1: Match by ISSN.
    issn_matches = (
        non_preprints.select(["row_id", "issn_list"])
        .explode("issn_list")
        .filter(pl.col("issn_list").is_not_null())
        .join(
            issn_lookup,
            left_on="issn_list",
            right_on="match_issn",
            how="inner",
        )
        .with_columns(
            pl.col("sjr_quartile")
            .replace_strict(QUARTILE_RANK, default=99, return_dtype=pl.Int32)
            .alias("_q_order")
        )
        .sort(
            by=["row_id", "_q_order", "sjr"],
            descending=[False, False, True],
            nulls_last=True,
        )
        .unique(subset=["row_id"], keep="first")
        .with_columns(pl.lit("issn").alias("match_method"))
        .select(["row_id", *match_cols, "match_method"])
    )

    # Pass 2: Match remaining non-preprints by normalized exact title.
    remaining_after_issn = non_preprints.join(
        issn_matches.select(["row_id"]), on="row_id", how="anti"
    )
    title_matches = (
        remaining_after_issn.filter(pl.col("norm_venue") != "")
        .select(["row_id", "norm_venue"])
        .join(
            title_lookup,
            left_on="norm_venue",
            right_on="norm_title",
            how="inner",
        )
        .with_columns(pl.lit("title").alias("match_method"))
        .select(["row_id", *match_cols, "match_method"])
    )

    # Pass 3: Match remaining by normalized title without trailing parens.
    matched_ids = pl.concat(
        [issn_matches.select(["row_id"]), title_matches.select(["row_id"])]
    )
    remaining_after_title = non_preprints.join(
        matched_ids, on="row_id", how="anti"
    )
    paren_matches = (
        remaining_after_title.filter(
            (pl.col("norm_venue_no_parens") != "")
            & (pl.col("norm_venue_no_parens") != pl.col("norm_venue"))
        )
        .select(["row_id", "norm_venue_no_parens"])
        .join(
            title_lookup,
            left_on="norm_venue_no_parens",
            right_on="norm_title",
            how="inner",
        )
        .with_columns(pl.lit("title_no_parens").alias("match_method"))
        .select(["row_id", *match_cols, "match_method"])
    )

    non_empty_matches = [
        df
        for df in (issn_matches, title_matches, paren_matches)
        if df.height > 0
    ]
    all_matches = (
        pl.concat(non_empty_matches)
        if non_empty_matches
        else pl.DataFrame(schema=empty_match_schema)
    )

    merged = bib_df.join(all_matches, on="row_id", how="left").sort("row_id")

    status_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit("Preprint"))
        .when(pl.col("sjr_quartile").is_not_null())
        .then(pl.lit("Ranked"))
        .when(pl.col("scimago_title").is_not_null())
        .then(pl.lit("Unranked"))
        .otherwise(pl.lit("Not Found"))
        .alias("status")
    )

    match_method_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit("preprint"))
        .when(pl.col("match_method").is_not_null())
        .then(pl.col("match_method"))
        .otherwise(pl.lit("none"))
        .alias("match_method")
    )

    quartile_num_expr = pl.col("sjr_quartile").replace_strict(
        QUARTILE_RANK, default=99, return_dtype=pl.Int32
    )

    preprint_low_val = 1 if flag_preprints else 0
    low_quality_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit(preprint_low_val, dtype=pl.Int8))
        .when(quartile_num_expr <= max_allowed_rank)
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.lit(1, dtype=pl.Int8))
        .alias("low_quality")
    )

    result = merged.with_columns([status_expr, match_method_expr])

    output_columns = [
        "cite_key",
        "entry_type",
        "year",
        "title",
        "authors",
        "venue",
        "issn",
        "status",
        "is_preprint",
        "preprint_source",
        "scimago_title",
        "sjr",
        "sjr_quartile",
        "h_index",
        "scimago_rank",
        "scimago_type",
        "publisher",
        "country",
        "match_method",
        "doi",
        "url",
    ]

    if include_low_quality:
        result = result.with_columns(low_quality_expr)
        output_columns.insert(
            output_columns.index("sjr_quartile") + 1, "low_quality"
        )

    return result.select(output_columns)
