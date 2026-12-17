"""Polars-based matching of BibTeX entries against journal ranking datasets."""

from __future__ import annotations

import re
import unicodedata

import polars as pl

from litbug.bib import BibEntry

QUARTILE_RANK: dict[str, int] = {
    "D1": 0,
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4,
}

_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "scimago_title": pl.String,
    "scimago_rank": pl.Int64,
    "sjr": pl.Float64,
    "sjr_quartile": pl.String,
    "h_index": pl.Int64,
    "scimago_type": pl.String,
    "publisher": pl.String,
    "country": pl.String,
    "scimago_issns": pl.List(pl.String),
}
_MATCH_COLS: list[str] = list(_MATCH_SCHEMA)

_OA_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "oa_title": pl.String,
    "oa_field": pl.String,
    "two_yr_impact": pl.Float64,
    "oa_quartile": pl.String,
    "h_index": pl.Int64,
    "is_core": pl.Boolean,
    "is_in_doaj": pl.Boolean,
    "is_preprint_repo": pl.Boolean,
    "oa_publisher": pl.String,
    "oa_country": pl.String,
    "oa_issns": pl.List(pl.String),
}
_OA_MATCH_COLS: list[str] = list(_OA_MATCH_SCHEMA)

_JUFO_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "jufo_name": pl.String,
    "jufo_level": pl.Int8,
    "norway_level": pl.Int8,
    "jufo_publisher": pl.String,
    "jufo_country": pl.String,
}
_JUFO_MATCH_COLS: list[str] = list(_JUFO_MATCH_SCHEMA)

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


def _norm_title_expr(col_name: str) -> pl.Expr:
    """Vectorized Polars journal-title normalization for large source tables."""
    return (
        pl.col(col_name)
        .cast(pl.String)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("&", " and ", literal=True)
        .str.replace_all(r"[^a-z0-9]+", " ")
        .str.strip_chars()
        .str.replace(r"^the\s+", "")
    )


def _rank_scimago_rows(scimago_df: pl.DataFrame) -> pl.DataFrame:
    """Adds helper sort keys, parsed ISSNs, and normalized titles to SCImago."""
    quartile_order = (
        pl.col("sjr_quartile")
        .replace_strict(QUARTILE_RANK, default=99, return_dtype=pl.Int32)
        .alias("_quartile_order")
    )
    norm_titles = [
        normalize_journal_name(val)
        for val in scimago_df.get_column("scimago_title").to_list()
    ]
    issn_lists: list[list[str]] = []
    for raw in scimago_df.get_column("scimago_issn_raw").to_list():
        if not raw:
            issn_lists.append([])
            continue
        tokens: list[str] = []
        for part in str(raw).split(","):
            cleaned = _ISSN_CLEAN_RE.sub("", part.upper())
            if len(cleaned) == 8 and cleaned not in tokens:
                tokens.append(cleaned)
        issn_lists.append(tokens)

    return scimago_df.with_columns(
        [
            quartile_order,
            pl.Series("norm_title", norm_titles, dtype=pl.String),
            pl.Series("scimago_issns", issn_lists, dtype=pl.List(pl.String)),
        ]
    ).sort(
        by=["_quartile_order", "sjr", "h_index"],
        descending=[False, True, True],
        nulls_last=True,
    )


def _rank_jufo_rows(jufo_df: pl.DataFrame) -> pl.DataFrame:
    """Sorts JUFO rows preferring serials over book publishers and high rank."""
    return jufo_df.with_columns(
        (pl.col("jufo_type") == "Kirjakustantaja").alias("_is_book_pub")
    ).sort(
        by=["_is_book_pub", "jufo_level", "norway_level"],
        descending=[False, True, True],
        nulls_last=True,
    )


def _build_issn_lookup(ranked_scimago: pl.DataFrame) -> pl.DataFrame:
    """Explodes SCImago ISSNs into a deduplicated lookup table."""
    return (
        ranked_scimago.with_columns(pl.col("scimago_issns").alias("match_issn"))
        .explode("match_issn")
        .filter(pl.col("match_issn").is_not_null())
        .unique(subset=["match_issn"], keep="first")
        .select(["match_issn", *_MATCH_COLS])
    )


def _build_title_lookup(ranked_scimago: pl.DataFrame) -> pl.DataFrame:
    """Builds a deduplicated normalized-title lookup table from SCImago."""
    return (
        ranked_scimago.filter(pl.col("norm_title") != "")
        .unique(subset=["norm_title"], keep="first")
        .select(["norm_title", *_MATCH_COLS])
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
        "citations": pl.Int64,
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
            "citations": entry.citations,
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


def _validate_min_quartile(min_quartile: str) -> int:
    quartile_key = min_quartile.upper()
    if quartile_key not in QUARTILE_RANK:
        raise ValueError(
            f"Invalid min_quartile '{min_quartile}'. "
            "Expected D1, Q1, Q2, Q3, or Q4."
        )
    return QUARTILE_RANK[quartile_key]


def _validate_min_jufo_level(min_jufo_level: int | None) -> None:
    if min_jufo_level is not None and min_jufo_level not in (1, 2, 3):
        raise ValueError(
            f"Invalid min_jufo_level '{min_jufo_level}'. Expected 1, 2, or 3."
        )


def _attach_abbreviations(
    df: pl.DataFrame,
    abbreviations_df: pl.DataFrame | None,
) -> pl.DataFrame:
    """Attaches ``abbr_issns`` and ``abbr_full_title`` via Polars left join."""
    if (
        abbreviations_df is None
        or abbreviations_df.height == 0
        or df.height == 0
    ):
        return df.with_columns(
            [
                pl.lit([], dtype=pl.List(pl.String)).alias("abbr_issns"),
                pl.lit("", dtype=pl.String).alias("abbr_full_title"),
            ]
        )

    dedup_abbr = abbreviations_df.unique(subset=["norm_abbr"], keep="first")
    primary = df.join(
        dedup_abbr.select(
            [
                "norm_abbr",
                pl.col("abbr_issns").alias("_p_issns"),
                pl.col("norm_full_title").alias("_p_title"),
            ]
        ),
        left_on="norm_venue",
        right_on="norm_abbr",
        how="left",
    )
    fallback = primary.join(
        dedup_abbr.select(
            [
                "norm_abbr",
                pl.col("abbr_issns").alias("_f_issns"),
                pl.col("norm_full_title").alias("_f_title"),
            ]
        ),
        left_on="norm_venue_no_parens",
        right_on="norm_abbr",
        how="left",
    )
    return fallback.with_columns(
        [
            pl.coalesce(
                [
                    pl.col("_p_issns"),
                    pl.col("_f_issns"),
                    pl.lit([], dtype=pl.List(pl.String)),
                ]
            ).alias("abbr_issns"),
            pl.coalesce(
                [pl.col("_p_title"), pl.col("_f_title"), pl.lit("")]
            ).alias("abbr_full_title"),
        ]
    ).drop(["_p_issns", "_p_title", "_f_issns", "_f_title"])


def match_entries(
    entries: list[BibEntry],
    scimago_df: pl.DataFrame,
    min_quartile: str = "Q1",
    include_low_quality: bool = True,
    flag_preprints: bool = False,
    abbreviations_df: pl.DataFrame | None = None,
    jufo_df: pl.DataFrame | None = None,
    min_jufo_level: int | None = None,
) -> pl.DataFrame:
    """Matches BibTeX entries against SCImago (and optional JUFO) using Polars.

    Matching runs in priority order for non-preprint entries:
    1. Exact normalized 8-digit ISSN match.
    2. Exact normalized journal title match.
    3. Exact normalized journal title match after stripping trailing
       parenthetical qualifiers (e.g. ``Nature (London)``).
    4. Medline/JabRef abbreviation ISSNs and expanded full titles.

    When ``jufo_df`` is provided, non-preprint entries are also matched against
    JUFO (bridging SCImago-resolved ISSNs when BibTeX lacks ISSNs). Any
    non-preprint entry rated JUFO Level ``0`` is flagged ``Flagged (JUFO L0)``
    with ``low_quality = 1``.

    Args:
        entries: Parsed BibTeX entries.
        scimago_df: Normalized SCImago DataFrame from
            ``load_scimago_dataframe``.
        min_quartile: Highest tier considered acceptable (``D1``, ``Q1``,
            ``Q2``, ``Q3``, or ``Q4``). Any non-preprint entry worse than this
            tier or unranked is flagged ``low_quality = 1``. Defaults to ``Q1``.
        include_low_quality: Whether to include the binary ``low_quality``
            column in the output DataFrame.
        flag_preprints: If True, preprints are also flagged ``low_quality = 1``.
            By default preprints are excluded (``low_quality = 0``).
        abbreviations_df: Optional NLM Medline + JabRef abbreviation lookup
            DataFrame from ``ensure_abbreviations_parquet``.
        jufo_df: Optional cached JUFO Parquet DataFrame for combined
            SCImago + JUFO matching and Level 0 flagging.
        min_jufo_level: Optional minimum JUFO level (1, 2, or 3) enforced when
            ``jufo_df`` is provided.

    Returns:
        A Polars DataFrame containing bibliography metadata, SCImago metrics,
        optional JUFO/Norway levels, match provenance, status, preprint
        indicators, and optional binary ``low_quality`` flag (0 or 1).

    Raises:
        ValueError: If ``min_quartile`` or ``min_jufo_level`` is invalid.
    """
    max_allowed_rank = _validate_min_quartile(min_quartile)
    _validate_min_jufo_level(min_jufo_level)

    bib_df = _entries_to_dataframe(entries)
    ranked_scimago = _rank_scimago_rows(scimago_df)
    issn_lookup = _build_issn_lookup(ranked_scimago)
    title_lookup = _build_title_lookup(ranked_scimago)

    empty_match_schema = {
        "row_id": pl.Int64,
        **_MATCH_SCHEMA,
        "match_method": pl.String,
    }

    non_preprints = _attach_abbreviations(
        bib_df.filter(pl.col("is_preprint") == 0), abbreviations_df
    )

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
        .select(["row_id", *_MATCH_COLS, "match_method"])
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
        .select(["row_id", *_MATCH_COLS, "match_method"])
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
        .select(["row_id", *_MATCH_COLS, "match_method"])
    )

    # Pass 4a: Match remaining via Medline/JabRef abbreviation ISSNs.
    matched_after_parens = pl.concat(
        [
            issn_matches.select(["row_id"]),
            title_matches.select(["row_id"]),
            paren_matches.select(["row_id"]),
        ]
    )
    rem_abbr = non_preprints.join(matched_after_parens, on="row_id", how="anti")
    abbr_issn_matches = (
        rem_abbr.select(["row_id", "abbr_issns"])
        .explode("abbr_issns")
        .filter(pl.col("abbr_issns").is_not_null())
        .join(
            issn_lookup,
            left_on="abbr_issns",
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
        .with_columns(pl.lit("abbr_issn").alias("match_method"))
        .select(["row_id", *_MATCH_COLS, "match_method"])
    )

    # Pass 4b: Match remaining via expanded full journal title.
    matched_after_abbr_issn = pl.concat(
        [matched_after_parens, abbr_issn_matches.select(["row_id"])]
    )
    rem_abbr_title = non_preprints.join(
        matched_after_abbr_issn, on="row_id", how="anti"
    )
    abbr_title_matches = (
        rem_abbr_title.filter(pl.col("abbr_full_title") != "")
        .select(["row_id", "abbr_full_title"])
        .join(
            title_lookup,
            left_on="abbr_full_title",
            right_on="norm_title",
            how="inner",
        )
        .with_columns(pl.lit("abbr_title").alias("match_method"))
        .select(["row_id", *_MATCH_COLS, "match_method"])
    )

    non_empty_matches = [
        df
        for df in (
            issn_matches,
            title_matches,
            paren_matches,
            abbr_issn_matches,
            abbr_title_matches,
        )
        if df.height > 0
    ]
    all_matches = (
        pl.concat(non_empty_matches)
        if non_empty_matches
        else pl.DataFrame(schema=empty_match_schema)
    )

    merged = bib_df.join(
        all_matches.drop("scimago_issns"), on="row_id", how="left"
    )
    has_jufo = jufo_df is not None
    if jufo_df is not None:
        jufo_candidates = non_preprints.join(
            all_matches.select(["row_id", "scimago_issns"]),
            on="row_id",
            how="left",
        )
        ranked_jufo = _rank_jufo_rows(jufo_df)
        jufo_matches = _match_against_source(
            candidates=jufo_candidates,
            ranked_source=ranked_jufo,
            issn_col="jufo_issns",
            title_col="jufo_name",
            alt_titles_col="jufo_alt_titles",
            match_schema=_JUFO_MATCH_SCHEMA,
            method_col="jufo_match_method",
            extra_issn_col="scimago_issns",
            extra_issn_method="scimago_issn",
        )
        merged = merged.join(jufo_matches, on="row_id", how="left")
        merged = merged.with_columns(
            [
                pl.coalesce(
                    [pl.col("publisher"), pl.col("jufo_publisher")]
                ).alias("publisher"),
                pl.coalesce([pl.col("country"), pl.col("jufo_country")]).alias(
                    "country"
                ),
            ]
        )

    merged = merged.sort("row_id")

    if has_jufo:
        status_expr = (
            pl.when(pl.col("is_preprint") == 1)
            .then(pl.lit("Preprint"))
            .when(pl.col("jufo_level") == 0)
            .then(pl.lit("Flagged (JUFO L0)"))
            .when(pl.col("sjr_quartile").is_not_null())
            .then(pl.lit("Ranked"))
            .when(pl.col("scimago_title").is_not_null())
            .then(pl.lit("Unranked"))
            .otherwise(pl.lit("Not Found"))
            .alias("status")
        )
    else:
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
    passes_quartile = quartile_num_expr <= max_allowed_rank

    preprint_low_val = 1 if flag_preprints else 0
    if has_jufo:
        passes_jufo = (
            pl.col("jufo_level").is_not_null()
            & (pl.col("jufo_level") >= min_jufo_level)
            if min_jufo_level is not None
            else pl.lit(True)
        )
        low_quality_expr = (
            pl.when(pl.col("is_preprint") == 1)
            .then(pl.lit(preprint_low_val, dtype=pl.Int8))
            .when(pl.col("jufo_level") == 0)
            .then(pl.lit(1, dtype=pl.Int8))
            .when(passes_quartile & passes_jufo)
            .then(pl.lit(0, dtype=pl.Int8))
            .otherwise(pl.lit(1, dtype=pl.Int8))
            .alias("low_quality")
        )
        jufo_method_expr = (
            pl.when(pl.col("is_preprint") == 1)
            .then(pl.lit("preprint"))
            .when(pl.col("jufo_match_method").is_not_null())
            .then(pl.col("jufo_match_method"))
            .otherwise(pl.lit("none"))
            .alias("jufo_match_method")
        )
        result = merged.with_columns(
            [status_expr, match_method_expr, jufo_method_expr]
        )
    else:
        low_quality_expr = (
            pl.when(pl.col("is_preprint") == 1)
            .then(pl.lit(preprint_low_val, dtype=pl.Int8))
            .when(passes_quartile)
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
        "citations",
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
    if has_jufo:
        q_idx = output_columns.index("sjr_quartile") + 1
        output_columns[q_idx:q_idx] = [
            "jufo_name",
            "jufo_level",
            "norway_level",
        ]
        m_idx = output_columns.index("match_method") + 1
        output_columns.insert(m_idx, "jufo_match_method")

    if include_low_quality:
        result = result.with_columns(low_quality_expr)
        anchor = "jufo_level" if has_jufo else "sjr_quartile"
        output_columns.insert(output_columns.index(anchor) + 1, "low_quality")

    return result.select(output_columns)


def _match_against_source(
    candidates: pl.DataFrame,
    ranked_source: pl.DataFrame,
    issn_col: str,
    title_col: str,
    alt_titles_col: str,
    match_schema: dict[str, pl.DataType],
    method_col: str,
    extra_issn_col: str | None = None,
    extra_issn_method: str = "openalex_issn",
) -> pl.DataFrame:
    """Runs multi-pass Polars matching (ISSN -> title -> no-parens -> alt)."""
    match_cols = list(match_schema)
    empty_schema = {
        "row_id": pl.Int64,
        **match_schema,
        method_col: pl.String,
    }
    if candidates.height == 0 or ranked_source.height == 0:
        return pl.DataFrame(schema=empty_schema)

    source_with_norm = ranked_source.with_columns(
        _norm_title_expr(title_col).alias("_norm_title")
    )

    issn_lookup = (
        source_with_norm.with_columns(pl.col(issn_col).alias("_match_issn"))
        .explode("_match_issn")
        .filter(
            pl.col("_match_issn").is_not_null() & (pl.col("_match_issn") != "")
        )
        .unique(subset=["_match_issn"], keep="first")
        .select(["_match_issn", *match_cols])
    )
    title_lookup = (
        source_with_norm.filter(pl.col("_norm_title") != "")
        .unique(subset=["_norm_title"], keep="first")
        .select(["_norm_title", *match_cols])
    )

    # Pass 1: BibTeX ISSN.
    issn_matches = (
        candidates.select(["row_id", "issn_list"])
        .explode("issn_list")
        .filter(pl.col("issn_list").is_not_null())
        .join(
            issn_lookup,
            left_on="issn_list",
            right_on="_match_issn",
            how="inner",
        )
        .unique(subset=["row_id"], keep="first")
        .with_columns(pl.lit("issn").alias(method_col))
        .select(["row_id", *match_cols, method_col])
    )
    found_frames: list[pl.DataFrame] = (
        [issn_matches] if issn_matches.height > 0 else []
    )
    matched_ids = issn_matches.select(["row_id"])

    # Optional bridge pass: ISSNs resolved via OpenAlex -> JUFO.
    if extra_issn_col is not None and extra_issn_col in candidates.columns:
        rem = candidates.join(matched_ids, on="row_id", how="anti")
        bridge_matches = (
            rem.select(["row_id", extra_issn_col])
            .explode(extra_issn_col)
            .filter(pl.col(extra_issn_col).is_not_null())
            .join(
                issn_lookup,
                left_on=extra_issn_col,
                right_on="_match_issn",
                how="inner",
            )
            .unique(subset=["row_id"], keep="first")
            .with_columns(pl.lit(extra_issn_method).alias(method_col))
            .select(["row_id", *match_cols, method_col])
        )
        if bridge_matches.height > 0:
            found_frames.append(bridge_matches)
            matched_ids = pl.concat(
                [matched_ids, bridge_matches.select(["row_id"])]
            )

    # Pass 2: Normalized primary title.
    rem = candidates.join(matched_ids, on="row_id", how="anti")
    title_matches = (
        rem.filter(pl.col("norm_venue") != "")
        .select(["row_id", "norm_venue"])
        .join(
            title_lookup,
            left_on="norm_venue",
            right_on="_norm_title",
            how="inner",
        )
        .with_columns(pl.lit("title").alias(method_col))
        .select(["row_id", *match_cols, method_col])
    )
    if title_matches.height > 0:
        found_frames.append(title_matches)
        matched_ids = pl.concat([matched_ids, title_matches.select(["row_id"])])

    # Pass 3: Normalized title without trailing parens.
    rem = candidates.join(matched_ids, on="row_id", how="anti")
    paren_matches = (
        rem.filter(
            (pl.col("norm_venue_no_parens") != "")
            & (pl.col("norm_venue_no_parens") != pl.col("norm_venue"))
        )
        .select(["row_id", "norm_venue_no_parens"])
        .join(
            title_lookup,
            left_on="norm_venue_no_parens",
            right_on="_norm_title",
            how="inner",
        )
        .with_columns(pl.lit("title_no_parens").alias(method_col))
        .select(["row_id", *match_cols, method_col])
    )
    if paren_matches.height > 0:
        found_frames.append(paren_matches)
        matched_ids = pl.concat([matched_ids, paren_matches.select(["row_id"])])

    # Pass 4: Alternate titles / abbreviations (only if entries remain).
    rem = candidates.join(matched_ids, on="row_id", how="anti").filter(
        pl.col("norm_venue") != ""
    )
    if rem.height > 0 and alt_titles_col in ranked_source.columns:
        alt_lookup = (
            ranked_source.explode(alt_titles_col)
            .filter(pl.col(alt_titles_col).is_not_null())
            .with_columns(_norm_title_expr(alt_titles_col).alias("_norm_alt"))
            .filter(pl.col("_norm_alt") != "")
            .unique(subset=["_norm_alt"], keep="first")
            .select(["_norm_alt", *match_cols])
        )
        alt_matches = (
            rem.select(["row_id", "norm_venue"])
            .join(
                alt_lookup,
                left_on="norm_venue",
                right_on="_norm_alt",
                how="inner",
            )
            .with_columns(pl.lit("alt_title").alias(method_col))
            .select(["row_id", *match_cols, method_col])
        )
        if alt_matches.height > 0:
            found_frames.append(alt_matches)
            matched_ids = pl.concat(
                [matched_ids, alt_matches.select(["row_id"])]
            )

    # Pass 5a: NLM Medline / JabRef abbreviation ISSNs.
    if "abbr_issns" in candidates.columns:
        rem = candidates.join(matched_ids, on="row_id", how="anti")
        abbr_issn_matches = (
            rem.select(["row_id", "abbr_issns"])
            .explode("abbr_issns")
            .filter(pl.col("abbr_issns").is_not_null())
            .join(
                issn_lookup,
                left_on="abbr_issns",
                right_on="_match_issn",
                how="inner",
            )
            .unique(subset=["row_id"], keep="first")
            .with_columns(pl.lit("abbr_issn").alias(method_col))
            .select(["row_id", *match_cols, method_col])
        )
        if abbr_issn_matches.height > 0:
            found_frames.append(abbr_issn_matches)
            matched_ids = pl.concat(
                [matched_ids, abbr_issn_matches.select(["row_id"])]
            )

    # Pass 5b: NLM Medline / JabRef expanded full title.
    if "abbr_full_title" in candidates.columns:
        rem = candidates.join(matched_ids, on="row_id", how="anti").filter(
            pl.col("abbr_full_title") != ""
        )
        abbr_title_matches = (
            rem.select(["row_id", "abbr_full_title"])
            .join(
                title_lookup,
                left_on="abbr_full_title",
                right_on="_norm_title",
                how="inner",
            )
            .with_columns(pl.lit("abbr_title").alias(method_col))
            .select(["row_id", *match_cols, method_col])
        )
        if abbr_title_matches.height > 0:
            found_frames.append(abbr_title_matches)

    if not found_frames:
        return pl.DataFrame(schema=empty_schema)
    return pl.concat(found_frames)


def match_entries_openalex_jufo(
    entries: list[BibEntry],
    openalex_df: pl.DataFrame,
    jufo_df: pl.DataFrame,
    min_quartile: str = "Q1",
    min_jufo_level: int | None = None,
    include_low_quality: bool = True,
    flag_preprints: bool = False,
    abbreviations_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Matches BibTeX entries against OpenAlex and JUFO combined using Polars.

    Matches against OpenAlex first (ISSN, title, parenthesis-stripped title,
    and alternate titles/abbreviations), then matches against JUFO using
    BibTeX ISSNs, OpenAlex-resolved ISSNs, and title fallbacks.

    Computes ``effective_tier`` by corroborating OpenAlex's citation-based
    ``oa_quartile`` with JUFO and Norwegian expert-panel levels:
    - ``jufo_level == 0``: never promoted (``Flagged (JUFO L0)``,
      ``low_quality = 1``).
    - ``jufo_level == 3``: promoted to ``D1``.
    - ``jufo_level == 2`` or ``norway_level == 2``: promoted to at least ``Q1``
      (preserving ``D1`` if already ``D1``).
    - Otherwise: uses ``oa_quartile``.

    Args:
        entries: Parsed BibTeX entries.
        openalex_df: Cached OpenAlex Parquet DataFrame.
        jufo_df: Cached JUFO Parquet DataFrame.
        min_quartile: Highest effective tier considered acceptable
            (``D1``, ``Q1``..``Q4``, default ``Q1``).
        min_jufo_level: Optional minimum JUFO level (1, 2, or 3). Entries
            below this level or unrated in JUFO are flagged ``low_quality = 1``.
        include_low_quality: Include the binary ``low_quality`` column (0/1).
        flag_preprints: If True, mark preprints as ``low_quality = 1``.
        abbreviations_df: Optional NLM Medline + JabRef abbreviation lookup
            DataFrame from ``ensure_abbreviations_parquet``.

    Returns:
        Polars DataFrame combining bibliography metadata, OpenAlex metrics and
        quartiles, ``effective_tier``, JUFO/Norway levels, status, and optional
        ``low_quality``.

    Raises:
        ValueError: If ``min_quartile`` or ``min_jufo_level`` is invalid.
    """
    max_allowed_rank = _validate_min_quartile(min_quartile)
    _validate_min_jufo_level(min_jufo_level)

    bib_df = _entries_to_dataframe(entries)
    non_preprints = _attach_abbreviations(
        bib_df.filter(pl.col("is_preprint") == 0), abbreviations_df
    )

    ranked_oa = openalex_df.with_columns(
        pl.col("oa_quartile")
        .replace_strict(QUARTILE_RANK, default=99, return_dtype=pl.Int32)
        .alias("_q_order")
    ).sort(
        by=["is_core", "_q_order", "two_yr_impact", "h_index", "works_count"],
        descending=[True, False, True, True, True],
        nulls_last=True,
    )

    oa_matches = _match_against_source(
        candidates=non_preprints,
        ranked_source=ranked_oa,
        issn_col="oa_issns",
        title_col="oa_title",
        alt_titles_col="oa_alt_titles",
        match_schema=_OA_MATCH_SCHEMA,
        method_col="oa_match_method",
    )

    # Pass OpenAlex-resolved ISSNs into JUFO matching as a bridge for
    # abbreviated or ISSN-less BibTeX entries.
    jufo_candidates = non_preprints.join(
        oa_matches.select(["row_id", "oa_issns"]), on="row_id", how="left"
    )
    ranked_jufo = _rank_jufo_rows(jufo_df)
    jufo_matches = _match_against_source(
        candidates=jufo_candidates,
        ranked_source=ranked_jufo,
        issn_col="jufo_issns",
        title_col="jufo_name",
        alt_titles_col="jufo_alt_titles",
        match_schema=_JUFO_MATCH_SCHEMA,
        method_col="jufo_match_method",
        extra_issn_col="oa_issns",
        extra_issn_method="openalex_issn",
    )

    merged = (
        bib_df.join(oa_matches.drop("oa_issns"), on="row_id", how="left")
        .join(jufo_matches, on="row_id", how="left")
        .sort("row_id")
    )

    # Upgrade entries matched to an OpenAlex preprint repository.
    effective_preprint = (
        (pl.col("is_preprint") == 1)
        | pl.col("is_preprint_repo").fill_null(False)
    ).cast(pl.Int8)
    effective_preprint_source = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.col("preprint_source"))
        .when(pl.col("is_preprint_repo").fill_null(False))
        .then(pl.coalesce([pl.col("oa_title"), pl.lit("Preprint")]))
        .otherwise(pl.lit(None, dtype=pl.String))
    )

    merged = merged.with_columns(
        [
            effective_preprint.alias("is_preprint"),
            effective_preprint_source.alias("preprint_source"),
            pl.coalesce(
                [pl.col("oa_publisher"), pl.col("jufo_publisher")]
            ).alias("publisher"),
            pl.coalesce([pl.col("oa_country"), pl.col("jufo_country")]).alias(
                "country"
            ),
            pl.col("is_core").fill_null(False).cast(pl.Int8).alias("is_core"),
            pl.col("is_in_doaj")
            .fill_null(False)
            .cast(pl.Int8)
            .alias("is_in_doaj"),
        ]
    )

    is_panel_leading = (pl.col("jufo_level") == 2).fill_null(False) | (
        pl.col("norway_level") == 2
    ).fill_null(False)
    effective_tier_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit(None, dtype=pl.String))
        .when(pl.col("jufo_level") == 0)
        .then(pl.col("oa_quartile"))
        .when(pl.col("jufo_level") == 3)
        .then(pl.lit("D1"))
        .when(is_panel_leading)
        .then(
            pl.when(pl.col("oa_quartile") == "D1")
            .then(pl.lit("D1"))
            .otherwise(pl.lit("Q1"))
        )
        .otherwise(pl.col("oa_quartile"))
        .alias("effective_tier")
    )
    merged = merged.with_columns(effective_tier_expr)

    status_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit("Preprint"))
        .when(pl.col("jufo_level") == 0)
        .then(pl.lit("Flagged (JUFO L0)"))
        .when(
            pl.col("effective_tier").is_not_null()
            | pl.col("oa_quartile").is_not_null()
            | pl.col("jufo_level").is_not_null()
        )
        .then(pl.lit("Ranked"))
        .when(
            pl.col("oa_title").is_not_null() | pl.col("jufo_name").is_not_null()
        )
        .then(pl.lit("Unranked"))
        .otherwise(pl.lit("Not Found"))
        .alias("status")
    )

    oa_method_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit("preprint"))
        .when(pl.col("oa_match_method").is_not_null())
        .then(pl.col("oa_match_method"))
        .otherwise(pl.lit("none"))
        .alias("oa_match_method")
    )
    jufo_method_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit("preprint"))
        .when(pl.col("jufo_match_method").is_not_null())
        .then(pl.col("jufo_match_method"))
        .otherwise(pl.lit("none"))
        .alias("jufo_match_method")
    )

    quartile_num_expr = pl.col("effective_tier").replace_strict(
        QUARTILE_RANK, default=99, return_dtype=pl.Int32
    )
    passes_quartile = quartile_num_expr <= max_allowed_rank
    passes_jufo = (
        pl.col("jufo_level").is_not_null()
        & (pl.col("jufo_level") >= min_jufo_level)
        if min_jufo_level is not None
        else pl.lit(True)
    )

    preprint_low_val = 1 if flag_preprints else 0
    low_quality_expr = (
        pl.when(pl.col("is_preprint") == 1)
        .then(pl.lit(preprint_low_val, dtype=pl.Int8))
        .when(pl.col("jufo_level") == 0)
        .then(pl.lit(1, dtype=pl.Int8))
        .when(passes_quartile & passes_jufo)
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.lit(1, dtype=pl.Int8))
        .alias("low_quality")
    )

    result = merged.with_columns(
        [status_expr, oa_method_expr, jufo_method_expr]
    )

    output_columns = [
        "cite_key",
        "entry_type",
        "year",
        "title",
        "authors",
        "citations",
        "venue",
        "issn",
        "status",
        "is_preprint",
        "preprint_source",
        "oa_title",
        "oa_field",
        "two_yr_impact",
        "oa_quartile",
        "effective_tier",
        "jufo_name",
        "jufo_level",
        "norway_level",
        "h_index",
        "is_core",
        "is_in_doaj",
        "publisher",
        "country",
        "oa_match_method",
        "jufo_match_method",
        "doi",
        "url",
    ]

    if include_low_quality:
        result = result.with_columns(low_quality_expr)
        output_columns.insert(
            output_columns.index("jufo_level") + 1, "low_quality"
        )

    return result.select(output_columns)
