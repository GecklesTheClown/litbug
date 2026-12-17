"""Tests for OpenAlex Parquet, JUFO zip caching, and combined matching."""

from __future__ import annotations

import datetime
import io
import json
import pathlib
import zipfile

import polars as pl
import pytest

from litbug.bib import parse_bib_string
from litbug.matcher import match_entries_openalex_jufo
from litbug.openalex_jufo import (
    JABREF_ABBRV_URL,
    MEDLINE_JOURNALS_URL,
    OPENALEX_MANIFEST_URL,
    OPENALEX_SCHEMA_VERSION,
    _ProgressBar,
    compute_openalex_quartiles,
    ensure_abbreviations_parquet,
    ensure_jufo_parquet,
    ensure_openalex_parquet,
    parse_abbreviations_sources,
    parse_jufo_zip_bytes,
)


def _make_raw_openalex_part_bytes() -> bytes:
    """Builds an in-memory Parquet file matching OpenAlex's real S3 schema."""
    rows = [
        # 4 Medicine journals so Q1, Q2, Q3, Q4 are each represented cleanly.
        {
            "id": "https://openalex.org/S1",
            "display_name": "Nature",
            "alternate_titles": ["Nature (London)"],
            "issn_l": "0028-0836",
            "issn": ["0028-0836", "1476-4687"],
            "type": "journal",
            "is_core": True,
            "is_in_doaj": False,
            "is_preprint_repository": False,
            "host_organization_name": "Nature Portfolio",
            "country_code": "GB",
            "works_count": 50000,
            "cited_by_count": 9000000,
            "summary_stats": {
                "2yr_mean_citedness": 45.0,
                "h_index": 1400,
                "i10_index": 100000,
            },
            "topics": [
                {
                    "id": "T1",
                    "display_name": "Genetics",
                    "count": 100,
                    "subfield": {"id": "SF1", "display_name": "Medicine"},
                    "field": {"id": "F1", "display_name": "Medicine"},
                    "domain": {"id": "D1", "display_name": "Health Sciences"},
                }
            ],
        },
        {
            "id": "https://openalex.org/S2",
            "display_name": "Proceedings of the National Academy of Sciences",
            "alternate_titles": ["PNAS"],
            "issn_l": "0027-8424",
            "issn": ["0027-8424", "1091-6490"],
            "type": "journal",
            "is_core": True,
            "is_in_doaj": False,
            "is_preprint_repository": False,
            "host_organization_name": "NAS",
            "country_code": "US",
            "works_count": 40000,
            "cited_by_count": 6000000,
            "summary_stats": {
                "2yr_mean_citedness": 12.0,
                "h_index": 800,
                "i10_index": 80000,
            },
            "topics": [
                {
                    "id": "T2",
                    "display_name": "Biology",
                    "count": 100,
                    "subfield": {"id": "SF1", "display_name": "Medicine"},
                    "field": {"id": "F1", "display_name": "Medicine"},
                    "domain": {"id": "D1", "display_name": "Health Sciences"},
                }
            ],
        },
        {
            "id": "https://openalex.org/S3",
            "display_name": "Controversial Mega Journal",
            "alternate_titles": [],
            "issn_l": "2222-3333",
            "issn": ["2222-3333"],
            "type": "journal",
            "is_core": True,
            "is_in_doaj": True,
            "is_preprint_repository": False,
            "host_organization_name": "MegaPub",
            "country_code": "CH",
            "works_count": 10000,
            "cited_by_count": 200000,
            "summary_stats": {
                "2yr_mean_citedness": 50.0,
                "h_index": 200,
                "i10_index": 5000,
            },
            "topics": [
                {
                    "id": "T3",
                    "display_name": "Medicine",
                    "count": 100,
                    "subfield": {"id": "SF1", "display_name": "Medicine"},
                    "field": {"id": "F1", "display_name": "Medicine"},
                    "domain": {"id": "D1", "display_name": "Health Sciences"},
                }
            ],
        },
        {
            "id": "https://openalex.org/S4",
            "display_name": "Mid Tier Medical Journal",
            "alternate_titles": [],
            "issn_l": "3333-4444",
            "issn": ["3333-4444"],
            "type": "journal",
            "is_core": True,
            "is_in_doaj": False,
            "is_preprint_repository": False,
            "host_organization_name": "MedPress",
            "country_code": "US",
            "works_count": 500,
            "cited_by_count": 3000,
            "summary_stats": {
                "2yr_mean_citedness": 3.0,
                "h_index": 45,
                "i10_index": 200,
            },
            "topics": [
                {
                    "id": "T4",
                    "display_name": "Medicine",
                    "count": 100,
                    "subfield": {"id": "SF1", "display_name": "Medicine"},
                    "field": {"id": "F1", "display_name": "Medicine"},
                    "domain": {"id": "D1", "display_name": "Health Sciences"},
                }
            ],
        },
        {
            "id": "https://openalex.org/S5",
            "display_name": "Low Tier Bulletin",
            "alternate_titles": [],
            "issn_l": "4444-5555",
            "issn": ["4444-5555"],
            "type": "journal",
            "is_core": False,
            "is_in_doaj": False,
            "is_preprint_repository": False,
            "host_organization_name": "SmallPress",
            "country_code": "US",
            "works_count": 200,
            "cited_by_count": 100,
            "summary_stats": {
                "2yr_mean_citedness": 0.4,
                "h_index": 5,
                "i10_index": 3,
            },
            "topics": [
                {
                    "id": "T5",
                    "display_name": "Medicine",
                    "count": 100,
                    "subfield": {"id": "SF1", "display_name": "Medicine"},
                    "field": {"id": "F1", "display_name": "Medicine"},
                    "domain": {"id": "D1", "display_name": "Health Sciences"},
                }
            ],
        },
        {
            "id": "https://openalex.org/S6",
            "display_name": "Tiny Open Repo",
            "alternate_titles": [],
            "issn_l": None,
            "issn": [],
            "type": "repository",
            "is_core": False,
            "is_in_doaj": False,
            "is_preprint_repository": True,
            "host_organization_name": "UniRepo",
            "country_code": "DE",
            "works_count": 500,
            "cited_by_count": 50,
            "summary_stats": {
                "2yr_mean_citedness": 0.1,
                "h_index": 3,
                "i10_index": 1,
            },
            "topics": [],
        },
    ]
    buf = io.BytesIO()
    pl.DataFrame(rows).write_parquet(buf)
    return buf.getvalue()


def _make_jufo_zip_bytes() -> bytes:
    records = [
        {
            "Jufo_ID": "1001",
            "Name": "Nature",
            "Abbreviation": "",
            "Other_Title": "",
            "ISSNL": "0028-0836",
            "ISSN1": "0028-0836",
            "ISSN2": "1476-4687",
            "Type": "Lehti/Sarja",
            "Country": "UNITED KINGDOM",
            "Publisher": "Nature Portfolio",
            "Level": "3",
            "Norway_Level": "2",
        },
        {
            "Jufo_ID": "1002",
            "Name": (
                "Proceedings of the National Academy of Sciences of the USA"
            ),
            "Abbreviation": "PNAS",
            "Other_Title": "",
            "ISSNL": "0027-8424",
            "ISSN1": "0027-8424",
            "ISSN2": "",
            "Type": "Lehti/Sarja",
            "Country": "UNITED STATES",
            "Publisher": "NAS",
            "Level": "3",
            "Norway_Level": "2",
        },
        {
            "Jufo_ID": "1003",
            "Name": "Controversial Mega Journal",
            "Abbreviation": "",
            "Other_Title": "",
            "ISSNL": "2222-3333",
            "ISSN1": "2222-3333",
            "ISSN2": "",
            "Type": "Lehti/Sarja",
            "Country": "SWITZERLAND",
            "Publisher": "MegaPub",
            "Level": "0",
            "Norway_Level": "0",
        },
        {
            "Jufo_ID": "1004",
            "Name": "Mid Tier Medical Journal",
            "Abbreviation": "",
            "Other_Title": "",
            "ISSNL": "3333-4444",
            "ISSN1": "3333-4444",
            "ISSN2": "",
            "Type": "Lehti/Sarja",
            "Country": "UNITED STATES",
            "Publisher": "MedPress",
            "Level": "1",
            "Norway_Level": "1",
        },
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("var/www/files/v1.1/massa.json", json.dumps(records))
    return buf.getvalue()


def test_ensure_openalex_and_jufo_download_and_cache(
    tmp_path: pathlib.Path,
) -> None:
    part_bytes = _make_raw_openalex_part_bytes()
    manifest = {
        "date": "2026-10-14",
        "files": [
            {"url": "s3://openalex/data/parquet/sources/part_0000.parquet"}
        ],
    }
    jufo_bytes = _make_jufo_zip_bytes()
    calls: list[str] = []

    def fake_get(url: str) -> tuple[bytes, dict[str, str]]:
        calls.append(url)
        if url == OPENALEX_MANIFEST_URL:
            return json.dumps(manifest).encode("utf-8"), {}
        if url.endswith("part_0000.parquet"):
            return part_bytes, {}
        return jufo_bytes, {"etag": '"v1"', "last-modified": "2026-12-15"}

    today = datetime.date(2026, 12, 16)
    oa = ensure_openalex_parquet(
        cache_dir=tmp_path, today=today, fetcher=fake_get, show_progress=False
    )
    jufo = ensure_jufo_parquet(
        cache_dir=tmp_path,
        today=today,
        fetcher=fake_get,
        head_fetcher=lambda _u: {"etag": '"v1"'},
        show_progress=False,
    )
    assert oa.source == "downloaded"
    assert oa.version == "2026-10-14"
    assert jufo.source == "downloaded"
    assert len(calls) == 3

    # Same-day second call hits local cache with zero network requests.
    calls.clear()
    oa2 = ensure_openalex_parquet(
        cache_dir=tmp_path, today=today, fetcher=fake_get, show_progress=False
    )
    jufo2 = ensure_jufo_parquet(
        cache_dir=tmp_path,
        today=today,
        fetcher=fake_get,
        head_fetcher=lambda _u: {"etag": '"v1"'},
        show_progress=False,
    )
    assert calls == []
    assert oa2.source == "cache"
    assert jufo2.source == "cache"


def test_combined_openalex_jufo_matching_and_flagging(
    tmp_path: pathlib.Path,
) -> None:
    part_bytes = _make_raw_openalex_part_bytes()
    manifest = {
        "date": "2026-10-14",
        "files": [
            {"url": "s3://openalex/data/parquet/sources/part_0000.parquet"}
        ],
    }
    oa = ensure_openalex_parquet(
        cache_dir=tmp_path,
        today=datetime.date(2026, 12, 16),
        fetcher=lambda u: (
            (json.dumps(manifest).encode("utf-8"), {})
            if u == OPENALEX_MANIFEST_URL
            else (part_bytes, {})
        ),
        show_progress=False,
    )
    oa_df = pl.read_parquet(oa.path)
    jufo_df = parse_jufo_zip_bytes(_make_jufo_zip_bytes())

    bib = r"""
    @article{nat2025,
      author = {Alice},
      title = {Top Study},
      journal = {Nature},
      issn = {0028-0836},
      year = {2025}
    }
    @article{pnas2024,
      author = {Bob},
      title = {Abbreviated Venue},
      journal = {PNAS},
      year = {2024}
    }
    @article{mega2025,
      author = {Mallory},
      title = {High Citation Questionable Venue},
      journal = {Controversial Mega Journal},
      year = {2025}
    }
    @article{low2023,
      author = {Eve},
      title = {Lower Tier},
      journal = {Low Tier Bulletin},
      year = {2023}
    }
    @article{repo2025,
      author = {Sam},
      title = {Repo Preprint},
      journal = {Tiny Open Repo},
      year = {2025}
    }
    """
    entries = parse_bib_string(bib).entries
    res = match_entries_openalex_jufo(
        entries, oa_df, jufo_df, min_quartile="Q2"
    )
    by_key = {row["cite_key"]: row for row in res.iter_rows(named=True)}

    # Nature: Q1/Q2 + JUFO Level 3 -> OK.
    assert by_key["nat2025"]["oa_match_method"] == "issn"
    assert by_key["nat2025"]["jufo_level"] == 3
    assert by_key["nat2025"]["norway_level"] == 2
    assert by_key["nat2025"]["is_core"] == 1
    assert by_key["nat2025"]["low_quality"] == 0

    # PNAS (no ISSN in .bib): matched OpenAlex via alt_title, then bridged into
    # JUFO via OpenAlex's resolved ISSN! Raw OpenAlex estimate is Q3, but
    # JUFO Level 3 promotes effective_tier to D1 -> low_quality = 0.
    assert by_key["pnas2024"]["oa_match_method"] == "alt_title"
    assert by_key["pnas2024"]["jufo_match_method"] == "openalex_issn"
    assert by_key["pnas2024"]["oa_quartile"] == "Q3"
    assert by_key["pnas2024"]["effective_tier"] == "D1"
    assert by_key["pnas2024"]["jufo_level"] == 3
    assert by_key["pnas2024"]["low_quality"] == 0

    # Controversial Mega Journal has highest 2yr impact (D1), BUT JUFO Level 0
    # overrides it to Flagged + low_quality = 1!
    assert by_key["mega2025"]["oa_quartile"] == "D1"
    assert by_key["mega2025"]["effective_tier"] == "D1"
    assert by_key["mega2025"]["jufo_level"] == 0
    assert by_key["mega2025"]["status"] == "Flagged (JUFO L0)"
    assert by_key["mega2025"]["low_quality"] == 1

    # Low Tier Bulletin: Q4 -> low_quality = 1.
    assert by_key["low2023"]["oa_quartile"] == "Q4"
    assert by_key["low2023"]["low_quality"] == 1

    # Matched OpenAlex preprint repository -> upgraded to Preprint, excluded
    # from low_quality by default.
    assert by_key["repo2025"]["status"] == "Preprint"
    assert by_key["repo2025"]["is_preprint"] == 1
    assert by_key["repo2025"]["low_quality"] == 0

    # min_jufo_level=2 flags journals without JUFO >= 2.
    strict = match_entries_openalex_jufo(
        entries, oa_df, jufo_df, min_quartile="Q4", min_jufo_level=2
    )
    strict_map = {r["cite_key"]: r for r in strict.iter_rows(named=True)}
    assert strict_map["nat2025"]["low_quality"] == 0
    assert strict_map["low2023"]["low_quality"] == 1

    with pytest.raises(ValueError):
        match_entries_openalex_jufo(entries, oa_df, jufo_df, min_jufo_level=5)


def test_compute_openalex_quartiles_empty_dataframe() -> None:
    empty = pl.DataFrame(
        schema={
            "openalex_id": pl.String,
            "oa_title": pl.String,
            "oa_alt_titles": pl.List(pl.String),
            "oa_issn_l": pl.String,
            "oa_issns_raw": pl.List(pl.String),
            "oa_type": pl.String,
            "is_core": pl.Boolean,
            "is_in_doaj": pl.Boolean,
            "is_preprint_repo": pl.Boolean,
            "oa_publisher": pl.String,
            "oa_country": pl.String,
            "works_count": pl.Int64,
            "cited_by_count": pl.Int64,
            "two_yr_impact": pl.Float64,
            "h_index": pl.Int64,
            "oa_field": pl.String,
        }
    )
    out = compute_openalex_quartiles(empty)
    assert out.height == 0
    assert "oa_quartile" in out.columns
    assert "oa_issns" in out.columns


def test_abbreviations_resolve_sci_rep_and_jabref(
    tmp_path: pathlib.Path,
) -> None:
    medline_sample = (
        b"--------------------------------------------------------\n"
        b"JrId: 39356\n"
        b"JournalTitle: Scientific reports\n"
        b"MedAbbr: Sci Rep\n"
        b"ISSN (Print): \n"
        b"ISSN (Online): 2045-2322\n"
        b"IsoAbbr: Sci Rep\n"
        b"NlmId: 101563288\n"
    )
    jabref_sample = b'"Mid Tier Medical Journal","Mid Tier Med. J.",""\n'

    def fake_get(url: str) -> tuple[bytes, dict[str, str]]:
        if url == MEDLINE_JOURNALS_URL:
            return medline_sample, {"last-modified": "Tue, 15 Dec 2026"}
        if url == JABREF_ABBRV_URL:
            return jabref_sample, {}
        raise AssertionError(f"Unexpected URL: {url}")

    cached = ensure_abbreviations_parquet(
        cache_dir=tmp_path,
        today=datetime.date(2026, 12, 16),
        fetcher=fake_get,
        show_progress=False,
    )
    assert cached is not None
    assert cached.source == "downloaded"
    abbr_df = pl.read_parquet(cached.path)

    # Verify Scientific Reports (Sci. Rep.) matches by abbr_issn and
    # Mid Tier Med. J. matches by abbr_title!
    oa_df = pl.DataFrame(
        [
            {
                "openalex_id": "https://openalex.org/S10",
                "oa_title": "Scientific Reports",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": True,
                "is_preprint_repo": False,
                "oa_publisher": "Nature Portfolio",
                "oa_country": "GB",
                "works_count": 200000,
                "cited_by_count": 5000000,
                "two_yr_impact": 5.23,
                "h_index": 461,
                "oa_field": "Multidisciplinary",
                "oa_issns": ["20452322"],
                "oa_quartile": "Q1",
            },
            {
                "openalex_id": "https://openalex.org/S11",
                "oa_title": "Mid Tier Medical Journal",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "MedPress",
                "oa_country": "US",
                "works_count": 500,
                "cited_by_count": 2000,
                "two_yr_impact": 3.0,
                "h_index": 40,
                "oa_field": "Medicine",
                "oa_issns": ["33334444"],
                "oa_quartile": "Q2",
            },
        ]
    )
    jufo_df = pl.DataFrame(
        [
            {
                "jufo_id": "2001",
                "jufo_name": "Scientific reports",
                "jufo_alt_titles": [],
                "jufo_issns": ["20452322"],
                "jufo_level": 1,
                "norway_level": 1,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "UNITED KINGDOM",
                "jufo_publisher": "Nature Portfolio",
            }
        ],
        schema={
            "jufo_id": pl.String,
            "jufo_name": pl.String,
            "jufo_alt_titles": pl.List(pl.String),
            "jufo_issns": pl.List(pl.String),
            "jufo_level": pl.Int8,
            "norway_level": pl.Int8,
            "jufo_type": pl.String,
            "jufo_country": pl.String,
            "jufo_publisher": pl.String,
        },
    )

    bib = """
    @article{Endo2016-wq,
      author = {Endo, Akira},
      title = {Targeted mutagenesis},
      journal = {Sci. Rep.},
      year = {2016}
    }
    @article{jab2024,
      author = {Jane},
      title = {Medical Study},
      journal = {Mid Tier Med. J.},
      year = {2024}
    }
    """
    entries = parse_bib_string(bib).entries
    res = match_entries_openalex_jufo(
        entries, oa_df, jufo_df, abbreviations_df=abbr_df
    )
    by_key = {row["cite_key"]: row for row in res.iter_rows(named=True)}

    assert by_key["Endo2016-wq"]["oa_title"] == "Scientific Reports"
    assert by_key["Endo2016-wq"]["oa_quartile"] == "Q1"
    assert by_key["Endo2016-wq"]["oa_match_method"] == "abbr_issn"
    assert by_key["Endo2016-wq"]["jufo_level"] == 1
    assert by_key["Endo2016-wq"]["low_quality"] == 0

    assert by_key["jab2024"]["oa_title"] == "Mid Tier Medical Journal"
    assert by_key["jab2024"]["oa_match_method"] == "abbr_title"

    assert parse_abbreviations_sources().height == 0


def test_best_subfield_quartile_picks_best_category() -> None:
    # Journal J2 has impact 3.5: ranked 2/4 (Q2) in Molecular Biology,
    # but ranked 1/4 (Q1) in Microbiology -> should receive Q1 (Microbiology).
    df = pl.DataFrame(
        [
            {
                "openalex_id": "S1",
                "oa_title": "Mega MolBio",
                "oa_alt_titles": [],
                "oa_issn_l": "1111-1111",
                "oa_issns_raw": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "US",
                "works_count": 100,
                "cited_by_count": 5000,
                "two_yr_impact": 20.0,
                "h_index": 200,
                "oa_field": "Biochemistry",
                "oa_subfields": ["Molecular Biology"],
            },
            {
                "openalex_id": "S2",
                "oa_title": "Microbial Genomics",
                "oa_alt_titles": [],
                "oa_issn_l": "2057-5858",
                "oa_issns_raw": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": True,
                "is_preprint_repo": False,
                "oa_publisher": "Microbiology Society",
                "oa_country": "GB",
                "works_count": 500,
                "cited_by_count": 5000,
                "two_yr_impact": 3.5,
                "h_index": 74,
                "oa_field": "Biochemistry",
                "oa_subfields": ["Molecular Biology", "Microbiology"],
            },
            {
                "openalex_id": "S3",
                "oa_title": "MolBio Mid",
                "oa_alt_titles": [],
                "oa_issn_l": "3333-3333",
                "oa_issns_raw": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "US",
                "works_count": 100,
                "cited_by_count": 500,
                "two_yr_impact": 2.0,
                "h_index": 30,
                "oa_field": "Biochemistry",
                "oa_subfields": ["Molecular Biology", "Microbiology"],
            },
            {
                "openalex_id": "S4",
                "oa_title": "MolBio Low",
                "oa_alt_titles": [],
                "oa_issn_l": "4444-4444",
                "oa_issns_raw": [],
                "oa_type": "journal",
                "is_core": False,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "US",
                "works_count": 100,
                "cited_by_count": 100,
                "two_yr_impact": 1.0,
                "h_index": 10,
                "oa_field": "Biochemistry",
                "oa_subfields": ["Molecular Biology", "Microbiology"],
            },
            {
                "openalex_id": "S5",
                "oa_title": "Microbe Low",
                "oa_alt_titles": [],
                "oa_issn_l": "5555-5555",
                "oa_issns_raw": [],
                "oa_type": "journal",
                "is_core": False,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "US",
                "works_count": 100,
                "cited_by_count": 50,
                "two_yr_impact": 0.5,
                "h_index": 5,
                "oa_field": "Immunology",
                "oa_subfields": ["Microbiology"],
            },
        ]
    )
    out = compute_openalex_quartiles(df)
    by_title = {r["oa_title"]: r for r in out.iter_rows(named=True)}
    assert by_title["Microbial Genomics"]["oa_quartile"] == "D1"
    assert by_title["Microbial Genomics"]["oa_field"] == "Microbiology"


def test_openalex_d1_and_jufo_norway_promotion() -> None:
    assert OPENALEX_SCHEMA_VERSION == "6"

    # Build 10 core Biology journals with impacts 1.0..10.0 so 90th pct (9.1)
    # yields D1 (10.0), Q1 (9.0, 8.0), Q2 (7.0, 6.0), Q3 (5.0, 4.0), Q4 (<=3).
    rows = [
        {
            "openalex_id": f"https://openalex.org/S{i}",
            "oa_title": f"Bio Journal {i}",
            "oa_alt_titles": [],
            "oa_issn_l": f"1000-{i:04d}",
            "oa_issns_raw": [],
            "oa_type": "journal",
            "is_core": True,
            "is_in_doaj": False,
            "is_preprint_repo": False,
            "oa_publisher": "BioPub",
            "oa_country": "GB",
            "works_count": 500,
            "cited_by_count": 5000,
            "two_yr_impact": float(i),
            "h_index": 50 * i,
            "oa_field": "Biology",
            "oa_subfields": ["Biology"],
        }
        for i in range(1, 11)
    ]
    oa_df = compute_openalex_quartiles(pl.DataFrame(rows))
    by_oa = {r["oa_title"]: r for r in oa_df.iter_rows(named=True)}
    assert by_oa["Bio Journal 10"]["oa_quartile"] == "D1"
    assert by_oa["Bio Journal 9"]["oa_quartile"] == "Q1"
    assert by_oa["Bio Journal 7"]["oa_quartile"] == "Q2"
    assert by_oa["Bio Journal 5"]["oa_quartile"] == "Q3"
    assert by_oa["Bio Journal 2"]["oa_quartile"] == "Q4"

    jufo_df = pl.DataFrame(
        [
            # Bio Journal 10 (D1) + JUFO L2 -> preserves D1!
            {
                "jufo_id": "10",
                "jufo_name": "Bio Journal 10",
                "jufo_alt_titles": [],
                "jufo_issns": ["10000010"],
                "jufo_level": 2,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "BioPub",
            },
            # Bio Journal 7 (Q2) + JUFO L2 -> promoted to Q1!
            {
                "jufo_id": "7",
                "jufo_name": "Bio Journal 7",
                "jufo_alt_titles": [],
                "jufo_issns": ["10000007"],
                "jufo_level": 2,
                "norway_level": 1,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "BioPub",
            },
            # Bio Journal 6 (Q2) + Norway L2 only -> promoted to Q1!
            {
                "jufo_id": "6",
                "jufo_name": "Bio Journal 6",
                "jufo_alt_titles": [],
                "jufo_issns": ["10000006"],
                "jufo_level": 1,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "BioPub",
            },
            # Bio Journal 5 (Q3) + JUFO L3 -> promoted to D1!
            {
                "jufo_id": "5",
                "jufo_name": "Bio Journal 5",
                "jufo_alt_titles": [],
                "jufo_issns": ["10000005"],
                "jufo_level": 3,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "BioPub",
            },
            # Bio Journal 4 (Q3) + JUFO L0 (even with Norway L2) -> NEVER
            # promoted; Flagged (JUFO L0), low_quality = 1!
            {
                "jufo_id": "4",
                "jufo_name": "Bio Journal 4",
                "jufo_alt_titles": [],
                "jufo_issns": ["10000004"],
                "jufo_level": 0,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "BioPub",
            },
        ],
        schema={
            "jufo_id": pl.String,
            "jufo_name": pl.String,
            "jufo_alt_titles": pl.List(pl.String),
            "jufo_issns": pl.List(pl.String),
            "jufo_level": pl.Int8,
            "norway_level": pl.Int8,
            "jufo_type": pl.String,
            "jufo_country": pl.String,
            "jufo_publisher": pl.String,
        },
    )

    bib = """
    @article{j10, title={T10}, journal={Bio Journal 10}, year={2025}}
    @article{j7, title={T7}, journal={Bio Journal 7}, year={2025}}
    @article{j6, title={T6}, journal={Bio Journal 6}, year={2025}}
    @article{j5, title={T5}, journal={Bio Journal 5}, year={2025}}
    @article{j4, title={T4}, journal={Bio Journal 4}, year={2025}}
    """
    entries = parse_bib_string(bib).entries
    res = match_entries_openalex_jufo(
        entries, oa_df, jufo_df, min_quartile="Q1"
    )
    by_key = {r["cite_key"]: r for r in res.iter_rows(named=True)}

    assert by_key["j10"]["oa_quartile"] == "D1"
    assert by_key["j10"]["effective_tier"] == "D1"
    assert by_key["j10"]["low_quality"] == 0

    assert by_key["j7"]["oa_quartile"] == "Q2"
    assert by_key["j7"]["effective_tier"] == "Q1"
    assert by_key["j7"]["low_quality"] == 0

    assert by_key["j6"]["oa_quartile"] == "Q2"
    assert by_key["j6"]["effective_tier"] == "Q1"
    assert by_key["j6"]["low_quality"] == 0

    assert by_key["j5"]["oa_quartile"] == "Q3"
    assert by_key["j5"]["effective_tier"] == "D1"
    assert by_key["j5"]["low_quality"] == 0

    assert by_key["j4"]["oa_quartile"] == "Q3"
    assert by_key["j4"]["effective_tier"] == "Q3"
    assert by_key["j4"]["status"] == "Flagged (JUFO L0)"
    assert by_key["j4"]["low_quality"] == 1

    # Strict min_quartile="D1": only D1 effective tiers pass.
    d1_only = match_entries_openalex_jufo(
        entries, oa_df, jufo_df, min_quartile="D1"
    )
    d1_map = {r["cite_key"]: r for r in d1_only.iter_rows(named=True)}
    assert d1_map["j10"]["low_quality"] == 0
    assert d1_map["j5"]["low_quality"] == 0
    assert d1_map["j7"]["low_quality"] == 1
    assert d1_map["j6"]["low_quality"] == 1


def test_progress_bar_formats_parts_and_bytes() -> None:
    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty = _FakeTTY()
    bar = _ProgressBar(
        "OpenAlex (2026-10-14)", total=2, unit="parts", stream=tty, width=10
    )
    bar.update(1, extra_bytes=1_500_000)
    bar.update(1, extra_bytes=1_500_000)
    bar.finish()
    output = tty.getvalue()
    assert "OpenAlex (2026-10-14)" in output
    assert "2/2 parts (100%)" in output
    assert "3.0 MB" in output

    non_tty = io.StringIO()
    byte_bar = _ProgressBar(
        "JUFO dataset", total=4_000_000, unit="B", stream=non_tty, width=10
    )
    byte_bar.update(2_000_000)
    byte_bar.update(2_000_000)
    byte_bar.finish()
    line = non_tty.getvalue()
    assert "\r" not in line
    assert "4.0/ 4.0 MB (100%)" in line or "4.0/4.0 MB (100%)" in line
