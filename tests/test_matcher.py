"""Tests for BibTeX parsing, preprint detection, and Polars matching."""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

from litbug.bib import parse_bib_string
from litbug.matcher import match_entries, normalize_journal_name
from litbug.scimago import load_scimago_dataframe

SAMPLE_SCIMAGO = (
    "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
    "Total Docs. (2025);Publisher;Country\n"
    '1;100;Nature;journal;"00280836, 14764687";19,123;Q1;1420;2600;'
    "Nature Research;United Kingdom\n"
    "2;101;The Journal of Neuroscience;journal;02706474;2,500;Q1;480;900;"
    "SfN;USA\n"
    "3;102;Science & Technology Studies;journal;22434690;0,720;Q2;30;50;"
    "ESTS;Finland\n"
    "4;103;Small Field Quarterly;journal;99990001;0,180;Q4;10;20;"
    "Tiny Press;UK\n"
    "5;104;Brand New Journal;journal;88880002;-;-;2;12;Fresh Press;USA\n"
    "6;105;Marshall-Hall Review;journal;77770003;1,500;Q1;80;100;Press;UK\n"
)

SAMPLE_BIB = r"""
@article{smith2024nature,
  author = {Alice Smith and Bob Jones},
  title = {Breakthrough {Results} in {Biology}},
  journal = {Nature (London)},
  year = {2024},
  issn = {0028-0836},
  eprint = {2401.00001},
  archivePrefix = {arXiv},
  doi = {10.1038/s41586-024-00001-1}
}

@article{parens2024nature,
  author = {Nora Parens},
  title = {Title Fallback Without ISSN},
  journal = {Nature (London)},
  year = {2024}
}

@article{doe2023neuro,
  author = {Jane Doe},
  title = {Cortical Dynamics},
  journal = {Journal of Neuroscience},
  year = {2023}
}

@article{lee2022sts,
  author = {Min Lee},
  title = {Methods in Science},
  journal = {Science \& Technology Studies},
  date = {2022-04-15}
}

@article{hall2024review,
  author = {Robin Hall},
  title = {Not a HAL Preprint},
  journal = {Marshall-Hall Review},
  year = {2024}
}

@article{low2021q4,
  author = {Pat Low},
  title = {A Niche Paper},
  journal = {Small Field Quarterly},
  year = {2021}
}

@article{unranked2025,
  author = {Sam New},
  title = {Very Fresh Study},
  journal = {Brand New Journal},
  year = {2025}
}

@article{missing2020,
  author = {Chris Ghost},
  title = {Unknown Venue Study},
  journal = {Nonexistent Obscure Journal},
  year = {2020}
}

@misc{arxiv2025pre,
  author = {Alex Pre},
  title = {Fast Preprint},
  year = {2025},
  eprint = {2501.12345},
  archivePrefix = {arXiv}
}

@misc{hal2025pre,
  author = {Luc HAL},
  title = {French Preprint},
  year = {2025},
  note = {hal-01234567}
}

@article{biorxiv2025,
  author = {Taylor Bio},
  title = {Early Findings},
  journal = {bioRxiv},
  year = {2025},
  doi = {10.1101/2025.01.01.123456}
}

@unpublished{draft2026,
  author = {Jordan Draft},
  title = {Work in Progress},
  note = {Manuscript in preparation},
  year = {2026}
}
"""


def test_normalize_journal_name() -> None:
    assert normalize_journal_name("The Journal of Neuroscience") == (
        "journal of neuroscience"
    )
    assert normalize_journal_name("Science & Technology") == (
        "science and technology"
    )
    assert normalize_journal_name("CA: A Cancer Journal") == (
        "ca a cancer journal"
    )


def test_parse_bib_and_preprint_detection() -> None:
    parsed = parse_bib_string(SAMPLE_BIB)
    assert parsed.failed_lines == ()
    by_key = {entry.cite_key: entry for entry in parsed.entries}

    # Published article with retained eprint should NOT be treated as preprint.
    assert not by_key["smith2024nature"].is_preprint
    assert by_key["smith2024nature"].issns == ("00280836",)

    # 'Marshall-Hall Review' must NOT trigger HAL preprint detection.
    assert not by_key["hall2024review"].is_preprint

    # Actual HAL ID should trigger HAL preprint detection.
    assert by_key["hal2025pre"].is_preprint
    assert by_key["hal2025pre"].preprint_source == "HAL"

    assert by_key["lee2022sts"].year == "2022"
    assert by_key["lee2022sts"].venue == "Science & Technology Studies"

    assert by_key["arxiv2025pre"].is_preprint
    assert by_key["arxiv2025pre"].preprint_source == "arXiv"

    assert by_key["biorxiv2025"].is_preprint
    assert by_key["biorxiv2025"].preprint_source == "bioRxiv"

    assert by_key["draft2026"].is_preprint
    assert by_key["draft2026"].preprint_source == "Unpublished"


def test_parse_bib_reports_malformed_entry_lines() -> None:
    broken = (
        "@article{good1, title={Ok}, journal={Nature}, year={2024}}\n"
        "@article{bad1, title={Unclosed}\n"
        "@article{good2, title={Also Ok}, journal={Science}, year={2025}}\n"
    )
    parsed = parse_bib_string(broken)
    assert [e.cite_key for e in parsed.entries] == ["good1", "good2"]
    assert parsed.failed_lines == (2,)


def test_match_entries_default_gt_q1_and_preprints_excluded(
    tmp_path: pathlib.Path,
) -> None:
    scimago_path = tmp_path / "scimago_2025.csv"
    scimago_path.write_text(SAMPLE_SCIMAGO, encoding="utf-8")
    scimago_df = load_scimago_dataframe(scimago_path)

    parsed = parse_bib_string(SAMPLE_BIB)
    results = match_entries(parsed.entries, scimago_df)
    by_key = {row["cite_key"]: row for row in results.iter_rows(named=True)}

    # Q1 matched by ISSN -> low_quality = 0.
    assert by_key["smith2024nature"]["match_method"] == "issn"
    assert by_key["smith2024nature"]["sjr_quartile"] == "Q1"
    assert by_key["smith2024nature"]["low_quality"] == 0

    # Q1 matched via Pass 3 (parenthesis-stripped title fallback).
    assert by_key["parens2024nature"]["match_method"] == "title_no_parens"
    assert by_key["parens2024nature"]["sjr_quartile"] == "Q1"
    assert by_key["parens2024nature"]["low_quality"] == 0

    # Q1 matched by normalized title (leading 'The' stripped): low_quality=0.
    assert by_key["doe2023neuro"]["match_method"] == "title"
    assert by_key["doe2023neuro"]["sjr_quartile"] == "Q1"
    assert by_key["doe2023neuro"]["low_quality"] == 0

    # Marshall-Hall Review matched as Q1, not a HAL preprint.
    assert by_key["hall2024review"]["status"] == "Ranked"
    assert by_key["hall2024review"]["sjr_quartile"] == "Q1"
    assert by_key["hall2024review"]["low_quality"] == 0

    # Q2 -> worse than Q1 -> low_quality = 1.
    assert by_key["lee2022sts"]["sjr_quartile"] == "Q2"
    assert by_key["lee2022sts"]["low_quality"] == 1

    # Q4 -> low_quality = 1.
    assert by_key["low2021q4"]["sjr_quartile"] == "Q4"
    assert by_key["low2021q4"]["low_quality"] == 1

    # Matched in SCImago without quartile -> Unranked, low_quality = 1.
    assert by_key["unranked2025"]["status"] == "Unranked"
    assert by_key["unranked2025"]["low_quality"] == 1

    # Not found -> low_quality = 1.
    assert by_key["missing2020"]["status"] == "Not Found"
    assert by_key["missing2020"]["low_quality"] == 1

    # Preprints excluded from low_quality by default -> low_quality = 0.
    for key in ("arxiv2025pre", "hal2025pre", "biorxiv2025", "draft2026"):
        assert by_key[key]["status"] == "Preprint"
        assert by_key[key]["is_preprint"] == 1
        assert by_key[key]["low_quality"] == 0


def test_match_entries_options(tmp_path: pathlib.Path) -> None:
    scimago_path = tmp_path / "scimago_2025.csv"
    scimago_path.write_text(SAMPLE_SCIMAGO, encoding="utf-8")
    scimago_df = load_scimago_dataframe(scimago_path)
    entries = parse_bib_string(SAMPLE_BIB).entries

    # Allow Q2 and flag preprints as low quality.
    results = match_entries(
        entries, scimago_df, min_quartile="Q2", flag_preprints=True
    )
    by_key = {row["cite_key"]: row for row in results.iter_rows(named=True)}
    assert by_key["lee2022sts"]["low_quality"] == 0
    assert by_key["low2021q4"]["low_quality"] == 1
    assert by_key["arxiv2025pre"]["low_quality"] == 1

    # Omit low_quality column completely.
    no_flag = match_entries(entries, scimago_df, include_low_quality=False)
    assert "low_quality" not in no_flag.columns

    with pytest.raises(ValueError):
        match_entries(entries, scimago_df, min_quartile="Q5")


def test_match_entries_scimago_with_d1_and_jufo(
    tmp_path: pathlib.Path,
) -> None:
    scimago_csv = (
        "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
        "Total Docs. (2025);Publisher;Country\n"
        '1;100;Nature;journal;"00280836, 14764687";19,123;D1;1420;2600;'
        "Nature Research;United Kingdom\n"
        "2;101;Flagged Mega Journal;journal;55556666;5,100;Q1;200;1000;"
        "MegaPress;CH\n"
        "3;102;Good Q1 Journal;journal;11112222;2,100;Q1;120;500;"
        "SocPress;US\n"
    )
    scimago_path = tmp_path / "scimago_2025.csv"
    scimago_path.write_text(scimago_csv, encoding="utf-8")
    scimago_df = load_scimago_dataframe(scimago_path)

    jufo_df = pl.DataFrame(
        [
            {
                "jufo_id": "1",
                "jufo_name": "Nature (London)",
                "jufo_alt_titles": [],
                "jufo_issns": ["00280836"],
                "jufo_level": 3,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "GB",
                "jufo_publisher": "Nature Research",
            },
            {
                "jufo_id": "2",
                "jufo_name": "Flagged Mega Journal",
                "jufo_alt_titles": [],
                "jufo_issns": ["55556666"],
                "jufo_level": 0,
                "norway_level": 0,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "CH",
                "jufo_publisher": "MegaPress",
            },
            {
                "jufo_id": "3",
                "jufo_name": "Good Q1 Journal",
                "jufo_alt_titles": [],
                "jufo_issns": ["11112222"],
                "jufo_level": 1,
                "norway_level": 1,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "US",
                "jufo_publisher": "SocPress",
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
    @article{nat, title={Top}, journal={Nature}, year={2025}}
    @article{flagged, title={Bad}, journal={Flagged Mega Journal}, year={2025}}
    @article{goodq1, title={Ok}, journal={Good Q1 Journal}, year={2025}}
    """
    entries = parse_bib_string(bib).entries
    res = match_entries(entries, scimago_df, jufo_df=jufo_df)
    by_key = {row["cite_key"]: row for row in res.iter_rows(named=True)}

    # Nature has no ISSN in BibTeX, matched SCImago by title, then bridged via
    # SCImago's resolved ISSN into JUFO!
    assert by_key["nat"]["sjr_quartile"] == "D1"
    assert by_key["nat"]["jufo_level"] == 3
    assert by_key["nat"]["jufo_match_method"] == "scimago_issn"
    assert by_key["nat"]["low_quality"] == 0

    # JUFO Level 0 overrides SCImago Q1 -> Flagged (JUFO L0), low_quality = 1!
    assert by_key["flagged"]["sjr_quartile"] == "Q1"
    assert by_key["flagged"]["jufo_level"] == 0
    assert by_key["flagged"]["status"] == "Flagged (JUFO L0)"
    assert by_key["flagged"]["low_quality"] == 1

    # Good Q1 passes default Q1 threshold.
    assert by_key["goodq1"]["low_quality"] == 0

    # min_quartile="D1" flags Q1 as low_quality = 1 while D1 passes.
    d1_res = match_entries(
        entries, scimago_df, min_quartile="D1", jufo_df=jufo_df
    )
    d1_map = {row["cite_key"]: row for row in d1_res.iter_rows(named=True)}
    assert d1_map["nat"]["low_quality"] == 0
    assert d1_map["goodq1"]["low_quality"] == 1

    # min_jufo_level=2 flags Good Q1 (JUFO L1).
    jufo_res = match_entries(
        entries, scimago_df, jufo_df=jufo_df, min_jufo_level=2
    )
    jufo_map = {row["cite_key"]: row for row in jufo_res.iter_rows(named=True)}
    assert jufo_map["nat"]["low_quality"] == 0
    assert jufo_map["goodq1"]["low_quality"] == 1
