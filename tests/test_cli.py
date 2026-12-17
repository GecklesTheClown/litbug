"""Tests for CSV/HTML report generation and the litbug CLI."""

from __future__ import annotations

import pathlib
import threading
import time
import webbrowser

import polars as pl
import pytest

import litbug.cli as cli_module
from litbug.bib import parse_bib_string
from litbug.citations import PaperCitationInfo
from litbug.cli import main as cli_main
from litbug.matcher import match_entries, match_entries_openalex_jufo
from litbug.openalex_jufo import CachedSource
from litbug.report import render_html_report, summarize_results
from litbug.scimago import ScimagoDataset, load_scimago_dataframe

CLI_SAMPLE_SCIMAGO = (
    "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
    "Total Docs. (2025);Publisher;Country\n"
    '1;100;Nature;journal;"00280836, 14764687";19,123;Q1;1420;2600;'
    "Nature Research;United Kingdom\n"
    "2;101;Science & Technology Studies;journal;22434690;0,720;Q2;30;50;"
    "ESTS;Finland\n"
)

CLI_SAMPLE_BIB = r"""
@article{smith2024nature,
  author = {Alice Smith and Bob Jones},
  title = {Breakthrough {Results} in {Biology}},
  journal = {Nature (London)},
  year = {2024},
  issn = {0028-0836},
  doi = {DOI: 10.1038/s41586-024-00001-1}
}

@article{lee2022sts,
  author = {Min Lee},
  title = {Methods in Science},
  journal = {Science \& Technology Studies},
  year = {2022},
  doi = {HTTPS://doi.org/10.23987/sts.12345}
}

@misc{arxiv2025pre,
  author = {Alex Pre},
  title = {Fast Preprint},
  year = {2025},
  eprint = {2501.12345},
  archivePrefix = {arXiv}
}
"""


def test_cli_end_to_end_with_local_scimago_csv(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")

    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(CLI_SAMPLE_BIB, encoding="utf-8")

    monkeypatch.setattr(
        cli_module,
        "fetch_paper_citations",
        lambda **_kw: (
            {
                "10.1038/s41586-024-00001-1": PaperCitationInfo(citations=142),
                "10.23987/sts.12345": PaperCitationInfo(citations=19),
            },
            None,
        ),
    )

    out_dir = tmp_path / "reports"
    exit_code = cli_main(
        [
            str(bib_file),
            "--scimago-csv",
            str(scimago_csv),
            "-o",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    csv_out = out_dir / "refs_report.csv"
    html_out = out_dir / "refs_report.html"
    assert csv_out.exists()
    assert html_out.exists()

    df = pl.read_csv(csv_out)
    assert df.height == 3
    assert "low_quality" in df.columns
    assert "is_preprint" in df.columns
    assert "citations" in df.columns
    by_key = {row["cite_key"]: row for row in df.iter_rows(named=True)}
    assert by_key["smith2024nature"]["low_quality"] == 0
    assert by_key["smith2024nature"]["citations"] == 142
    assert by_key["lee2022sts"]["low_quality"] == 1
    assert by_key["lee2022sts"]["citations"] == 19
    assert by_key["arxiv2025pre"]["low_quality"] == 0
    assert by_key["arxiv2025pre"]["status"] == "Preprint"

    html_text = html_out.read_text(encoding="utf-8")
    assert "LitterBug Journal Ranking Report" in html_text
    assert "<th>" in html_text and "Citations</th>" in html_text
    assert ">142<" in html_text
    assert "smith2024nature" in html_text
    assert "Preprint (arXiv)" in html_text
    assert "1 (Low)" in html_text
    # Normalized DOI links (no 'doi:' prefix or double 'https://doi.org/').
    assert 'href="https://doi.org/10.1038/s41586-024-00001-1"' in html_text
    assert 'href="HTTPS://doi.org/10.23987/sts.12345"' in html_text


def test_cli_import_and_offline_run(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / "cache"
    raw_csv = tmp_path / "downloaded.csv"
    raw_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    bib_file = tmp_path / "sample.bib"
    bib_file.write_text(CLI_SAMPLE_BIB, encoding="utf-8")

    assert (
        cli_main(["import", str(raw_csv), "--cache-dir", str(cache_dir)]) == 0
    )
    assert (cache_dir / "scimago_2025.csv").exists()

    out_dir = tmp_path / "out"
    assert (
        cli_main(
            [
                str(bib_file),
                "--source",
                "scimago",
                "--offline",
                "--cache-dir",
                str(cache_dir),
                "--no-low-quality",
                "-o",
                str(out_dir),
            ]
        )
        == 0
    )
    df = pl.read_csv(out_dir / "sample_report.csv")
    assert "low_quality" not in df.columns


def test_cli_warns_on_malformed_bib_entry(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    bib_file = tmp_path / "broken.bib"
    bib_file.write_text(
        "@article{bad, title={Unclosed}\n"
        "@article{ok, title={Good}, journal={Nature}, year={2024}}\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    assert (
        cli_main(
            [
                str(bib_file),
                "--scimago-csv",
                str(scimago_csv),
                "-o",
                str(out_dir),
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "skipped 1 malformed BibTeX entry" in captured.err
    html_text = (out_dir / "broken_report.html").read_text(encoding="utf-8")
    assert "malformed BibTeX entry was skipped" in html_text


def test_cli_update_subcommand(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_scimago = tmp_path / "scimago_2025.csv"
    fake_scimago.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")

    monkeypatch.setattr(
        cli_module,
        "ensure_scimago_csv",
        lambda **_kw: ScimagoDataset(
            year=2025, path=fake_scimago, source="downloaded"
        ),
    )
    assert (
        cli_main(
            [
                "update",
                "--source",
                "scimago",
                "--force",
                "--cache-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert "SCImago 2025 CSV ready (downloaded)" in capsys.readouterr().out

    fake_oa = tmp_path / "openalex_sources.parquet"
    fake_jufo = tmp_path / "jufo_channels.parquet"
    monkeypatch.setattr(
        cli_module,
        "ensure_openalex_parquet",
        lambda **_kw: CachedSource(
            path=fake_oa, version="2026-10-14", source="downloaded"
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "ensure_jufo_parquet",
        lambda **_kw: CachedSource(
            path=fake_jufo, version="2026-12-15", source="downloaded"
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "ensure_abbreviations_parquet",
        lambda **_kw: None,
    )
    assert cli_main(["update", "--cache-dir", str(tmp_path)]) == 0
    out_text = capsys.readouterr().out
    assert "OpenAlex (2026-10-14, downloaded)" in out_text
    assert "JUFO (2026-12-15, downloaded)" in out_text


def test_cli_handles_missing_and_directory_paths(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")

    # Missing .bib file returns exit code 1.
    assert (
        cli_main(
            [
                str(tmp_path / "does_not_exist.bib"),
                "--scimago-csv",
                str(scimago_csv),
            ]
        )
        == 1
    )
    assert "Error:" in capsys.readouterr().err

    # Directory passed as .bib file returns exit code 1 cleanly (no traceback).
    assert cli_main([str(tmp_path), "--scimago-csv", str(scimago_csv)]) == 1
    assert "got directory" in capsys.readouterr().err


def test_cli_handles_empty_bib_file(tmp_path: pathlib.Path) -> None:
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    empty_bib = tmp_path / "empty.bib"
    empty_bib.write_text("", encoding="utf-8")
    out_dir = tmp_path / "out"

    assert (
        cli_main(
            [
                str(empty_bib),
                "--scimago-csv",
                str(scimago_csv),
                "-o",
                str(out_dir),
            ]
        )
        == 0
    )
    df = pl.read_csv(out_dir / "empty_report.csv")
    assert df.height == 0
    assert (out_dir / "empty_report.html").exists()


def test_cli_default_openalex_jufo_mode_end_to_end(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    oa_path = cache_dir / "openalex_sources.parquet"
    jufo_path = cache_dir / "jufo_channels.parquet"

    pl.DataFrame(
        [
            {
                "openalex_id": "https://openalex.org/S1",
                "oa_title": "Nature",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "Nature Portfolio",
                "oa_country": "GB",
                "works_count": 50000,
                "cited_by_count": 9000000,
                "two_yr_impact": 45.0,
                "h_index": 1400,
                "oa_field": "Medicine",
                "oa_issns": ["00280836"],
                "oa_quartile": "Q1",
            }
        ]
    ).write_parquet(oa_path)
    pl.DataFrame(
        [
            {
                "jufo_id": "1001",
                "jufo_name": "Nature",
                "jufo_alt_titles": [],
                "jufo_issns": ["00280836"],
                "jufo_level": 3,
                "norway_level": 2,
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
    ).write_parquet(jufo_path)

    monkeypatch.setattr(
        cli_module,
        "ensure_openalex_parquet",
        lambda **_kw: CachedSource(
            path=oa_path, version="2026-10-14", source="cache"
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "ensure_jufo_parquet",
        lambda **_kw: CachedSource(
            path=jufo_path, version="2026-12-15", source="cache"
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "ensure_abbreviations_parquet",
        lambda **_kw: None,
    )
    monkeypatch.setattr(
        cli_module,
        "fetch_paper_citations",
        lambda **_kw: (
            {"10.1038/s41586-024-00001-1": PaperCitationInfo(citations=88)},
            None,
        ),
    )

    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(CLI_SAMPLE_BIB, encoding="utf-8")
    out_dir = tmp_path / "oa_out"

    assert (
        cli_main(
            [
                str(bib_file),
                "--cache-dir",
                str(cache_dir),
                "-o",
                str(out_dir),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "litbug scimago" in stdout
    df = pl.read_csv(out_dir / "refs_report.csv")
    assert "oa_quartile" in df.columns
    assert "effective_tier" in df.columns
    assert "jufo_level" in df.columns
    assert "citations" in df.columns
    html_text = (out_dir / "refs_report.html").read_text(encoding="utf-8")
    assert "OpenAlex (2026-10-14) + JUFO" in html_text
    assert "Est. Tier (OpenAlex)" in html_text
    assert "% Q1/D1" in html_text
    assert "Level 3 (Top)" in html_text
    assert "JUFO L0" in html_text
    assert ">88<" in html_text
    assert "https://www.scimagojr.com/journalsearch.php?q=00280836" in html_text


def test_cli_auto_selects_cached_scimago_with_jufo_and_override(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    raw_csv = tmp_path / "scimago_2025.csv"
    raw_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    assert (
        cli_main(["import", str(raw_csv), "--cache-dir", str(cache_dir)]) == 0
    )

    jufo_path = cache_dir / "jufo_channels.parquet"
    pl.DataFrame(
        [
            {
                "jufo_id": "1001",
                "jufo_name": "Nature",
                "jufo_alt_titles": [],
                "jufo_issns": ["00280836"],
                "jufo_level": 3,
                "norway_level": 2,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "UNITED KINGDOM",
                "jufo_publisher": "Nature Portfolio",
            },
            {
                "jufo_id": "1002",
                "jufo_name": "Science & Technology Studies",
                "jufo_alt_titles": [],
                "jufo_issns": ["22434690"],
                "jufo_level": 1,
                "norway_level": 1,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "FINLAND",
                "jufo_publisher": "ESTS",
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
    ).write_parquet(jufo_path)

    oa_path = cache_dir / "openalex_sources.parquet"
    pl.DataFrame(
        [
            {
                "openalex_id": "https://openalex.org/S1",
                "oa_title": "Nature",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "Nature Portfolio",
                "oa_country": "GB",
                "works_count": 50000,
                "cited_by_count": 9000000,
                "two_yr_impact": 45.0,
                "h_index": 1400,
                "oa_field": "Medicine",
                "oa_issns": ["00280836"],
                "oa_quartile": "D1",
            }
        ]
    ).write_parquet(oa_path)

    monkeypatch.setattr(
        cli_module,
        "fetch_paper_citations",
        lambda **_kw: ({}, None),
    )

    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(CLI_SAMPLE_BIB, encoding="utf-8")
    out_auto = tmp_path / "out_auto"

    # Without --source, cached SCImago CSV is auto-selected + JUFO attached!
    assert (
        cli_main(
            [
                str(bib_file),
                "--offline",
                "--cache-dir",
                str(cache_dir),
                "-o",
                str(out_auto),
            ]
        )
        == 0
    )
    df_auto = pl.read_csv(out_auto / "refs_report.csv")
    assert "sjr_quartile" in df_auto.columns
    assert "jufo_level" in df_auto.columns
    html_auto = (out_auto / "refs_report.html").read_text(encoding="utf-8")
    assert "SCImago 2025 (cache) + JUFO" in html_auto
    assert "SCImago Tier" in html_auto
    assert "<th>JUFO Level</th>" in html_auto
    assert "JUFO L0" in html_auto
    assert "Borderline" in html_auto
    assert "50.0%" in html_auto  # 1 Q1 out of 2 non-preprints (preprint excl.)

    # Explicit --source openalex-jufo overrides cached SCImago auto-selection.
    out_oa = tmp_path / "out_oa"
    assert (
        cli_main(
            [
                str(bib_file),
                "--source",
                "openalex-jufo",
                "--offline",
                "--cache-dir",
                str(cache_dir),
                "-o",
                str(out_oa),
            ]
        )
        == 0
    )
    df_oa = pl.read_csv(out_oa / "refs_report.csv")
    assert "oa_quartile" in df_oa.columns
    assert "effective_tier" in df_oa.columns


def test_report_q1_d1_pct_borderline_and_scimago_links(
    tmp_path: pathlib.Path,
) -> None:
    # 0 non-preprints -> "% Q1/D1" must be "0.0%".
    preprint_only_bib = (
        "@misc{p1, title={Preprint}, year={2025}, "
        "eprint={2501.00001}, archivePrefix={arXiv}}\n"
    )
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    scimago_df = load_scimago_dataframe(scimago_csv)

    pre_df = match_entries(
        parse_bib_string(preprint_only_bib).entries, scimago_df
    )
    pre_summary = summarize_results(pre_df)
    assert pre_summary["q1_d1_pct"] == 0.0
    pre_html = render_html_report(pre_df, bib_name="pre.bib")
    assert ">0.0%<" in pre_html
    assert "Verify on SCImago" not in pre_html

    # OpenAlex + JUFO report: D1, Q2 core (Borderline), Q2 JUFO L0 (Flagged),
    # Q3 (Ranked, not Borderline), Not Found, and Preprint.
    oa_df = pl.DataFrame(
        [
            {
                "openalex_id": "S1",
                "oa_title": "Top Journal",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "GB",
                "works_count": 500,
                "cited_by_count": 5000,
                "two_yr_impact": 20.0,
                "h_index": 300,
                "oa_field": "Biology",
                "oa_issns": ["11112222"],
                "oa_quartile": "D1",
            },
            {
                "openalex_id": "S2",
                "oa_title": "Core Q2 Venue",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "P",
                "oa_country": "US",
                "works_count": 400,
                "cited_by_count": 2000,
                "two_yr_impact": 4.0,
                "h_index": 80,
                "oa_field": "Biology",
                "oa_issns": ["33334444"],
                "oa_quartile": "Q2",
            },
            {
                "openalex_id": "S3",
                "oa_title": "Predatory Q2 Venue",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": True,
                "is_preprint_repo": False,
                "oa_publisher": "BadPub",
                "oa_country": "CH",
                "works_count": 1000,
                "cited_by_count": 3000,
                "two_yr_impact": 4.2,
                "h_index": 60,
                "oa_field": "Biology",
                "oa_issns": ["55556666"],
                "oa_quartile": "Q2",
            },
            {
                "openalex_id": "S4",
                "oa_title": "Lower Q3 Venue",
                "oa_alt_titles": [],
                "oa_type": "journal",
                "is_core": True,
                "is_in_doaj": False,
                "is_preprint_repo": False,
                "oa_publisher": "SmallPub",
                "oa_country": "US",
                "works_count": 200,
                "cited_by_count": 500,
                "two_yr_impact": 1.5,
                "h_index": 20,
                "oa_field": "Biology",
                "oa_issns": ["77778888"],
                "oa_quartile": "Q3",
            },
        ]
    )
    jufo_df = pl.DataFrame(
        [
            {
                "jufo_id": "1",
                "jufo_name": "Predatory Q2 Venue",
                "jufo_alt_titles": [],
                "jufo_issns": ["55556666"],
                "jufo_level": 0,
                "norway_level": 0,
                "jufo_type": "Lehti/Sarja",
                "jufo_country": "CH",
                "jufo_publisher": "BadPub",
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
    @article{k1, title={A}, journal={Top Journal},
      issn={1111-2222}, year={2025}}
    @article{k2, title={B}, journal={Core Q2 Venue}, year={2025}}
    @article{k3, title={C}, journal={Predatory Q2 Venue}, year={2025}}
    @article{k4, title={D}, journal={Lower Q3 Venue}, year={2025}}
    @misc{k5, title={E}, year={2025},
      eprint={2501.99999}, archivePrefix={arXiv}}
    """
    res = match_entries_openalex_jufo(
        parse_bib_string(bib).entries, oa_df, jufo_df, min_quartile="Q1"
    )
    by_key = {r["cite_key"]: r for r in res.iter_rows(named=True)}
    assert by_key["k2"]["low_quality"] == 1
    assert by_key["k3"]["low_quality"] == 1

    summary = summarize_results(res)
    assert summary["D1"] == 1
    assert summary["q1_d1_pct"] == pytest.approx(25.0)  # 1 of 4 non-preprints

    html_doc = render_html_report(res, bib_name="audit.bib", summary=summary)
    assert 'data-filter="D1"' in html_doc
    assert ">25.0%<" in html_doc
    assert html_doc.count(">Borderline<") == 1
    assert "Flagged (JUFO L0)" in html_doc
    assert "https://www.scimagojr.com/journalsearch.php?q=11112222" in html_doc
    assert (
        "https://www.scimagojr.com/journalsearch.php?q=Core+Q2+Venue"
        in html_doc
    )
    # 4 non-preprint rows get Verify on SCImago; preprint k5 does not.
    assert html_doc.count("Verify on SCImago") == 4


def test_cli_scimago_from_downloads_and_watch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    downloads_dir = tmp_path / "downloads"
    downloads_dir.mkdir()
    cache_dir = tmp_path / "cache"

    # Only a partial .crdownload exists -> --from-downloads fails cleanly.
    (downloads_dir / "scimagojr 2025.csv.crdownload").write_text(
        CLI_SAMPLE_SCIMAGO, encoding="utf-8"
    )
    assert (
        cli_main(
            [
                "scimago",
                "--from-downloads",
                "--downloads-dir",
                str(downloads_dir),
                "--cache-dir",
                str(cache_dir),
            ]
        )
        == 1
    )
    assert "No valid SCImago CSV" in capsys.readouterr().err

    # Add a valid SCImago CSV -> --from-downloads imports it cleanly.
    valid_csv = downloads_dir / "scimagojr 2025.csv"
    valid_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")
    assert (
        cli_main(
            [
                "scimago",
                "--from-downloads",
                "--downloads-dir",
                str(downloads_dir),
                "--cache-dir",
                str(cache_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Detected download: scimagojr 2025.csv" in out
    assert "Imported SCImago 2025 CSV into cache:" in out
    assert "SCImago 2025 + JUFO + Crossref" in out
    assert (cache_dir / "scimago_2025.csv").exists()

    # Interactive browser-assist watch mode (with fast poll_interval).
    watch_downloads = tmp_path / "watch_downloads"
    watch_downloads.mkdir()
    watch_cache = tmp_path / "watch_cache"
    opened_urls: list[str] = []

    def fake_open(url: str) -> bool:
        opened_urls.append(url)
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)

    def _drop_csv() -> None:
        time.sleep(0.03)
        (watch_downloads / "scimagojr 2025.csv").write_text(
            CLI_SAMPLE_SCIMAGO, encoding="utf-8"
        )

    thread = threading.Thread(target=_drop_csv, daemon=True)
    thread.start()
    rc = cli_module._run_scimago(
        [
            "--year",
            "2025",
            "--downloads-dir",
            str(watch_downloads),
            "--cache-dir",
            str(watch_cache),
            "--timeout",
            "3",
        ],
        poll_interval=0.02,
    )
    thread.join(timeout=1.0)
    assert rc == 0
    assert opened_urls == [
        "https://www.scimagojr.com/journalrank.php?year=2025"
    ]
    watch_out = capsys.readouterr().out
    assert "Opening https://www.scimagojr.com/journalrank.php?year=2025" in (
        watch_out
    )
    assert "Detected download: scimagojr 2025.csv" in watch_out
    assert (watch_cache / "scimago_2025.csv").exists()

    # Timeout prints fallback message and returns 1.
    empty_dir = tmp_path / "empty_downloads"
    empty_dir.mkdir()
    rc_timeout = cli_module._run_scimago(
        [
            "--downloads-dir",
            str(empty_dir),
            "--cache-dir",
            str(watch_cache),
            "--timeout",
            "0.05",
        ],
        poll_interval=0.02,
    )
    assert rc_timeout == 1
    assert "falling back to OpenAlex + JUFO" in capsys.readouterr().err

    # KeyboardInterrupt prints cancellation fallback message and returns 1.
    monkeypatch.setattr(
        cli_module,
        "wait_for_scimago_download",
        lambda **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    rc_cancel = cli_module._run_scimago(
        [
            "--downloads-dir",
            str(empty_dir),
            "--cache-dir",
            str(watch_cache),
        ],
        poll_interval=0.02,
    )
    assert rc_cancel == 1
    assert (
        "SCImago download cancelled — falling back to OpenAlex + JUFO."
        in capsys.readouterr().err
    )
