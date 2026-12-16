"""Tests for CSV/HTML report generation and the litbug CLI."""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

import litbug.cli as cli_module
from litbug.cli import main as cli_main
from litbug.scimago import ScimagoDataset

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


def test_cli_end_to_end_with_local_scimago_csv(tmp_path: pathlib.Path) -> None:
    scimago_csv = tmp_path / "scimago_2025.csv"
    scimago_csv.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")

    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(CLI_SAMPLE_BIB, encoding="utf-8")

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
    by_key = {row["cite_key"]: row for row in df.iter_rows(named=True)}
    assert by_key["smith2024nature"]["low_quality"] == 0
    assert by_key["lee2022sts"]["low_quality"] == 1
    assert by_key["arxiv2025pre"]["low_quality"] == 0
    assert by_key["arxiv2025pre"]["status"] == "Preprint"

    html_text = html_out.read_text(encoding="utf-8")
    assert "litbug Journal Ranking Report" in html_text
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
    fake_path = tmp_path / "scimago_2025.csv"
    fake_path.write_text(CLI_SAMPLE_SCIMAGO, encoding="utf-8")

    def fake_ensure(**_kwargs: object) -> ScimagoDataset:
        return ScimagoDataset(year=2025, path=fake_path, source="downloaded")

    monkeypatch.setattr(cli_module, "ensure_scimago_csv", fake_ensure)
    assert cli_main(["update", "--force", "--cache-dir", str(tmp_path)]) == 0
    assert "SCImago 2025 CSV ready (downloaded)" in capsys.readouterr().out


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
