"""Tests for SCImago CSV caching, validation, and Polars loading."""

from __future__ import annotations

import datetime
import pathlib

import pytest

from litbug.scimago import (
    ScimagoDownloadError,
    detect_csv_year,
    ensure_scimago_csv,
    import_scimago_csv,
    load_scimago_dataframe,
    validate_scimago_csv,
)

SAMPLE_CSV_2024 = (
    "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
    "Total Docs. (2024);Publisher;Country\n"
    '1;100;Nature;journal;"00280836, 14764687";18,509;Q1;1391;2500;'
    "Nature Research;United Kingdom\n"
)

SAMPLE_CSV_2025 = (
    "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
    "Total Docs. (2025);Publisher;Country\n"
    '1;100;Nature;journal;"00280836, 14764687";19,123;Q1;1420;2600;'
    "Nature Research;United Kingdom\n"
    "2;200;Regional Journal;journal;12345678;0,450;Q3;22;120;Small Press;USA\n"
    "3;300;Unranked Venue;journal;00012345;-;-;4;15;New Press;Canada\n"
)


def test_detect_csv_year() -> None:
    assert detect_csv_year("Rank;Title;Total Docs. (2025);SJR") == 2025
    assert detect_csv_year("Rank;Title;SJR") is None


def test_validate_scimago_csv_rejects_html() -> None:
    html = b"<!DOCTYPE html><html><title>Just a moment...</title></html>"
    is_valid, year, reason = validate_scimago_csv(html)
    assert not is_valid
    assert year is None
    assert "HTML" in reason


def test_validate_scimago_csv_accepts_valid_csv() -> None:
    is_valid, year, reason = validate_scimago_csv(
        SAMPLE_CSV_2025.encode("utf-8")
    )
    assert is_valid
    assert year == 2025
    assert reason == ""


def test_ensure_scimago_downloads_newer_year(tmp_path: pathlib.Path) -> None:
    # Seed cache with 2024 data checked yesterday.
    old_file = tmp_path / "scimago_2024.csv"
    old_file.write_text(SAMPLE_CSV_2024, encoding="utf-8")

    requested: list[int] = []

    def fake_fetcher(year: int) -> bytes:
        requested.append(year)
        if year == 2026:
            raise ScimagoDownloadError("Not released yet")
        if year == 2025:
            return SAMPLE_CSV_2025.encode("utf-8")
        raise ScimagoDownloadError("Unexpected year")

    dataset = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 5, 10),
        fetcher=fake_fetcher,
    )
    assert requested == [2026, 2025]
    assert dataset.year == 2025
    assert dataset.source == "downloaded"
    assert (tmp_path / "scimago_2025.csv").exists()

    # Subsequent call on the same day should hit cache without fetching.
    requested.clear()
    cached = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 5, 10),
        fetcher=fake_fetcher,
    )
    assert requested == []
    assert cached.year == 2025
    assert cached.source == "cache"


def test_ensure_scimago_falls_back_to_cache_on_challenge(
    tmp_path: pathlib.Path,
) -> None:
    old_file = tmp_path / "scimago_2024.csv"
    old_file.write_text(SAMPLE_CSV_2024, encoding="utf-8")

    def blocked_fetcher(year: int) -> bytes:
        raise ScimagoDownloadError(f"HTTP 403 Cloudflare challenge for {year}")

    dataset = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 6, 1),
        fetcher=blocked_fetcher,
    )
    assert dataset.year == 2024
    assert dataset.source == "cache"
    assert dataset.warning is not None
    assert "Cloudflare" in dataset.warning


def test_import_and_load_scimago_dataframe(tmp_path: pathlib.Path) -> None:
    download_file = tmp_path / "scimagojr_download.csv"
    download_file.write_text(SAMPLE_CSV_2025, encoding="utf-8")
    cache_dir = tmp_path / "cache"

    dataset = import_scimago_csv(download_file, cache_dir=cache_dir)
    assert dataset.year == 2025
    assert dataset.path == cache_dir / "scimago_2025.csv"

    df = load_scimago_dataframe(dataset.path)
    assert df.height == 3
    sjr_vals = df.get_column("sjr").to_list()
    assert sjr_vals[0] == pytest.approx(19.123)
    assert sjr_vals[1] == pytest.approx(0.45)
    assert sjr_vals[2] is None
    assert df.get_column("sjr_quartile").to_list() == ["Q1", "Q3", None]
    # Leading zero preserved on ISSN string.
    assert df.get_column("scimago_issn_raw").to_list()[2] == "00012345"
