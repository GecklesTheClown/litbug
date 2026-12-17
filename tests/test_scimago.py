"""Tests for SCImago CSV caching, validation, and Polars loading."""

from __future__ import annotations

import datetime
import json
import pathlib
import threading
import time
import urllib.error
import urllib.request

import pytest

from litbug.scimago import (
    METADATA_FILENAME,
    ScimagoDownloadError,
    detect_csv_year,
    download_scimago_csv,
    ensure_scimago_csv,
    find_scimago_in_downloads,
    import_scimago_csv,
    load_scimago_dataframe,
    resolve_local_scimago_csv,
    snapshot_scimago_downloads,
    validate_scimago_csv,
    wait_for_scimago_download,
)

SAMPLE_CSV_2023 = (
    "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
    "Total Docs. (2023);Publisher;Country\n"
    '1;100;Nature;journal;"00280836, 14764687";17,900;Q1;1350;2400;'
    "Nature Research;United Kingdom\n"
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
    old_file = tmp_path / "scimago_2024.csv"
    old_file.write_text(SAMPLE_CSV_2024, encoding="utf-8")

    requested: list[int] = []

    def fake_fetcher(year: int) -> bytes:
        requested.append(year)
        if year == 2026:
            raise ScimagoDownloadError("Not released yet", retryable=True)
        if year == 2025:
            return SAMPLE_CSV_2025.encode("utf-8")
        raise ScimagoDownloadError("Unexpected year", retryable=False)

    dataset = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 5, 10),
        fetcher=fake_fetcher,
    )
    assert requested == [2026, 2025]
    assert dataset.year == 2025
    assert dataset.source == "downloaded"
    assert (tmp_path / "scimago_2025.csv").exists()

    # Metadata stores only last_checked.
    meta = json.loads((tmp_path / METADATA_FILENAME).read_text())
    assert meta == {"last_checked": "2026-05-10"}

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


def test_ensure_scimago_stops_immediately_on_non_retryable_error(
    tmp_path: pathlib.Path,
) -> None:
    old_file = tmp_path / "scimago_2015.csv"
    old_file.write_text(SAMPLE_CSV_2024, encoding="utf-8")

    requested: list[int] = []

    def blocked_fetcher(year: int) -> bytes:
        requested.append(year)
        raise ScimagoDownloadError(
            f"HTTP 403 Cloudflare challenge for {year}", retryable=False
        )

    dataset = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 6, 1),
        fetcher=blocked_fetcher,
    )
    assert requested == [2026]
    assert dataset.year == 2015
    assert dataset.source == "cache"
    assert dataset.warning is not None
    assert "Cloudflare" in dataset.warning


def test_ensure_scimago_clamps_lookback_for_old_cache(
    tmp_path: pathlib.Path,
) -> None:
    old_file = tmp_path / "scimago_2015.csv"
    old_file.write_text(SAMPLE_CSV_2024, encoding="utf-8")

    requested: list[int] = []

    def missing_fetcher(year: int) -> bytes:
        requested.append(year)
        raise ScimagoDownloadError(f"HTTP 404 for {year}", retryable=True)

    ensure_scimago_csv(
        cache_dir=tmp_path,
        today=datetime.date(2026, 6, 1),
        fetcher=missing_fetcher,
    )
    assert requested == [2026, 2025, 2024, 2023]


def test_pinned_year_does_not_suppress_daily_update_check(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "scimago_2024.csv").write_text(
        SAMPLE_CSV_2024, encoding="utf-8"
    )
    today = datetime.date(2026, 6, 1)

    pinned = ensure_scimago_csv(
        cache_dir=tmp_path,
        year=2023,
        today=today,
        fetcher=lambda _y: SAMPLE_CSV_2023.encode("utf-8"),
    )
    assert pinned.year == 2023
    assert not (tmp_path / METADATA_FILENAME).exists()

    latest = ensure_scimago_csv(
        cache_dir=tmp_path,
        today=today,
        fetcher=lambda y: (
            SAMPLE_CSV_2025.encode("utf-8")
            if y == 2025
            else (_ for _ in ()).throw(ScimagoDownloadError("404"))
        ),
    )
    assert latest.year == 2025
    assert latest.source == "downloaded"


def test_download_scimago_handles_missing_http_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(*_args: object, **_kwargs: object) -> object:
        raise urllib.error.HTTPError(
            url="https://www.scimagojr.com/journalrank.php?year=2025&out=xls",
            code=403,
            msg="Forbidden",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ScimagoDownloadError) as exc_info:
        download_scimago_csv(2025)
    assert not exc_info.value.retryable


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
    assert df.get_column("scimago_issn_raw").to_list()[2] == "00012345"


def test_load_scimago_without_quartile_column_and_filename_year(
    tmp_path: pathlib.Path,
) -> None:
    csv_path = tmp_path / "scimagojr_2025.csv"
    csv_path.write_text(
        "Rank;Title;Issn;SJR\n1;Nature;00280836;19,123\n",
        encoding="utf-8",
    )
    dataset = resolve_local_scimago_csv(csv_path)
    assert dataset.year == 2025

    df = load_scimago_dataframe(csv_path)
    assert df.height == 1
    assert df.get_column("sjr_quartile").to_list() == [None]
    assert df.get_column("sjr").to_list()[0] == pytest.approx(19.123)


def test_load_scimago_computes_d1_from_categories(
    tmp_path: pathlib.Path,
) -> None:
    lines = [
        "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;H index;"
        "Total Docs. (2025);Publisher;Country;Categories"
    ]
    # 10 Microbiology journals: rank 1 (1/10 <= 0.10) becomes D1, rank 2 stays
    # Q1. Journal 10 also sits in Tiny Field (only 2 journals) -> stays Q4.
    for idx in range(1, 11):
        sjr_val = f"{11 - idx},000"
        q = "Q1" if idx <= 3 else ("Q2" if idx <= 5 else "Q4")
        cats = (
            '"Microbiology (Q1); Medicine (miscellaneous) (Q1)"'
            if idx == 1
            else '"Microbiology (Q1); Tiny Field (Q2)"'
            if idx == 2
            else f'"Microbiology ({q})"'
        )
        lines.append(
            f"{idx};{100 + idx};Micro J{idx};journal;100000{idx:02d};"
            f"{sjr_val};{q};50;100;Pub;US;{cats}"
        )
    # Null-SJR journal in Microbiology should not inflate category count or get
    # D1, and Small Field (< 10 journals) should never promote to D1.
    lines.append(
        "11;111;Null SJR Micro;journal;10000011;-;-;5;10;Pub;US;"
        '"Microbiology (Q4)"'
    )
    lines.append(
        "12;112;Small Cat Top;journal;10000012;5,000;Q1;40;50;Pub;US;"
        '"Tiny Field (Q1)"'
    )

    csv_path = tmp_path / "scimago_2025.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    df = load_scimago_dataframe(csv_path)
    by_title = {row["scimago_title"]: row for row in df.iter_rows(named=True)}

    assert by_title["Micro J1"]["sjr_quartile"] == "D1"
    assert by_title["Micro J2"]["sjr_quartile"] == "Q1"
    assert by_title["Micro J4"]["sjr_quartile"] == "Q2"
    assert by_title["Micro J10"]["sjr_quartile"] == "Q4"
    assert by_title["Null SJR Micro"]["sjr_quartile"] is None
    assert by_title["Small Cat Top"]["sjr_quartile"] == "Q1"


def test_downloads_scan_and_wait_helpers(tmp_path: pathlib.Path) -> None:
    # Partial downloads and HTML masquerading as CSV must be ignored.
    (tmp_path / "scimagojr 2025.csv.crdownload").write_text(
        SAMPLE_CSV_2025, encoding="utf-8"
    )
    (tmp_path / "scimagojr 2025.csv.part").write_text(
        SAMPLE_CSV_2025, encoding="utf-8"
    )
    (tmp_path / "scimago_html.csv").write_text(
        "<!DOCTYPE html><html>challenge</html>", encoding="utf-8"
    )
    assert find_scimago_in_downloads(tmp_path) is None

    existing = snapshot_scimago_downloads(tmp_path)
    target = tmp_path / "scimagojr 2025.csv"

    def _delayed_write() -> None:
        time.sleep(0.03)
        target.write_text(SAMPLE_CSV_2025, encoding="utf-8")

    writer = threading.Thread(target=_delayed_write, daemon=True)
    writer.start()
    found = wait_for_scimago_download(
        downloads_dir=tmp_path,
        existing_mtimes=existing,
        timeout=2.0,
        poll_interval=0.02,
    )
    writer.join(timeout=1.0)
    assert found == target
    assert find_scimago_in_downloads(tmp_path) == target

    # Timing out when nothing new arrives raises TimeoutError.
    snap_after = snapshot_scimago_downloads(tmp_path)
    with pytest.raises(TimeoutError):
        wait_for_scimago_download(
            downloads_dir=tmp_path,
            existing_mtimes=snap_after,
            timeout=0.05,
            poll_interval=0.02,
        )
