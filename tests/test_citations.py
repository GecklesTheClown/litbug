"""Tests for Crossref batch paper citation lookup and caching."""

from __future__ import annotations

import datetime
import json
import pathlib

from litbug.bib import parse_bib_string
from litbug.citations import (
    enrich_entries_with_citations,
    fetch_paper_citations,
    normalize_doi,
)


def test_normalize_doi() -> None:
    assert normalize_doi("https://doi.org/10.1099/MGEN.0.000393") == (
        "10.1099/mgen.0.000393"
    )
    assert normalize_doi("DOI: 10.1038/srep38169") == "10.1038/srep38169"
    assert normalize_doi("") == ""


def test_fetch_and_cache_paper_citations(tmp_path: pathlib.Path) -> None:
    bib = """
    @article{bush2020,
      author = {Bush, S.},
      title = {Human reads},
      journal = {Microbial Genomics},
      year = {2020},
      doi = {https://doi.org/10.1099/mgen.0.000393}
    }
    @article{missing2024,
      author = {Jane},
      title = {Unknown DOI},
      journal = {Some Journal},
      year = {2024},
      doi = {10.9999/not-found}
    }
    """
    entries = parse_bib_string(bib).entries
    batches_seen: list[list[str]] = []

    def fake_batch(dois: list[str]) -> bytes:
        batches_seen.append(dois)
        payload = {
            "message": {
                "items": [
                    {
                        "DOI": "10.1099/mgen.0.000393",
                        "is-referenced-by-count": 24,
                        "ISSN": ["2057-5858"],
                    }
                ]
            }
        }
        return json.dumps(payload).encode("utf-8")

    today = datetime.date(2026, 12, 17)
    cmap, warning = fetch_paper_citations(
        entries,
        cache_dir=tmp_path,
        today=today,
        batch_fetcher=fake_batch,
        show_progress=False,
    )
    assert warning is None
    assert len(batches_seen) == 1
    assert cmap["10.1099/mgen.0.000393"].citations == 24
    assert cmap["10.1099/mgen.0.000393"].issns == ("20575858",)
    assert cmap["10.9999/not-found"].citations is None

    # Enriching attaches citations AND supplements missing ISSN from Crossref.
    enriched = enrich_entries_with_citations(entries, cmap)
    assert enriched[0].citations == 24
    assert enriched[0].issns == ("20575858",)
    assert enriched[1].citations is None

    # Second run within 7 days uses local cache with zero network requests.
    batches_seen.clear()
    cmap2, warning2 = fetch_paper_citations(
        entries,
        cache_dir=tmp_path,
        today=today + datetime.timedelta(days=3),
        batch_fetcher=fake_batch,
        show_progress=False,
    )
    assert warning2 is None
    assert batches_seen == []
    assert cmap2["10.1099/mgen.0.000393"].citations == 24


def test_fetch_paper_citations_graceful_on_network_error(
    tmp_path: pathlib.Path,
) -> None:
    entries = parse_bib_string(
        "@article{k1, title={T}, journal={J}, doi={10.1000/test}}"
    ).entries

    def failing_batch(_dois: list[str]) -> bytes:
        raise OSError("network down")

    cmap, warning = fetch_paper_citations(
        entries,
        cache_dir=tmp_path,
        batch_fetcher=failing_batch,
        show_progress=False,
    )
    assert cmap == {}
    assert warning is not None
    assert "Crossref" in warning
