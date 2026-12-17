# LitterBug (`litbug`)

High-quality papers are the lifeblood of academic research, which is why I like
to check that the references I cite come from reputable journals. However, the
existing tools I tried felt limited and often burned through an absurd amount of
AI tokens for something that should be straightforward. So I built **LitterBug**
(`litbug`) — a simple CLI tool that takes a `.bib` file and outputs an HTML
report and CSV of the journal rankings for every paper in your bibliography,
ready to inspect or drop straight into a supplementary materials section. It's
not going to change your life, but it certainly saved me a bit of time :)

## Features

- **Zero-setup OpenAlex + JUFO rankings (default)**: Automatically downloads and
  caches two open, no-API-key datasets locally in `~/.cache/litbug` as compact
  Parquet files:
  - **OpenAlex** (public S3 Parquet snapshot, updated quarterly): 2-year mean
    citedness (Impact Factor proxy), `h_index`, CWTS `is_core` flag, DOAJ
    status, and field-normalized **Q1–Q4 quartiles** computed in Polars.
  - **JUFO Publication Forum** (updated nightly): expert-panel peer-reviewed
    ratings (`Level 3` Top, `Level 2` Leading, `Level 1` Basic, and `Level 0`
    explicitly flagged non-scientific/questionable) plus Norwegian
    Kanalregisteret levels.
- **Polars-powered matching**: Matches BibTeX entries by normalized ISSN,
  normalized title, parenthesis-stripped title, and journal abbreviations /
  alternate titles, bridging OpenAlex ISSNs into JUFO automatically.
- **Configurable binary `low_quality` flag**: Defaults to flagging anything
  worse than `Q1` (`Q2`–`Q4`, unranked, not found) **or** explicitly rated
  `JUFO Level 0` as `low_quality=1`. Configurable via `--min-quartile`,
  `--min-jufo-level`, or disabled with `--no-low-quality`.
- **Preprint & unpublished handling**: Detects preprints (`arXiv`, `bioRxiv`,
  `medRxiv`, `ChemRxiv`, `SSRN`, `OSF`, `Research Square`, `HAL`,
  `@unpublished`, and OpenAlex preprint repositories) with dedicated badges,
  excluded from `low_quality` by default (opt-in with `--flag-preprints`).
- **Optional SCImago (SJR) mode**: Pass a local SCImago CSV via
  `--scimago-csv <file>` (or cache it with `litbug import <file>`) whenever you
  want official Scopus/SCImago SJR quartiles.
- **Per-paper citation counts (default)**: Automatically fetches paper citation
  counts (and fallback ISSNs) in batches via Crossref's free DOI API, cached
  locally for 7 days (skip with `--no-citations` or `--offline`).
- **CSV & HTML reports**: Outputs a clean CSV via Polars and a self-contained
  filterable/sortable HTML report.

## How Matching Works

For every non-preprint entry in your `.bib` file, `litbug` runs a multi-pass
Polars matching pipeline against both **OpenAlex** and **JUFO**:

1. **ISSN match**: Exact match on normalized 8-digit ISSNs (highest precision).
2. **Normalized title match**: Case-insensitive, accent-stripped title match
   (`&` normalized to `and`, punctuation collapsed, leading `The` ignored).
3. **Parenthesis-stripped title match**: Strips trailing qualifiers such as
   `Nature (London)` if exact title didn't match.
4. **Alternate titles & abbreviations**: Falls back to OpenAlex alternate titles
   and JUFO abbreviations/other titles (catching venues like `PNAS`).
5. **ISO-4 / PubMed & JabRef abbreviation expansion**: Uses a cached lookup
   built from NCBI's `J_Medline.txt` and JabRef's journal abbreviations list to
   expand abbreviated BibTeX venues like `Sci. Rep.` → `Scientific Reports`
   (ISSN `2045-2322`), `Nat. Biotechnol.`, or `Plant Physiol.` and match by
   resolved ISSN or expanded title.
6. **OpenAlex-to-JUFO ISSN bridging**: If a BibTeX entry had no ISSN (or only an
   abbreviation) and matched OpenAlex by title, `litbug` bridges OpenAlex's
   resolved ISSNs directly into JUFO so both citation metrics and expert-panel
   ratings are attached.

Field-normalized **Q1–Q4 quartiles** are computed in Polars across OpenAlex's
252 ASJC-derived subfields (mirroring SCImago's *Best Quartile* methodology):
active journals/conferences/book series (`>= 20` works, positive 2-year mean
citedness) are ranked within each of their primary subfields, and each venue
receives its best subfield quartile. Any venue explicitly rated **JUFO Level 0**
is always flagged `low_quality=1` even if its raw citation average is high.

## Installation

LitterBug uses [`uv`](https://docs.astral.sh/uv/) for Python environment and
package management. If you don't have `uv` installed yet:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install as a CLI tool (recommended)

Install `litbug` globally with `uv tool` so you can run it from any directory:

```bash
uv tool install git+https://github.com/GecklesTheClown/litbug.git
```

To upgrade later:

```bash
uv tool upgrade litbug
```

### Run without installing

```bash
uvx --from git+https://github.com/GecklesTheClown/litbug.git litbug refs.bib
```

### Install from source (development)

```bash
git clone https://github.com/GecklesTheClown/litbug.git
cd litbug
uv sync
uv run litbug --help
```

## Usage

```bash
# Analyze a BibTeX file using OpenAlex + JUFO (auto-downloads once and caches)
litbug refs.bib

# Put reports in a specific directory
litbug refs.bib -o reports/

# Customize quality thresholds (e.g., accept Q1–Q2 and require JUFO Level >= 1)
litbug refs.bib --min-quartile Q2 --min-jufo-level 1

# Also flag preprints as low quality
litbug refs.bib --flag-preprints

# Omit the binary low_quality column
litbug refs.bib --no-low-quality

# Refresh cached OpenAlex + JUFO data manually
litbug update --force

# Optional: use a browser-downloaded SCImago CSV for official SJR quartiles
litbug refs.bib --scimago-csv ~/Downloads/"scimagojr 2025.csv"
litbug import ~/Downloads/"scimagojr 2025.csv"
litbug refs.bib --source scimago --offline
```

## Development

Formatted and linted with Ruff following the Google Python Style Guide (80-char
line length, Google-style docstrings):

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```

## Disclaimer

This tool was built in collaboration with Google Gemini (Gemini 4 Neon) using
Google Antigravity. Default journal metrics combine OpenAlex (CC0) and the
Finnish Publication Forum (JUFO), with optional SCImago (SJR) CSV support;
please double-check any flagged or unmatched entries before using results in
formal publications or supplementary materials.
