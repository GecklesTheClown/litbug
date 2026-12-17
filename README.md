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

- **Unified "Best Available" rankings**:
  - **OpenAlex + JUFO (zero-setup default)**: Automatically downloads and caches
    two open, no-API-key datasets locally in `~/.cache/litbug` as compact
    Parquet files:
    - **OpenAlex** (public S3 Parquet snapshot, updated quarterly): 2-year mean
      citedness (Impact Factor proxy), `h_index`, CWTS `is_core` flag, DOAJ
      status, and field-normalized **D1 (top 10%) & Q1–Q4 tiers** computed in
      Polars.
    - **JUFO Publication Forum** (updated nightly): expert-panel peer-reviewed
      ratings (`Level 3` Top, `Level 2` Leading, `Level 1` Basic, and `Level 0`
      explicitly flagged non-scientific/questionable) plus Norwegian
      Kanalregisteret levels.
    - **JUFO + Norway corroboration (`effective_tier`)**: Keeps OpenAlex's raw
      citation estimate in `oa_quartile` while promoting `JUFO Level 3` venues
      to `D1` and `JUFO Level 2` / `Norway Level 2` venues to at least `Q1`
      (preserving `D1`), so respected society journals aren't false-flagged;
      `JUFO Level 0` is never promoted and is always flagged `low_quality=1`.
  - **SCImago (SJR) + JUFO (auto-detected once cached)**: Run `litbug scimago`
    once a year (or pass `--scimago-csv <file>` / `litbug import <file>`) to
    cache an official SCImago CSV. Whenever a cached SCImago CSV is present,
    `litbug refs.bib` automatically switches to **SCImago + JUFO + Crossref**
    (computing exact **D1** top-10% rankings from SCImago `Categories` + `SJR`,
    while still attaching JUFO/Norway levels and Level 0 flagging). Override at
    any time with `--source openalex-jufo` or `--source scimago`.
- **Polars-powered matching**: Matches BibTeX entries by normalized ISSN,
  normalized title, parenthesis-stripped title, and journal abbreviations /
  alternate titles, bridging OpenAlex or SCImago ISSNs into JUFO automatically.
- **Configurable binary `low_quality` flag**: Defaults to flagging anything
  worse than `Q1` (`Q2`–`Q4`, unranked, not found) **or** explicitly rated
  `JUFO Level 0` as `low_quality=1`. Configurable via `--min-quartile`
  (`D1`, `Q1`–`Q4`), `--min-jufo-level`, or disabled with `--no-low-quality`.
- **Preprint & unpublished handling**: Detects preprints (`arXiv`, `bioRxiv`,
  `medRxiv`, `ChemRxiv`, `SSRN`, `OSF`, `Research Square`, `HAL`,
  `@unpublished`, and OpenAlex preprint repositories) with dedicated badges,
  excluded from `low_quality` and `% Q1/D1` by default (opt-in to flagging with
  `--flag-preprints`).
- **Per-paper citation counts (default)**: Automatically fetches paper citation
  counts (and fallback ISSNs) in batches via Crossref's free DOI API, cached
  locally for 7 days (skip with `--no-citations` or `--offline`).
- **Manuscript-prep CSV & HTML reports**: Outputs a clean CSV via Polars and a
  self-contained filterable/sortable HTML report with **`% Q1/D1`** and
  **`D1`** KPI cards, amber **`Borderline`** badges for `Q2` core/SCImago
  journals, JUFO level badges/filters in both modes, and 1-click **Verify on
  SCImago** links on every non-preprint row.

## How Matching Works

For every non-preprint entry in your `.bib` file, `litbug` runs a multi-pass
Polars matching pipeline against **SCImago** (when cached/provided) or
**OpenAlex**, combined with **JUFO**:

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
6. **ISSN bridging into JUFO**: If a BibTeX entry had no ISSN (or only an
   abbreviation) and matched OpenAlex or SCImago by title, `litbug` bridges the
   resolved ISSNs directly into JUFO so both citation metrics and expert-panel
   ratings are attached.

Field-normalized **D1 (top 10%) & Q1–Q4 tiers** are computed in Polars:
- In **OpenAlex + JUFO mode**, active journals/conferences/book series
  (`>= 20` works, positive 2-year mean citedness) are evaluated across their top
  3 of OpenAlex's 252 ASJC-derived subfields (`>= 90th` percentile for `D1`,
  `75th`/`50th`/`25th` for `Q1`–`Q3`), then corroborated with JUFO/Norway
  expert-panel levels into `effective_tier`.
- In **SCImago + JUFO mode**, journals with non-null `SJR` are ranked within
  each SCImago category (`Categories` column) to promote the top 10%
  (`rank / count <= 0.10`, categories with `>= 10` journals) to `D1`, keeping
  official `SJR Best Quartile` (`Q1`–`Q4`) otherwise.

Any venue explicitly rated **JUFO Level 0** is always flagged `low_quality=1`
even if its raw citation average or SJR is high.

## Installation

LitterBug uses [`uv`](https://docs.astral.sh/uv/) for Python environment and
package management. If you don't have `uv` installed yet:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 1. Install `litbug` as a CLI tool (recommended)

Install `litbug` globally with `uv tool` so you can run it from any directory:

```bash
uv tool install git+https://github.com/GecklesTheClown/litbug.git
```

To upgrade or reinstall the latest version from GitHub later:

```bash
uv tool install --force --refresh git+https://github.com/GecklesTheClown/litbug.git
```

### 2. Set up official SCImago SJR rankings (recommended, once a year)

SCImago puts a Cloudflare check on direct downloads and only publishes new
rankings once a year. Run:

```bash
litbug scimago
```

This opens `scimagojr.com/journalrank.php` in your browser—just click
**Download data** and `litbug` will watch `~/Downloads`, validate the file, and
cache it automatically. Once cached, every `litbug refs.bib` run automatically
uses official **SCImago D1/Q1–Q4 + JUFO + Crossref citations**.

*(Already downloaded the CSV? Run `litbug scimago --from-downloads`. If you skip
this step altogether, `litbug` automatically falls back to **OpenAlex + JUFO +
Crossref** with zero setup.)*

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
# Analyze a BibTeX file (auto-uses SCImago + JUFO if cached, else OpenAlex + JUFO)
litbug refs.bib

# Put reports in a specific directory
litbug refs.bib -o reports/

# Customize quality thresholds (e.g., require top 10% D1, or accept Q1–Q2 + JUFO >= 1)
litbug refs.bib --min-quartile D1
litbug refs.bib --min-quartile Q2 --min-jufo-level 1

# Also flag preprints as low quality
litbug refs.bib --flag-preprints

# Omit the binary low_quality column
litbug refs.bib --no-low-quality

# Refresh cached OpenAlex + JUFO data manually
litbug update --force

# Annual browser-assisted SCImago setup (opens SCImago, watches ~/Downloads, imports)
litbug scimago
litbug scimago --from-downloads   # import newest SCImago CSV already in ~/Downloads

# Or supply / import a SCImago CSV manually
litbug refs.bib --scimago-csv ~/Downloads/"scimagojr 2025.csv"
litbug import ~/Downloads/"scimagojr 2025.csv"

# Explicitly choose backend even when SCImago is cached
litbug refs.bib --source openalex-jufo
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
