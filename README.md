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

- **Polars-powered matching**: Reads SCImago's `;`-delimited, `,`-decimal CSV
  with Polars and matches BibTeX entries by normalized ISSN first, then
  normalized journal title.
- **Automatic SCImago year check & caching**: Caches SCImago CSVs locally
  (`~/.cache/litbug`) and checks whether a newer ranking year is available.
  Also supports importing or passing a browser-downloaded CSV directly if
  SCImago presents a Cloudflare challenge.
- **Configurable binary `low_quality` flag**: Defaults to flagging anything
  worse than `Q1` (`Q2`, `Q3`, `Q4`, unranked, or not found) as `low_quality=1`.
  Configurable via `--min-quartile` or disabled with `--no-low-quality`.
- **Preprint & unpublished handling**: Detects preprints (`arXiv`, `bioRxiv`,
  `medRxiv`, `ChemRxiv`, `SSRN`, `OSF`, `Research Square`, `@unpublished`, etc.)
  with dedicated `Preprint` badges/columns, excluded from `low_quality` by
  default (opt-in with `--flag-preprints`).
- **CSV & HTML reports**: Outputs a clean CSV via Polars and a self-contained
  filterable/sortable HTML report.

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
# Analyze a BibTeX file (outputs refs_report.csv and refs_report.html)
uv run litbug refs.bib

# Put reports in a specific directory
uv run litbug refs.bib -o reports/

# Customize quality threshold (e.g., accept Q1 and Q2)
uv run litbug refs.bib --min-quartile Q2

# Also flag preprints as low quality
uv run litbug refs.bib --flag-preprints

# Omit the binary low_quality column
uv run litbug refs.bib --no-low-quality

# Check for or force-download the latest SCImago CSV
uv run litbug update --force

# Use or import a browser-downloaded SCImago CSV (e.g., if Cloudflare blocks CLI fetches)
uv run litbug import ~/Downloads/scimagojr_2025.csv
uv run litbug refs.bib --scimago-csv ~/Downloads/scimagojr_2025.csv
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
Google Antigravity. Journal rankings come from SCImago Journal & Country Rank
(SJR); please double-check any flagged or unmatched entries before using results
in formal publications or supplementary materials.
