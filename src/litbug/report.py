"""CSV and self-contained HTML report generation for litbug."""

from __future__ import annotations

import datetime
import html
import pathlib

import polars as pl


def write_csv_report(df: pl.DataFrame, output_path: pathlib.Path) -> None:
    """Writes the matched journal ranking DataFrame to a CSV file.

    Args:
        df: Matched results DataFrame from ``match_entries``.
        output_path: Destination ``.csv`` file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(output_path)


def summarize_results(df: pl.DataFrame) -> dict[str, int]:
    """Computes summary counts for terminal and HTML display.

    Args:
        df: Matched results DataFrame from ``match_entries``.

    Returns:
        Dictionary of summary counts.
    """
    total = df.height
    q_counts = {
        q: df.filter(pl.col("sjr_quartile") == q).height
        for q in ("Q1", "Q2", "Q3", "Q4")
    }
    preprints = df.filter(pl.col("is_preprint") == 1).height
    unranked = df.filter(pl.col("status") == "Unranked").height
    not_found = df.filter(pl.col("status") == "Not Found").height
    low_quality = (
        df.filter(pl.col("low_quality") == 1).height
        if "low_quality" in df.columns
        else 0
    )

    return {
        "total": total,
        "Q1": q_counts["Q1"],
        "Q2": q_counts["Q2"],
        "Q3": q_counts["Q3"],
        "Q4": q_counts["Q4"],
        "preprints": preprints,
        "unranked": unranked,
        "not_found": not_found,
        "low_quality": low_quality,
    }


def _esc(value: object) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _quartile_badge(quartile: str | None) -> str:
    if quartile in ("Q1", "Q2", "Q3", "Q4"):
        css_cls = f"badge badge-{quartile.lower()}"
        return f'<span class="{css_cls}">{quartile}</span>'
    return '<span class="badge badge-muted">&mdash;</span>'


def _status_badge(status: str, preprint_source: str | None) -> str:
    if status == "Preprint":
        label = (
            f"Preprint ({_esc(preprint_source)})"
            if preprint_source and preprint_source != "Preprint"
            else "Preprint"
        )
        return f'<span class="badge badge-preprint">{label}</span>'
    if status == "Ranked":
        return '<span class="badge badge-ranked">Ranked</span>'
    if status == "Unranked":
        return '<span class="badge badge-warn">Unranked</span>'
    return '<span class="badge badge-muted">Not Found</span>'


def _low_quality_badge(flag: int) -> str:
    if flag == 1:
        return '<span class="badge badge-low">1 (Low)</span>'
    return '<span class="badge badge-ok">0 (OK)</span>'


def _format_sjr(sjr: float | None) -> str:
    if sjr is None:
        return "&mdash;"
    return f"{sjr:.3f}"


def render_html_report(
    df: pl.DataFrame,
    bib_name: str,
    scimago_year: int | None,
    min_quartile: str,
    flag_preprints: bool,
) -> str:
    """Renders a self-contained HTML report string for matched BibTeX entries.

    Args:
        df: Matched results DataFrame from ``match_entries``.
        bib_name: Name of the input ``.bib`` file.
        scimago_year: Year of the SCImago dataset used, if known.
        min_quartile: Configured acceptable quartile threshold (e.g. ``Q1``).
        flag_preprints: Whether preprints were flagged as low quality.

    Returns:
        Complete HTML5 document string.
    """
    summary = summarize_results(df)
    has_low_quality = "low_quality" in df.columns
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    year_label = str(scimago_year) if scimago_year else "Unknown"
    preprint_rule = (
        "preprints flagged" if flag_preprints else "preprints excluded"
    )
    low_pct = (
        f"{(summary['low_quality'] / summary['total']) * 100:.1f}%"
        if summary["total"] > 0
        else "0.0%"
    )

    cards = [
        ("Total Entries", str(summary["total"]), "card-neutral"),
        ("Q1", str(summary["Q1"]), "card-q1"),
        ("Q2", str(summary["Q2"]), "card-q2"),
        ("Q3", str(summary["Q3"]), "card-q3"),
        ("Q4", str(summary["Q4"]), "card-q4"),
        ("Preprints", str(summary["preprints"]), "card-preprint"),
        (
            "Unranked / Missing",
            str(summary["unranked"] + summary["not_found"]),
            "card-muted",
        ),
    ]
    if has_low_quality:
        cards.append(
            (
                f"Low Quality (> {min_quartile.upper()})",
                f"{summary['low_quality']} ({low_pct})",
                "card-low",
            )
        )

    cards_html = "\n".join(
        f'<div class="card {cls}">'
        f'<div class="card-label">{_esc(label)}</div>'
        f'<div class="card-value">{_esc(val)}</div>'
        "</div>"
        for label, val, cls in cards
    )

    rows_html: list[str] = []
    for row in df.iter_rows(named=True):
        quartile = row["sjr_quartile"] or ""
        status = row["status"] or ""
        low_q = row.get("low_quality")
        sjr_val = row["sjr"]
        h_index = row["h_index"]
        doi = row["doi"] or ""
        title_text = _esc(row["title"] or "(Untitled)")
        if doi:
            doi_url = (
                doi
                if doi.startswith("http")
                else f"https://doi.org/{doi.lstrip('/')}"
            )
            title_cell = (
                f'<a href="{_esc(doi_url)}" target="_blank" '
                f'rel="noopener noreferrer">{title_text}</a>'
            )
        else:
            title_cell = title_text

        venue_display = _esc(row["venue"] or "—")
        scimago_title = _esc(row["scimago_title"] or "—")
        match_method = _esc(row["match_method"] or "none")
        low_cell = (
            f"<td>{_low_quality_badge(int(low_q))}</td>"
            if has_low_quality
            else ""
        )

        sjr_sort = sjr_val if sjr_val is not None else -1
        h_sort = h_index if h_index is not None else -1
        h_display = str(h_index) if h_index is not None else "&mdash;"
        data_low = str(low_q) if has_low_quality else "0"
        data_preprint = str(row["is_preprint"])
        rows_html.append(
            f'<tr data-quartile="{_esc(quartile)}" '
            f'data-status="{_esc(status)}" '
            f'data-preprint="{data_preprint}" '
            f'data-low="{data_low}">'
            f'<td class="mono">{_esc(row["cite_key"])}</td>'
            f"<td>{_esc(row['year'])}</td>"
            f'<td class="title-col">{title_cell}'
            f'<div class="sub">{_esc(row["authors"])}</div></td>'
            f"<td>{venue_display}"
            f'<div class="sub">Matched: {scimago_title} '
            f"({match_method})</div></td>"
            f"<td>{_status_badge(status, row['preprint_source'])}</td>"
            f"<td>{_quartile_badge(quartile or None)}</td>"
            f"{low_cell}"
            f'<td class="num" data-sort="{sjr_sort}">'
            f"{_format_sjr(sjr_val)}</td>"
            f'<td class="num" data-sort="{h_sort}">{h_display}</td>'
            "</tr>"
        )

    low_header = "<th>Low Quality</th>" if has_low_quality else ""
    low_filter_btn = (
        '<button type="button" class="pill" data-filter="low">'
        "Low Quality</button>"
        if has_low_quality
        else ""
    )
    subtitle_rule = (
        f"Low-quality rule: worse than {min_quartile.upper()} ({preprint_rule})"
        if has_low_quality
        else "Low-quality flag disabled"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>litbug report &mdash; {_esc(bib_name)}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --q1: #15803d;
      --q1-bg: #dcfce7;
      --q2: #1d4ed8;
      --q2-bg: #dbeafe;
      --q3: #b45309;
      --q3-bg: #fef3c7;
      --q4: #b91c1c;
      --q4-bg: #fee2e2;
      --preprint: #6d28d9;
      --preprint-bg: #ede9fe;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      padding: 24px;
    }}
    .container {{ max-width: 1320px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px; font-size: 1.6rem; }}
    .meta {{ color: var(--muted); font-size: 0.9rem; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 12px;
      margin: 20px 0;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      border-top: 3px solid var(--border);
    }}
    .card-q1 {{ border-top-color: var(--q1); }}
    .card-q2 {{ border-top-color: var(--q2); }}
    .card-q3 {{ border-top-color: var(--q3); }}
    .card-q4 {{ border-top-color: var(--q4); }}
    .card-preprint {{ border-top-color: var(--preprint); }}
    .card-low {{ border-top-color: var(--q4); }}
    .card-label {{ font-size: 0.8rem; color: var(--muted); }}
    .card-value {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }}
    .search {{
      flex: 1 1 260px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.92rem;
      background: #fff;
    }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill {{
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.82rem;
      cursor: pointer;
    }}
    .pill.active {{
      background: var(--text);
      color: #fff;
      border-color: var(--text);
    }}
    .table-wrap {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
      white-space: nowrap;
    }}
    tbody tr:hover {{ background: #f8fafc; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .title-col {{ max-width: 380px; }}
    .title-col a {{ color: inherit; text-decoration: none; font-weight: 500; }}
    .title-col a:hover {{ text-decoration: underline; }}
    .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 3px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .badge-q1, .badge-ok, .badge-ranked {{
      background: var(--q1-bg);
      color: var(--q1);
    }}
    .badge-q2 {{ background: var(--q2-bg); color: var(--q2); }}
    .badge-q3, .badge-warn {{ background: var(--q3-bg); color: var(--q3); }}
    .badge-q4, .badge-low {{ background: var(--q4-bg); color: var(--q4); }}
    .badge-preprint {{
      background: var(--preprint-bg);
      color: var(--preprint);
    }}
    .badge-muted {{ background: #f1f5f9; color: var(--muted); }}
    .count-note {{ font-size: 0.82rem; color: var(--muted); margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>litbug Journal Ranking Report</h1>
      <div class="meta">
        BibTeX: <strong>{_esc(bib_name)}</strong> &middot;
        SCImago Year: <strong>{_esc(year_label)}</strong> &middot;
        {_esc(subtitle_rule)} &middot;
        Generated: {_esc(generated_at)}
      </div>
    </header>

    <section class="cards">
      {cards_html}
    </section>

    <section class="controls">
      <input id="search" class="search" type="search"
             placeholder="Filter by key, title, author, or journal...">
      <div class="pills" id="filters">
        <button type="button" class="pill active" data-filter="all">All</button>
        {low_filter_btn}
        <button type="button" class="pill" data-filter="preprint">
          Preprints
        </button>
        <button type="button" class="pill" data-filter="Q1">Q1</button>
        <button type="button" class="pill" data-filter="Q2">Q2</button>
        <button type="button" class="pill" data-filter="Q3">Q3</button>
        <button type="button" class="pill" data-filter="Q4">Q4</button>
        <button type="button" class="pill" data-filter="missing">
          Not Found
        </button>
      </div>
    </section>

    <div class="table-wrap">
      <table id="report-table">
        <thead>
          <tr>
            <th>Cite Key</th>
            <th>Year</th>
            <th>Title &amp; Authors</th>
            <th>Venue</th>
            <th>Status</th>
            <th>Quartile</th>
            {low_header}
            <th class="num">SJR</th>
            <th class="num">H-Index</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    <div id="visible-count" class="count-note"></div>
  </div>

  <script>
    (function() {{
      const search = document.getElementById("search");
      const pills = document.querySelectorAll("#filters .pill");
      const tbody = document.querySelector("#report-table tbody");
      const rows = Array.from(tbody.querySelectorAll("tr"));
      const countEl = document.getElementById("visible-count");
      let activeFilter = "all";

      function applyFilters() {{
        const q = search.value.trim().toLowerCase();
        let visible = 0;
        for (const row of rows) {{
          const matchesText = !q || row.textContent.toLowerCase().includes(q);
          let matchesFilter = true;
          if (activeFilter === "low") {{
            matchesFilter = row.dataset.low === "1";
          }} else if (activeFilter === "preprint") {{
            matchesFilter = row.dataset.preprint === "1";
          }} else if (activeFilter === "missing") {{
            matchesFilter =
              row.dataset.status === "Not Found" ||
              row.dataset.status === "Unranked";
          }} else if (activeFilter !== "all") {{
            matchesFilter = row.dataset.quartile === activeFilter;
          }}
          const show = matchesText && matchesFilter;
          row.style.display = show ? "" : "none";
          if (show) visible += 1;
        }}
        countEl.textContent =
          "Showing " + visible + " of " + rows.length + " entries";
      }}

      pills.forEach((btn) => {{
        btn.addEventListener("click", () => {{
          pills.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          activeFilter = btn.dataset.filter;
          applyFilters();
        }});
      }});
      search.addEventListener("input", applyFilters);

      const headers = document.querySelectorAll("#report-table thead th");
      headers.forEach((th, idx) => {{
        let asc = true;
        th.addEventListener("click", () => {{
          const sorted = Array.from(tbody.querySelectorAll("tr")).sort(
            (a, b) => {{
              const cellA = a.children[idx];
              const cellB = b.children[idx];
              if (cellA.dataset.sort !== undefined) {{
                const numA = parseFloat(cellA.dataset.sort);
                const numB = parseFloat(cellB.dataset.sort);
                return asc ? numA - numB : numB - numA;
              }}
              return asc
                ? cellA.textContent.localeCompare(cellB.textContent)
                : cellB.textContent.localeCompare(cellA.textContent);
            }}
          );
          asc = !asc;
          sorted.forEach((r) => tbody.appendChild(r));
        }});
      }});

      applyFilters();
    }})();
  </script>
</body>
</html>
"""


def write_html_report(
    df: pl.DataFrame,
    output_path: pathlib.Path,
    bib_name: str,
    scimago_year: int | None,
    min_quartile: str,
    flag_preprints: bool,
) -> None:
    """Writes a self-contained HTML journal ranking report to disk.

    Args:
        df: Matched results DataFrame from ``match_entries``.
        output_path: Destination ``.html`` file path.
        bib_name: Name of the input ``.bib`` file.
        scimago_year: SCImago ranking year used, if known.
        min_quartile: Acceptable quartile threshold.
        flag_preprints: Whether preprints were flagged as low quality.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = render_html_report(
        df=df,
        bib_name=bib_name,
        scimago_year=scimago_year,
        min_quartile=min_quartile,
        flag_preprints=flag_preprints,
    )
    output_path.write_text(document, encoding="utf-8")
