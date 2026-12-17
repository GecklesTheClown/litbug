"""CSV and self-contained HTML report generation for litbug."""

from __future__ import annotations

import datetime
import html
import pathlib
import re
import urllib.parse
from collections.abc import Mapping

import polars as pl

from litbug.matcher import QUARTILE_RANK

_DOI_PREFIX_RE = re.compile(r"^doi:\s*", re.IGNORECASE)
_SCIMAGO_SEARCH_URL = "https://www.scimagojr.com/journalsearch.php?q="


def write_csv_report(df: pl.DataFrame, output_path: pathlib.Path) -> None:
    """Writes the matched journal ranking DataFrame to a CSV file.

    Args:
        df: Matched results DataFrame.
        output_path: Destination ``.csv`` file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(output_path)


def summarize_results(df: pl.DataFrame) -> dict[str, int | float]:
    """Computes summary counts and ``% Q1/D1`` in a single Polars pass.

    Supports OpenAlex + JUFO, SCImago + JUFO, and standalone SCImago
    DataFrames.

    Args:
        df: Matched results DataFrame.

    Returns:
        Dictionary of summary counts and ``q1_d1_pct`` (percentage of
        non-preprint entries rated ``D1`` or ``Q1``).
    """
    if df.height == 0:
        return {
            "total": 0,
            "D1": 0,
            "Q1": 0,
            "Q2": 0,
            "Q3": 0,
            "Q4": 0,
            "preprints": 0,
            "unranked": 0,
            "not_found": 0,
            "low_quality": 0,
            "jufo_top": 0,
            "jufo_flagged": 0,
            "q1_d1_pct": 0.0,
        }

    if "effective_tier" in df.columns:
        q_col = "effective_tier"
    elif "oa_quartile" in df.columns:
        q_col = "oa_quartile"
    else:
        q_col = "sjr_quartile"

    non_preprint = pl.col("is_preprint") == 0
    exprs = [
        (non_preprint & (pl.col(q_col) == "D1")).sum().alias("D1"),
        (non_preprint & (pl.col(q_col) == "Q1")).sum().alias("Q1"),
        (non_preprint & (pl.col(q_col) == "Q2")).sum().alias("Q2"),
        (non_preprint & (pl.col(q_col) == "Q3")).sum().alias("Q3"),
        (non_preprint & (pl.col(q_col) == "Q4")).sum().alias("Q4"),
        (pl.col("is_preprint") == 1).sum().alias("preprints"),
        (pl.col("status") == "Unranked").sum().alias("unranked"),
        (pl.col("status") == "Not Found").sum().alias("not_found"),
    ]
    if "low_quality" in df.columns:
        exprs.append((pl.col("low_quality") == 1).sum().alias("low_quality"))
    if "jufo_level" in df.columns:
        exprs.append((pl.col("jufo_level") >= 2).sum().alias("jufo_top"))
        exprs.append((pl.col("jufo_level") == 0).sum().alias("jufo_flagged"))

    row = df.select(exprs).row(0, named=True)
    d1_count = int(row["D1"] or 0)
    q1_count = int(row["Q1"] or 0)
    preprints = int(row["preprints"] or 0)
    non_preprint_total = df.height - preprints
    q1_d1_pct = (
        ((d1_count + q1_count) / non_preprint_total) * 100.0
        if non_preprint_total > 0
        else 0.0
    )
    return {
        "total": df.height,
        "D1": d1_count,
        "Q1": q1_count,
        "Q2": int(row["Q2"] or 0),
        "Q3": int(row["Q3"] or 0),
        "Q4": int(row["Q4"] or 0),
        "preprints": preprints,
        "unranked": int(row["unranked"] or 0),
        "not_found": int(row["not_found"] or 0),
        "low_quality": int(row.get("low_quality") or 0),
        "jufo_top": int(row.get("jufo_top") or 0),
        "jufo_flagged": int(row.get("jufo_flagged") or 0),
        "q1_d1_pct": q1_d1_pct,
    }


def _normalize_doi_url(doi: str) -> str:
    """Converts a raw DOI string or URL into a clean HTTPS link."""
    cleaned = _DOI_PREFIX_RE.sub("", doi.strip())
    if cleaned.lower().startswith(("http://", "https://")):
        return cleaned
    return f"https://doi.org/{cleaned.lstrip('/')}"


def _scimago_verify_link(row: Mapping[str, object]) -> str:
    """Builds a 1-click SCImago journal search link for non-preprint rows."""
    if row.get("is_preprint") == 1:
        return ""
    raw_issn = str(row.get("issn") or "").strip()
    query = ""
    if raw_issn:
        for part in raw_issn.split(","):
            token = part.strip()
            if token:
                query = token
                break
    if not query:
        for field in ("venue", "oa_title", "scimago_title"):
            candidate = str(row.get(field) or "").strip()
            if candidate:
                query = candidate
                break
    if not query:
        return ""
    url = f"{_SCIMAGO_SEARCH_URL}{urllib.parse.quote_plus(query)}"
    return (
        f' <a class="verify-link" href="{_esc(url)}" '
        f'target="_blank" rel="noopener noreferrer">Verify on SCImago</a>'
    )


def _esc(value: object) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _quartile_badge(quartile: str | None) -> str:
    if quartile in ("D1", "Q1", "Q2", "Q3", "Q4"):
        css_cls = f"badge badge-{quartile.lower()}"
        return f'<span class="{css_cls}">{quartile}</span>'
    return '<span class="badge badge-muted">&mdash;</span>'


def _jufo_badge(level: int | None) -> str:
    if level == 3:
        return '<span class="badge badge-q1">Level 3 (Top)</span>'
    if level == 2:
        return '<span class="badge badge-q2">Level 2 (Leading)</span>'
    if level == 1:
        return '<span class="badge badge-warn">Level 1 (Basic)</span>'
    if level == 0:
        return '<span class="badge badge-q4">Level 0 (Flagged)</span>'
    return '<span class="badge badge-muted">&mdash;</span>'


def _status_badge(
    status: str,
    preprint_source: str | None,
    *,
    is_borderline: bool = False,
) -> str:
    if status == "Preprint":
        label = (
            f"Preprint ({_esc(preprint_source)})"
            if preprint_source and preprint_source != "Preprint"
            else "Preprint"
        )
        return f'<span class="badge badge-preprint">{label}</span>'
    if status == "Flagged (JUFO L0)":
        return '<span class="badge badge-q4">Flagged (JUFO L0)</span>'
    if is_borderline:
        return '<span class="badge badge-warn">Borderline</span>'
    if status == "Ranked":
        return '<span class="badge badge-ranked">Ranked</span>'
    if status == "Unranked":
        return '<span class="badge badge-muted">Unranked</span>'
    return '<span class="badge badge-muted">Not Found</span>'


def _low_quality_badge(flag: int) -> str:
    if flag == 1:
        return '<span class="badge badge-low">1 (Low)</span>'
    return '<span class="badge badge-ok">0 (OK)</span>'


def _format_float(value: float | None) -> str:
    if value is None:
        return "&mdash;"
    return f"{value:.3f}"


def render_html_report(
    df: pl.DataFrame,
    bib_name: str,
    scimago_year: int | None = None,
    min_quartile: str = "Q1",
    flag_preprints: bool = False,
    summary: Mapping[str, int | float] | None = None,
    failed_lines: tuple[int, ...] = (),
    dataset_label: str | None = None,
    min_jufo_level: int | None = None,
) -> str:
    """Renders a self-contained HTML report string for matched BibTeX entries.

    Automatically formats columns for OpenAlex + JUFO, SCImago + JUFO, or
    standalone SCImago inputs.

    Args:
        df: Matched results DataFrame.
        bib_name: Name of the input ``.bib`` file.
        scimago_year: Optional SCImago ranking year (when using SCImago mode).
        min_quartile: Configured acceptable tier threshold (e.g. ``Q1``).
        flag_preprints: Whether preprints were flagged as low quality.
        summary: Optional precomputed summary dict from ``summarize_results``.
        failed_lines: Optional 1-based starting lines of malformed BibTeX blocks
            skipped during parsing.
        dataset_label: Human-readable source description shown in the header.
        min_jufo_level: Optional minimum JUFO level configured by the user.

    Returns:
        Complete HTML5 document string.
    """
    is_openalex = "oa_quartile" in df.columns
    has_effective_tier = "effective_tier" in df.columns
    has_jufo = "jufo_level" in df.columns
    counts = summary if summary is not None else summarize_results(df)
    has_low_quality = "low_quality" in df.columns
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    if dataset_label:
        source_label = dataset_label
    elif is_openalex:
        source_label = "OpenAlex + JUFO"
    else:
        year_str = str(scimago_year) if scimago_year else "Unknown"
        source_label = (
            f"SCImago {year_str} + JUFO" if has_jufo else f"SCImago {year_str}"
        )

    preprint_rule = (
        "preprints flagged" if flag_preprints else "preprints excluded"
    )
    total_entries = int(counts["total"])
    low_count = int(counts["low_quality"])
    low_pct = (
        f"{(low_count / total_entries) * 100:.1f}%"
        if total_entries > 0
        else "0.0%"
    )
    d1_count = int(counts.get("D1", 0))
    q1_count = int(counts["Q1"])
    preprints_count = int(counts["preprints"])
    if "q1_d1_pct" in counts:
        q1_d1_pct_val = float(counts["q1_d1_pct"])
    else:
        non_preprints = total_entries - preprints_count
        q1_d1_pct_val = (
            ((d1_count + q1_count) / non_preprints) * 100.0
            if non_preprints > 0
            else 0.0
        )

    cards = [
        ("Total Entries", str(total_entries), "card-neutral"),
        ("% Q1/D1", f"{q1_d1_pct_val:.1f}%", "card-d1"),
        ("D1", str(d1_count), "card-d1"),
        ("Q1", str(q1_count), "card-q1"),
        ("Q2", str(int(counts["Q2"])), "card-q2"),
        ("Q3", str(int(counts["Q3"])), "card-q3"),
        ("Q4", str(int(counts["Q4"])), "card-q4"),
    ]
    if has_jufo:
        cards.append(("JUFO L2/L3", str(int(counts["jufo_top"])), "card-q1"))
        cards.append(
            ("JUFO L0 Flagged", str(int(counts["jufo_flagged"])), "card-q4")
        )
    cards.extend(
        [
            ("Preprints", str(preprints_count), "card-preprint"),
            (
                "Unranked / Missing",
                str(int(counts["unranked"]) + int(counts["not_found"])),
                "card-muted",
            ),
        ]
    )
    if has_low_quality:
        cards.append(
            (
                f"Low Quality (> {min_quartile.upper()})",
                f"{low_count} ({low_pct})",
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

    warning_banner = ""
    if failed_lines:
        lines_str = ", ".join(str(line) for line in failed_lines)
        warning_banner = (
            '<div class="warning-banner">'
            f"Warning: {len(failed_lines)} malformed BibTeX "
            f"{'entry was' if len(failed_lines) == 1 else 'entries were'} "
            f"skipped (line{'s' if len(failed_lines) > 1 else ''}: "
            f"{_esc(lines_str)})."
            "</div>"
        )

    rows_html: list[str] = []
    for row in df.iter_rows(named=True):
        if has_effective_tier:
            quartile = row["effective_tier"] or ""
        elif is_openalex:
            quartile = row["oa_quartile"] or ""
        else:
            quartile = row["sjr_quartile"] or ""

        status = row["status"] or ""
        low_q = row.get("low_quality")
        h_index = row["h_index"]
        citations = row.get("citations")
        cites_sort = citations if citations is not None else -1
        cites_display = f"{citations:,}" if citations is not None else "&mdash;"
        doi = row["doi"] or ""
        title_text = _esc(row["title"] or "(Untitled)")
        if doi:
            doi_url = _normalize_doi_url(doi)
            title_cell = (
                f'<a href="{_esc(doi_url)}" target="_blank" '
                f'rel="noopener noreferrer">{title_text}</a>'
            )
        else:
            title_cell = title_text

        venue_display = _esc(row["venue"] or "—")
        verify_link = _scimago_verify_link(row)
        low_cell = (
            f"<td>{_low_quality_badge(int(low_q))}</td>"
            if has_low_quality
            else ""
        )
        h_sort = h_index if h_index is not None else -1
        h_display = str(h_index) if h_index is not None else "&mdash;"
        tier_sort = QUARTILE_RANK.get(quartile, 99)
        data_low = str(low_q) if has_low_quality else "0"
        data_preprint = str(row["is_preprint"])
        jufo_level = row.get("jufo_level") if has_jufo else None
        data_jufo = str(jufo_level) if jufo_level is not None else ""
        jufo_cell = f"<td>{_jufo_badge(jufo_level)}</td>" if has_jufo else ""

        is_borderline = (
            row["is_preprint"] == 0
            and quartile == "Q2"
            and jufo_level != 0
            and status != "Flagged (JUFO L0)"
            and (
                (row.get("is_core") == 1)
                if is_openalex
                else bool(row.get("scimago_title"))
            )
        )
        status_cell = _status_badge(
            status,
            row["preprint_source"],
            is_borderline=is_borderline,
        )

        if is_openalex:
            oa_title = _esc(row["oa_title"] or "—")
            oa_field = _esc(row["oa_field"] or "")
            field_note = f" &middot; {oa_field}" if oa_field else ""
            oa_method = _esc(row["oa_match_method"] or "none")
            jufo_method = _esc(row["jufo_match_method"] or "none")
            impact_val = row["two_yr_impact"]
            impact_sort = impact_val if impact_val is not None else -1
            core_badge = (
                '<span class="badge badge-ok">Core</span>'
                if row["is_core"] == 1
                else '<span class="badge badge-muted">&mdash;</span>'
            )
            raw_oa_q = row["oa_quartile"] or ""
            tier_sub = ""
            if has_effective_tier and quartile and quartile != raw_oa_q:
                oa_note = _esc(raw_oa_q) if raw_oa_q else "unranked"
                tier_sub = f'<div class="sub">OA: {oa_note}</div>'
            rows_html.append(
                f'<tr data-quartile="{_esc(quartile)}" '
                f'data-status="{_esc(status)}" '
                f'data-preprint="{data_preprint}" '
                f'data-jufo="{data_jufo}" '
                f'data-low="{data_low}">'
                f'<td class="mono">{_esc(row["cite_key"])}</td>'
                f"<td>{_esc(row['year'])}</td>"
                f'<td class="title-col">{title_cell}'
                f'<div class="sub">{_esc(row["authors"])}</div></td>'
                f"<td>{venue_display}{verify_link}"
                f'<div class="sub">OpenAlex: {oa_title} ({oa_method})'
                f"{field_note} &middot; JUFO: {jufo_method}</div></td>"
                f"<td>{status_cell}</td>"
                f'<td data-sort="{tier_sort}">'
                f"{_quartile_badge(quartile or None)}{tier_sub}</td>"
                f"{jufo_cell}"
                f"{low_cell}"
                f'<td class="num" data-sort="{cites_sort}">'
                f"{cites_display}</td>"
                f'<td class="num" data-sort="{impact_sort}">'
                f"{_format_float(impact_val)}</td>"
                f'<td class="num" data-sort="{h_sort}">{h_display}</td>'
                f"<td>{core_badge}</td>"
                "</tr>"
            )
        else:
            scimago_title = _esc(row["scimago_title"] or "—")
            match_method = _esc(row["match_method"] or "none")
            sjr_val = row["sjr"]
            sjr_sort = sjr_val if sjr_val is not None else -1
            jufo_sub = ""
            if has_jufo:
                jufo_method = _esc(row.get("jufo_match_method") or "none")
                jufo_sub = f" &middot; JUFO: {jufo_method}"
            rows_html.append(
                f'<tr data-quartile="{_esc(quartile)}" '
                f'data-status="{_esc(status)}" '
                f'data-preprint="{data_preprint}" '
                f'data-jufo="{data_jufo}" '
                f'data-low="{data_low}">'
                f'<td class="mono">{_esc(row["cite_key"])}</td>'
                f"<td>{_esc(row['year'])}</td>"
                f'<td class="title-col">{title_cell}'
                f'<div class="sub">{_esc(row["authors"])}</div></td>'
                f"<td>{venue_display}{verify_link}"
                f'<div class="sub">Matched: {scimago_title} '
                f"({match_method}){jufo_sub}</div></td>"
                f"<td>{status_cell}</td>"
                f'<td data-sort="{tier_sort}">'
                f"{_quartile_badge(quartile or None)}</td>"
                f"{jufo_cell}"
                f"{low_cell}"
                f'<td class="num" data-sort="{cites_sort}">'
                f"{cites_display}</td>"
                f'<td class="num" data-sort="{sjr_sort}">'
                f"{_format_float(sjr_val)}</td>"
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
    jufo_filter_btns = (
        '<button type="button" class="pill" data-filter="jufo0">'
        "JUFO L0</button>"
        '<button type="button" class="pill" data-filter="jufo_top">'
        "JUFO L2/L3</button>"
        if has_jufo
        else ""
    )
    tier_header = (
        "<th>Est. Tier (OpenAlex)</th>"
        if is_openalex
        else "<th>SCImago Tier</th>"
    )
    jufo_header = "<th>JUFO Level</th>" if has_jufo else ""
    metric_header = (
        '<th class="num">2yr Impact</th>'
        if is_openalex
        else '<th class="num">SJR</th>'
    )
    core_header = "<th>CWTS Core</th>" if is_openalex else ""

    if has_low_quality:
        extra_jufo = (
            f" or JUFO < L{min_jufo_level}"
            if has_jufo and min_jufo_level is not None
            else (" or JUFO L0" if has_jufo else "")
        )
        subtitle_rule = (
            f"Low-quality rule: worse than {min_quartile.upper()}"
            f"{extra_jufo} ({preprint_rule})"
        )
    else:
        subtitle_rule = "Low-quality flag disabled"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LitterBug Report &mdash; {_esc(bib_name)}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --d1: #0f766e;
      --d1-bg: #ccfbf1;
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
    .container {{ max-width: 1380px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px; font-size: 1.6rem; }}
    .meta {{ color: var(--muted); font-size: 0.9rem; }}
    .warning-banner {{
      margin-top: 12px;
      padding: 10px 14px;
      border-radius: 8px;
      background: var(--q3-bg);
      color: var(--q3);
      font-size: 0.88rem;
      font-weight: 500;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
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
    .card-d1 {{ border-top-color: var(--d1); }}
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
    .title-col {{ max-width: 360px; }}
    .title-col a {{ color: inherit; text-decoration: none; font-weight: 500; }}
    .title-col a:hover {{ text-decoration: underline; }}
    .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 3px; }}
    .verify-link {{
      font-size: 0.74rem;
      color: var(--q2);
      text-decoration: none;
      margin-left: 6px;
      white-space: nowrap;
    }}
    .verify-link:hover {{ text-decoration: underline; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .badge-d1 {{ background: var(--d1-bg); color: var(--d1); }}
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
      <h1>LitterBug Journal Ranking Report</h1>
      <div class="meta">
        BibTeX: <strong>{_esc(bib_name)}</strong> &middot;
        Source: <strong>{_esc(source_label)}</strong> &middot;
        {_esc(subtitle_rule)} &middot;
        Generated: {_esc(generated_at)}
      </div>
      {warning_banner}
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
        {jufo_filter_btns}
        <button type="button" class="pill" data-filter="preprint">
          Preprints
        </button>
        <button type="button" class="pill" data-filter="D1">D1</button>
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
            {tier_header}
            {jufo_header}
            {low_header}
            <th class="num">Citations</th>
            {metric_header}
            <th class="num">H-Index</th>
            {core_header}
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
          }} else if (activeFilter === "jufo0") {{
            matchesFilter = row.dataset.jufo === "0";
          }} else if (activeFilter === "jufo_top") {{
            matchesFilter =
              row.dataset.jufo === "2" || row.dataset.jufo === "3";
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
    scimago_year: int | None = None,
    min_quartile: str = "Q1",
    flag_preprints: bool = False,
    summary: Mapping[str, int | float] | None = None,
    failed_lines: tuple[int, ...] = (),
    dataset_label: str | None = None,
    min_jufo_level: int | None = None,
) -> None:
    """Writes a self-contained HTML journal ranking report to disk.

    Args:
        df: Matched results DataFrame.
        output_path: Destination ``.html`` file path.
        bib_name: Name of the input ``.bib`` file.
        scimago_year: Optional SCImago ranking year.
        min_quartile: Acceptable quartile threshold.
        flag_preprints: Whether preprints were flagged as low quality.
        summary: Optional precomputed summary dict from ``summarize_results``.
        failed_lines: Optional 1-based starting lines of skipped BibTeX blocks.
        dataset_label: Optional source label displayed in the HTML header.
        min_jufo_level: Optional minimum JUFO level configured by the user.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = render_html_report(
        df=df,
        bib_name=bib_name,
        scimago_year=scimago_year,
        min_quartile=min_quartile,
        flag_preprints=flag_preprints,
        summary=summary,
        failed_lines=failed_lines,
        dataset_label=dataset_label,
        min_jufo_level=min_jufo_level,
    )
    output_path.write_text(document, encoding="utf-8")
