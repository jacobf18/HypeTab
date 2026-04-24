from __future__ import annotations

import base64
import io
import json
from html import escape
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _chart_base64(feature_rows: list[dict[str, float]], title: str) -> str:
    labels = [f"feature_{row['feature_idx']}" for row in feature_rows]
    values = [row["mean_abs_zscore"] for row in feature_rows]
    colors = ["#d1495b" if idx == 0 else "#2e6f95" for idx in range(len(feature_rows))]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(range(len(values)), values, color=colors, edgecolor="#17324d", linewidth=0.8)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean |z-score|", fontsize=9)
    ax.set_title(title, fontsize=10, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _render_row_table(sample_rows: list[dict[str, Any]], feature_columns: list[int], top_feature_idx: int) -> str:
    header_cells = []
    for feature_idx in feature_columns:
        classes = "feature-col top-feature" if feature_idx == top_feature_idx else "feature-col"
        header_cells.append(f'<th class="{classes}">feature_{feature_idx}</th>')

    body_rows = []
    for row in sample_rows:
        cells = [
            f"<td>{int(row['dataset_id'])}</td>",
            f"<td>{int(row['row_idx'])}</td>",
            f"<td>{row['activation_value']:.3f}</td>",
        ]
        zscores = row["feature_zscores"]
        for feature_idx in feature_columns:
            value = zscores.get(f"feature_{feature_idx}")
            display = "—" if value is None else f"{float(value):+.2f}"
            classes = "top-feature" if feature_idx == top_feature_idx else ""
            cells.append(f'<td class="{classes}">{display}</td>')
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    return (
        '<table class="row-table">'
        "<thead><tr><th>Dataset</th><th>Row</th><th>Activation</th>"
        + "".join(header_cells)
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


def _render_neuron_card(
    interpretation: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, float]],
) -> str:
    top_feature_idx = int(interpretation["top_feature_idx"])
    feature_columns = [int(row["feature_idx"]) for row in feature_rows[:8]]
    chart_data = feature_rows[:10]
    image_b64 = _chart_base64(chart_data, f"Neuron {int(interpretation['neuron_id'])} feature signal")
    badge_class = f"badge {escape(str(interpretation['quality']))}"

    details_html = (
        f'<div class="meta"><span class="{badge_class}">{escape(str(interpretation["quality"]))}</span>'
        f'<span class="meta-pill">Monosemanticity {float(interpretation["monosemanticity_score"]):.2f}</span>'
        f'<span class="meta-pill">Top feature feature_{top_feature_idx}</span>'
        f'<span class="meta-pill">Direction {escape(str(interpretation["top_feature_direction"]))}</span>'
        f'<span class="meta-pill">Activation freq {float(interpretation["activation_frequency"]):.4f}</span></div>'
    )

    feature_list = "".join(
        [
            (
                "<li>"
                f"<strong>feature_{int(row['feature_idx'])}</strong>: "
                f"contrast {float(row['contrast_zscore']):+.2f}, "
                f"mean |z| {float(row['mean_abs_zscore']):.2f}, "
                f"mean z {float(row['mean_zscore']):+.2f}"
                "</li>"
            )
            for row in feature_rows[:5]
        ]
    )

    return (
        f'<section class="neuron-entry" id="neuron-{int(interpretation["neuron_id"])}">'
        f'<div class="card-header"><div><div class="eyebrow">Neuron {int(interpretation["neuron_id"])}</div>'
        f'<h2>{escape(str(interpretation["hypothesis_string"]))}</h2></div></div>'
        f"{details_html}"
        '<div class="card-grid">'
        '<div class="card-panel">'
        '<h3>Top-5 Activating Rows</h3>'
        f"{_render_row_table(sample_rows, feature_columns, top_feature_idx)}"
        "</div>"
        '<div class="card-panel">'
        '<h3>Feature Signal</h3>'
        f'<img alt="Neuron feature chart" class="feature-chart" src="data:image/png;base64,{image_b64}" />'
        '<ul class="feature-list">'
        f"{feature_list}"
        "</ul>"
        "</div>"
        "</div>"
        "</section>"
    )


def render_html_report(
    output_path: Path,
    hypotheses_df: pd.DataFrame,
    sampled_neurons: list[dict[str, Any]],
    quality_counts: dict[str, int],
) -> None:
    total_neurons = len(hypotheses_df)
    clean_frac = quality_counts.get("clean", 0) / max(total_neurons, 1)
    mean_monosemanticity = float(hypotheses_df["monosemanticity_score"].mean())
    warning_html = ""
    if clean_frac < 0.20:
        warning_html = (
            '<div class="warning">'
            "Fewer than 20% of neurons were classified as clean. Human review should treat the hypotheses as lower-confidence."
            "</div>"
        )

    cards_html = "".join(
        [
            _render_neuron_card(
                interpretation=entry["interpretation"],
                sample_rows=entry["top_rows"][:5],
                feature_rows=entry["feature_rows"],
            )
            for entry in sampled_neurons
        ]
    )

    summary_items = "".join(
        [
            f'<div class="summary-card"><div class="summary-label">{escape(label.title())}</div><div class="summary-value">{count}</div></div>'
            for label, count in [("total neurons", total_neurons), ("clean", quality_counts.get("clean", 0)), ("diffuse", quality_counts.get("diffuse", 0)), ("dead", quality_counts.get("dead", 0))]
        ]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Gate 1 Neuron Review</title>
  <style>
    :root {{
      --bg: #f6f1e8;
      --panel: rgba(255, 252, 246, 0.92);
      --ink: #172534;
      --muted: #5e6a73;
      --accent: #d1495b;
      --accent-soft: #f2d7cf;
      --blue: #2e6f95;
      --border: rgba(23, 37, 52, 0.14);
      --shadow: 0 18px 40px rgba(23, 37, 52, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(209, 73, 91, 0.14), transparent 28%),
        radial-gradient(circle at top right, rgba(46, 111, 149, 0.16), transparent 30%),
        linear-gradient(180deg, #f8f4ee 0%, var(--bg) 100%);
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
    }}
    .wrap {{ max-width: 1420px; margin: 0 auto; padding: 32px 24px 72px; }}
    .hero {{
      padding: 28px 30px;
      border: 1px solid var(--border);
      background: linear-gradient(135deg, rgba(255,255,255,0.85), rgba(248, 236, 225, 0.95));
      border-radius: 26px;
      box-shadow: var(--shadow);
      margin-bottom: 24px;
    }}
    .eyebrow {{
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 12px;
      color: var(--blue);
      font-weight: 700;
    }}
    h1 {{ margin: 10px 0 12px; font-size: 42px; line-height: 1.05; }}
    h2 {{ margin: 8px 0 12px; font-size: 24px; line-height: 1.25; }}
    h3 {{ margin: 0 0 14px; font-size: 18px; }}
    p {{ color: var(--muted); font-size: 16px; line-height: 1.55; }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin: 22px 0 12px;
    }}
    .summary-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 16px 18px;
      box-shadow: var(--shadow);
    }}
    .summary-label {{
      text-transform: uppercase;
      letter-spacing: 0.1em;
      font-size: 11px;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .summary-value {{ font-size: 28px; font-weight: 700; }}
    .meta-summary {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 14px;
    }}
    .meta-pill, .badge {{
      display: inline-flex;
      align-items: center;
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255,255,255,0.72);
      font-size: 13px;
      font-weight: 700;
    }}
    .badge.clean {{ background: #dcefe0; }}
    .badge.diffuse {{ background: #f6e6bd; }}
    .badge.dead {{ background: #f6d8db; }}
    .warning {{
      margin: 18px 0 0;
      padding: 14px 16px;
      border-radius: 16px;
      background: #fff2d6;
      border: 1px solid rgba(141, 99, 14, 0.18);
      color: #734f00;
      font-weight: 700;
    }}
    .neuron-list {{
      display: grid;
      gap: 18px;
      margin-top: 22px;
    }}
    .neuron-entry {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 24px;
      box-shadow: var(--shadow);
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: start;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 14px 0 18px;
    }}
    .card-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(320px, 0.95fr);
      gap: 18px;
    }}
    .card-panel {{
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 16px;
      background: rgba(255,255,255,0.58);
    }}
    .row-table {{
      width: 100%;
      border-collapse: collapse;
      font-family: "SFMono-Regular", "Menlo", monospace;
      font-size: 12px;
    }}
    .row-table th, .row-table td {{
      padding: 7px 8px;
      border-bottom: 1px solid rgba(23, 37, 52, 0.08);
      text-align: right;
      white-space: nowrap;
    }}
    .row-table th:first-child, .row-table td:first-child,
    .row-table th:nth-child(2), .row-table td:nth-child(2) {{ text-align: left; }}
    .row-table th:nth-child(3), .row-table td:nth-child(3) {{ text-align: right; }}
    .row-table .top-feature {{
      background: rgba(209, 73, 91, 0.11);
      color: #7b2230;
      font-weight: 700;
    }}
    .feature-chart {{
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: white;
    }}
    .feature-list {{
      margin: 14px 0 0;
      padding-left: 18px;
      color: var(--muted);
    }}
    .feature-list li {{ margin-bottom: 6px; }}
    @media (max-width: 980px) {{
      .card-grid {{ grid-template-columns: 1fr; }}
      h1 {{ font-size: 34px; }}
      .row-table {{ display: block; overflow-x: auto; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="eyebrow">Human Gate 1</div>
      <h1>Programmatic SAE Neuron Interpretation Review</h1>
      <p>This report summarizes automatically generated neuron hypotheses from the Task D sparse autoencoder. Each card below shows the inferred pattern, a compact view of the highest-activating rows, and the strongest feature-level signal for human spot-checking.</p>
      <div class="summary-grid">{summary_items}</div>
      <div class="meta-summary">
        <span class="meta-pill">Mean monosemanticity {mean_monosemanticity:.2f}</span>
        <span class="meta-pill">Sample size 50 neurons</span>
        <span class="meta-pill">Clean fraction {clean_frac:.1%}</span>
      </div>
      {warning_html}
    </section>
    <div class="neuron-list">
      {cards_html}
    </div>
  </div>
</body>
</html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
