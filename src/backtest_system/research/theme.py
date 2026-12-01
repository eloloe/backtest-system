"""One chart theme for every figure the CLI, the report, and the app draw.

The page is a paper research note: one ink, one muted rule, and a short
set of data colors that stay readable on both the light page and the dark
page. Figures do not carry their own palette.
"""

from __future__ import annotations

import plotly.graph_objects as go

FONT = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'

# Light page. Dark mode recolors the chrome in the HTML; these data colors
# are mid-tone so the lines still read on either paper.
PAPER = "#f6f4ef"
INK = "#1c1917"
MUTED = "#5c5852"
HAIRLINE = "rgba(28, 25, 23, 0.16)"
EQUITY = "#1f5f73"
BENCHMARK = "#8d5a2b"
NOISE = "#8a847c"
POSITIVE = "#1d6b45"
NEGATIVE = "#8d3b3b"
DRAWDOWN = "#8d3b3b"
DRAWDOWN_FILL = "rgba(141, 59, 59, 0.16)"
CROSSCHECK = "#3d6b7a"
VOLUME = "rgba(31, 95, 115, 0.35)"

DARK_PAPER = "#141413"
DARK_INK = "#eceae4"
DARK_MUTED = "#c2beb6"
DARK_HAIRLINE = "rgba(236, 234, 228, 0.18)"

# Cell fills stay light enough that the ink numerals pass contrast.
HEATMAP = [
    [0.0, "#c9897a"],
    [0.5, "#f6f4ef"],
    [1.0, "#6a9a86"],
]

MONTHS = ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"]

_CHART_CONFIG = {"displayModeBar": False, "responsive": True}


def apply(fig: go.Figure, *, height: int | None = None, grid: bool = True) -> go.Figure:
    """Lay a figure onto the paper. Title text already on the figure stays."""
    fig.update_layout(
        template={"data": {}, "layout": {}},
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(family=FONT, color=INK, size=13),
        title_font=dict(family=FONT, color=INK, size=18),
        title_x=0,
        title_xanchor="left",
        title_pad=dict(b=6),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            x=0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT, size=12, color=MUTED),
        ),
        margin=dict(l=64, r=24, t=56, b=72),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=HAIRLINE,
            font=dict(family=FONT, color=INK, size=12),
        ),
        autosize=True,
    )
    if height is not None:
        fig.update_layout(height=height)
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linewidth=1,
        linecolor=HAIRLINE,
        zeroline=False,
        automargin=True,
        tickfont=dict(family=FONT, size=11, color=MUTED),
        title_font=dict(family=FONT, size=12, color=MUTED),
    )
    fig.update_yaxes(
        showgrid=bool(grid),
        gridcolor=HAIRLINE,
        gridwidth=1,
        showline=False,
        zeroline=False,
        automargin=True,
        tickfont=dict(family=FONT, size=11, color=MUTED),
        title_font=dict(family=FONT, size=12, color=MUTED),
    )
    if not grid:
        fig.update_xaxes(showline=False)
    return fig


def chart_config() -> dict:
    return dict(_CHART_CONFIG)


PAGE_CSS = """
:root {
  --paper: #f6f4ef;
  --ink: #1c1917;
  --muted: #5c5852;
  --line: rgba(28, 25, 23, 0.16);
  --up: #1d6b45;
  --down: #8d3b3b;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #141413;
    --ink: #eceae4;
    --muted: #c2beb6;
    --line: rgba(236, 234, 228, 0.18);
    --up: #9dccb0;
    --down: #e3b1ac;
  }
}
* { box-sizing: border-box; }
html { background: var(--paper); }
body {
  margin: 0 auto;
  max-width: 960px;
  padding: 48px 28px 88px;
  background: var(--paper);
  color: var(--ink);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  font-variant-numeric: tabular-nums;
  line-height: 1.5;
  font-size: 16px;
}
main { min-width: 0; }
.kicker {
  margin: 0 0 8px;
  color: var(--muted);
  font-size: 0.75rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
h1 {
  margin: 0;
  font-size: 2rem;
  font-weight: 560;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.meta { margin: 10px 0 0; color: var(--muted); }
.stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 18px 24px;
  margin: 36px 0 8px;
}
.stat { border-top: 1px solid var(--line); padding-top: 10px; }
.stat span { display: block; color: var(--muted); font-size: 0.8rem; }
.stat b { display: block; margin-top: 4px; font-size: 1.45rem; font-weight: 560; letter-spacing: -0.02em; }
.stat.up b { color: var(--up); }
.stat.down b { color: var(--down); }
h2 { margin: 40px 0 4px; font-size: 1.05rem; font-weight: 560; }
.lede { margin: 0 0 8px; color: var(--muted); font-size: 0.92rem; }
.chart { margin: 0 0 8px; min-width: 0; }
table { width: 100%; border-collapse: collapse; margin-top: 8px; }
th, td { border-top: 1px solid var(--line); padding: 8px 0; text-align: left; vertical-align: baseline; }
td:last-child, th:last-child { text-align: right; }
.notes { margin: 12px 0 0; padding: 0; }
.notes li { margin: 6px 0; }
details { margin-top: 28px; }
summary { cursor: pointer; color: var(--muted); }
summary:focus-visible, a:focus-visible { outline: 2px solid var(--ink); outline-offset: 3px; }
footer { margin-top: 48px; color: var(--muted); font-size: 0.85rem; }
@media (max-width: 720px) {
  body { padding: 28px 16px 64px; }
  h1 { font-size: 1.6rem; }
  .stats { grid-template-columns: 1fr 1fr; }
  .stat b { font-size: 1.25rem; }
}
"""

PAINT_JS = """
<script>
(function () {
  function paint() {
    var dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    var ink = dark ? "#eceae4" : "#1c1917";
    var muted = dark ? "#c2beb6" : "#5c5852";
    var paper = dark ? "#141413" : "#f6f4ef";
    var grid = dark ? "rgba(236,234,228,0.18)" : "rgba(28,25,23,0.16)";
    var layout = {
      paper_bgcolor: paper,
      plot_bgcolor: paper,
      "font.color": ink,
      "title.font.color": ink,
      "legend.font.color": muted,
      "hoverlabel.bgcolor": paper,
      "hoverlabel.font.color": ink,
      "xaxis.tickfont.color": muted,
      "yaxis.tickfont.color": muted,
      "xaxis.title.font.color": muted,
      "yaxis.title.font.color": muted,
      "xaxis.gridcolor": grid,
      "yaxis.gridcolor": grid,
      "xaxis.linecolor": grid,
      "yaxis.linecolor": grid
    };
    document.querySelectorAll(".plotly-graph-div").forEach(function (el) {
      if (!window.Plotly) return;
      window.Plotly.relayout(el, layout).catch(function () {});
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", paint);
  } else {
    paint();
  }
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
})();
</script>
"""


def document(title: str, body: str, *, include_plotly: bool = True) -> str:
    """A full HTML page. Plotly.js is the CDN build already used by write_html."""
    from plotly.offline import get_plotlyjs_version

    script = ""
    if include_plotly:
        version = get_plotlyjs_version()
        script = f'<script src="https://cdn.plot.ly/plotly-{version}.min.js" charset="utf-8"></script>'
    return (
        "<!doctype html>\n"
        '<html lang="zh-Hant">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"{script}\n"
        f"<style>{PAGE_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{body}\n"
        f"{PAINT_JS}\n"
        "</body>\n"
        "</html>\n"
    )
