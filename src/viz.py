"""Shared plot style and table helper (same look as notebook 01).

Usage in a notebook:
    from src.viz import apply_style, show_table, save_fig, thousands, PALETTE, LABEL_ORDER
    apply_style()
"""
import html

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns
from IPython.display import HTML, display

from src import config

LABEL_ORDER = ["bonafide", "spoof"]
PALETTE = {"bonafide": "#2E86AB", "spoof": "#E4572E"}
TYPE_COLORS = {"TTS": "#4C72B0", "VC": "#DD8452", "TTS_VC": "#55A868"}
VALUE_COLORS = {**PALETTE, **TYPE_COLORS}   # cells with these values are coloured in tables

FIG_COUNTER = {"n": 0}
TABLE_COUNTER = {"n": 0}


def reset_counters():
    FIG_COUNTER["n"] = 0
    TABLE_COUNTER["n"] = 0


# ---------------------------------------------------------------- plots
def apply_style():
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9CA3AF",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.labelcolor": "#374151",
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.title_fontsize": 10,
    })


def save_fig(fig, name: str, caption: str):
    """Save a figure (300 dpi PNG) to results/figures and print a numbered caption."""
    FIG_COUNTER["n"] += 1
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    display(HTML(
        f"<div style='margin:4px 0 18px 0;font-size:13px;'>"
        f"<b>Figure {FIG_COUNTER['n']}:</b> {caption}<br>"
        f"<span style='opacity:.65;font-size:12px;'>Saved → {path.relative_to(config.ROOT).as_posix()}</span></div>"
    ))


def thousands(ax, axis="y"):
    fmt = mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ---------------------------------------------------------------- tables
_HEADER_BG = "#1F3A5F"
_ROW_ALT = "#F3F6FA"
_BORDER = "#D9E0EA"
_TEXT = "#1F2937"

TABLE_STYLES = [
    {"selector": "", "props": [
        ("border-collapse", "collapse"), ("font-family", "'Segoe UI', Roboto, Arial, sans-serif"),
        ("font-size", "13px"), ("margin", "4px 0 4px 0"), ("border", f"1px solid {_BORDER}"),
    ]},
    {"selector": "caption", "props": [
        ("caption-side", "top"), ("text-align", "left"), ("font-size", "13.5px"),
        ("font-weight", "600"), ("padding", "0 0 8px 0"), ("color", "inherit"),
    ]},
    {"selector": "thead th", "props": [
        ("background-color", _HEADER_BG), ("color", "white"), ("font-weight", "600"),
        ("padding", "8px 14px"), ("text-align", "center"), ("border", f"1px solid {_HEADER_BG}"),
        ("white-space", "nowrap"),
    ]},
    {"selector": "tbody td", "props": [
        ("background-color", "white"), ("color", _TEXT), ("padding", "6px 14px"),
        ("border-bottom", f"1px solid {_BORDER}"), ("white-space", "nowrap"),
    ]},
    {"selector": "tbody tr:nth-child(even) td", "props": [("background-color", _ROW_ALT)]},
    {"selector": "tbody tr:hover td", "props": [("background-color", "#E6EEF8")]},
]


def _value_css(v):
    if isinstance(v, str) and v in VALUE_COLORS:
        return f"color: {VALUE_COLORS[v]}; font-weight: 600;"
    return ""


def show_table(df, caption, *, fmt=None, bars=None, bar_max=100, save_as=None,
               keep_index=True, text_left=None, note=None, numbered=True):
    """Display a DataFrame as a numbered, styled table.

    df         : DataFrame to show (index is turned into normal columns)
    caption    : table title (numbered automatically, e.g. "Table 3: ...")
    fmt        : dict {column: format string or function} to override defaults
    bars       : list of percentage columns to draw in-cell bars for
    bar_max    : max value for bars (100 for percentages)
    save_as    : file name (without .csv) to save the raw table to results/metrics/
    keep_index : include the index as columns
    text_left  : columns to left-align (default: all non-numeric columns)
    note       : small note shown under the table
    numbered   : False for helper tables that are not report tables (no "Table N")
    """
    if numbered:
        TABLE_COUNTER["n"] += 1
    title = f"Table {TABLE_COUNTER['n']}: {caption}" if numbered else caption
    t = df.copy()
    if save_as:
        t.to_csv(config.METRICS_DIR / f"{save_as}.csv", index=keep_index)

    t.columns.name = None
    if keep_index and (isinstance(t.index, pd.MultiIndex) or t.index.name is not None):
        t = t.reset_index()
    else:
        t = t.reset_index(drop=True)
    t.columns = [str(c) for c in t.columns]

    formats = {}
    for c in t.columns:
        if pd.api.types.is_bool_dtype(t[c]):
            continue
        if pd.api.types.is_integer_dtype(t[c]):
            formats[c] = "{:,.0f}"
        elif pd.api.types.is_float_dtype(t[c]):
            formats[c] = "{:,.2f}"
    if fmt:
        formats.update(fmt)

    numeric = [c for c in t.columns if pd.api.types.is_numeric_dtype(t[c]) and not pd.api.types.is_bool_dtype(t[c])]
    left = ([c for c in text_left if c in t.columns] if text_left is not None
            else [c for c in t.columns if c not in numeric])

    sty = (
        t.style
        .format(formats, na_rep="—")
        .hide(axis="index")
        .set_caption(title)
        .set_table_styles(TABLE_STYLES)
    )
    right = [c for c in t.columns if c not in left]
    if right:
        sty = sty.set_properties(subset=right, **{"text-align": "right"})
    if left:
        sty = sty.set_properties(subset=left, **{"text-align": "left"})
    color_cols = [c for c in t.columns if t[c].astype(str).isin(VALUE_COLORS.keys()).any()]
    if color_cols:
        sty = sty.map(_value_css, subset=color_cols)
    if bars:
        sty = sty.bar(subset=bars, color="#F6C8BB", vmin=0, vmax=bar_max, height=70, width=100)

    display(sty)
    foot = []
    if note:
        foot.append(html.escape(note))
    if save_as:
        foot.append(f"Saved → results/metrics/{save_as}.csv")
    if foot:
        display(HTML(
            "<div style='margin:2px 0 18px 0;font-size:12px;opacity:.7;'>" + "<br>".join(foot) + "</div>"
        ))
