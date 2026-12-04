"""Centralized Plotly chart builders with consistent dark-mode styling and takeaway titles."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.theme import (
    BG_SECONDARY,
    BORDER_COLOR,
    PRIMARY,
    SLATE,
    SLATE_LIGHT,
    SLATE_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


def _style_figure(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 320,
    showlegend: bool = False,
) -> go.Figure:
    """Apply consistent layout, typography, gridlines, and margins to a Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 14, "color": TEXT_PRIMARY, "family": "IBM Plex Sans, sans-serif"},
        }
        if title
        else None,
        font={"family": "IBM Plex Sans, sans-serif", "size": 12, "color": TEXT_PRIMARY},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin={"l": 12, "r": 16, "t": 44 if title else 20, "b": 36},
        hoverlabel={
            "bgcolor": BG_SECONDARY,
            "bordercolor": BORDER_COLOR,
            "font": {"color": TEXT_PRIMARY, "family": "IBM Plex Sans, sans-serif"},
        },
        xaxis={
            "title": {"text": xaxis_title, "font": {"color": TEXT_SECONDARY, "size": 12}} if xaxis_title else None,
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": BORDER_COLOR,
            "showline": False,
            "tickfont": {"color": TEXT_SECONDARY, "size": 11},
        },
        yaxis={
            "title": {"text": yaxis_title, "font": {"color": TEXT_SECONDARY, "size": 12}} if yaxis_title else None,
            "gridcolor": "rgba(148, 163, 184, 0.08)",
            "zerolinecolor": BORDER_COLOR,
            "showline": False,
            "tickfont": {"color": TEXT_PRIMARY, "size": 11},
        },
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "y": -0.22,
            "font": {"color": TEXT_SECONDARY, "size": 11},
        },
    )
    return fig


def render_chart(fig: go.Figure, key: str | None = None, alt: str = "") -> None:
    """Render a Plotly figure using Streamlit's current stretch sizing."""
    kwargs = {
        "width": "stretch",
        "config": {"displayModeBar": False},
    }
    if key:
        kwargs["key"] = key
    if alt:
        kwargs["alt"] = alt
    st.plotly_chart(fig, **kwargs)


def horizontal_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str = "",
    highlight_value: str | None = None,
    highlight_set: set[str] | None = None,
    hover_suffix: str = "records",
    height: int = 320,
    x_range: list[float] | None = None,
    highlight_top: bool = True,
) -> go.Figure:
    """Build a horizontal bar chart highlighting the top or matched item with the primary accent."""
    plot_df = df.sort_values(x_col, ascending=True)
    top_label = plot_df[y_col].iloc[-1] if not plot_df.empty else None

    colors = []
    for val in plot_df[y_col]:
        if highlight_set is not None:
            colors.append(PRIMARY if val in highlight_set else SLATE_MUTED)
        elif highlight_value is not None:
            colors.append(PRIMARY if val == highlight_value else SLATE_MUTED)
        elif highlight_top and val == top_label:
            colors.append(PRIMARY)
        else:
            colors.append(SLATE)

    fig = go.Figure(
        go.Bar(
            x=plot_df[x_col],
            y=plot_df[y_col],
            orientation="h",
            marker_color=colors,
            hovertemplate=f"%{{y}}: %{{x:,.1f}} {hover_suffix}<extra></extra>"
            if pd.api.types.is_float_dtype(plot_df[x_col])
            else f"%{{y}}: %{{x:,}} {hover_suffix}<extra></extra>",
        )
    )
    _style_figure(
        fig,
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title or None,
        height=height,
    )
    if x_range:
        fig.update_xaxes(range=x_range)
    return fig


def work_arrangement_donut(counts_df: pd.DataFrame, title: str, height: int = 320) -> go.Figure:
    """Build a donut chart comparing work arrangements using primary accent and slate tones."""
    palette = [PRIMARY, SLATE, SLATE_LIGHT, SLATE_MUTED]
    fig = go.Figure(
        go.Pie(
            labels=counts_df["Work Style"],
            values=counts_df["Count"],
            hole=0.58,
            marker={"colors": palette[: len(counts_df)], "line": {"color": "#0E1117", "width": 2}},
            textfont={"color": TEXT_PRIMARY, "size": 12},
            hovertemplate="%{label}: %{value:,} records (%{percent})<extra></extra>",
        )
    )
    return _style_figure(fig, title=title, height=height, showlegend=True)


def salary_range_chart(stats_df: pd.DataFrame, title: str, height: int = 340) -> go.Figure:
    """Build an interquartile (P25-P75) range bar chart with median markers."""
    ordered = stats_df.sort_values("Median")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=ordered["Upper (75%)"] - ordered["Lower (25%)"],
            y=ordered["Role"],
            orientation="h",
            base=ordered["Lower (25%)"],
            marker_color="rgba(100, 116, 139, 0.35)",
            marker_line={"color": SLATE_LIGHT, "width": 1},
            name="P25–P75 range",
            customdata=ordered[["Upper (75%)", "Median"]],
            hovertemplate="%{y}<br>P25: $%{base:,.0f}<br>Median: $%{customdata[1]:,.0f}<br>P75: $%{customdata[0]:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Median"],
            y=ordered["Role"],
            mode="markers",
            marker={"color": PRIMARY, "size": 11, "line": {"color": TEXT_PRIMARY, "width": 1.5}},
            name="Median (P50)",
            hovertemplate="%{y}: median $%{x:,.0f}<extra></extra>",
        )
    )
    return _style_figure(
        fig,
        title=title,
        xaxis_title="Annual salary (USD)",
        height=height,
        showlegend=True,
    )


def grouped_remote_salary_chart(comp_work: pd.DataFrame, title: str, height: int = 340) -> go.Figure:
    """Build grouped horizontal bars comparing remote and on-site median salary by role."""
    fig = go.Figure()
    color_map = {
        "Remote": PRIMARY,
        "On-site / Hybrid": SLATE,
        "Unknown": SLATE_MUTED,
    }
    for style in comp_work["Work Style"].unique():
        sub = comp_work[comp_work["Work Style"] == style]
        fig.add_trace(
            go.Bar(
                x=sub["Median Salary"],
                y=sub["Role"],
                orientation="h",
                name=style,
                marker_color=color_map.get(style, SLATE_LIGHT),
                hovertemplate="%{y} (%{fullData.name}): median $%{x:,.0f}<extra></extra>",
            )
        )
    _style_figure(
        fig,
        title=title,
        xaxis_title="Median annual salary (USD)",
        height=height,
        showlegend=True,
    )
    fig.update_layout(barmode="group")
    return fig


def salary_histogram_chart(
    salaries: pd.Series,
    predicted_salary: float,
    role: str,
    median_salary: float,
    height: int = 310,
) -> go.Figure:
    """Build a salary distribution histogram with a vertical line for the predicted estimate."""
    diff_pct = ((predicted_salary - median_salary) / median_salary * 100) if median_salary else 0.0
    direction = "above" if diff_pct >= 0 else "below"
    title = f"Predicted ${predicted_salary:,.0f} is {abs(diff_pct):.0f}% {direction} the {role} median (${median_salary:,.0f})"

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=salaries,
            nbinsx=28,
            marker_color=SLATE,
            marker_line={"color": "#0E1117", "width": 1},
            name="Disclosed salaries",
            hovertemplate="$%{x:,.0f}: %{y} records<extra></extra>",
        )
    )
    fig.add_vline(
        x=predicted_salary,
        line_color=PRIMARY,
        line_width=2.5,
        annotation_text=f"Estimate: ${predicted_salary:,.0f}",
        annotation_font={"color": TEXT_PRIMARY, "size": 12},
        annotation_position="top",
    )
    return _style_figure(
        fig,
        title=title,
        xaxis_title="Annual salary (USD)",
        yaxis_title="Postings",
        height=height,
        showlegend=False,
    )

