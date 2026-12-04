"""Shared UI primitives and chart palette using native Streamlit components."""
from __future__ import annotations

import streamlit as st

BG_DARK = "#0E1117"
BG_SECONDARY = "#161B22"
PRIMARY = "#E32636"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
SLATE_MUTED = "#475569"
TEXT_PRIMARY = "#F0F6FC"
TEXT_SECONDARY = "#8B949E"
BORDER_COLOR = "#30363D"
SUCCESS = "#22C55E"

PALETTE = [
    PRIMARY,
    SLATE,
    SLATE_LIGHT,
    SUCCESS,
    SLATE_MUTED,
    "#F87171",
    "#CBD5E1",
    "#334155",
]


def apply_base_css() -> None:
    """Keep default page spacing consistent without overriding config.toml theme."""
    return None


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a plain page heading and concise description."""
    prefix = f"{icon} " if icon else ""
    st.title(f"{prefix}{title}")
    if subtitle:
        st.caption(subtitle)


def section_title(text: str, icon: str = "") -> None:
    """Render a section subheading."""
    prefix = f"{icon} " if icon else ""
    st.subheader(f"{prefix}{text}")


def empty_state(icon: str, title: str, message: str) -> None:
    """Render a bordered native empty-state notice."""
    with st.container(border=True):
        prefix = f"{icon} " if icon else ""
        st.markdown(f"**{prefix}{title}**")
        st.caption(message)


def kpi_row(metrics: list[dict]) -> None:
    """Render a row of bordered native metric tiles."""
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            st.metric(
                label=m["label"],
                value=m["value"],
                delta=m.get("delta"),
                help=m.get("help"),
                border=True,
            )
