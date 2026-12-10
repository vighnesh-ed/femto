"""Reusable KPI card and metric badge components for the FEMTO-ST dashboard."""
from __future__ import annotations

import streamlit as st


def render_kpi_card(
    title: str,
    value: str | int | float,
    subtitle: str = "",
    delta: str | None = None,
    delta_color: str = "normal",
    help_text: str | None = None,
) -> None:
    """Render a KPI metric container with title, value, subtitle and optional delta."""
    with st.container(border=True):
        if help_text:
            st.caption(f"{title} ⓘ", help=help_text)
        else:
            st.caption(title)
        st.markdown(f"### {value}")
        if subtitle:
            st.caption(subtitle)
        if delta:
            st.caption(f"**{delta}**")


def render_kpi_row(cards: list[dict]) -> None:
    """Render a horizontal row of KPI cards across responsive Streamlit columns.

    Each card dict should contain:
        - title (str)
        - value (str | int | float)
        - optional subtitle (str)
        - optional help_text (str)
        - optional delta (str)
    """
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            render_kpi_card(
                title=card.get("title", ""),
                value=card.get("value", ""),
                subtitle=card.get("subtitle", ""),
                delta=card.get("delta"),
                delta_color=card.get("delta_color", "normal"),
                help_text=card.get("help_text"),
            )
