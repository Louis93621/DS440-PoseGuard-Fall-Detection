"""Small presentation helpers shared by the offline and live review pages."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st


def safe(value):
    return escape(str(value if value is not None else "—"))


def header(live=False):
    st.set_page_config(
        page_title="PoseGuard · Analysis console · " + ("Live review" if live else "Offline analysis"),
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    css = (Path(__file__).parent / "assets/style.css").read_text(encoding="utf-8")
    site = Path(__file__).resolve().parents[1] / "site"
    for name, family, weight in (
        ("b612-400", "B612", "400"),
        ("b612-700", "B612", "700"),
        ("b612-mono-400", "B612 Mono", "400"),
        ("b612-mono-700", "B612 Mono", "700"),
        ("barlow-condensed", "Barlow Condensed", "600"),
    ):
        font = site / "fonts" / f"{name}.woff2"
        if font.is_file():
            data = b64encode(font.read_bytes()).decode("ascii")
            css += (
                f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{weight};"
                f"font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2')}}"
            )
    logo = site / "mark.svg"
    mark = ""
    if logo.is_file():
        # Inline the mark so its tones follow the panel tokens in either theme.
        mark = (
            logo.read_text(encoding="utf-8")
            .replace("<svg ", '<svg aria-hidden="true" width="30" height="29" ', 1)
            .replace('fill="#e8e6e1"', 'style="fill:var(--pg-ink)"')
            .replace('fill="#8f9aa3"', 'style="fill:var(--pg-steel)"')
            .replace('fill="#111315"', 'style="fill:var(--pg-panel)"')
        )
    # Style-only HTML is applied without taking a row in the layout.
    st.html(f"<style>{css}</style>")
    with st.container(key="masthead"):
        brand, switch = st.columns([4, 1], vertical_alignment="center")
        with brand:
            st.markdown(
                f'<div class="pg-brand">{mark}PoseGuard<span>Analysis console</span></div>',
                unsafe_allow_html=True,
            )
        with switch:
            st.page_link(
                "app.py" if live else "pages/2_Live_Backend.py",
                label="Offline analysis" if live else "Live review",
                icon=":material/analytics:" if live else ":material/monitor_heart:",
            )


def title(name, status, tone, facts):
    st.html(
        f'<div class="pg-title"><div class="pg-heading"><h1>{safe(name)}</h1>'
        f'<span class="pg-status {tone}">{safe(status)}</span></div>'
        f"{readouts(facts, 'pg-meta')}</div>"
    )


def section(name, detail=""):
    st.html(
        f'<div class="pg-section"><h2>{safe(name)}</h2><small>{safe(detail)}</small></div>'
    )


def readouts(items, style=""):
    cells = "".join(
        f"<div><dt>{safe(label)}</dt><dd>{safe(value)}</dd></div>"
        for label, value in items
    )
    return f'<dl class="pg-readouts {style}">{cells}</dl>'


def facts(items):
    rows = "".join(
        f"<div><dt>{safe(label)}</dt><dd>{safe(value)}</dd></div>"
        for label, value in items
    )
    st.html(f'<dl class="pg-facts">{rows}</dl>')


def notice(label, detail, tone=""):
    st.html(
        f'<div class="pg-notice {tone}"><strong>{safe(label)}</strong>{safe(detail)}</div>'
    )


def footer():
    st.html(
        '<div class="pg-footer">Research prototype <span>·</span> Review all alerts. '
        "A missed alert cannot establish safety.</div>"
    )
