"""Streamlit web application for SmartFlow — City Traffic Flow Solver."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.export import build_full_report_csv, build_road_flows_csv
from src.models import Junction, Road, TrafficNetwork, ValidationError
from src.solver import SolutionType, SolveResult, solve_traffic_network

st.set_page_config(
    page_title="SmartFlow | City Traffic Flow Solver",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="expanded",
)


THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "scheme": "dark",
        "bg": "#000000",
        "nav": "#080808",
        "sidebar": "#080808",
        "card": "#111111",
        "card_elevated": "#141414",
        "input": "#171717",
        "hover": "#242424",
        "border": "#292929",
        "border_strong": "#3D3D3D",
        "text": "#FFFFFF",
        "secondary": "#A3A3A3",
        "muted": "#737373",
        "primary_bg": "#FFFFFF",
        "primary_text": "#000000",
        "primary_hover": "#E5E5E5",
        "secondary_bg": "#171717",
        "secondary_text": "#FFFFFF",
        "secondary_hover": "#262626",
        "disabled_bg": "#111111",
        "disabled_text": "#737373",
        "disabled_border": "#242424",
        "grid_alt": "#161616",
        "grid_accent": "rgba(255, 255, 255, 0.12)",
        "success": "#22C55E",
        "warning": "#F59E0B",
        "error": "#EF4444",
        "info": "#A3A3A3",
        "badge_bg": "#FFFFFF",
        "badge_text": "#000000",
    },
    "light": {
        "scheme": "light",
        "bg": "#FFFFFF",
        "nav": "#FFFFFF",
        "sidebar": "#F6F6F6",
        "card": "#F6F6F6",
        "card_elevated": "#FAFAFA",
        "input": "#FFFFFF",
        "hover": "#EAEAEA",
        "border": "#E2E2E2",
        "border_strong": "#CCCCCC",
        "text": "#000000",
        "secondary": "#545454",
        "muted": "#757575",
        "primary_bg": "#000000",
        "primary_text": "#FFFFFF",
        "primary_hover": "#262626",
        "secondary_bg": "#EEEEEE",
        "secondary_text": "#000000",
        "secondary_hover": "#E2E2E2",
        "disabled_bg": "#F3F3F3",
        "disabled_text": "#8C8C8C",
        "disabled_border": "#E5E5E5",
        "grid_alt": "#FAFAFA",
        "grid_accent": "rgba(0, 0, 0, 0.08)",
        "success": "#16A34A",
        "warning": "#D97706",
        "error": "#DC2626",
        "info": "#000000",
        "badge_bg": "#000000",
        "badge_text": "#FFFFFF",
    },
}


PRESET_NETWORKS: dict[str, dict] = {
    "Custom / Empty": {
        "junctions": [],
        "roads": [],
    },
    "Unique Solution (3-Junction Line)": {
        "junctions": [
            {"name": "A", "incoming": 150.0, "outgoing": 50.0},
            {"name": "B", "incoming": 20.0, "outgoing": 40.0},
            {"name": "C", "incoming": 0.0, "outgoing": 80.0},
        ],
        "roads": [
            {"name": "x1", "from_junction": "A", "to_junction": "B"},
            {"name": "x2", "from_junction": "B", "to_junction": "C"},
        ],
    },
    "Multiple Solutions (4-Junction Loop)": {
        "junctions": [
            {"name": "A", "incoming": 400.0, "outgoing": 0.0},
            {"name": "B", "incoming": 200.0, "outgoing": 300.0},
            {"name": "C", "incoming": 0.0, "outgoing": 500.0},
            {"name": "D", "incoming": 200.0, "outgoing": 0.0},
        ],
        "roads": [
            {"name": "x1", "from_junction": "A", "to_junction": "B"},
            {"name": "x2", "from_junction": "B", "to_junction": "C"},
            {"name": "x3", "from_junction": "D", "to_junction": "C"},
            {"name": "x4", "from_junction": "A", "to_junction": "D"},
        ],
    },
    "No Solution (Inconsistent Flows)": {
        "junctions": [
            {"name": "A", "incoming": 20.0, "outgoing": 0.0},
            {"name": "B", "incoming": 0.0, "outgoing": 10.0},
        ],
        "roads": [
            {"name": "x", "from_junction": "A", "to_junction": "B"},
        ],
    },
    "Physically Invalid (Negative Flow)": {
        "junctions": [
            {"name": "A", "incoming": 0.0, "outgoing": 5.0},
            {"name": "B", "incoming": 5.0, "outgoing": 0.0},
        ],
        "roads": [
            {"name": "x", "from_junction": "A", "to_junction": "B"},
        ],
    },
}


def _init_session_state() -> None:
    """Initialize session state with a default solvable example and theme."""
    if "theme" not in st.session_state:
        st.session_state.theme = "dark"
    if "junctions" not in st.session_state:
        default = PRESET_NETWORKS["Unique Solution (3-Junction Line)"]
        st.session_state.junctions = [dict(j) for j in default["junctions"]]
        st.session_state.roads = [dict(r) for r in default["roads"]]
    if "solve_result" not in st.session_state:
        st.session_state.solve_result = None
    if "solved_network" not in st.session_state:
        st.session_state.solved_network = None
    if "solve_error" not in st.session_state:
        st.session_state.solve_error = None


def _inject_theme_css(mode: str) -> None:
    """Inject Uber-inspired monochrome dark or light CSS across all Streamlit components."""
    t = THEMES[mode]
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {t['scheme']} !important;
            --sf-bg: {t['bg']};
            --sf-nav: {t['nav']};
            --sf-sidebar: {t['sidebar']};
            --sf-card: {t['card']};
            --sf-input: {t['input']};
            --sf-hover: {t['hover']};
            --sf-border: {t['border']};
            --sf-text: {t['text']};
            --sf-secondary: {t['secondary']};
            --sf-muted: {t['muted']};
        }}

        /* Canvas & global typography */
        html,
        body,
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {{
            color-scheme: {t['scheme']} !important;
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {t['bg']} !important;
            border-bottom: 1px solid {t['border']} !important;
            height: 3.25rem !important;
        }}

        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] span,
        [data-testid="stToolbar"] svg,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] button,
        [data-testid="collapsedControl"] svg {{
            color: {t['text']} !important;
            fill: {t['text']} !important;
        }}

        [data-testid="stDecoration"] {{
            display: none !important;
        }}

        .block-container {{
            max-width: 1360px;
            padding-top: 4.25rem !important;
            padding-bottom: 4rem !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {{
            background-color: {t['sidebar']} !important;
            color: {t['text']} !important;
        }}

        section[data-testid="stSidebar"] {{
            border-right: 1px solid {t['border']} !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {{
            color: {t['text']} !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
        }}

        section[data-testid="stSidebar"] hr {{
            border-color: {t['border']} !important;
        }}

        /* Headings & labels (scoped so buttons keep their own colors) */
        h1, h2, h3, h4, h5,
        [data-testid="stHeadingWithActionElements"] h1,
        [data-testid="stHeadingWithActionElements"] h2,
        [data-testid="stHeadingWithActionElements"] h3,
        [data-testid="stHeadingWithActionElements"] h4 {{
            color: {t['text']} !important;
            letter-spacing: -0.025em;
            font-weight: 600 !important;
        }}

        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {{
            color: {t['text']} !important;
            font-weight: 500 !important;
            font-size: 0.86rem !important;
        }}

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {{
            color: {t['text']};
        }}

        [data-testid="stCaptionContainer"] p,
        [data-testid="stHelp"] {{
            color: {t['muted']} !important;
            font-size: 0.78rem !important;
        }}

        /* Top Web-App Navigation Bar */
        .sf-navbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.85rem 1.15rem;
            background-color: {t['nav']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            margin-bottom: 1.5rem;
        }}

        .sf-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        .sf-logo {{
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background-color: {t['badge_bg']};
            color: {t['badge_text']} !important;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 0.85rem;
            letter-spacing: -0.04em;
        }}

        .sf-brand-name {{
            color: {t['text']} !important;
            font-weight: 700;
            font-size: 1.05rem;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}

        .sf-brand-sub {{
            color: {t['muted']} !important;
            font-size: 0.75rem;
            line-height: 1.2;
        }}

        .sf-nav-links {{
            display: flex;
            align-items: center;
            gap: 0.35rem;
            flex-wrap: wrap;
        }}

        .sf-nav-link {{
            color: {t['secondary']} !important;
            text-decoration: none !important;
            font-size: 0.84rem;
            font-weight: 500;
            padding: 0.42rem 0.8rem;
            border-radius: 999px;
            border: 1px solid transparent;
            transition: background-color 120ms ease, color 120ms ease;
        }}

        .sf-nav-link:hover {{
            color: {t['text']} !important;
            background-color: {t['hover']};
        }}

        .sf-nav-pill {{
            color: {t['text']} !important;
            background-color: {t['card']};
            border: 1px solid {t['border']};
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }}

        /* Hero & Section Headers */
        .sf-hero {{
            padding: 0.25rem 0 1.25rem 0;
            border-bottom: 1px solid {t['border']};
            margin-bottom: 1.25rem;
        }}

        .sf-eyebrow {{
            color: {t['muted']} !important;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }}

        .sf-title {{
            color: {t['text']} !important;
            font-size: clamp(2rem, 4vw, 3rem);
            font-weight: 700;
            letter-spacing: -0.045em;
            line-height: 1.05;
            margin: 0;
        }}

        .sf-subtitle {{
            color: {t['secondary']} !important;
            font-size: 0.98rem;
            line-height: 1.6;
            max-width: 780px;
            margin-top: 0.6rem;
        }}

        .sf-section-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.65rem;
        }}

        .sf-section-title {{
            color: {t['text']} !important;
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}

        .sf-step-tag {{
            color: {t['muted']} !important;
            background-color: {t['card']};
            border: 1px solid {t['border']};
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
        }}

        /* Telemetry KPI Cards */
        .sf-kpi-card {{
            background-color: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.5rem;
        }}

        .sf-kpi-label {{
            color: {t['muted']} !important;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.25rem;
        }}

        .sf-kpi-value {{
            color: {t['text']} !important;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.15;
        }}

        .sf-kpi-note {{
            color: {t['secondary']} !important;
            font-size: 0.76rem;
            margin-top: 0.2rem;
        }}

        /* Forms & containers */
        [data-testid="stForm"] {{
            background-color: {t['card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            padding: 1.2rem 1.2rem 1rem !important;
        }}

        [data-testid="stForm"] > div {{
            background-color: transparent !important;
        }}

        /* Text & number inputs */
        [data-baseweb="input"],
        [data-baseweb="base-input"] {{
            background-color: {t['input']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
            color: {t['text']} !important;
        }}

        [data-baseweb="input"]:focus-within,
        [data-baseweb="base-input"]:focus-within {{
            border-color: {t['text']} !important;
            box-shadow: 0 0 0 1px {t['text']} !important;
        }}

        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        textarea {{
            background-color: {t['input']} !important;
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            caret-color: {t['text']} !important;
        }}

        input::placeholder,
        textarea::placeholder {{
            color: {t['muted']} !important;
            -webkit-text-fill-color: {t['muted']} !important;
            opacity: 1 !important;
        }}

        /* Number input steppers */
        [data-testid="stNumberInput"] button {{
            background-color: {t['secondary_bg']} !important;
            color: {t['text']} !important;
            border-color: {t['border']} !important;
        }}

        [data-testid="stNumberInput"] button:hover:not(:disabled) {{
            background-color: {t['hover']} !important;
        }}

        [data-testid="stNumberInput"] button svg {{
            fill: {t['text']} !important;
        }}

        /* Selectboxes & dropdown portals */
        [data-baseweb="select"] > div {{
            background-color: {t['input']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
            color: {t['text']} !important;
        }}

        [data-baseweb="select"] > div[aria-disabled="true"] {{
            background-color: {t['disabled_bg']} !important;
            border-color: {t['disabled_border']} !important;
        }}

        [data-baseweb="select"] > div[aria-disabled="true"] * {{
            color: {t['disabled_text']} !important;
            -webkit-text-fill-color: {t['disabled_text']} !important;
        }}

        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input {{
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
        }}

        [data-baseweb="select"] svg {{
            fill: {t['secondary']} !important;
        }}

        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="menu"],
        [role="listbox"] {{
            background-color: {t['card_elevated']} !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 10px !important;
            color: {t['text']} !important;
        }}

        [role="option"] {{
            background-color: {t['card_elevated']} !important;
            color: {t['text']} !important;
        }}

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {{
            background-color: {t['hover']} !important;
            color: {t['text']} !important;
        }}

        /* Uber-style Primary Buttons */
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"],
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background-color: {t['primary_bg']} !important;
            color: {t['primary_text']} !important;
            border: 1px solid {t['primary_bg']} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            min-height: 2.9rem !important;
            letter-spacing: -0.01em !important;
            transition: background-color 120ms ease, transform 80ms ease;
        }}

        button[data-testid="stBaseButton-primary"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] *,
        .stButton > button[kind="primary"] *,
        .stFormSubmitButton > button[kind="primary"] * {{
            color: {t['primary_text']} !important;
            -webkit-text-fill-color: {t['primary_text']} !important;
        }}

        button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover:not(:disabled),
        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stFormSubmitButton > button[kind="primary"]:hover:not(:disabled) {{
            background-color: {t['primary_hover']} !important;
            border-color: {t['primary_hover']} !important;
        }}

        /* Uber-style Secondary & Form Submit Buttons */
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        [data-testid="stFormSubmitButton"] > button,
        .stButton > button:not([kind="primary"]) {{
            background-color: {t['secondary_bg']} !important;
            color: {t['secondary_text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            min-height: 2.65rem !important;
            transition: background-color 120ms ease, border-color 120ms ease;
        }}

        button[data-testid="stBaseButton-secondary"] *,
        button[data-testid="stBaseButton-secondaryFormSubmit"] *,
        [data-testid="stFormSubmitButton"] > button *,
        .stButton > button:not([kind="primary"]) * {{
            color: {t['secondary_text']} !important;
            -webkit-text-fill-color: {t['secondary_text']} !important;
        }}

        button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover:not(:disabled),
        [data-testid="stFormSubmitButton"] > button:hover:not(:disabled),
        .stButton > button:not([kind="primary"]):hover:not(:disabled) {{
            background-color: {t['secondary_hover']} !important;
            border-color: {t['border_strong']} !important;
        }}

        /* Disabled Buttons */
        button[data-testid^="stBaseButton-"]:disabled,
        [data-testid="stFormSubmitButton"] > button:disabled,
        .stButton > button:disabled {{
            background-color: {t['disabled_bg']} !important;
            border-color: {t['disabled_border']} !important;
            color: {t['disabled_text']} !important;
            opacity: 1 !important;
            cursor: not-allowed !important;
        }}

        button[data-testid^="stBaseButton-"]:disabled *,
        [data-testid="stFormSubmitButton"] > button:disabled *,
        .stButton > button:disabled * {{
            color: {t['disabled_text']} !important;
            -webkit-text-fill-color: {t['disabled_text']} !important;
        }}

        /* CSV Download Buttons: white background, black text, subtle rounded corners */
        [data-testid="stDownloadButton"] button:not(:disabled),
        [data-testid="stDownloadButton"] button[data-testid^="stBaseButton-"]:not(:disabled) {{
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            min-height: 2.8rem !important;
            transition: background-color 120ms ease, border-color 120ms ease;
        }}

        [data-testid="stDownloadButton"] button:not(:disabled) *,
        [data-testid="stDownloadButton"] button[data-testid^="stBaseButton-"]:not(:disabled) * {{
            color: #000000 !important;
            fill: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
        }}

        [data-testid="stDownloadButton"] button:hover:not(:disabled),
        [data-testid="stDownloadButton"] button[data-testid^="stBaseButton-"]:hover:not(:disabled) {{
            background-color: #E5E5E5 !important;
            border-color: #A3A3A3 !important;
        }}

        [data-testid="stDownloadButton"] button:disabled,
        [data-testid="stDownloadButton"] button[data-testid^="stBaseButton-"]:disabled {{
            background-color: {t['disabled_bg']} !important;
            border-color: {t['disabled_border']} !important;
            color: {t['disabled_text']} !important;
            border-radius: 8px !important;
            min-height: 2.8rem !important;
        }}

        [data-testid="stDownloadButton"] button:disabled *,
        [data-testid="stDownloadButton"] button[data-testid^="stBaseButton-"]:disabled * {{
            color: {t['disabled_text']} !important;
            fill: {t['disabled_text']} !important;
            -webkit-text-fill-color: {t['disabled_text']} !important;
        }}

        /* Dataframes & Tables */
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {{
            color-scheme: {t['scheme']} !important;
            background-color: {t['card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            overflow: hidden;
            --gdg-bg-cell: {t['input']};
            --gdg-bg-cell-medium: {t['grid_alt']};
            --gdg-bg-header: {t['card']};
            --gdg-bg-header-hovered: {t['hover']};
            --gdg-bg-header-has-focus: {t['hover']};
            --gdg-text-dark: {t['text']};
            --gdg-text-medium: {t['secondary']};
            --gdg-text-light: {t['muted']};
            --gdg-text-header: {t['text']};
            --gdg-text-header-selected: {t['text']};
            --gdg-text-group-header: {t['secondary']};
            --gdg-border-color: {t['border']};
            --gdg-accent-color: {t['text']};
            --gdg-accent-light: {t['grid_accent']};
        }}

        /* Alerts */
        [data-testid="stAlert"] {{
            background-color: {t['card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            color: {t['text']} !important;
        }}

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] li {{
            color: {t['text']} !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
            border-left: 4px solid {t['success']} !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
            border-left: 4px solid {t['warning']} !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
            border-left: 4px solid {t['error']} !important;
        }}

        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{
            border-left: 4px solid {t['info']} !important;
        }}

        /* Code & Dividers */
        code,
        pre,
        [data-testid="stCode"] {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            background-color: {t['card']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 6px !important;
        }}

        hr {{
            border-color: {t['border']} !important;
        }}

        /* Responsive adjustments */
        @media (max-width: 900px) {{
            .sf-navbar {{
                flex-direction: column;
                align-items: flex-start;
            }}
            .block-container {{
                padding: 1rem 0.9rem 3rem !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_preset(preset_name: str) -> None:
    """Replace current junctions and roads with the chosen preset."""
    preset = PRESET_NETWORKS[preset_name]
    st.session_state.junctions = [dict(j) for j in preset["junctions"]]
    st.session_state.roads = [dict(r) for r in preset["roads"]]
    st.session_state.solve_result = None
    st.session_state.solved_network = None
    st.session_state.solve_error = None


def _network_matches_session(network: TrafficNetwork | None) -> bool:
    """Return True if the solved network matches the current session junctions and roads."""
    if network is None:
        return False
    current_junctions = [
        (j["name"], float(j["incoming"]), float(j["outgoing"]))
        for j in st.session_state.junctions
    ]
    solved_junctions = [
        (j.name, j.incoming, j.outgoing) for j in network.junctions
    ]
    current_roads = [
        (r["name"], r["from_junction"], r["to_junction"])
        for r in st.session_state.roads
    ]
    solved_roads = [
        (r.name, r.from_junction, r.to_junction) for r in network.roads
    ]
    return current_junctions == solved_junctions and current_roads == solved_roads


def _format_value(val: float) -> str:
    """Format numeric outputs cleanly for display."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.2f}"


def _render_navbar() -> None:
    """Render a clean, minimal top bar without logos, buttons, or nav links."""
    st.markdown(
        """
        <div class="sf-navbar">
            <div class="sf-brand">
                <div>
                    <div class="sf-brand-name">SmartFlow</div>
                    <div class="sf-brand-sub">City Traffic Flow Solver</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_strip() -> None:
    """Display summary telemetry cards for the active network."""
    junctions = st.session_state.junctions
    roads = st.session_state.roads
    total_in = sum(j["incoming"] for j in junctions)
    total_out = sum(j["outgoing"] for j in junctions)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="sf-kpi-card">
                <div class="sf-kpi-label">Junctions</div>
                <div class="sf-kpi-value">{len(junctions)}</div>
                <div class="sf-kpi-note">Conservation equations</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="sf-kpi-card">
                <div class="sf-kpi-label">Unknown Roads</div>
                <div class="sf-kpi-value">{len(roads)}</div>
                <div class="sf-kpi-note">Directed road variables</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="sf-kpi-card">
                <div class="sf-kpi-label">Known Inflow</div>
                <div class="sf-kpi-value">{_format_value(total_in)}</div>
                <div class="sf-kpi-note">Vehicles entering network</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="sf-kpi-card">
                <div class="sf-kpi-label">Known Outflow</div>
                <div class="sf-kpi-value">{_format_value(total_out)}</div>
                <div class="sf-kpi-note">Vehicles leaving network</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_solution_status(result: SolveResult) -> None:
    """Display solution classification and physical feasibility banners."""
    rank_info = (
        f"rank(A) = {result.rank_A}, "
        f"rank([A | B]) = {result.rank_augmented}, "
        f"unknown roads = {result.num_unknowns}"
    )

    if result.solution_type == SolutionType.UNIQUE:
        if result.is_physically_valid:
            st.success(
                f"**Solution Status: Unique Solution (Physically Valid)** — {rank_info}"
            )
        else:
            st.warning(
                f"**Solution Status: Unique Mathematical Solution — No Physically Valid Solution** "
                f"({rank_info}). {result.summary}"
            )

    elif result.solution_type == SolutionType.NO_SOLUTION:
        st.error(
            f"**Solution Status: No Solution (Inconsistent System)** — {rank_info}"
        )
        if result.contradiction_details:
            st.markdown("**Why the equations contradict each other:**")
            for detail in result.contradiction_details:
                st.markdown(f"- {detail}")

    else:
        if result.is_physically_valid:
            st.info(
                f"**Solution Status: Multiple Solutions (Physically Valid Nonnegative Flows Exist)** "
                f"— {rank_info}"
            )
        else:
            st.error(
                f"**Solution Status: Multiple Mathematical Solutions — No Physically Valid Solution** "
                f"({rank_info}). {result.summary}"
            )

        if result.free_variables:
            st.markdown(f"**Free variable(s):** `{', '.join(result.free_variables)}`")

        if result.free_variable_bounds is not None:
            bounds = result.free_variable_bounds
            upper = (
                "∞"
                if bounds.max_value == float("inf")
                else _format_value(bounds.max_value)
            )
            st.markdown(
                f"**Nonnegative feasibility range:** "
                f"`{_format_value(bounds.min_value)} ≤ {bounds.variable_name} ≤ {upper}`"
            )

        if result.parametric_expressions:
            st.markdown("**Parametric expressions:**")
            param_df = pd.DataFrame(
                [
                    {"Road": road_name, "Expression": expr}
                    for road_name, expr in result.parametric_expressions.items()
                ]
            )
            st.dataframe(param_df, use_container_width=True, hide_index=True)


def _render_results(
    result: SolveResult, network: TrafficNetwork, roads_data: list[dict]
) -> None:
    """Render solution status, road flows, verification, CSV exports, equations, and AX = B matrices."""
    st.markdown('<div id="results"></div>', unsafe_allow_html=True)
    st.divider()
    st.markdown(
        '<div class="sf-section-head">'
        '<div class="sf-section-title">Solver Output &amp; Diagnostics</div>'
        '<div class="sf-step-tag">03 / ANALYSIS</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    _render_solution_status(result)

    flow_col, ver_col = st.columns(2, gap="large")

    with flow_col:
        st.markdown("#### Road-Wise Traffic Flows")
        if result.flows is None:
            st.warning("No physically valid nonnegative road flows can be assigned.")
        else:
            direction_map = {
                r["name"]: f"{r['from_junction']} → {r['to_junction']}"
                for r in roads_data
            }
            flow_rows = [
                {
                    "Road": road_name,
                    "Direction": direction_map.get(road_name, ""),
                    "Flow (vehicles)": _format_value(flow_val),
                    "Physical Check": "Valid (>= 0)" if flow_val >= 0 else "Invalid (< 0)",
                }
                for road_name, flow_val in result.flows.items()
            ]
            st.dataframe(
                pd.DataFrame(flow_rows),
                use_container_width=True,
                hide_index=True,
            )
            if result.solution_type == SolutionType.MULTIPLE_SOLUTIONS:
                st.caption(
                    "Note: Displayed flows are one representative nonnegative solution (not the only solution)."
                )

    with ver_col:
        st.markdown('<div id="verification"></div>', unsafe_allow_html=True)
        st.markdown("#### Equation Verification")
        if not result.verifications:
            st.info(
                "Verification is unavailable because no balanced flow assignment exists."
            )
        else:
            ver_rows = [
                {
                    "Junction": v.junction_name,
                    "Total Entering": _format_value(v.total_entering),
                    "Total Leaving": _format_value(v.total_leaving),
                    "Difference": _format_value(v.difference),
                    "Balanced": "Yes" if v.is_balanced else "No",
                }
                for v in result.verifications
            ]
            st.dataframe(
                pd.DataFrame(ver_rows),
                use_container_width=True,
                hide_index=True,
            )
            if result.all_verified:
                st.caption(
                    f"All original junction equations verified "
                    f"(max residual: {result.max_residual:.2e})."
                )

    # --- CSV Export Buttons (below Flows & Verification, before Equations & Matrix AX = B) ---
    road_flows_available = result.flows is not None
    road_flows_csv = (
        build_road_flows_csv(network, result).encode("utf-8")
        if road_flows_available
        else b""
    )
    full_report_csv = build_full_report_csv(network, result).encode("utf-8")

    dl_col1, dl_col2 = st.columns(2, gap="large")
    with dl_col1:
        st.download_button(
            label="Download Road Flows (CSV)",
            data=road_flows_csv,
            file_name="smartflow_road_flows.csv",
            mime="text/csv",
            icon=":material/download:",
            disabled=not road_flows_available,
            use_container_width=True,
            key="download_road_flows_csv",
        )
        if not road_flows_available:
            disabled_msg = (
                "Road Flows CSV is disabled because no solution exists for this network."
                if result.solution_type == SolutionType.NO_SOLUTION
                else "Road Flows CSV is disabled because no physically valid nonnegative flow assignment exists."
            )
            st.caption(disabled_msg)
    with dl_col2:
        st.download_button(
            label="Download Full Report (CSV)",
            data=full_report_csv,
            file_name="smartflow_full_report.csv",
            mime="text/csv",
            icon=":material/download:",
            use_container_width=True,
            key="download_full_report_csv",
        )

    st.markdown('<div id="equations"></div>', unsafe_allow_html=True)
    eq_col, mat_col = st.columns(2, gap="large")

    with eq_col:
        st.markdown("#### Generated Mathematical Equations")
        eq_rows = [
            {
                "Junction": eq.junction_name,
                "Conservation (In = Out)": eq.balance_equation,
                "Standard Form (AX = B)": eq.standard_equation,
            }
            for eq in result.system.equations
        ]
        st.dataframe(
            pd.DataFrame(eq_rows),
            use_container_width=True,
            hide_index=True,
        )

    with mat_col:
        st.markdown("#### Matrix Form AX = B")
        a_df = pd.DataFrame(
            result.system.A,
            index=list(result.system.junction_names),
            columns=list(result.system.variable_names),
        )
        b_df = pd.DataFrame(
            {"B (In - Out)": result.system.B},
            index=list(result.system.junction_names),
        )
        sub_a, sub_b = st.columns([3, 1])
        with sub_a:
            st.caption("Coefficient Matrix A")
            st.dataframe(a_df, use_container_width=True)
        with sub_b:
            st.caption("Result Vector B")
            st.dataframe(b_df, use_container_width=True)


def main() -> None:
    """Render the SmartFlow City Traffic Flow Solver web application."""
    _init_session_state()
    _inject_theme_css(st.session_state.theme)

    with st.sidebar:
        st.markdown(
            '<div class="sf-eyebrow">SmartFlow / Studio</div>'
            '<div style="font-size:1.25rem;font-weight:700;letter-spacing:-0.03em;'
            'margin:0.15rem 0 0.9rem;">Network Presets</div>',
            unsafe_allow_html=True,
        )
        st.caption("LOAD A TEST SCENARIO")
        selected_preset = st.selectbox(
            "Load a sample network",
            options=list(PRESET_NETWORKS.keys()),
            index=1,
        )
        if st.button("Load Selected Network", use_container_width=True):
            _load_preset(selected_preset)
            st.rerun()

        if st.button("Clear All", use_container_width=True):
            _load_preset("Custom / Empty")
            st.rerun()

        st.divider()
        st.caption("APPEARANCE")
        is_dark = st.session_state.theme == "dark"
        toggle_label = "Switch to Light Mode" if is_dark else "Switch to Dark Mode"
        if st.button(toggle_label, key="theme_toggle_btn", use_container_width=True):
            st.session_state.theme = "light" if is_dark else "dark"
            st.rerun()

        st.divider()
        st.caption("CONSERVATION LAW")
        st.markdown(
            "At every junction, **vehicles entering = vehicles leaving**. "
            "Unknown outgoing roads take coefficient `+1`, unknown incoming roads `-1`, "
            "and `B = known incoming - known outgoing`."
        )

    _render_navbar()

    st.markdown(
        """
        <div class="sf-hero">
            <div class="sf-eyebrow">City Traffic Flow Solver</div>
            <div class="sf-title">Understand every intersection.</div>
            <div class="sf-subtitle">
                Model directed road networks, solve conservation equations in matrix form
                <code>AX = B</code>, check nonnegative physical flows, and verify every junction.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_kpi_strip()

    st.markdown('<div id="builder"></div>', unsafe_allow_html=True)
    left_col, right_col = st.columns(2, gap="large")

    # --- Section 1: Junctions ---
    with left_col:
        st.markdown(
            '<div class="sf-section-head">'
            '<div class="sf-section-title">1. Junctions (Known Incoming &amp; Outgoing)</div>'
            '<div class="sf-step-tag">01 / NODES</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        with st.form("add_junction_form", clear_on_submit=True):
            j_name = st.text_input("Junction Name", placeholder="e.g., A")
            c1, c2 = st.columns(2)
            with c1:
                j_in = st.number_input(
                    "Known Incoming", min_value=0.0, value=0.0, step=10.0
                )
            with c2:
                j_out = st.number_input(
                    "Known Outgoing", min_value=0.0, value=0.0, step=10.0
                )
            add_j = st.form_submit_button("Add Junction", use_container_width=True)

        if add_j:
            try:
                new_j = Junction(name=j_name, incoming=j_in, outgoing=j_out)
                if any(j["name"] == new_j.name for j in st.session_state.junctions):
                    raise ValidationError(f"Duplicate junction name: '{new_j.name}'.")
                st.session_state.junctions.append(
                    {
                        "name": new_j.name,
                        "incoming": new_j.incoming,
                        "outgoing": new_j.outgoing,
                    }
                )
                st.session_state.solve_result = None
                st.session_state.solved_network = None
                st.session_state.solve_error = None
            except ValidationError as exc:
                st.error(str(exc))

        if st.session_state.junctions:
            j_df = pd.DataFrame(
                [
                    {
                        "Junction": j["name"],
                        "Known Incoming": _format_value(j["incoming"]),
                        "Known Outgoing": _format_value(j["outgoing"]),
                    }
                    for j in st.session_state.junctions
                ]
            )
            st.dataframe(j_df, use_container_width=True, hide_index=True)

            rem_j_col, btn_j_col = st.columns([3, 1])
            with rem_j_col:
                remove_j_name = st.selectbox(
                    "Remove junction",
                    options=[j["name"] for j in st.session_state.junctions],
                    label_visibility="collapsed",
                    key="remove_junction_select",
                )
            with btn_j_col:
                if st.button(
                    "Remove", key="remove_junction_btn", use_container_width=True
                ):
                    st.session_state.junctions = [
                        j
                        for j in st.session_state.junctions
                        if j["name"] != remove_j_name
                    ]
                    st.session_state.roads = [
                        r
                        for r in st.session_state.roads
                        if r["from_junction"] != remove_j_name
                        and r["to_junction"] != remove_j_name
                    ]
                    st.session_state.solve_result = None
                    st.session_state.solved_network = None
                    st.session_state.solve_error = None
                    st.rerun()
        else:
            st.info(
                "No junctions added yet. Add at least two junctions to connect roads."
            )

    # --- Section 2: Unknown Roads ---
    with right_col:
        st.markdown(
            '<div class="sf-section-head">'
            '<div class="sf-section-title">2. Unknown Roads (Directed Connections)</div>'
            '<div class="sf-step-tag">02 / EDGES</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        junction_names = [j["name"] for j in st.session_state.junctions]

        with st.form("add_road_form", clear_on_submit=True):
            r_name = st.text_input("Road Name", placeholder="e.g., x1")
            rc1, rc2 = st.columns(2)
            with rc1:
                src_j = st.selectbox(
                    "Source Junction",
                    options=(
                        junction_names
                        if junction_names
                        else ["(Add junctions first)"]
                    ),
                    disabled=not junction_names,
                )
            with rc2:
                dst_j = st.selectbox(
                    "Destination Junction",
                    options=(
                        junction_names
                        if junction_names
                        else ["(Add junctions first)"]
                    ),
                    index=1 if len(junction_names) > 1 else 0,
                    disabled=not junction_names,
                )
            add_r = st.form_submit_button(
                "Add Road",
                use_container_width=True,
                disabled=len(junction_names) < 2,
            )

        if add_r:
            try:
                new_r = Road(name=r_name, from_junction=src_j, to_junction=dst_j)
                if any(r["name"] == new_r.name for r in st.session_state.roads):
                    raise ValidationError(f"Duplicate road name: '{new_r.name}'.")
                st.session_state.roads.append(
                    {
                        "name": new_r.name,
                        "from_junction": new_r.from_junction,
                        "to_junction": new_r.to_junction,
                    }
                )
                st.session_state.solve_result = None
                st.session_state.solved_network = None
                st.session_state.solve_error = None
            except ValidationError as exc:
                st.error(str(exc))

        if st.session_state.roads:
            r_df = pd.DataFrame(
                [
                    {
                        "Road": r["name"],
                        "Source": r["from_junction"],
                        "Destination": r["to_junction"],
                    }
                    for r in st.session_state.roads
                ]
            )
            st.dataframe(r_df, use_container_width=True, hide_index=True)

            rem_r_col, btn_r_col = st.columns([3, 1])
            with rem_r_col:
                remove_r_name = st.selectbox(
                    "Remove road",
                    options=[r["name"] for r in st.session_state.roads],
                    label_visibility="collapsed",
                    key="remove_road_select",
                )
            with btn_r_col:
                if st.button(
                    "Remove", key="remove_road_btn", use_container_width=True
                ):
                    st.session_state.roads = [
                        r for r in st.session_state.roads if r["name"] != remove_r_name
                    ]
                    st.session_state.solve_result = None
                    st.session_state.solved_network = None
                    st.session_state.solve_error = None
                    st.rerun()
        else:
            st.info(
                "No roads added yet. Add at least one road connecting two junctions."
            )

    # --- Section 3: Solve Action Bar ---
    st.markdown('<div id="solve"></div>', unsafe_allow_html=True)
    st.divider()

    if st.button("Calculate Traffic Flow", type="primary", use_container_width=True):
        try:
            junctions = [
                Junction(j["name"], j["incoming"], j["outgoing"])
                for j in st.session_state.junctions
            ]
            roads = [
                Road(r["name"], r["from_junction"], r["to_junction"])
                for r in st.session_state.roads
            ]
            network = TrafficNetwork.create(junctions=junctions, roads=roads)
            st.session_state.solve_result = solve_traffic_network(network)
            st.session_state.solved_network = network
            st.session_state.solve_error = None
        except ValidationError as exc:
            st.session_state.solve_result = None
            st.session_state.solved_network = None
            st.session_state.solve_error = str(exc)

    if st.session_state.solve_error:
        st.error(f"Input Error: {st.session_state.solve_error}")

    if st.session_state.solve_result is not None and not _network_matches_session(
        st.session_state.solved_network
    ):
        st.session_state.solve_result = None
        st.session_state.solved_network = None

    if (
        st.session_state.solve_result is not None
        and st.session_state.solved_network is not None
    ):
        _render_results(
            st.session_state.solve_result,
            st.session_state.solved_network,
            st.session_state.roads,
        )


if __name__ == "__main__":
    main()
