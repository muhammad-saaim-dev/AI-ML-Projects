import html
import os
import time

from dotenv import load_dotenv

load_dotenv()  # Must be loaded before core/ imports

import streamlit as st
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain
from core.summarize import generate_title, summarize
from core.transcriber import is_hindi_or_urdu, transcribe_all, transcribe_video
from utils.audio_processor import process_input

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

st.set_page_config(
    page_title="VideoMind AI — Multimodal Video & Meeting Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

STEPS = [
    ("01", "Transcribe", "Audio & Speech-to-Text"),
    ("02", "Summarize", "Title & Executive Brief"),
    ("03", "Extract Insights", "Actions, Decisions & Qs"),
    ("04", "RAG Index", "Chroma Vector Store"),
]


def _init_session_state() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "pipeline_result" not in st.session_state:
        st.session_state.pipeline_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "step_states" not in st.session_state:
        st.session_state.step_states = [
            {"status": "idle", "elapsed": None} for _ in STEPS
        ]
    if "app_status" not in st.session_state:
        st.session_state.app_status = "ready"
    if "source_mode_radio" not in st.session_state:
        st.session_state.source_mode_radio = "YouTube URL"
    if "youtube_url_input" not in st.session_state:
        st.session_state.youtube_url_input = ""
    if "language_select" not in st.session_state:
        st.session_state.language_select = "auto"


def _build_theme_css(dark_mode: bool) -> str:
    if dark_mode:
        p = {
            "app_bg": "#0B1120",
            "sidebar_bg": "#111827",
            "card_bg": "#1E293B",
            "card_soft": "#0F172A",
            "input_bg": "#0F172A",
            "text_main": "#F8FAFC",
            "text_body": "#CBD5E1",
            "text_muted": "#94A3B8",
            "border": "#334155",
            "border_input": "#475569",
            "hero_bg": "linear-gradient(135deg, #1E1B4B 0%, #312E81 100%)",
            "step_active_bg": "#1E1B4B",
            "step_done_bg": "#064E3B",
            "step_done_text": "#6EE7B7",
            "hover_bg": "#334155",
            "badge_bg": "#312E81",
            "badge_text": "#E0E7FF",
            "badge_border": "#4F46E5",
        }
    else:
        p = {
            "app_bg": "#F8FAFC",
            "sidebar_bg": "#FFFFFF",
            "card_bg": "#FFFFFF",
            "card_soft": "#F8FAFC",
            "input_bg": "#FFFFFF",
            "text_main": "#0F172A",
            "text_body": "#334155",
            "text_muted": "#64748B",
            "border": "#E2E8F0",
            "border_input": "#CBD5E1",
            "hero_bg": "linear-gradient(135deg, #0F172A 0%, #1E293B 100%)",
            "step_active_bg": "#F5F3FF",
            "step_done_bg": "#ECFDF5",
            "step_done_text": "#047857",
            "hover_bg": "#EEF2FF",
            "badge_bg": "#EEF2FF",
            "badge_text": "#4338CA",
            "badge_border": "#C7D2FE",
        }

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: {p["app_bg"]} !important;
    color: {p["text_main"]} !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

/* Hide default Streamlit chrome & Deploy button while keeping sidebar toggle */
#MainMenu {{ visibility: hidden; }}
footer {{ visibility: hidden; }}
[data-testid="stDecoration"],
[data-testid="stAppDeployButton"] {{
    display: none !important;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
}}
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] button {{
    color: {p["text_main"]} !important;
}}

.block-container {{
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}}

/* Explicit contrast lock for all general Streamlit typography */
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stMarkdown,
.stMarkdown p,
.stMarkdown li,
.stMarkdown span,
.stMarkdown strong,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stRadio label,
.stRadio div[role="radiogroup"] p,
.stSelectbox label,
.stTextInput label,
.stFileUploader label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {{
    color: {p["text_main"]} !important;
}}

/* Sidebar Styling */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {{
    background-color: {p["sidebar_bg"]} !important;
    border-right: 1px solid {p["border"]} !important;
}}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    color: {p["text_main"]} !important;
}}

.sidebar-section-title {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: {p["text_main"]} !important;
    margin: 0.85rem 0 0.4rem 0 !important;
}}

.sidebar-brand {{
    background: {p["card_soft"]};
    border: 1px solid {p["border"]};
    border-left: 4px solid #4F46E5;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.85rem;
}}

.sidebar-brand-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 800;
    color: {p["text_main"]} !important;
    margin: 0;
}}

.sidebar-brand-sub {{
    font-size: 0.78rem;
    color: {p["text_body"]} !important;
    margin-top: 0.2rem;
}}

/* Inputs, Selectbox & File Uploader */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="input"] input,
[data-baseweb="base-input"],
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div {{
    background-color: {p["input_bg"]} !important;
    color: {p["text_main"]} !important;
    border-color: {p["border_input"]} !important;
    border-radius: 10px !important;
}}

[data-baseweb="select"] > div {{
    border: 1px solid {p["border_input"]} !important;
}}

.stTextInput input::placeholder,
[data-baseweb="input"] input::placeholder {{
    color: {p["text_muted"]} !important;
    opacity: 1 !important;
}}

[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] svg {{
    color: {p["text_main"]} !important;
    fill: {p["text_main"]} !important;
}}

[data-baseweb="popover"],
[role="listbox"],
[role="option"] {{
    background-color: {p["card_bg"]} !important;
    color: {p["text_main"]} !important;
}}

[role="option"]:hover {{
    background-color: {p["hover_bg"]} !important;
    color: {p["text_main"]} !important;
}}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{
    background-color: {p["input_bg"]} !important;
    border: 1.5px dashed {p["border_input"]} !important;
    border-radius: 10px !important;
    color: {p["text_main"]} !important;
}}

[data-testid="stFileUploader"] section *,
[data-testid="stFileUploaderDropzone"] * {{
    color: {p["text_body"]} !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: {p["card_bg"]} !important;
    color: {p["text_main"]} !important;
    border: 1px solid {p["border_input"]} !important;
}}

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] textarea {{
    background-color: {p["input_bg"]} !important;
    color: {p["text_main"]} !important;
    border-color: {p["border_input"]} !important;
}}

/* Primary Indigo Buttons */
div.stButton > button[kind="primary"],
div.stDownloadButton > button {{
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.62rem 1.1rem !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.28) !important;
    transition: transform 0.16s ease, box-shadow 0.16s ease !important;
}}

div.stButton > button[kind="primary"] *,
div.stDownloadButton > button * {{
    color: #FFFFFF !important;
}}

div.stButton > button[kind="primary"]:hover,
div.stDownloadButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.36) !important;
}}

/* Secondary & Quick Demo Preset Buttons */
div.stButton > button[kind="secondary"] {{
    background-color: {p["card_bg"]} !important;
    color: {p["text_main"]} !important;
    border: 1px solid {p["border_input"]} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    transition: all 0.16s ease !important;
}}

div.stButton > button[kind="secondary"] * {{
    color: {p["text_main"]} !important;
}}

div.stButton > button[kind="secondary"]:hover {{
    border-color: #4F46E5 !important;
    background-color: {p["hover_bg"]} !important;
    transform: translateY(-1px) !important;
}}

/* Hero Top Bar — High-specificity pure white text on dark gradient */
.stApp .hero-dark-bar {{
    background: {p["hero_bg"]} !important;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 1.2rem 1.6rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 1.15rem;
}}

.stApp .hero-dark-bar .hero-dark-title,
.stApp .hero-dark-bar h1 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}}

.stApp .hero-dark-bar .hero-dark-sub,
.stApp .hero-dark-bar p {{
    font-size: 0.86rem !important;
    color: #CBD5E1 !important;
    margin: 0.28rem 0 0 0 !important;
}}

.stApp .hero-dark-bar a {{
    display: none !important;
}}

.stApp .hero-dark-bar .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.4rem 0.95rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    white-space: nowrap;
}}

.stApp .hero-dark-bar .status-ready {{
    background: rgba(255, 255, 255, 0.14);
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.28);
}}

.stApp .hero-dark-bar .status-processing {{
    background: rgba(99, 102, 241, 0.35);
    color: #FFFFFF !important;
    border: 1px solid #818CF8;
}}

.stApp .hero-dark-bar .status-indexed {{
    background: rgba(16, 185, 129, 0.25);
    color: #A7F3D0 !important;
    border: 1px solid #10B981;
}}

/* 4-Step Live Pipeline Strip */
.stepper-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
}}

@media (max-width: 900px) {{
    .stepper-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.stApp .step-card {{
    background: {p["card_bg"]} !important;
    border: 1px solid {p["border"]};
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}}

.stApp .step-card.step-active {{
    border: 1.5px solid #4F46E5;
    background: {p["step_active_bg"]} !important;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.14);
}}

.stApp .step-card.step-done {{
    border: 1.5px solid #10B981;
    background: {p["step_done_bg"]} !important;
}}

.step-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.3rem;
}}

.stApp .step-num {{
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    color: {p["text_body"]} !important;
}}

.stApp .step-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.92rem;
    font-weight: 700;
    color: {p["text_main"]} !important;
}}

.stApp .step-sub {{
    font-size: 0.77rem;
    color: {p["text_muted"]} !important;
    margin-top: 0.15rem;
}}

.stApp .step-badge-done {{
    font-size: 0.74rem;
    font-weight: 700;
    color: {p["step_done_text"]} !important;
}}

.stApp .step-badge-active {{
    font-size: 0.74rem;
    font-weight: 700;
    color: #6366F1 !important;
}}

.stApp .step-badge-idle {{
    font-size: 0.74rem;
    font-weight: 600;
    color: {p["text_muted"]} !important;
}}

.spinner-dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #6366F1;
    margin-right: 4px;
    animation: pulse 1s infinite ease-in-out;
}}

@keyframes pulse {{
    0%, 100% {{ opacity: 0.35; transform: scale(0.85); }}
    50% {{ opacity: 1; transform: scale(1.15); }}
}}

/* Pre-analysis 3-Card Capabilities Grid */
.cap-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 0.5rem;
}}

@media (max-width: 900px) {{
    .cap-grid {{
        grid-template-columns: 1fr;
    }}
}}

.stApp .cap-card {{
    background: {p["card_bg"]} !important;
    border: 1px solid {p["border"]};
    border-top: 4px solid #4F46E5;
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}}

.stApp .cap-card-emerald {{ border-top-color: #10B981; }}
.stApp .cap-card-purple {{ border-top-color: #8B5CF6; }}

.cap-icon {{
    font-size: 1.5rem;
    margin-bottom: 0.5rem;
}}

.stApp .cap-card .cap-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: {p["text_main"]} !important;
    margin: 0 0 0.35rem 0;
}}

.stApp .cap-card .cap-desc {{
    font-size: 0.86rem;
    line-height: 1.55;
    color: {p["text_body"]} !important;
    margin: 0;
}}

/* Modern Pill Tabs */
div[data-baseweb="tab-list"] {{
    gap: 0.45rem;
    background: {p["card_bg"]} !important;
    padding: 0.42rem;
    border-radius: 12px;
    border: 1px solid {p["border"]};
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}}

button[data-baseweb="tab"] {{
    border-radius: 8px !important;
    padding: 0.46rem 0.9rem !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: {p["text_body"]} !important;
    background: transparent !important;
}}

button[data-baseweb="tab"] * {{
    color: {p["text_body"]} !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(79, 70, 229, 0.25);
}}

button[data-baseweb="tab"][aria-selected="true"] * {{
    color: #FFFFFF !important;
}}

div[data-baseweb="tab-highlight"] {{
    display: none;
}}

/* Insight & Title Cards */
.stApp .title-badge-card {{
    background: {p["card_bg"]} !important;
    border: 1px solid {p["border"]};
    border-left: 5px solid #4F46E5;
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin: 0.85rem 0;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}

.stApp .title-kicker {{
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6366F1 !important;
    margin-bottom: 0.2rem;
}}

.stApp .title-heading {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: {p["text_main"]} !important;
    margin: 0;
    line-height: 1.3;
}}

.stApp .card-header-strip {{
    background: {p["card_bg"]} !important;
    border: 1px solid {p["border"]};
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}}

.stApp .accent-blue {{ border-top: 4px solid #3B82F6; }}
.stApp .accent-emerald {{ border-top: 4px solid #10B981; }}
.stApp .accent-purple {{ border-top: 4px solid #8B5CF6; }}
.stApp .accent-amber {{ border-top: 4px solid #F59E0B; }}

.stApp .card-title-txt {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: {p["text_main"]} !important;
    margin: 0;
}}

/* Chat Bubbles */
.chat-row {{
    display: flex;
    margin-bottom: 0.8rem;
}}

.chat-row-user {{ justify-content: flex-end; }}
.chat-row-ai {{ justify-content: flex-start; }}

.chat-bubble {{
    max-width: 82%;
    padding: 0.8rem 1.05rem;
    border-radius: 14px;
    font-size: 0.9rem;
    line-height: 1.55;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}}

.stApp .chat-user {{
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    color: #FFFFFF !important;
    border-bottom-right-radius: 4px;
}}

.stApp .chat-user * {{
    color: #FFFFFF !important;
}}

.stApp .chat-ai {{
    background: {p["card_bg"]} !important;
    color: {p["text_main"]} !important;
    border: 1px solid {p["border"]};
    border-bottom-left-radius: 4px;
}}

/* Transcript Viewer */
.stApp .transcript-box {{
    background: {p["card_bg"]} !important;
    border: 1px solid {p["border"]};
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    max-height: 460px;
    overflow-y: auto;
    font-size: 0.9rem;
    line-height: 1.7;
    color: {p["text_main"]} !important;
    white-space: pre-wrap;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}}

.stApp .metric-badge {{
    display: inline-block;
    background: {p["badge_bg"]};
    color: {p["badge_text"]} !important;
    border: 1px solid {p["badge_border"]};
    border-radius: 999px;
    padding: 0.28rem 0.78rem;
    font-size: 0.8rem;
    font-weight: 700;
}}
</style>
"""


def _set_demo_sample(url: str, language: str) -> None:
    st.session_state.source_mode_radio = "YouTube URL"
    st.session_state.youtube_url_input = url
    st.session_state.language_select = language


def _render_hero(status: str) -> str:
    if status == "processing":
        pill_cls, pill_txt = "status-processing", "⚡ Processing"
    elif status == "indexed":
        pill_cls, pill_txt = "status-indexed", "✅ Indexed"
    else:
        pill_cls, pill_txt = "status-ready", "● Ready"

    return f"""
    <div class="hero-dark-bar">
        <div>
            <h1 class="hero-dark-title">🎬 VideoMind AI — Multimodal Video &amp; Meeting Studio</h1>
            <p class="hero-dark-sub">Whisper + Gemini Transcription · Structured Intelligence · Semantic Vector RAG</p>
        </div>
        <div class="status-pill {pill_cls}">{html.escape(pill_txt)}</div>
    </div>
    """


def _render_stepper(step_states: list[dict]) -> str:
    cards = []
    for (num, title, sub), state in zip(STEPS, step_states):
        status = state["status"]
        elapsed = state["elapsed"]
        if status == "done":
            card_cls = "step-card step-done"
            badge = f'<span class="step-badge-done">✓ {elapsed:.1f}s</span>'
        elif status == "active":
            card_cls = "step-card step-active"
            badge = '<span class="step-badge-active"><span class="spinner-dot"></span>Running</span>'
        else:
            card_cls = "step-card"
            badge = '<span class="step-badge-idle">Pending</span>'

        cards.append(
            f'<div class="{card_cls}">'
            f'<div class="step-top"><span class="step-num">STEP {num}</span>{badge}</div>'
            f'<div class="step-title">{html.escape(title)}</div>'
            f'<div class="step-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    return f'<div class="stepper-grid">{"".join(cards)}</div>'


def _save_uploaded_file(uploaded_file) -> str:
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    dest_path = os.path.join(DOWNLOAD_DIR, uploaded_file.name)
    with open(dest_path, "wb") as fh:
        fh.write(uploaded_file.getbuffer())
    return dest_path


def _transcribe_source(source: str, is_url: bool, language: str) -> str:
    if is_url and (language == "auto" or is_hindi_or_urdu(language)):
        return transcribe_video(source, language=language)
    chunks = process_input(source)
    return transcribe_all(chunks, language=language)


def _handle_rag_query(prompt_text: str) -> None:
    rag_chain = st.session_state.pipeline_result["rag_chain"]
    st.session_state.chat_history.append({"role": "user", "content": prompt_text})
    answer = ask_question(rag_chain, prompt_text)
    st.session_state.chat_history.append({"role": "assistant", "content": answer})


_init_session_state()

# ── Left Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">🎬 VideoMind Studio</div>
            <div class="sidebar-brand-sub">Executive Video &amp; Meeting Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.toggle("🌙 Dark Mode", key="dark_mode")

    st.markdown('<div class="sidebar-section-title">1. Input Source</div>', unsafe_allow_html=True)
    source_mode = st.radio(
        "Source Type",
        options=["YouTube URL", "Upload Local File"],
        key="source_mode_radio",
        label_visibility="collapsed",
    )

    uploaded_file = None
    if source_mode == "YouTube URL":
        youtube_url = st.text_input(
            "YouTube Link",
            key="youtube_url_input",
            placeholder="https://www.youtube.com/watch?v=...",
        ).strip()
    else:
        youtube_url = ""
        uploaded_file = st.file_uploader(
            "Upload Audio / Video",
            type=["mp4", "mp3", "wav", "m4a"],
        )

    st.markdown('<div class="sidebar-section-title">2. Language Routing</div>', unsafe_allow_html=True)
    language = st.selectbox(
        "Transcription Language",
        options=["auto", "english", "urdu", "hindi", "hinglish"],
        key="language_select",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section-title">Quick Demo Samples</div>', unsafe_allow_html=True)
    st.button(
        "🎙️ Sample 1: Urdu Discussion (Gemini)",
        use_container_width=True,
        on_click=_set_demo_sample,
        args=("https://www.youtube.com/watch?v=F96BYcPhOyU", "auto"),
    )
    st.button(
        "🤖 Sample 2: AI Economy (English)",
        use_container_width=True,
        on_click=_set_demo_sample,
        args=("https://www.youtube.com/watch?v=_Q-e_nczWqM&t=223s", "english"),
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    analyze_clicked = st.button(
        "🚀 Analyze & Index Video",
        type="primary",
        use_container_width=True,
    )

# Inject selected Light/Dark theme CSS
st.markdown(_build_theme_css(st.session_state.dark_mode), unsafe_allow_html=True)

# ── Top Hero Bar & Live 4-Step Pipeline Strip ─────────────────────────────────
hero_placeholder = st.empty()
stepper_placeholder = st.empty()

hero_placeholder.markdown(_render_hero(st.session_state.app_status), unsafe_allow_html=True)
stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)

# ── Sequential Pipeline Execution ─────────────────────────────────────────────
if analyze_clicked:
    is_url = source_mode == "YouTube URL"
    if is_url and not youtube_url:
        st.warning("Please enter a valid YouTube URL or pick a Quick Demo Sample in the sidebar.")
    elif not is_url and uploaded_file is None:
        st.warning("Please upload a local file (mp4, mp3, wav, m4a).")
    else:
        st.session_state.app_status = "processing"
        st.session_state.step_states = [
            {"status": "idle", "elapsed": None} for _ in STEPS
        ]
        st.session_state.chat_history = []
        hero_placeholder.markdown(_render_hero("processing"), unsafe_allow_html=True)

        try:
            source_input = youtube_url if is_url else _save_uploaded_file(uploaded_file)

            # Step 1: Transcribe
            st.session_state.step_states[0]["status"] = "active"
            stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)
            t0 = time.perf_counter()
            transcript = _transcribe_source(source_input, is_url=is_url, language=language)
            st.session_state.step_states[0] = {"status": "done", "elapsed": time.perf_counter() - t0}

            # Step 2: Summarize
            st.session_state.step_states[1]["status"] = "active"
            stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)
            t1 = time.perf_counter()
            title = generate_title(transcript)
            summary = summarize(transcript)
            st.session_state.step_states[1] = {"status": "done", "elapsed": time.perf_counter() - t1}

            # Step 3: Extract Insights
            st.session_state.step_states[2]["status"] = "active"
            stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)
            t2 = time.perf_counter()
            action_items = extract_action_items(transcript)
            key_decisions = extract_key_decisions(transcript)
            open_questions = extract_questions(transcript)
            st.session_state.step_states[2] = {"status": "done", "elapsed": time.perf_counter() - t2}

            # Step 4: RAG Index
            st.session_state.step_states[3]["status"] = "active"
            stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)
            t3 = time.perf_counter()
            rag_chain = build_rag_chain(transcript)
            st.session_state.step_states[3] = {"status": "done", "elapsed": time.perf_counter() - t3}

            st.session_state.pipeline_result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": key_decisions,
                "open_questions": open_questions,
                "rag_chain": rag_chain,
                "source": source_input,
                "is_url": is_url,
            }
            st.session_state.app_status = "indexed"
            hero_placeholder.markdown(_render_hero("indexed"), unsafe_allow_html=True)
            stepper_placeholder.markdown(_render_stepper(st.session_state.step_states), unsafe_allow_html=True)
        except Exception as exc:
            st.session_state.app_status = "ready"
            hero_placeholder.markdown(_render_hero("ready"), unsafe_allow_html=True)
            st.error(f"Pipeline failed: {exc}")

# ── Main Workspace ────────────────────────────────────────────────────────────
result = st.session_state.pipeline_result

if result is None:
    st.markdown(
        """
        <div class="cap-grid">
            <div class="cap-card">
                <div class="cap-icon">🎙️</div>
                <h3 class="cap-title">Whisper + Gemini Multimodal STT</h3>
                <p class="cap-desc">Automatically routes Hindi &amp; Urdu videos to Gemini for fast Roman Urdu transcription, and runs Whisper on local or English audio.</p>
            </div>
            <div class="cap-card cap-card-emerald">
                <div class="cap-icon">🎯</div>
                <h3 class="cap-title">Structured Action &amp; Decision Extractor</h3>
                <p class="cap-desc">Extracts executive titles, concise bullet summaries, assigned action items, key decisions, and open follow-up questions.</p>
            </div>
            <div class="cap-card cap-card-purple">
                <div class="cap-icon">💬</div>
                <h3 class="cap-title">Semantic Vector RAG Chat</h3>
                <p class="cap-desc">Chunks and embeds the full transcript into ChromaDB so you can ask grounded questions with zero hallucinations.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    left_col, right_col = st.columns([4, 6], gap="large")

    # Left Column (40%): Video/Audio Player + Title Badge + Executive Summary
    with left_col:
        src = result.get("source", "")
        if src:
            ext = os.path.splitext(src)[1].lower()
            if result.get("is_url") or ext in {".mp4", ".mov", ".webm", ".mkv"}:
                st.video(src)
            else:
                st.audio(src)

        st.markdown(
            f"""
            <div class="title-badge-card">
                <div class="title-kicker">AI Generated Title</div>
                <h2 class="title-heading">{html.escape(result["title"])}</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="card-header-strip accent-blue"><div class="card-title-txt">📋 Executive Summary</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(result["summary"])

        report_md = (
            f"# {result['title']}\n\n"
            f"## Executive Summary\n\n{result['summary']}\n\n"
            f"## Action Items\n\n{result['action_items']}\n\n"
            f"## Key Decisions\n\n{result['key_decisions']}\n\n"
            f"## Open Questions\n\n{result['open_questions']}\n"
        )
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=report_md,
            file_name="videomind_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    # Right Column (60%): Chat (RAG), Action Items & Decisions, Full Transcript
    with right_col:
        tab_chat, tab_insights, tab_transcript = st.tabs(
            [
                "💬 Chat with Video (RAG)",
                "🎯 Action Items & Decisions",
                "📝 Full Transcript",
            ]
        )

        with tab_chat:
            st.markdown(
                '<div class="card-header-strip accent-blue"><div class="card-title-txt">💬 Ask Questions Grounded in Transcript</div></div>',
                unsafe_allow_html=True,
            )

            p1, p2, p3 = st.columns(3)
            with p1:
                if st.button("Key takeaways?", use_container_width=True):
                    _handle_rag_query("What are the main takeaways from this video?")
                    st.rerun()
            with p2:
                if st.button("Main arguments?", use_container_width=True):
                    _handle_rag_query("Summarize the main arguments discussed.")
                    st.rerun()
            with p3:
                if st.button("Next steps / owners?", use_container_width=True):
                    _handle_rag_query("Were any deadlines, owners, or next steps mentioned?")
                    st.rerun()

            for msg in st.session_state.chat_history:
                safe_text = html.escape(msg["content"]).replace("\n", "<br>")
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="chat-row chat-row-user"><div class="chat-bubble chat-user">{safe_text}</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="chat-row chat-row-ai"><div class="chat-bubble chat-ai">{safe_text}</div></div>',
                        unsafe_allow_html=True,
                    )

            user_prompt = st.chat_input("Ask anything about the video transcript...")
            if user_prompt:
                _handle_rag_query(user_prompt)
                st.rerun()

        with tab_insights:
            st.markdown(
                '<div class="card-header-strip accent-emerald"><div class="card-title-txt">✅ Action Items</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(result["action_items"])

            st.markdown(
                '<div class="card-header-strip accent-purple"><div class="card-title-txt">🔑 Key Decisions</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(result["key_decisions"])

            st.markdown(
                '<div class="card-header-strip accent-amber"><div class="card-title-txt">❓ Open Questions</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(result["open_questions"])

        with tab_transcript:
            transcript_text = result["transcript"]
            char_count = len(transcript_text)
            word_count = len(transcript_text.split())

            c_badge, c_dl = st.columns([2, 1])
            with c_badge:
                st.markdown(
                    f'<span class="metric-badge">{word_count:,} words &bull; {char_count:,} characters</span>',
                    unsafe_allow_html=True,
                )
            with c_dl:
                st.download_button(
                    label="⬇️ Download Transcript (.txt)",
                    data=transcript_text,
                    file_name="transcript.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            st.markdown(
                f'<div class="transcript-box">{html.escape(transcript_text)}</div>',
                unsafe_allow_html=True,
            )
