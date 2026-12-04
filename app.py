import os
import re
import time
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from langchain_core.messages import HumanMessage

from ingest import ingest_pdf, ingest_multiple
from rag_pipeline import (
    rag_app, set_active_collection, available_filters, issues_for, issue_display,
)
from chat_manager import (
    load_chats, create_chat, rename_chat, delete_chat, get_chat_meta,
)
from config import (
    EMBEDDING_MODELS, DEFAULT_EMBEDDING,
    LLM_PROVIDERS, DEFAULT_LLM,
    DOC_TYPE_LABELS,
)
from arabic_numbers import numbers_to_digits
from voice import voice_client
from voice.voice_client import VoiceServiceError
from gazette_theme import (
    inject_theme, render_masthead, render_sources_strip, render_empty_state,
    sidebar_section, highlight_active_chat,
)

# Near top of app.py, before rendering anything
from rag_pipeline import _state, set_active_collection
from config import COLLECTION_NAME, DEFAULT_EMBEDDING

active = st.session_state.get("collection") or COLLECTION_NAME
model_key = st.session_state.get("embedding_model_key") or DEFAULT_EMBEDDING

if _state.get("collection") != active:
    try:
        set_active_collection(active, model_key)
    except Exception as e:
        # Stale collection saved with an old chat: fall back to the default one.
        st.warning(f"Could not load collection '{active}': {e}. Using '{COLLECTION_NAME}' instead.")
        st.session_state.collection = COLLECTION_NAME
        st.session_state.embedding_model_key = DEFAULT_EMBEDDING
        if _state.get("collection") != COLLECTION_NAME:
            set_active_collection(COLLECTION_NAME, DEFAULT_EMBEDDING)

# ============================================================
# CONSTANTS
# ============================================================
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
SUPPORTED_CHART_TYPES = {
    "bar", "barh", "horizontal_bar", "column",
    "line", "area", "pie", "donut", "scatter", "table",
}
# Language of the user's spoken question (Whisper). Answers are always
# spoken in the language they are written in (auto-detected by the TTS service).
STT_LANGUAGES = {"Arabic": "ar", "English": "en", "Auto-detect": "auto"}
AVATARS = {"user": ":material/person:", "assistant": ":material/account_balance:"}
MAX_CACHED_AUDIO = 40  # answers kept in memory for replay
AUDIO_SWITCH_MARGIN = 0.3  # seconds; covers browser load time between parts


# ============================================================
# VOICE (STT / TTS services)
# ============================================================
@st.cache_data(ttl=15, show_spinner=False)
def voice_status() -> dict:
    return {"stt": voice_client.stt_health(), "tts": voice_client.tts_health()}


def transcribe_recording(audio_file) -> Optional[str]:
    """Turn a chat-input recording into text. Returns None if nothing usable."""
    language = STT_LANGUAGES[st.session_state.voice_lang]
    with st.spinner("🎤 Transcribing..."):
        try:
            text = voice_client.transcribe(audio_file.getvalue(), language)
        except VoiceServiceError as e:
            st.warning(f"🎤 {e}")
            return None
    if not text:
        st.warning("🎤 I couldn't hear any speech in that recording. Please try again.")
        return None
    # Whisper sometimes spells numbers out ("رقم اربعه"); the documents use digits.
    return numbers_to_digits(text)


def play_answer_audio(text: str, cache_key: tuple) -> None:
    """Speak an answer in parts that grow without gaps.

    The first clause plays as soon as it is generated. Later parts are
    generated in the background while earlier ones play, each as large as can
    be ready in time (see voice_client.start_speech_stream). Once the last
    part has finished playing, the player is replaced by the whole answer as
    one file (no autoplay) for replaying; the same file is cached for history.
    """
    status = st.empty()
    player = st.empty()

    status.caption("🔊 Preparing voice...")
    try:
        sentences, lang = voice_client.prepare(text)
    except VoiceServiceError as e:
        status.caption(f"🔇 {e}")
        return
    if not sentences:
        status.empty()
        return

    wavs, failed, last_end = [], False, 0.0
    status.caption("🔊 Speaking...")
    parts, stop = voice_client.start_speech_stream(sentences, lang, AUDIO_SWITCH_MARGIN)
    try:
        while True:
            item = parts.get()
            if item[0] == "done":
                break
            if item[0] == "error":
                status.caption(f"🔇 {item[1]}")
                failed = True
                continue
            _, wav, start_at = item
            # Let the previous part finish before swapping in the next one.
            wait = start_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            player.audio(wav, format="audio/wav", autoplay=True)
            last_end = time.monotonic() + voice_client.wav_duration(wav)
            wavs.append(wav)
    finally:
        stop.set()  # a rerun or new question abandons the remaining parts

    if wavs:
        # Swap in the whole answer only after the last part has finished playing.
        wait = last_end - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        full = voice_client.concat_wavs(wavs)
        player.audio(full, format="audio/wav")
        cache = st.session_state.audio_cache
        cache[cache_key] = full
        while len(cache) > MAX_CACHED_AUDIO:
            cache.pop(next(iter(cache)))
    if not failed:
        status.empty()


def render_message_audio(text: str, cache_key: tuple) -> None:
    """Replay a cached answer, or offer a button to synthesize it on demand."""
    wav = st.session_state.audio_cache.get(cache_key)
    if wav:
        st.audio(wav, format="audio/wav")
    elif st.button("Listen", icon=":material/volume_up:", key=f"tts_{cache_key[0]}_{cache_key[1]}"):
        play_answer_audio(text, cache_key)


# ============================================================
# TEXT RENDERING (RTL-aware)
# ============================================================
def display_text(text: Any) -> None:
    """Render text with RTL direction if it contains Arabic characters."""
    if not isinstance(text, str):
        text = str(text)
    # Strip any accidental HTML from the LLM before rendering markdown
    if ARABIC_RE.search(text):
        st.markdown(
            f'<div dir="rtl" style="text-align: right;">{text}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(text)


# ============================================================
# ROBUST CHART RENDERING
# ============================================================
def _to_number(val: Any) -> Optional[float]:
    """Coerce a value to float. Handles '1,234', '45%', '$12.3M', 'N/A'."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        try:
            return float(val)
        except (ValueError, OverflowError):
            return None
    s = str(val).strip()
    if not s or s.lower() in {"n/a", "na", "none", "null", "-", "--", "?"}:
        return None
    # Remove common formatting noise
    s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    is_percent = s.endswith("%")
    if is_percent:
        s = s[:-1]
    try:
        v = float(s)
        return v / 100.0 if is_percent and abs(v) > 1 else v
    except ValueError:
        # Try extracting the first number inside the string: "12.3M users"
        m = re.search(r"-?\d+(\.\d+)?", s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                pass
    return None


def _sanitize_series(labels: list, values: list):
    """Drop rows whose value can't be coerced to a number."""
    clean_labels, clean_values = [], []
    for lab, val in zip(labels, values):
        num = _to_number(val)
        if num is None:
            continue
        clean_labels.append(str(lab))
        clean_values.append(num)
    return clean_labels, clean_values


def render_chart(chart_data: Any, key: str = None) -> None:
    """
    Render a chart from a structured chart_data dict.

    Expected schema (all fields optional / forgiving):
        {
          "type": "bar|barh|line|area|pie|donut|scatter|table",
          "title": str,
          "labels": [...] or "x": [...],
          "values": [...] or "y": [...],
          "series": [ {"name": str, "values": [...]}, ... ],   # multi-series
          "dataframe": {"columns": [...], "rows": [[...], ...]} # for type="table"
        }
    """
    if not chart_data or not isinstance(chart_data, dict):
        return

    chart_type = str(chart_data.get("type", "bar")).lower().strip()
    if chart_type == "horizontal_bar":
        chart_type = "barh"
    if chart_type == "column":
        chart_type = "bar"
    if chart_type not in SUPPORTED_CHART_TYPES:
        chart_type = "bar"

    title = str(chart_data.get("title") or "")

    try:
        # ---------- TABLE ----------
        if chart_type == "table":
            df_raw = chart_data.get("dataframe")
            if isinstance(df_raw, dict) and df_raw.get("rows"):
                df = pd.DataFrame(df_raw["rows"], columns=df_raw.get("columns"))
            elif chart_data.get("labels") and chart_data.get("values"):
                df = pd.DataFrame({
                    "label": chart_data["labels"],
                    "value": chart_data["values"],
                })
            else:
                return
            st.dataframe(df, use_container_width=True, hide_index=True)
            return

        # ---------- MULTI-SERIES ----------
        series = chart_data.get("series")
        if series and isinstance(series, list):
            labels = chart_data.get("labels") or chart_data.get("x") or []
            labels = [str(x) for x in labels]
            if not labels:
                max_len = max((len(s.get("values", [])) for s in series), default=0)
                labels = [str(i + 1) for i in range(max_len)]
            df = pd.DataFrame({"label": labels})
            for s in series:
                name = str(s.get("name", "Series"))
                vals = s.get("values", [])
                _, nums = _sanitize_series(
                    (vals + [None] * len(labels))[: len(labels)],
                    (vals + [None] * len(labels))[: len(labels)],
                ) if False else _sanitize_series(
                    [f"r{i}" for i in range(min(len(vals), len(labels)))],
                    vals[: len(labels)],
                )
                df[name] = pd.Series(nums, index=range(len(nums)))
            df_melt = df.melt(id_vars="label", var_name="series", value_name="value")
            if chart_type == "line":
                fig = px.line(df_melt, x="label", y="value", color="series",
                              title=title, markers=True)
            elif chart_type == "pie" or chart_type == "donut":
                fig = px.pie(df_melt.dropna(), names="label", values="value", title=title)
                if chart_type == "donut":
                    fig.update_traces(hole=0.45)
            else:
                fig = px.bar(df_melt, x="label", y="value", color="series",
                             title=title, barmode="group")
                
            _show_fig(fig, key=key)
            return

        # ---------- SINGLE SERIES ----------
        labels = chart_data.get("labels") or chart_data.get("x") or []
        values = chart_data.get("values") or chart_data.get("y") or []

        if isinstance(values, (int, float)) and isinstance(labels, str):
            # Degenerate case: single scalar
            st.metric(labels, values)
            return

        n = min(len(labels), len(values))
        if n == 0:
            st.caption("⚠️ Chart data was empty.")
            return
        labels, values = labels[:n], values[:n]

        clean_labels, clean_values = _sanitize_series(labels, values)
        if not clean_labels:
            st.caption("⚠️ Chart values were not numeric enough to plot.")
            return

        df = pd.DataFrame({"label": clean_labels, "value": clean_values})

        if chart_type == "pie":
            fig = px.pie(df, names="label", values="value", title=title)
        elif chart_type == "donut":
            fig = px.pie(df, names="label", values="value", title=title)
            fig.update_traces(hole=0.45)
        elif chart_type == "line":
            fig = px.line(df, x="label", y="value", title=title, markers=True)
        elif chart_type == "area":
            fig = px.area(df, x="label", y="value", title=title)
        elif chart_type == "scatter":
            fig = px.scatter(df, x="label", y="value", title=title)
        elif chart_type == "barh":
            fig = px.bar(df, x="value", y="label", title=title,
                         orientation="h", labels={"value": "Value", "label": ""})
        else:  # bar
            fig = px.bar(df, x="label", y="value", title=title)

        _show_fig(fig, key=key)

    except Exception as e:
        st.warning(f"⚠️ Could not render chart ({e}). Raw data shown below.")
        with st.expander("Raw chart data"):
            st.json(chart_data)


def _show_fig(fig: go.Figure, key: str = None) -> None:
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_size=13,
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key=key,
    )


def part_label(doc_type) -> str:
    return DOC_TYPE_LABELS.get(doc_type, f"Type {doc_type}")


def describe_filters(filters: dict) -> str:
    """'Searching 2025 · Part 1 · Issue 10', or all documents."""
    if not filters:
        return "Searching all documents"
    bits = []
    if filters.get("year") is not None:
        bits.append(str(filters["year"]))
    if filters.get("doc_type") is not None:
        bits.append(part_label(filters["doc_type"]))
    if filters.get("issue") is not None:
        bits.append(f"Issue {issue_display(filters['issue'])}")
    return "Searching " + " · ".join(bits)


def hit_origin(hit: dict) -> str:
    """'2025 · Part 1 · Issue 10' for a retrieved chunk, else its file name."""
    if hit.get("year") is None:
        return str(hit.get("source_name", "?"))
    bits = [str(hit["year"])]
    if hit.get("doc_type") is not None:
        bits.append(part_label(hit["doc_type"]))
    if hit.get("issue") is not None:
        bits.append(f"Issue {issue_display(hit['issue'])}")
    return " · ".join(bits)


def render_debug_panel(debug: dict) -> None:
    with st.expander("Retrieval debug", icon=":material/manage_search:"):
        st.write(f"**Search query:** `{debug.get('search_query', '')}`")
        original = debug.get("original_question")
        if original and original.strip() != str(debug.get("search_query", "")).strip():
            st.write(f"**Original question:** `{original}`")
        if "filters" in debug:
            st.write(f"**Filters:** {describe_filters(debug['filters'])}")
        st.write(f"**Intent:** `{debug.get('intent', '?')}`")
        st.write(f"**Embedding:** `{debug.get('embedding_model_key', '?')}`")
        st.write(f"**LLM:** `{debug.get('llm_key', '?')}`")
        if debug.get("computed_result"):
            st.write(f"**Computed:** `{debug['computed_result']}`")
        attempts = debug.get("attempts") or []
        if len(attempts) > 1:
            st.write(f"**Searches:** {len(attempts)} (no answer on the first chunks, retried on new ones)")
            for n, a in enumerate(attempts, 1):
                st.caption(
                    f"{n}. `{a['query'][:80]}` · {a['hits']} chunks · "
                    f"{'answered' if a['answered'] else 'no answer'}"
                )
        if debug.get("fallback_passages"):
            st.caption("No search produced an answer; showing the closest passages instead.")

        hits = debug.get("hits") or []
        if not hits:
            return

        st.markdown(f"**Retrieved chunks ({len(hits)}):**")
        for hit in hits:
            # Backwards-compat: old checkpoints stored tuples
            if not isinstance(hit, dict):
                st.write(f"- {hit}")
                continue

            label = (
                f"#{hit['rank']} · {hit_origin(hit)} · p.{hit['page']} · "
                f"score={hit['score']:.3f} · {hit.get('content_type', 'text')}"
            )
            with st.expander(label):
                url = hit.get("source_url")
                if url and str(url).startswith("http"):
                    st.markdown(f"🔗 [{url}]({url})")
                content = hit.get("content", "")
                # Reuse RTL detection for Arabic chunks
                if ARABIC_RE.search(content):
                    st.markdown(
                        f'<div dir="rtl" style="text-align:right;white-space:pre-wrap;">'
                        f'{content}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.code(content, language=None)
                st.caption(f"{len(content)} chars")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Lebanese Gazette Assistant", page_icon="📜", layout="wide")
inject_theme()
render_masthead()


# ---------- Session State ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "embedding_model_key" not in st.session_state:
    st.session_state.embedding_model_key = DEFAULT_EMBEDDING
if "llm_key" not in st.session_state:
    st.session_state.llm_key = DEFAULT_LLM
if "collection" not in st.session_state:
    st.session_state.collection = None
if "voice_autoplay" not in st.session_state:
    st.session_state.voice_autoplay = True
if "voice_lang" not in st.session_state:
    st.session_state.voice_lang = "Arabic"
if "audio_cache" not in st.session_state:
    st.session_state.audio_cache = {}  # (thread_id, message_index) -> wav bytes

if "thread_id" not in st.session_state:
    chats = load_chats()
    if chats:
        st.session_state.thread_id = max(chats, key=lambda k: chats[k]["created"])
        meta = chats.get(st.session_state.thread_id, {})
        saved_coll = meta.get("collection_name")
        saved_model = meta.get("embedding_model_key") or DEFAULT_EMBEDDING
        saved_llm = meta.get("llm_key") or DEFAULT_LLM
        if saved_coll:
            try:
                set_active_collection(saved_coll, saved_model)
                st.session_state.collection = saved_coll
                st.session_state.embedding_model_key = saved_model
                st.session_state.llm_key = saved_llm
            except Exception as e:
                st.warning(f"Could not load collection for latest chat: {e}")
    else:
        st.session_state.thread_id = create_chat("New Chat")


# ---------- Sidebar ----------
with st.sidebar:
    sidebar_section("Chats")

    if st.button("New chat", icon=":material/add:", use_container_width=True, type="primary"):
        new_id = create_chat(
            "New Chat",
            embedding_model_key=st.session_state.embedding_model_key,
            collection_name=st.session_state.collection,
        )
        st.session_state.thread_id = new_id
        st.session_state.messages = []
        st.rerun()

    chats = load_chats()
    sorted_chats = sorted(chats.items(), key=lambda x: x[1]["created"], reverse=True)
    highlight_active_chat(st.session_state.thread_id)

    for tid, meta in sorted_chats:
        label = meta["title"][:25]

        col1, col2 = st.columns([5, 1], vertical_alignment="center")
        with col1:
            if st.button(label, key=f"chat_{tid}", use_container_width=True):
                st.session_state.thread_id = tid
                st.session_state.messages = []

                chat_meta = chats.get(tid, {})
                saved_model = chat_meta.get("embedding_model_key") or DEFAULT_EMBEDDING
                saved_coll = chat_meta.get("collection_name")
                saved_llm = chat_meta.get("llm_key") or DEFAULT_LLM

                if saved_coll:
                    try:
                        set_active_collection(saved_coll, saved_model)
                        st.session_state.embedding_model_key = saved_model
                        st.session_state.collection = saved_coll
                        st.session_state.llm_key = saved_llm
                    except Exception as e:
                        st.error(f"Could not load collection '{saved_coll}': {e}")

                st.rerun()

        with col2:
            if st.button(":material/delete:", key=f"del_{tid}", help="Delete this chat", type="tertiary"):
                delete_chat(tid)
                if st.session_state.thread_id == tid:
                    remaining = load_chats()
                    if remaining:
                        new_tid = max(remaining, key=lambda k: remaining[k]["created"])
                        st.session_state.thread_id = new_tid
                        meta = remaining[new_tid]
                        saved_coll = meta.get("collection_name")
                        saved_model = meta.get("embedding_model_key") or DEFAULT_EMBEDDING
                        if saved_coll:
                            try:
                                set_active_collection(saved_coll, saved_model)
                                st.session_state.collection = saved_coll
                                st.session_state.embedding_model_key = saved_model
                            except Exception:
                                pass
                    else:
                        st.session_state.thread_id = create_chat("New Chat")
                    st.session_state.messages = []
                st.rerun()

    # ----- LLM Model -----
    sidebar_section("Language model")

    llm_keys = list(LLM_PROVIDERS.keys())
    default_llm_idx = (
        llm_keys.index(st.session_state.llm_key)
        if st.session_state.llm_key in llm_keys
        else llm_keys.index(DEFAULT_LLM)
    )

    selected_llm = st.selectbox(
        "Choose LLM",
        options=llm_keys,
        index=default_llm_idx,
        format_func=lambda k: LLM_PROVIDERS[k]["label"],
        help="GPT-OSS 120B: better reasoning. GPT-OSS 20B: faster.",
    )

    if st.session_state.llm_key != selected_llm:
        st.session_state.llm_key = selected_llm

    st.caption(f"Model: `{LLM_PROVIDERS[selected_llm]['model']}`")

    # ----- Embedding Model -----
    sidebar_section("Embedding model")
    model_keys = list(EMBEDDING_MODELS.keys())
    default_index = (
        model_keys.index(st.session_state.embedding_model_key)
        if st.session_state.embedding_model_key in model_keys
        else model_keys.index(DEFAULT_EMBEDDING)
    )
    selected_model_key = st.selectbox(
        "Choose embedding model",
        options=model_keys,
        index=default_index,
        help="Switching requires re-ingesting documents.",
    )
    st.caption(f"Model: `{EMBEDDING_MODELS[selected_model_key]}`")
    if "m3" in selected_model_key or "multilingual" in selected_model_key:
        st.caption("✅ Multilingual model — good for Arabic and English.")
    else:
        st.caption("⚠️ English only. For Arabic, choose `bge-m3` before ingesting.")

    if selected_model_key != st.session_state.embedding_model_key:
        st.session_state.embedding_model_key = selected_model_key

    # ----- Search filters (year, gazette part, issue) -----
    sidebar_section("Search filters")
    filter_opts = available_filters()
    year_options = [None] + filter_opts["years"]
    part_options = [None] + filter_opts["doc_types"]
    # Reset a choice that the loaded collection no longer has.
    if st.session_state.get("flt_year") not in year_options:
        st.session_state.flt_year = None
    if st.session_state.get("flt_part") not in part_options:
        st.session_state.flt_part = None
    flt_year = st.selectbox(
        "Year", year_options, key="flt_year",
        format_func=lambda y: "All years" if y is None else str(y),
    )
    flt_part = st.selectbox(
        "Part", part_options, key="flt_part",
        format_func=lambda t: "All parts" if t is None else part_label(t),
    )
    issue_options = [None] + issues_for(flt_year, flt_part)
    if st.session_state.get("flt_issue") not in issue_options:
        st.session_state.flt_issue = None  # that issue doesn't exist for this year/part
    flt_issue = st.selectbox(
        "Issue", issue_options, key="flt_issue",
        format_func=lambda i: "All issues" if i is None else f"Issue {issue_display(i)}",
    )
    search_filters = {
        k: v for k, v in
        {"year": flt_year, "doc_type": flt_part, "issue": flt_issue}.items()
        if v is not None
    }
    st.caption(describe_filters(search_filters))

    # ----- LLM Settings -----
    sidebar_section("Settings")
    with st.expander("Retrieval & generation", icon=":material/tune:"):
        use_expansion = st.checkbox(
            "Query expansion", value=True,
            help="Rewrites each question into a clean formal-Arabic search query: "
                 "numbers as digits, dialect and speech-recognition typos fixed.",
        )
        top_k = st.slider("Top-K chunks", 1, 10, 3)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
        show_debug = st.checkbox("Show retrieval debug", value=True)

    # ----- Voice -----
    sidebar_section("Voice")
    status = voice_status()
    st.caption(
        f"Speech-to-text {'🟢' if status['stt'] else '🔴'} · "
        f"Text-to-speech {'🟢' if status['tts'] else '🔴'}"
    )
    if not (status["stt"] and status["tts"]):
        st.caption("Start the voice services with `start_all.ps1`.")
    st.checkbox("Auto-speak answers", key="voice_autoplay")
    st.selectbox(
        "Spoken question language",
        options=list(STT_LANGUAGES),
        key="voice_lang",
        help="Language you speak into the mic. Answers are read in the language they are written in.",
    )

    # ----- Document Upload -----
    sidebar_section("Documents")
    st.caption(f"Current: `{st.session_state.get('collection', 'none')}`")

    chunk_size = st.slider("Chunk size", 500, 2500, 1400, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 25)

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "xlsx", "pptx" , "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        has_arabic = False
        for f in uploaded_files:
            head = f.read(2048)
            f.seek(0)
            try:
                text_head = head.decode("utf-8", errors="ignore")
                if ARABIC_RE.search(text_head):
                    has_arabic = True
                    break
            except Exception:
                pass

        if has_arabic and "m3" not in selected_model_key and "multilingual" not in selected_model_key:
            st.warning("⚠️ Arabic detected. Select `bge-m3` before ingesting.")

    if st.button("Ingest all & switch", icon=":material/upload_file:", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("Please select at least one file first.")
        else:
            os.makedirs("data", exist_ok=True)
            doc_paths = []

            for uploaded in uploaded_files:
                ext = os.path.splitext(uploaded.name)[1].lower()
                safe = uploaded.name.replace(" ", "_").replace(ext, "")
                doc_path = f"data/{safe}{ext}"
                with open(doc_path, "wb") as f:
                    f.write(uploaded.read())
                doc_paths.append(doc_path)

            st.info(f"Files: {[os.path.basename(p) for p in doc_paths]}")
            st.caption(f"Using embedding model: `{selected_model_key}`")

            coll = f"multi_{selected_model_key}_{int(time.time())}_{chunk_size}_{chunk_overlap}"

            with st.spinner(f"Ingesting {len(doc_paths)} document(s)..."):
                try:
                    if len(doc_paths) == 1:
                        counts = {os.path.basename(doc_paths[0]):
                                  ingest_pdf(doc_paths[0], coll,
                                             chunk_size=chunk_size,
                                             chunk_overlap=chunk_overlap,
                                             embedding_model_key=selected_model_key)}
                    else:
                        counts = ingest_multiple(
                            doc_paths, coll,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            embedding_model_key=selected_model_key,
                        )

                    set_active_collection(coll, selected_model_key)

                    source_docs = [name for name in counts.keys() if not name.startswith("_")]

                    new_tid = create_chat(
                        "New Chat",
                        embedding_model_key=selected_model_key,
                        collection_name=coll,
                        source_documents=source_docs,
                    )

                    st.session_state.messages = []
                    st.session_state.thread_id = new_tid
                    st.session_state.collection = coll
                    st.session_state.embedding_model_key = selected_model_key

                    summary = "\n".join(f"- **{name}**: {n} chunks"
                                        for name, n in counts.items()
                                        if not name.startswith("_"))
                    st.success(f"✅ Ingested {len(doc_paths)} doc(s) with `{selected_model_key}`:\n\n{summary}")
                except Exception as e:
                    st.error(f"❌ Ingestion failed: {e}")


# ============================================================
# MAIN AREA
# ============================================================

# ---------- Active chat metadata bar ----------
current_meta = get_chat_meta(st.session_state.thread_id)
if current_meta:
    render_sources_strip(
        current_meta.get("source_documents") or [],
        current_meta.get("embedding_model_key", "?"),
        _state.get("collection"),  # the collection search actually uses
    )


# ---------- Hydrate messages from LangGraph state ----------
if not st.session_state.messages:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    try:
        state = rag_app.get_state(config)
        if state and state.values.get("messages"):
            for msg in state.values["messages"]:
                role = "user" if isinstance(msg, HumanMessage) else "assistant"
                entry = {"role": role, "content": msg.content}
                # Read attached chart data + debug from the message
                if role == "assistant":
                    entry["chart_data"] = msg.additional_kwargs.get("chart_data")
                    entry["debug"] = msg.additional_kwargs.get("debug")
                st.session_state.messages.append(entry)
    except Exception:
        pass

hero = st.empty()
if not st.session_state.messages:
    with hero.container():
        render_empty_state()


# ---------- Render prior messages ----------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        display_text(msg["content"])
        if msg.get("voice"):
            st.caption(":material/mic: Asked by voice")

        if msg.get("chart_data"):
            render_chart(msg["chart_data"], key=f"chart_msg_{i}")

        if show_debug and msg.get("debug"):
            render_debug_panel(msg["debug"])

        if msg["role"] == "assistant":
            render_message_audio(msg["content"], (st.session_state.thread_id, i))


# ---------- Chat input (type, or press the mic to speak) ----------
submission = st.chat_input(
    "Ask about the documents...",
    accept_audio=True,
    audio_sample_rate=16000,
)

prompt, from_voice = None, False
if submission is not None:
    prompt = (submission.text or "").strip() or None
    if prompt is None and submission.audio is not None:
        prompt = transcribe_recording(submission.audio)
        from_voice = prompt is not None

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "voice": from_voice}
    )
    hero.empty()  # the welcome panel gives way to the first question
    with st.chat_message("user", avatar=AVATARS["user"]):
        display_text(prompt)
        if from_voice:
            st.caption(":material/mic: Asked by voice")

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = rag_app.invoke(
                {
                    "messages": [HumanMessage(content=prompt)],
                    "use_expansion": use_expansion,
                    "top_k": top_k,
                    "filters": search_filters,
                    "temperature": temperature,
                    "llm_key": st.session_state.llm_key,
                },
                config=config,
            )
            last = result["messages"][-1]
            answer = last.content
            chart_data = last.additional_kwargs.get("chart_data")
            debug = last.additional_kwargs.get("debug", {}) or {}

        display_text(answer)
        if chart_data:
            render_chart(chart_data, key=f"chart_live_{st.session_state.thread_id}")

        if show_debug and debug:
            render_debug_panel(debug)

        # Text is already on screen; now add the voice.
        audio_key = (st.session_state.thread_id, len(st.session_state.messages))
        if st.session_state.voice_autoplay:
            play_answer_audio(answer, audio_key)
        else:
            render_message_audio(answer, audio_key)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "chart_data": chart_data,
        "debug": debug,
    })

    chats = load_chats()
    if chats.get(st.session_state.thread_id, {}).get("title") == "New Chat":
        new_title = prompt[:30] + ("..." if len(prompt) > 30 else "")
        rename_chat(st.session_state.thread_id, new_title)