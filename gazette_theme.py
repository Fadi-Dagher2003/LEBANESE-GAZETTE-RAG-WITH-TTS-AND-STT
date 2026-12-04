"""
Newspaper ("gazette") look for the Streamlit app.

Colours and fonts live in .streamlit/config.toml. This module adds what the
theme options cannot express: a faded gazette page in the background, the
paper sheet the chat sits on, the masthead, sidebar section labels and the
styling of chat messages.
"""

import base64
import html
import random
from datetime import date
from functools import lru_cache
from pathlib import Path

import streamlit as st

LOGO_PATH = Path(__file__).parent / "Header_logo.jpg"

# How visible the gazette page behind the app is (0 = hidden, ~0.15 = strong).
BACKGROUND_PRINT_OPACITY = 0.10

AR_MONTHS = [
    "كانون الثاني", "شباط", "آذار", "نيسان", "أيار", "حزيران",
    "تموز", "آب", "أيلول", "تشرين الأول", "تشرين الثاني", "كانون الأول",
]
AR_WEEKDAYS = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]

# Stylized cedar for the dateline.
CEDAR_SVG = (
    '<svg viewBox="0 0 40 40" width="18" height="18" aria-hidden="true">'
    '<path fill="#16643A" d="M20 2l6 7h-3.5l7.5 7h-4.5l9 9H23.5l8 6H22v7h-4v-7H8.5l8-6H5.5l9-9H10l7.5-7H14z"/>'
    "</svg>"
)


# ============================================================
# BACKGROUND: a faded gazette page (built once, as an SVG)
# ============================================================
def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


@lru_cache(maxsize=1)
def _gazette_page_uri() -> str:
    """A newspaper page in Arabic layout: masthead, rules, headlines and text columns."""
    rnd = random.Random(1924)
    w, h = 1600, 2200
    margin, gutter, cols = 80, 40, 5
    col_w = (w - 2 * margin - (cols - 1) * gutter) / cols
    ink = "#3B2E1A"
    font = "Amiri, 'Traditional Arabic', 'Times New Roman', serif"
    heads = ["مرسوم", "قانون", "قرار", "تعميم", "إعلان", "مراسيم", "قرارات", "بلاغ"]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<g opacity="{BACKGROUND_PRINT_OPACITY}" fill="{ink}" font-family="{font}">',
        # Masthead
        f'<text x="{w / 2}" y="150" font-size="118" font-weight="700" text-anchor="middle">الجريدة الرسمية</text>',
        f'<rect x="{margin}" y="196" width="{w - 2 * margin}" height="7"/>',
        f'<rect x="{margin}" y="210" width="{w - 2 * margin}" height="2"/>',
        f'<text x="{w / 2}" y="246" font-size="26" text-anchor="middle">قوانين · مراسيم · قرارات</text>',
        f'<rect x="{margin}" y="262" width="{w - 2 * margin}" height="2"/>',
    ]

    top = 300
    for c in range(cols):
        right = w - margin - c * (col_w + gutter)  # Arabic: first column on the right
        left = right - col_w
        if c:
            out.append(f'<rect x="{right + gutter / 2 - 0.75:.1f}" y="{top}" width="1.5" height="{h - top - margin}"/>')

        y, has_photo = top + rnd.randint(0, 30), False
        while y < h - margin - 40:
            roll = rnd.random()
            if roll < 0.16:  # headline
                word = rnd.choice(heads)
                out.append(
                    f'<text x="{right:.1f}" y="{y + 30}" font-size="34" font-weight="700" '
                    f'text-anchor="end">{word}</text>'
                )
                y += 46
                for _ in range(rnd.randint(1, 2)):
                    bw = col_w * rnd.uniform(0.55, 0.95)
                    out.append(f'<rect x="{right - bw:.1f}" y="{y}" width="{bw:.1f}" height="11"/>')
                    y += 20
                y += 8
            elif roll < 0.22 and not has_photo:  # photo / table box
                bh = rnd.randint(130, 220)
                out.append(
                    f'<rect x="{left:.1f}" y="{y}" width="{col_w:.1f}" height="{bh}" '
                    f'fill-opacity="0.35"/>'
                )
                y += bh + 22
                has_photo = True
            else:  # paragraph
                for i in range(rnd.randint(4, 10)):
                    last = i and rnd.random() < 0.18
                    indent = 22 if i == 0 else 0
                    lw = col_w * (rnd.uniform(0.3, 0.8) if last else 1) - indent
                    out.append(f'<rect x="{right - indent - lw:.1f}" y="{y}" width="{lw:.1f}" height="5"/>')
                    y += 13
                    if last:
                        break
                y += 14
        if c < cols - 1 and rnd.random() < 0.5:  # rule across part of the page
            out.append(f'<rect x="{left:.1f}" y="{y}" width="{col_w:.1f}" height="2"/>')

    out.append("</g></svg>")
    return _svg_uri("".join(out))


@lru_cache(maxsize=1)
def _grain_uri() -> str:
    """Fine paper grain."""
    return _svg_uri(
        '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="220">'
        '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" stitchTiles="stitch"/>'
        '<feColorMatrix values="0 0 0 0 0.30  0 0 0 0 0.24  0 0 0 0 0.14  0.10 0 0 0 0"/></filter>'
        '<rect width="100%" height="100%" filter="url(#n)"/></svg>'
    )


@lru_cache(maxsize=1)
def _logo_uri() -> str | None:
    if not LOGO_PATH.exists():
        return None
    return "data:image/jpeg;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode()


# ============================================================
# CSS
# ============================================================
_FONTS = (
    "https://fonts.googleapis.com/css2"
    "?family=Source+Serif+4:ital,opsz,wght@0,8..60,400..700;1,8..60,400..600"
    "&family=Playfair+Display:wght@600..900"
    "&family=Amiri:wght@400;700"
    "&family=Noto+Naskh+Arabic:wght@400..700"
    "&display=swap"
)

_CSS = """
@import url('__FONTS__');

:root {
  --ink: #1E1B16;
  --ink-soft: #4A4337;
  --paper: #F4EEDF;
  --sheet: rgba(252, 250, 244, 0.95);
  --rule: #D3C8AE;
  --red: #9A1F25;
  --green: #16643A;
  --head: 'Playfair Display', Amiri, Georgia, serif;
  --arabic: Amiri, 'Noto Naskh Arabic', 'Traditional Arabic', serif;
  --sheet-w: 1080px;
}

/* ---------- The desk: faded gazette print + grain ---------- */
.stApp {
  background-color: var(--paper);
  background-image:
    url('__GRAIN__'),
    radial-gradient(ellipse at 50% 30%, rgba(255,252,244,0) 50%, rgba(98,74,34,0.12) 100%),
    url('__PAGE__');
  background-size: 220px 220px, 100% 100%, max(1600px, 100vw) auto;
  background-position: 0 0, center, center top;
  background-repeat: repeat, no-repeat, no-repeat;
  background-attachment: fixed, fixed, fixed;
}
[data-testid="stHeader"] { background: transparent; }

/* ---------- The sheet the chat sits on ----------
   Painted as a centred band on the scroll area, so it always reaches the
   bottom without making the page taller (a min-height on the content would
   push it past the window, and the chat view then scrolls down by itself). */
[data-testid="stAppScrollToBottomContainer"] {
  --half: calc(var(--sheet-w) / 2);
  background: linear-gradient(to right,
    transparent calc(50% - var(--half) - 28px),
    rgba(70, 50, 20, 0.07) calc(50% - var(--half) - 1px),
    var(--rule) calc(50% - var(--half) - 1px), var(--rule) calc(50% - var(--half)),
    var(--sheet) calc(50% - var(--half)), var(--sheet) calc(50% + var(--half)),
    var(--rule) calc(50% + var(--half)), var(--rule) calc(50% + var(--half) + 1px),
    rgba(70, 50, 20, 0.07) calc(50% + var(--half) + 1px),
    transparent calc(50% + var(--half) + 28px));
}
[data-testid="stMainBlockContainer"] {
  max-width: var(--sheet-w);
  padding-top: 2.6rem;
  padding-left: 2.6rem;
  padding-right: 2.6rem;
}
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stBottomBlockContainer"] {
  max-width: var(--sheet-w);
  padding-left: 2.6rem;
  padding-right: 2.6rem;
  background: rgba(252, 250, 244, 0.97);
  border-left: 1px solid var(--rule);
  border-right: 1px solid var(--rule);
  border-top: 1px solid var(--rule);
}
@media (max-width: 1180px) {
  [data-testid="stBottomBlockContainer"] { border-left: none; border-right: none; }
}

/* ---------- Masthead ---------- */
.masthead { margin: 0 0 1.4rem; color: var(--ink); }
.mast-row {
  display: grid;
  grid-template-columns: 150px 1fr 150px;
  align-items: center;
  gap: 1.4rem;
}
.ear {
  height: 108px;
  border: 1px solid var(--ink);
  padding: 0.45rem 0.55rem;
  display: flex; flex-direction: column; justify-content: center;
  text-align: center; font-size: 0.78rem; line-height: 1.35; color: var(--ink-soft);
}
.ear.photo { padding: 3px; }
.ear.photo img {
  width: 100%; height: 100%; object-fit: cover; object-position: 50% 45%;
  mix-blend-mode: multiply; filter: sepia(0.25) saturate(0.85);
}
.ear-title {
  font-family: var(--head); font-weight: 700; color: var(--red);
  text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.66rem;
  border-bottom: 1px solid var(--ink); padding-bottom: 0.3rem; margin-bottom: 0.35rem;
}
.nameplate { text-align: center; }
.nameplate .ar { font-family: var(--arabic); font-size: 1.3rem; line-height: 1.5; color: var(--ink-soft); }
.nameplate .title {
  font-family: var(--head); font-weight: 900; line-height: 1.02;
  font-size: clamp(2.1rem, 4vw, 3.3rem); letter-spacing: -0.01em;
}
.nameplate .sub {
  display: flex; align-items: center; justify-content: center; gap: 0.9rem;
  margin-top: 0.5rem; font-size: 0.74rem; letter-spacing: 0.42em;
  text-transform: uppercase; color: var(--ink-soft);
}
.nameplate .sub::before, .nameplate .sub::after {
  content: ""; flex: 0 1 64px; height: 1px; background: currentColor;
}
.mast-rule { margin-top: 1rem; height: 5px; border-top: 3px solid var(--ink); border-bottom: 1px solid var(--ink); }
.dateline {
  display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 1rem;
  padding: 0.45rem 0.1rem; border-bottom: 1px solid var(--ink);
  font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-soft);
}
.dateline .mid { display: flex; align-items: center; gap: 0.45rem; letter-spacing: 0.16em; }
.dateline .ar {
  text-align: right; text-transform: none; letter-spacing: 0;
  font-family: var(--arabic); font-size: 0.95rem;
}
@media (max-width: 900px) {
  .mast-row { grid-template-columns: 1fr; }
  .ear { display: none; }
  .dateline { grid-template-columns: 1fr 1fr; }
  .dateline .mid { display: none; }
}

/* ---------- "Sources" strip under the masthead ---------- */
.sources {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.35rem 0.8rem;
  font-size: 0.9rem; color: var(--ink-soft);
  padding: 0 0 0.7rem; border-bottom: 1px solid var(--rule);
}
.sources .label, .kicker {
  font-family: var(--head); font-weight: 700; color: var(--red);
  text-transform: uppercase; letter-spacing: 0.16em; font-size: 0.68rem;
}
.sources .docs { flex: 1; }
.collection {
  display: flex; align-items: baseline; gap: 0.8rem;
  font-size: 0.9rem; color: var(--ink-soft); padding: 0 0 0.35rem;
}
.collection .label {
  font-family: var(--head); font-weight: 700; color: var(--red);
  text-transform: uppercase; letter-spacing: 0.16em; font-size: 0.68rem;
}
.collection code { font-size: 0.8rem; background: #FFFDF7; word-break: break-all; }
.sources .model {
  font-size: 0.78rem; border: 1px solid var(--rule); padding: 0.05rem 0.5rem;
  background: #FFFDF7; white-space: nowrap;
}

/* ---------- Empty state ---------- */
.hero { text-align: center; padding: 2.4rem 1rem 1.2rem; color: var(--ink); }
.hero-title { font-family: var(--head); font-size: 2rem; font-weight: 700; margin: 0.35rem 0 0.55rem; }
.hero-sub { max-width: 580px; margin: 0 auto; color: var(--ink-soft); font-size: 1.02rem; line-height: 1.6; }
.clippings { margin-top: 1.6rem; display: flex; flex-wrap: wrap; justify-content: center; gap: 0.8rem; }
.clip {
  width: 240px; text-align: left; background: #FFFDF7;
  border: 1px solid var(--rule); border-top: 3px solid var(--ink);
  padding: 0.65rem 0.85rem 0.75rem; font-size: 0.95rem; line-height: 1.45;
  box-shadow: 0 1px 2px rgba(60, 40, 10, 0.06);
}
.clip[dir="rtl"] { text-align: right; font-family: var(--arabic); font-size: 1.05rem; }
.clip .kicker { display: block; margin-bottom: 0.3rem; color: var(--green); }
.clip[dir="rtl"] .kicker { font-family: var(--head); }

/* ---------- Chat messages ---------- */
[data-testid="stChatMessage"] {
  background: #FFFDF8;
  border: 1px solid var(--rule);
  border-radius: 3px;
  padding: 1rem 1.15rem;
  box-shadow: 0 1px 2px rgba(60, 40, 10, 0.05);
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
  background: #EFE8D6;
  border-color: #E0D5BC;
  box-shadow: none;
}
[data-testid="stChatMessageAvatarCustom"] {
  border-radius: 2px;
  border: 1px solid var(--ink);
  background: #FFFDF7;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarCustom"] {
  background: var(--green);
  border-color: var(--green);
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarCustom"] span {
  color: #FFFDF7 !important;
}
[data-testid="stChatMessageContent"] { font-size: 1.02rem; line-height: 1.65; }
[data-testid="stChatMessageContent"] div[dir="rtl"] { font-size: 1.1rem; line-height: 1.9; }

/* ---------- Chat input ---------- */
[data-testid="stChatInput"] { background: #FFFDF8; border-radius: 3px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background-image: url('__GRAIN__'); }
.side-section {
  font-family: var(--head); font-weight: 800; font-size: 0.78rem; color: var(--ink);
  text-transform: uppercase; letter-spacing: 0.18em;
  border-top: 3px solid var(--ink); border-bottom: 1px solid var(--ink);
  padding: 0.34rem 0 0.3rem; margin-top: 0.9rem;
}
/* Chat list: plain index entries instead of boxed buttons */
[data-testid="stSidebar"] [class*="st-key-chat_"] button {
  justify-content: flex-start; text-align: left;
  background: transparent; border: none; border-bottom: 1px dotted var(--rule);
  border-radius: 0; padding-left: 0.6rem; min-height: 2.1rem;
}
[data-testid="stSidebar"] [class*="st-key-chat_"] button:hover { background: rgba(22, 100, 58, 0.07); }
[data-testid="stSidebar"] [class*="st-key-chat_"] button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] [class*="st-key-chat_"] button [data-testid="stMarkdownContainer"] { width: 100%; }
[data-testid="stSidebar"] [class*="st-key-chat_"] button p { text-align: left; unicode-bidi: plaintext; }

/* ---------- Expanders ---------- */
[data-testid="stExpander"] details { background: rgba(255, 253, 247, 0.7); }
"""


def inject_theme() -> None:
    css = (
        _CSS.replace("__FONTS__", _FONTS)
        .replace("__GRAIN__", _grain_uri())
        .replace("__PAGE__", _gazette_page_uri())
    )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def highlight_active_chat(thread_id: str) -> None:
    """Mark the open chat in the sidebar list (buttons get an st-key-<key> class).

    !important because this style sits in the sidebar, which comes before the
    main theme CSS in the page, so the general chat-list rule would win a tie.
    """
    st.markdown(
        f"<style>[data-testid='stSidebar'] .st-key-chat_{thread_id} button {{"
        "background: rgba(22,100,58,0.11) !important;"
        "border-left: 3px solid var(--green) !important; font-weight: 600;}"
        "</style>",
        unsafe_allow_html=True,
    )


# ============================================================
# MASTHEAD / SECTIONS / EMPTY STATE
# ============================================================
def _arabic_date(d: date) -> str:
    return f"{AR_WEEKDAYS[d.weekday()]} {d.day} {AR_MONTHS[d.month - 1]} {d.year}"


def render_masthead() -> None:
    today = date.today()
    logo = _logo_uri()
    left_ear = (
        f'<div class="ear photo"><img src="{logo}" alt=""></div>'
        if logo
        else '<div class="ear"><div class="ear-title">Archive</div>Laws, decrees and decisions</div>'
    )
    parts = [
        '<div class="masthead">',
        '<div class="mast-row">',
        left_ear,
        '<div class="nameplate">',
        '<div class="ar" dir="rtl">مساعد الجريدة الرسمية اللبنانية</div>',
        '<div class="title">The Lebanese Gazette</div>',
        '<div class="sub">Research Assistant</div>',
        "</div>",
        '<div class="ear"><div class="ear-title">Ask in</div>'
        "Arabic or English<br>typed or spoken</div>",
        "</div>",
        '<div class="mast-rule"></div>',
        '<div class="dateline">',
        f"<span>Beirut · {today.strftime('%A, %d %B %Y').replace(' 0', ' ')}</span>",
        f'<span class="mid">{CEDAR_SVG} Laws · Decrees · Decisions</span>',
        f'<span class="ar" dir="rtl">{_arabic_date(today)}</span>',
        "</div>",
        "</div>",
    ]
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_sources_strip(docs: list[str], model: str, collection: str | None = None) -> None:
    """The collection, documents and embedding model of the open chat."""
    names = (
        " · ".join(html.escape(d) for d in docs)
        if docs
        else "<em>No documents linked to this chat</em>"
    )
    coll = (
        f'<div class="collection"><span class="label">Collection</span>'
        f'<code>{html.escape(collection)}</code></div>'
        if collection
        else ""
    )
    st.markdown(
        f'{coll}<div class="sources"><span class="label">Sources</span>'
        f'<span class="docs">{names}</span>'
        f'<span class="model">{html.escape(model)}</span></div>',
        unsafe_allow_html=True,
    )


def sidebar_section(title: str) -> None:
    st.markdown(f'<div class="side-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(
        "".join([
            '<div class="hero">',
            '<div class="kicker">New inquiry</div>',
            '<div class="hero-title">Ask the Gazette</div>',
            '<div class="hero-sub">Upload gazette issues in the sidebar, then ask about any law, '
            "decree or decision, in Arabic or English, typed or spoken.</div>",
            '<div class="clippings">',
            '<div class="clip" dir="rtl"><span class="kicker">Arabic</span>'
            "ما هي المراسيم الصادرة في هذا العدد؟</div>",
            '<div class="clip"><span class="kicker">Summary</span>'
            "“Summarize decree no. 1 of 2026”</div>",
            '<div class="clip"><span class="kicker">Chart</span>'
            "“Chart the number of decisions per ministry”</div>",
            "</div></div>",
        ]),
        unsafe_allow_html=True,
    )
