import re
import io
import numpy as np
import unicodedata
import pandas as pd
from typing import TypedDict, Annotated
import chromadb
from rank_bm25 import BM25Okapi

from arabic_numbers import numbers_to_digits
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from config import (
    GROQ_API_KEY, LLM_PROVIDERS, DEFAULT_LLM,
    EMBEDDING_MODELS, DEFAULT_EMBEDDING,
    RERANKER_MODEL, CHROMA_DIR, COLLECTION_NAME, TOP_K, TOTAL_CANDIDATES,
)


# ============================================================
# ARABIC NORMALIZATION + TOKENIZER
# ============================================================
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")

STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he","in",
    "is","it","its","of","on","that","the","to","was","were","what","when",
    "where","which","who","will","with",
}


def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآ]", "ا", text)
    text = re.sub(r"[ى]", "ي", text)
    text = re.sub(r"[ة]", "ه", text)
    text = unicodedata.normalize("NFKC", text)
    arabic_digits = "٠١٢٣٤٥٦٧٨٩"
    text = text.translate(str.maketrans(arabic_digits, "0123456789"))
    return text


def tokenize(text):
    text = text.lower()
    text = normalize_arabic(text)
    return [
        t for t in re.findall(r"\b[\w\u0600-\u06FF]+\b", text)
        if t not in STOPWORDS
    ]


# ============================================================
# EMBEDDING MODEL CACHE
# ============================================================
_emb_cache = {}


def _get_embedding_model(model_key: str):
    if model_key not in _emb_cache:
        model_name = EMBEDDING_MODELS.get(
            model_key, EMBEDDING_MODELS[DEFAULT_EMBEDDING]
        )
        _emb_cache[model_key] = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
            query_encode_kwargs={
                "prompt": "Represent this sentence for searching relevant passages: ",
            },
            cache_folder="./models",
        )
    return _emb_cache[model_key]


# ============================================================
# RERANKER
# ============================================================
_reranker = CrossEncoder(RERANKER_MODEL, device="cpu")


# ============================================================
# ACTIVE STATE
# ============================================================
_state = {
    "collection": None,
    "embedding_model_key": None,
    "vectorstore": None,
    "chunks": None,
    "bm25": None,
}


def set_active_collection(
    collection_name: str,
    embedding_model_key: str = DEFAULT_EMBEDDING,
):
    """Load a collection and build its BM25 index.

    Raises ValueError if the collection does not exist in CHROMA_DIR or is
    empty. Nothing is created, and the currently loaded collection stays
    active when loading fails.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.get_collection(collection_name)
    except Exception:
        raise ValueError(f"Collection '{collection_name}' not found in {CHROMA_DIR}")

    print(f"Loading embedding model: {embedding_model_key}...")
    emb = _get_embedding_model(embedding_model_key)
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=emb,
    )

    total_chunks = vectorstore._collection.count()
    if total_chunks == 0:
        raise ValueError(f"Collection '{collection_name}' is empty")

    # Paginated fetch to stay under the SQLite variable limit
    print(f"Loading chunks from '{collection_name}' in batches...")
    all_chunks = []
    batch_size = 5000
    offset = 0
    while offset < total_chunks:
        data = vectorstore.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        for i in range(len(data["ids"])):
            all_chunks.append(Document(
                page_content=data["documents"][i],
                metadata=data["metadatas"][i],
            ))
        offset += batch_size
        print(f"  Loaded {min(offset, total_chunks)} / {total_chunks} chunks...")

    print("Building BM25 index...")
    bm25 = BM25Okapi([tokenize(c.page_content) for c in all_chunks])

    # Switch only once everything is built
    _state.update(
        vectorstore=vectorstore,
        chunks=all_chunks,
        bm25=bm25,
        collection=collection_name,
        embedding_model_key=embedding_model_key,
        filter_options=_build_filter_options(all_chunks),
        filter_cache={},
    )
    print(f"✅ Successfully loaded collection '{collection_name}' with {len(all_chunks)} chunks.")


# ============================================================
# METADATA FILTERS (year, doc_type = gazette part, issue)
# ============================================================
FILTER_FIELDS = ("year", "doc_type", "issue")


def issue_display(issue) -> str:
    """How an issue is shown: 15, '15m', and 'issue017m1' -> '17m1'."""
    return re.sub(r"^issue0*", "", str(issue))


def _issue_sort_key(issue):
    """15 before '15m' before 16 (some issues are stored as strings like '15m')."""
    shown = issue_display(issue)
    m = re.match(r"(\d+)(.*)", shown)
    return (int(m.group(1)), m.group(2)) if m else (10**9, shown)


def _build_filter_options(chunks) -> dict:
    years, doc_types, issues = set(), set(), {}
    for c in chunks:
        meta = c.metadata
        year, doc_type, issue = meta.get("year"), meta.get("doc_type"), meta.get("issue")
        if year is not None:
            years.add(year)
        if doc_type is not None:
            doc_types.add(doc_type)
        if year is not None and doc_type is not None and issue is not None:
            issues.setdefault((year, doc_type), set()).add(issue)
    return {
        "years": sorted(years),
        "doc_types": sorted(doc_types),
        "issues": {k: sorted(v, key=_issue_sort_key) for k, v in issues.items()},
    }


def available_filters() -> dict:
    """Years, doc_types and issues present in the loaded collection."""
    return _state.get("filter_options") or {"years": [], "doc_types": [], "issues": {}}


def issues_for(year=None, doc_type=None) -> list:
    """Issues that exist for a year and part (None = any)."""
    found = set()
    for (y, t), values in available_filters()["issues"].items():
        if (year is None or y == year) and (doc_type is None or t == doc_type):
            found.update(values)
    return sorted(found, key=_issue_sort_key)


def _clean_filters(filters) -> dict:
    return {k: v for k, v in (filters or {}).items() if k in FILTER_FIELDS and v is not None}


def _matches(meta: dict, filters: dict) -> bool:
    return all(meta.get(k) == v for k, v in filters.items())


def _filtered_indices(filters):
    """Indices of the chunks that pass the filters (None = no filter). Cached."""
    filters = _clean_filters(filters)
    if not filters:
        return None
    key = tuple(sorted((k, repr(v)) for k, v in filters.items()))
    cache = _state.setdefault("filter_cache", {})
    if key not in cache:
        cache[key] = [i for i, c in enumerate(_state["chunks"]) if _matches(c.metadata, filters)]
    return cache[key]


def _chroma_where(filters):
    """The same filters as a Chroma `where` clause (None = no filter)."""
    clauses = [{k: v} for k, v in _clean_filters(filters).items()]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


set_active_collection(COLLECTION_NAME, DEFAULT_EMBEDDING)


# ============================================================
# LLM CACHE
# ============================================================
_llm_cache = {}


def _get_llm(temperature: float, llm_key: str = DEFAULT_LLM):
    cache_key = (round(temperature, 2), llm_key)
    if cache_key not in _llm_cache:
        cfg = LLM_PROVIDERS.get(llm_key, LLM_PROVIDERS[DEFAULT_LLM])
        provider = cfg.get("provider", "groq")
        model_name = cfg["model"]

        if provider == "ollama":
            # Initialize local Ollama model
            _llm_cache[cache_key] = ChatOllama(
                model=model_name,
                temperature=temperature,
            )
        else:
            # Default to Groq cloud model
            _llm_cache[cache_key] = ChatGroq(
                api_key=GROQ_API_KEY,
                model=model_name,
                temperature=temperature,
            )
    return _llm_cache[cache_key]


# ============================================================
# RETRIEVAL
# ============================================================
def _chunk_key(d: Document) -> str:
    """Stable id of a chunk (BM25 and Chroma return different Document objects)."""
    return d.metadata.get("content_hash") or str(hash(d.page_content))


def _bm25_search(query, max_k=TOTAL_CANDIDATES, filters=None):
    if _state["bm25"] is None:
        return []
    tokens = tokenize(query) or re.findall(r"[\u0600-\u06FF\w]+", query.lower())
    scores = _state["bm25"].get_scores(tokens)
    allowed = _filtered_indices(filters)
    pool = range(len(scores)) if allowed is None else allowed
    top = sorted(pool, key=lambda i: scores[i], reverse=True)[:max_k]
    return [_state["chunks"][i] for i in top if scores[i] > 0]


def hybrid_rerank_search(query, top_n=TOP_K, exclude=None, filters=None, keyword_extra=None):
    """BM25 + vector candidates, reranked by the cross-encoder.

    exclude: chunk keys (see _chunk_key) to skip, so a retry searches
    different chunks than the ones already tried.
    filters: {"year", "doc_type", "issue"} values to restrict the search to.
    keyword_extra: more words for BM25 only (e.g. the user's original wording
    next to the rewritten query); the vector search and reranker use `query`.
    """
    exclude = exclude or set()
    filters = _clean_filters(filters)
    keyword_query = f"{query} {keyword_extra}" if keyword_extra and keyword_extra != query else query

    # Direct table lookup: "table 1" → return that chunk
    table_nums = re.findall(r"table\s*(\d+)", query.lower())
    if table_nums:
        matched, seen_hashes = [], set(exclude)
        for c in _state["chunks"]:
            if c.metadata.get("content_type") != "table" or not _matches(c.metadata, filters):
                continue
            if any(f"[TABLE {n}]" in c.page_content for n in table_nums):
                h = _chunk_key(c)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    matched.append((c, 1.0))
        if matched:
            return matched[:top_n]

    # Excluded chunks still take top slots in both lists, so look further down.
    seen, candidates = set(exclude), []
    for d in _bm25_search(keyword_query, max_k=TOTAL_CANDIDATES + len(exclude), filters=filters):
        if len(candidates) >= TOTAL_CANDIDATES:
            break
        k = _chunk_key(d)
        if k not in seen:
            seen.add(k)
            candidates.append(d)

    need = max(0, TOTAL_CANDIDATES - len(candidates))
    if need > 0:
        for d in _state["vectorstore"].similarity_search(
            query, k=need + len(candidates) + len(exclude), filter=_chroma_where(filters)
        ):
            if len(candidates) >= TOTAL_CANDIDATES:
                break
            k = _chunk_key(d)
            if k not in seen:
                seen.add(k)
                candidates.append(d)

    if not candidates:
        return []

    pairs = [(query, d.page_content) for d in candidates]
    raw = _reranker.predict(pairs)
    probs = 1 / (1 + np.exp(-np.array(raw)))
    ranked = sorted(zip(candidates, probs), key=lambda x: x[1], reverse=True)
    return [(d, float(s)) for d, s in ranked[:top_n]]


def _build_context(results):
    parts = []
    for d, _ in results:
        meta = d.metadata
        url = meta.get("source_url") or meta.get("source")
        title = meta.get("source_name", "document")
        page = meta.get("page", "?")

        if url and url.startswith("http"):
            citation = f"[{title}, page {page} — {url}]"
        else:
            citation = f"[{title}, page {page}]"

        parts.append(f"{citation} {d.page_content}")
    return "\n\n---\n\n".join(parts)


def _hits_debug(results) -> list[dict]:
    return [
        {
            "rank": i + 1,
            "source_name": d.metadata.get("source_name", "?"),
            "page": d.metadata.get("page", "?"),
            "source_url": d.metadata.get("source_url") or d.metadata.get("source"),
            "content_type": d.metadata.get("content_type", "text"),
            "year": d.metadata.get("year"),
            "doc_type": d.metadata.get("doc_type"),
            "issue": d.metadata.get("issue"),
            "score": round(float(s), 4),
            "content": d.page_content,
        }
        for i, (d, s) in enumerate(results)
    ]


# ============================================================
# "NO ANSWER" DETECTION + RETRY FALLBACK
# ============================================================
MAX_RETRIEVAL_ATTEMPTS = 3   # first search + up to 2 retries on new chunks
FALLBACK_PASSAGES = 3        # passages shown when every attempt fails

# Matched against the answer after normalize_arabic (أ→ا, ة→ه, ى→ي).
_NO_ANSWER_RE = re.compile(
    r"i don'?t have (?:that|this|the|any|enough) information"
    r"|(?:not|isn'?t) (?:found|available|mentioned|provided) in the (?:provided )?(?:documents|context)"
    r"|(?:documents|context) (?:does|do) not (?:contain|mention|provide)"
    r"|no relevant information"
    r"|لا تتوفر|لا يتوفر|غير متوفر|لا املك|ليس لدي|لا توجد (?:اي )?معلومات|لم اجد|لم يتم العثور|لا تحتوي",
    re.IGNORECASE,
)


def _is_no_answer(answer: str) -> bool:
    """True when the LLM returned nothing, or only said it has no information."""
    text = (answer or "").strip()
    if len(text) < 2:
        return True
    # A long answer that mentions a gap somewhere is still an answer.
    return len(text) < 300 and bool(_NO_ANSWER_RE.search(normalize_arabic(text.lower())))


def _closest_passages_answer(hits: list[dict], question: str) -> str:
    """Last resort: quote the best passages found, with citations (no LLM)."""
    arabic = bool(re.search(r"[؀-ۿ]", question))
    if not hits:
        return (
            "لم أجد أي مقطع مرتبط بهذا السؤال في الوثائق. جرّب صياغة أخرى أو كلمات مفتاحية مختلفة."
            if arabic else
            "I couldn't find any passage related to this question in the documents. "
            "Try rephrasing it or using different keywords."
        )

    intro = (
        "لم أجد إجابة مباشرة على هذا السؤال في الوثائق. هذه أقرب المقاطع التي وجدتها:"
        if arabic else
        "I couldn't find a direct answer to this in the documents. "
        "These are the closest passages I found:"
    )
    lines = [intro, ""]
    for n, h in enumerate(hits[:FALLBACK_PASSAGES], 1):
        excerpt = re.sub(r"\s+", " ", h.get("content", "")).strip()
        if len(excerpt) > 350:
            excerpt = excerpt[:350].rsplit(" ", 1)[0] + "…"
        url = h.get("source_url")
        if url and str(url).startswith("http"):
            cite = f"[source: {url} ]"
        else:
            cite = f"[source: {h.get('source_name', '?')}, page {h.get('page', '?')}]"
        lines.append(f"{n}. {excerpt} {cite}")
    return "\n".join(lines)


def _retry_queries(search_query: str, question: str) -> list[str]:
    """Query variants for retries: expanded query, original question, bare keywords."""
    question = numbers_to_digits(question)
    variants = [numbers_to_digits(search_query or ""), question, " ".join(tokenize(question))]
    out = []
    for v in variants:
        v = (v or "").strip()
        if v and v not in out:
            out.append(v)
    return out or [question]

# ============================================================
# GRAPH STATE
# ============================================================
class RAGState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context: str
    search_query: str
    use_expansion: bool
    top_k: int
    temperature: float
    llm_key: str
    intent: str
    chart_data: dict
    computed_result: str
    debug: dict
    seen_chunks: list   # keys of chunks already given to the LLM this turn
    filters: dict       # {"year", "doc_type", "issue"} chosen in the sidebar


# ============================================================
# SAFE EXPRESSION EVALUATION
# ============================================================
_EXPR_BLACKLIST = re.compile(
    r"(__|import|exec|eval\(|open\(|os\.|sys\.|globals|locals|input\(|"
    r"subprocess|requests|getattr|setattr|delattr|compile|memoryview|"
    r"breakpoint|help\(|exit|quit|\bwhile\b|\bfor\b|lambda)",
    re.IGNORECASE,
)


def _safe_eval(expression: str, df: pd.DataFrame):
    """Evaluate a pandas expression with no builtins. Raises on anything suspicious."""
    expression = expression.strip().strip("`").rstrip(";").strip()
    if not expression or len(expression) > 800:
        raise ValueError("Expression missing or too long.")
    if _EXPR_BLACKLIST.search(expression):
        raise ValueError("Expression contains disallowed constructs.")
    return eval(expression, {"df": df, "pd": pd, "np": np, "__builtins__": {}}, {})


# ============================================================
# TABLE EXTRACTION (markdown → DataFrame)
# ============================================================
def _extract_tables(context: str) -> list[pd.DataFrame]:
    """Parse markdown tables out of retrieved chunks, robustly."""
    tables = []
    for block in context.split("\n\n---\n\n"):
        # Strip the "[source, page N]" citation that _build_context prepends —
        # it can share a line with the table's first row and corrupt the header.
        block = re.sub(
            r"^\s*\[[^\]]*page[^\]]*\]\s*", "", block, count=1, flags=re.IGNORECASE
        )
        lines = [l for l in block.split("\n") if "|" in l]
        if len(lines) < 2:
            continue
        # A markdown table needs a separator row (---|---)
        sep_idx = next(
            (i for i, l in enumerate(lines) if re.match(r"^\s*\|?[\s:|-]+\|?\s*$", l)
             and "-" in l),
            None,
        )
        if sep_idx is None:
            continue
        header = lines[:sep_idx]
        body = lines[sep_idx + 1:]
        try:
            text = "\n".join(header + body)
            df = pd.read_csv(io.StringIO(text), sep="|", skipinitialspace=True)
            df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
            df.columns = [str(c).strip() for c in df.columns]
            df = df.dropna(how="all")
            # Drop TOTAL rows — they double-count when summing
            # Drop TOTAL/SUBTOTAL rows wherever they appear — not just column 0
            total_mask = df.apply(
                lambda r: r.astype(str).str.upper().str.strip().str.match(
                    r"^(GRAND\s+)?TOTALS?(:|\s|$)", na=False
                ).any(),
                axis=1,
            )
            df = df[~total_mask]
            if not df.empty:
                tables.append(df.reset_index(drop=True))
        except Exception:
            continue
    return tables


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """'1,234' / '$45' / '12%' / '٣٤' → numeric; junk → NaN."""
    s = series.astype(str).str.strip()
    s = (s.str.replace(",", "", regex=False)
           .str.replace("$", "", regex=False)
           .str.replace("€", "", regex=False)
           .str.replace("£", "", regex=False)
           .str.replace("٬", "", regex=False))  # Arabic thousands separator
    pct = s.str.endswith("%")
    s = s.str.rstrip("%").str.strip()
    s = s.str.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    num = pd.to_numeric(s, errors="coerce")
    num = num.where(~pct | (num.abs() <= 1), num / 100.0)
    return num


# ============================================================
# CHART BUILDER (bar / pie / line / area)
# ============================================================
MAX_PIE_SLICES = 10
MAX_BARS = 15
MAX_CHART_POINTS = 50


def _chart_type_from_question(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ("pie", "donut", "doughnut", "share", "proportion", "percentage of")):
        return "pie"
    if any(k in q for k in ("line", "trend", "over time", "over the years", "monthly")):
        return "line"
    if "area" in q:
        return "area"
    if any(k in q for k in ("scatter", "correlation", "each", "relationship between")):
        return "scatter"
    return "bar"  # default & safest


def _clean_label(value) -> str:
    s = str(value).strip()
    return s if s and s.lower() != "nan" else "?"


def _build_chart_data(result, chart_type: str, title: str):
    """
    Turn a pandas result into a validated chart_data dict (or None).

    Handles: DataFrame (2+ cols), Series, scalars (no chart).
    Pie  → top-N slices + "Other" bucket.
    Bar  → sorted desc, capped at MAX_BARS.
    """
    try:
        if isinstance(result, pd.Series):
            result = result.reset_index()

        if not isinstance(result, pd.DataFrame) or result.empty or len(result.columns) < 2:
            return None

        result = result.dropna(how="any").copy()
        if result.empty:
            return None

        labels = result.iloc[:, 0].map(_clean_label).tolist()

        # --- Multi-series case: 1 label col + 2+ numeric cols ---
        numeric_cols = [
            c for c in result.columns[1:]
            if _coerce_numeric(result[c]).notna().sum() > 0
        ]
        if len(numeric_cols) >= 2 and chart_type in ("bar", "line", "area"):
            series = []
            for c in numeric_cols[:5]:  # cap series count
                vals = _coerce_numeric(result[c])
                series.append({
                    "name": str(c),
                    "values": [float(v) if pd.notna(v) else None for v in vals],
                })
            return {
                "type": chart_type,
                "title": title,
                "labels": labels[:MAX_CHART_POINTS],
                "series": series,
            }

        # --- Single-series case ---
        values = _coerce_numeric(result.iloc[:, 1])
        df = pd.DataFrame({"label": labels, "value": values}).dropna(subset=["value"])
        if df.empty:
            return None

        # Aggregate duplicate labels (defensive)
        df = df.groupby("label", as_index=False)["value"].sum()

        if chart_type == "pie":
            df = df.reindex(df["value"].abs().sort_values(ascending=False).index)
            if len(df) > MAX_PIE_SLICES:
                top = df.head(MAX_PIE_SLICES - 1)
                other = pd.DataFrame([{
                    "label": "Other",
                    "value": df["value"].iloc[MAX_PIE_SLICES - 1:].sum(),
                }])
                df = pd.concat([top, other], ignore_index=True)
        else:
            df = df.sort_values("value", ascending=False).head(MAX_BARS)

        # Reject pathological charts
        if not np.isfinite(df["value"]).all():
            return None

        return {
            "type": chart_type,
            "title": title,
            "labels": df["label"].tolist(),
            "values": [float(v) for v in df["value"]],
        }
    except Exception:
        return None


# ============================================================
# GRAPH NODES
# ============================================================
_EXPANSION_SYSTEM = (
    "You turn a user's question about the Lebanese Official Gazette into ONE standalone search query.\n"
    "Rules:\n"
    "- If the question is in Arabic (formal or Lebanese dialect), write the query in formal Arabic (MSA), "
    "e.g. شو -> ما, في شي -> هل يوجد. If it is in English, keep it in English.\n"
    "- Use the chat history only to resolve pronouns and follow-ups (e.g. 'and the second one?').\n"
    "- Write ALL numbers as Western digits: اربعه -> 4, الفين وخمسه وعشرين -> 2025, "
    "العدد الخامس عشر -> العدد 15.\n"
    "- The question may come from speech recognition. Fix its errors: missing hamza (اريد -> أريد), "
    "ه written for ة (الجريده -> الجريدة), words wrongly joined or split (شوفي -> شو في), and a word that "
    "was clearly misheard (رغم -> رقم before a number).\n"
    "- Keep names, decree/law/issue numbers and dates exactly. Do NOT add page numbers, table numbers, "
    "or anything the user did not ask.\n"
    "Return ONLY the query, on one line, with no explanation."
)


def expand_query_node(state: RAGState):
    """Rewrite the question into a clean search query (MSA, digits, typos fixed).

    Runs on every question when query expansion is on, including the first
    one of a chat. Any failure falls back to the question itself.
    """
    last_user = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    fallback = numbers_to_digits(last_user)
    if not state.get("use_expansion", True) or not last_user.strip():
        return {"search_query": fallback}

    llm = _get_llm(0.0, state.get("llm_key", DEFAULT_LLM))
    qe_prompt = ChatPromptTemplate.from_messages([
        ("system", _EXPANSION_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    qe_chain = qe_prompt | llm | StrOutputParser()

    try:
        r = qe_chain.invoke({
            "question": last_user,
            "chat_history": state["messages"][:-1][-6:],  # recent turns are enough for follow-ups
        }).strip()
        half = len(r) // 2
        if r[:half].strip() == r[half:].strip():
            r = r[:half].strip()
        search_query = r.split("\n")[0].strip().strip('"«»')
    except Exception as e:
        print(f"[rag] query expansion failed: {e}")
        search_query = ""

    # Guard against empty or runaway rewrites.
    if not search_query or len(search_query) > 3 * len(last_user) + 40:
        search_query = fallback
    return {"search_query": numbers_to_digits(search_query)}


def classify_intent_node(state: RAGState):
    last_user = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    llm = _get_llm(0.0, state.get("llm_key", DEFAULT_LLM))

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Classify the user's question into one of three categories.\n"
         "Return ONLY one word: simple, table, or stats.\n\n"
         "- simple: a normal question answerable by reading text\n"
         "- table:  a request to see a table's raw content\n"
         "- stats:  a question that requires computation on numbers "
         "(count, sum, mean, max, min, filter, group, compare, or a request for a chart, plot, graph, or visualization)"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    try:
        intent = chain.invoke({"question": last_user}).strip().lower()
    except Exception:
        intent = "simple"

    if intent not in ("simple", "table", "stats"):
        intent = "simple"

    return {"intent": intent}

def reset_turn_node(state: RAGState):
    """Clear per-turn scratch fields so nothing leaks from the previous turn."""
    return {
        "context": "",
        "search_query": "",
        "intent": "",
        "computed_result": None,
        "chart_data": None,
        "debug": {},
        "seen_chunks": [],
    }

def retrieve_node(state: RAGState):
    question = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    query = numbers_to_digits(state.get("search_query") or question)
    top_k = state.get("top_k", TOP_K)
    filters = _clean_filters(state.get("filters"))
    # BM25 also gets the user's own words, so a weak rewrite can't hide a keyword hit.
    results = hybrid_rerank_search(query, top_n=top_k, filters=filters, keyword_extra=question)

    context = _build_context(results) if results else "No relevant information found."

    debug = {
        "search_query": query,
        "original_question": question,
        "filters": filters,
        "embedding_model_key": _state.get("embedding_model_key"),
        "llm_key": state.get("llm_key", DEFAULT_LLM),
        "hits": _hits_debug(results),
        "chart_data": state.get("chart_data"),
    }
    return {
        "context": context,
        "debug": debug,
        "seen_chunks": [_chunk_key(d) for d, _ in results],
    }


def compute_stats_node(state: RAGState):
    context = state.get("context", "")
    last_user = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    title = last_user[:80] + ("..." if len(last_user) > 80 else "")

    # 1. Extract tables
    tables = _extract_tables(context)
    if not tables:
        return {"computed_result": "No tables found in the retrieved context.",
                "chart_data": None}

    combined = pd.concat(tables, ignore_index=True, sort=False)

    # 2. Chart type from the question
    chart_type = _chart_type_from_question(last_user)

    # 3. Hard override for QTY distribution
    qty_col = next(
        (c for c in combined.columns
         if any(k in str(c).lower() for k in ("qty", "quantity"))),
        None,
    )
    q_lower = last_user.lower()
    is_distribution = any(kw in q_lower for kw in [
        "distribution", "pie", "chart", "bar", "breakdown", "how many", "count"
    ])

    result = None
    used_expression = None

    if qty_col and is_distribution:
        try:
            qty = _coerce_numeric(combined[qty_col]).dropna()
            if (qty % 1 == 0).all():          # 2, "2", "2.0" → same slice
                qty = qty.astype(int)
            result = qty.value_counts().sort_index().reset_index()
            result.columns = [qty_col, "count"]
            used_expression = f"df['{qty_col}'].value_counts().reset_index()"
        except Exception:
            result = None

    # 4. LLM planner fallback / general path
    if result is None:
        llm = _get_llm(0.0, state.get("llm_key", DEFAULT_LLM))
        planner_prompt = ChatPromptTemplate.from_messages([
            ("system",
            "You are a pandas expert. Given a user question and a DataFrame `df`, "
            "write a SHORT pandas expression. Return ONLY the expression.\n\n"
            "STRICT RULES:\n"
            "- Do NOT plot anything. Do NOT use .plot(), matplotlib, or seaborn.\n"
            "- The expression must return DATA (a number, string, Series, or DataFrame).\n"
            "- Prefer groupby + .sum()/.mean()/.size() + .reset_index() so the result "
            "has a label column and a numeric value column.\n"
            "- The chart is rendered separately by the app.\n\n"
            "Patterns:\n"
            "- Sum by group:    df.groupby('X')['Y'].sum().reset_index()\n"
            "- Count by group:  df.groupby('X').size().reset_index(name='count')\n"
            "- Distribution:    df['X'].value_counts().reset_index()\n"
            "- Average:         df.groupby('X')['Y'].mean().reset_index()\n"
            "- Single sum:      df['X'].sum()\n"
            "- Single count:    df.shape[0]\n"
            "- Max row:         df.loc[[df['X'].idxmax()]]\n\n"
            "Columns: {columns}\nSample:\n{sample}"),
            ("human", "{question}"),
        ])
        planner = planner_prompt | llm | StrOutputParser()

        try:
            expression = planner.invoke({
                "columns": list(combined.columns),
                "sample": combined.head(5).to_string(),
                "question": last_user,
            }).strip()
        except Exception as e:
            return {"computed_result": f"Planning failed: {e}",
                    "chart_data": None}

        try:
            result = _safe_eval(expression, combined)
            used_expression = expression.strip().strip("`")
        except Exception as e:
            return {"computed_result": f"Computation failed: {e}",
                    "chart_data": None}

    # 5. Format output
    chart_data = _build_chart_data(result, chart_type, title)

    if isinstance(result, pd.Series):
        result = result.reset_index()

    if isinstance(result, pd.DataFrame):
        out = result.copy()
        # Truncate huge tables in the text answer
        if len(out) > 50:
            out = out.head(50)
        result_str = out.to_markdown(index=False)
    else:
        result_str = str(result)

    if used_expression and len(result_str) < 400:
        result_str += f"\n\n_Expression: `{used_expression}`_"

    return {"computed_result": result_str, "chart_data": chart_data}


def generate_answer_node(state: RAGState):
    last_user = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    context = state.get("context", "")
    computed = state.get("computed_result")

    llm = _get_llm(
        state.get("temperature", 0.1),
        state.get("llm_key", DEFAULT_LLM),
    )

    ans_prompt = ChatPromptTemplate.from_messages([
        ("system",
        "You are a historian and data analyst assistant. "
        "Answer using ONLY the context below.\n\n"
        "CITATION RULES:\n"
        "- Each context block begins with a citation in square brackets, "
        "containing the filename, page, and URL.\n"
        "- At the end of each factual sentence, add: [source: <url>]\n"
        "- Use the URL exactly as given in the context. Do not invent or modify URLs.\n"
        "- If no URL is present, cite [source: <filename>, page <page>].\n"
        "- make the URL formt clickable add spaces at the end of the URL\n"
        "- If the context lacks the answer, reply: "
        "'I don't have that information in the provided documents.'\n\n"
        "'always reply with something from retreived documents'\n\n"
        "Do NOT wrap your answer in code blocks.\n\n"
        "Context:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    ans_chain = ans_prompt | llm | StrOutputParser()

    def ask(ctx: str) -> str:
        if computed:
            ctx = f"Computed result:\n{computed}\n\nSource tables:\n{ctx}"
        try:
            return ans_chain.invoke({
                "context": ctx,
                "question": last_user,
                "chat_history": state["messages"][:-1],
            })
        except Exception as e:  # API error / timeout: treat as "no answer" and retry
            print(f"[rag] answer generation failed: {e}")
            return ""

    base_debug = state.get("debug", {}) or {}
    hits = base_debug.get("hits", [])
    all_hits = list(hits)
    seen = set(state.get("seen_chunks") or [])
    search_query = state.get("search_query") or last_user
    queries = _retry_queries(search_query, last_user)
    top_k = state.get("top_k", TOP_K)

    answer = ask(context)
    attempts = [{"query": search_query, "hits": len(hits), "answered": not _is_no_answer(answer)}]

    # Nothing useful came back: search again on chunks not tried yet,
    # with a different form of the question each time.
    while _is_no_answer(answer) and len(attempts) < MAX_RETRIEVAL_ATTEMPTS:
        query = queries[len(attempts) % len(queries)]
        results = hybrid_rerank_search(
            query, top_n=top_k * 2, exclude=seen, filters=state.get("filters"),
            keyword_extra=last_user,
        )
        if not results:
            attempts.append({"query": query, "hits": 0, "answered": False})
            continue
        seen.update(_chunk_key(d) for d, _ in results)
        hits = _hits_debug(results)
        all_hits.extend(hits)
        answer = ask(_build_context(results))
        attempts.append({"query": query, "hits": len(hits), "answered": not _is_no_answer(answer)})
        print(f"[rag] retry {len(attempts) - 1}: '{query[:60]}' -> "
              f"{'answered' if attempts[-1]['answered'] else 'no answer'}")

    # Still nothing: never return an empty reply; quote the closest passages.
    fallback = _is_no_answer(answer)
    if fallback:
        best = sorted(all_hits, key=lambda h: h["score"], reverse=True)
        answer = _closest_passages_answer(best, last_user)
        hits = best[:FALLBACK_PASSAGES]

    debug = {
        **base_debug,
        "hits": hits,                 # chunks behind the final answer
        "attempts": attempts,
        "fallback_passages": fallback,
        "intent": state.get("intent"),
        "computed_result": state.get("computed_result"),
        "chart_data": state.get("chart_data"),
    }
    # Attach chart_data + debug to the message itself, so it survives
    # when the message is reloaded from LangGraph checkpoints.
    message = AIMessage(
        content=answer,
        additional_kwargs={
            "chart_data": state.get("chart_data"),
            "intent": state.get("intent"),
            "computed_result": state.get("computed_result"),
            "debug": debug,
        },
    )

    return {
        "messages": [message],
        "computed_result": state.get("computed_result"),
        "chart_data": state.get("chart_data"),
        "debug": debug,
    }


# ============================================================
# BUILD GRAPH
# ============================================================
def build_rag_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("reset_turn", reset_turn_node)      # <-- new
    workflow.add_node("expand_query", expand_query_node)
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("compute_stats", compute_stats_node)
    workflow.add_node("generate_answer", generate_answer_node)

    workflow.add_edge(START, "reset_turn")                # <-- was START -> expand_query
    workflow.add_edge("reset_turn", "expand_query")       # <-- new
    workflow.add_edge("expand_query", "classify_intent")
    workflow.add_edge("classify_intent", "retrieve")

    workflow.add_conditional_edges(
        "retrieve",
        lambda state: state["intent"],
        {
            "simple": "generate_answer",
            "table":  "generate_answer",
            "stats":  "compute_stats",
        },
    )

    workflow.add_edge("compute_stats", "generate_answer")
    workflow.add_edge("generate_answer", END)

    conn = sqlite3.connect("rag_memory.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return workflow.compile(checkpointer=checkpointer)


rag_app = build_rag_graph()