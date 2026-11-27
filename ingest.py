import os
import re
import hashlib
import pdfplumber
import copy
import openpyxl
import arabic_reshaper
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pptx import Presentation
from bidi.algorithm import get_display
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import (
    DOC_PATH, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODELS, DEFAULT_EMBEDDING,
    CHUNK_SIZE, CHUNK_OVERLAP, MIN_WORDS,
)

# Rows of table data per chunk (header is repeated in each chunk)
MAX_TABLE_ROWS = 50
# Set False to disable Arabic visual-order repair if it corrupts your PDFs
REPAIR_ARABIC = True


# ============================================================
# CLEANING
# ============================================================
def repair_arabic_line(line: str) -> str:
    """Fix reversed Arabic text from PDF extraction.

    Conservative: only repairs lines that are PURELY Arabic (no Latin/digits),
    because reversing a mixed line corrupts numbers, prices and URLs.
    """
    if not REPAIR_ARABIC:
        return line
    if not re.search(r"[\u0600-\u06FF]", line):
        return line
    if re.search(r"[A-Za-z0-9]", line):          # mixed line → leave as extracted
        return line
    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", line))
    total_chars = len(line.strip())
    if total_chars == 0 or arabic_chars / total_chars < 0.5:
        return line
    reversed_line = line[::-1]
    reshaped = arabic_reshaper.reshape(reversed_line)
    return get_display(reshaped)


def clean_text(text: str) -> str:
    lines = text.split("\n")
    lines = [repair_arabic_line(l) for l in lines]
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=\w)", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    return text.strip()


# ============================================================
# TABLE FORMATTING & CLEANING
# ============================================================
def sanitize_cell(cell) -> str:
    """Clean cell text so it doesn't break Markdown tables."""
    if not cell:
        return ""
    text = str(cell).strip()
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = text.replace("\n", " ")
    text = text.replace("|", "\\|")
    return text


def format_table_as_text(table) -> str:
    if not table:
        return ""

    cleaned_table = []
    for row in table:
        cleaned_row = [sanitize_cell(c) for c in row]
        if any(cleaned_row):
            cleaned_table.append(cleaned_row)

    if not cleaned_table:
        return ""

    max_cols = max(len(row) for row in cleaned_table)
    normalized_table = [row + [""] * (max_cols - len(row)) for row in cleaned_table]

    header_row = normalized_table[0]
    if not any(header_row):
        header_row = [f"Col {i+1}" for i in range(max_cols)]
        data_start = 0
    else:
        header_row = [h if h else f"Col {i+1}" for i, h in enumerate(header_row)]
        data_start = 1

    lines = ["| " + " | ".join(header_row) + " |"]
    lines.append("|" + "|".join(["---"] * max_cols) + "|")
    for row in normalized_table[data_start:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def chunk_table_rows(
    rows: list[list],
    label: str,
    source_name: str,
    path: str,
    page: int,
    extra_meta: dict | None = None,
) -> list[Document]:
    """Format a table and chunk it if it has more than MAX_TABLE_ROWS data rows.

    Every chunk starts with `[TABLE {label}]` so rag_pipeline's direct
    table lookup (f"[TABLE {n}]") works for ALL formats, not just PDF.
    """
    formatted = format_table_as_text(rows)
    if not formatted:
        return []

    lines = formatted.split("\n")
    header = lines[:2]                              # header + separator
    body = lines[2:]
    if len(body) <= MAX_TABLE_ROWS:
        suffix = f"\n[rows 1-{len(body)}]" if body else ""
        return [Document(
            page_content=f"[TABLE {label}]\n{formatted}{suffix}",
            metadata={**{"page": page, "source": path, "source_name": source_name,
                          "content_type": "table"}, **(extra_meta or {})},
        )]

    docs = []
    for start in range(0, len(body), MAX_TABLE_ROWS):
        part = header + body[start:start + MAX_TABLE_ROWS]
        end = start + len(body[start:start + MAX_TABLE_ROWS])
        docs.append(Document(
            page_content=f"[TABLE {label}]\n" + "\n".join(part) + f"\n[rows {start+1}-{end}]",
            metadata={**{"page": page, "source": path, "source_name": source_name,
                          "content_type": "table",
                          "row_range": f"{start+1}-{end}"}, **(extra_meta or {})},
        ))
    return docs


# ============================================================
# PDF EXTRACTION
# ============================================================
def extract_pdf_tables(page) -> list[list[list]]:
    """Return raw table row-lists (not formatted strings) for chunking later."""
    tables_raw = []
    settings_lined = {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "intersection_y_tolerance": 15,
        "intersection_x_tolerance": 15,
    }
    settings_text = {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
    }

    try:
        tables = page.extract_tables(table_settings=settings_lined)
        if not tables:
            tables = page.extract_tables(table_settings=settings_text)

        for table in tables:
            if table and any(any(cell for cell in row) for row in table):
                tables_raw.append(table)
    except Exception as e:
        print(f"Warning: Failed to extract table on page {page.page_number} - {e}")
    return tables_raw


def extract_pdf(path: str) -> list[Document]:
    source_name = os.path.basename(path)
    docs = []
    table_counter = 0  # GLOBAL across pages — previously reset per page,
                       # causing duplicate [TABLE 1] labels on every page
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text() or ""

            if raw.strip():
                cleaned = clean_text(raw)
                if cleaned:
                    docs.append(Document(
                        page_content=cleaned,
                        metadata={"page": i, "source": path, "source_name": source_name, "content_type": "text"},
                    ))

            for table in extract_pdf_tables(page):
                table_counter += 1
                docs.extend(chunk_table_rows(
                    table, str(table_counter), source_name, path, i,
                ))
    return docs

# ============================================================
# MARKDOWN EXTRACTION
# ============================================================
def extract_markdown(path: str) -> list[Document]:
    """
    Read a .md file as plain text.
    Splits on '## <url>' headers so each page becomes its own Document,
    preserving the URL as metadata (needed for citations).
    """
    source_name = os.path.basename(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    docs = []

    # If the file uses the "## https://..." page convention, split on it
    parts = re.split(r'\n##\s+(https?://\S+)\s*\n', text)

    if len(parts) > 1:
        # Multi-page file: parts = [header, url1, body1, url2, body2, ...]
        for i in range(1, len(parts), 2):
            url = parts[i].strip()
            body = parts[i + 1] if i + 1 < len(parts) else ""
            body = body.strip()
            if not body:
                continue
            docs.append(Document(
                page_content=body,
                metadata={
                    "source": path,
                    "source_name": source_name,
                    "source_url": url,
                    "content_type": "text",
                    "page": i // 2 + 1,          # keep numeric page for merge logic
                },
            ))
    else:
        # Single-page markdown — treat whole file as one Document
        cleaned = text.strip()
        if cleaned:
            docs.append(Document(
                page_content=cleaned,
                metadata={
                    "source": path,
                    "source_name": source_name,
                    "content_type": "text",
                    "page": 1,
                },
            ))

    return docs
# ============================================================
# DOCX EXTRACTION
# ============================================================
def extract_docx(path: str) -> list[Document]:
    source_name = os.path.basename(path)
    doc = DocxDocument(path)
    docs = []
    current_page = 1
    recent_text_buffer = ""
    table_counter = 0

    for child in doc.element.body:
        if child.tag.endswith("p"):
            p = Paragraph(child, doc)
            text = p.text.strip()
            xml_str = child.xml
            has_page_break = 'type="page"' in xml_str or "lastRenderedPageBreak" in xml_str

            if text:
                cleaned = clean_text(text)
                if cleaned:
                    recent_text_buffer = cleaned  # store CLEANED text as caption
                    docs.append(Document(
                        page_content=cleaned,
                        metadata={"page": current_page, "source": path, "source_name": source_name, "content_type": "text"},
                    ))

            if has_page_break:
                current_page += 1

        elif child.tag.endswith("tbl"):
            table_counter += 1
            table = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]

            if any(any(c for c in row) for row in rows):
                caption = recent_text_buffer if recent_text_buffer else f"Table {table_counter}"
                t_docs = chunk_table_rows(
                    rows, str(table_counter), source_name, path, current_page,
                    extra_meta={"table_index": table_counter},
                )
                # Prepend the caption line to the first chunk
                if t_docs:
                    first = t_docs[0]
                    first.page_content = first.page_content.replace(
                        f"[TABLE {table_counter}]\n",
                        f"[TABLE {table_counter}] {caption}\n", 1,
                    )
                docs.extend(t_docs)

    return docs


# ============================================================
# EXCEL EXTRACTION
# ============================================================
def extract_excel(path: str) -> list[Document]:
    source_name = os.path.basename(path)
    wb = openpyxl.load_workbook(path, data_only=True)
    docs = []
    table_counter = 0  # GLOBAL across sheets (was missing → sheets had no [TABLE n] label)

    for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
        sheet = wb[sheet_name]
        all_rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c).strip() if c is not None else "" for c in row]
            if any(cells):
                all_rows.append(cells)

        if not all_rows:
            continue

        headers = all_rows[0]
        data_rows = all_rows[1:]

        if not data_rows:
            formatted = format_table_as_text([headers])
            if formatted:
                table_counter += 1
                docs.append(Document(
                    page_content=f"[TABLE {table_counter}] [SHEET] {sheet_name}\n{formatted}",
                    metadata={"page": sheet_idx, "source": path, "source_name": source_name,
                              "content_type": "table", "sheet_name": sheet_name},
                ))
            continue

        table_counter += 1
        t_docs = chunk_table_rows(
            all_rows, str(table_counter), source_name, path, sheet_idx,
            extra_meta={"sheet_name": sheet_name},
        )
        # Label with sheet name so humans can see where it came from
        for d in t_docs:
            d.page_content = d.page_content.replace(
                f"[TABLE {table_counter}]\n",
                f"[TABLE {table_counter}] [SHEET] {sheet_name}\n", 1,
            )
        docs.extend(t_docs)

    return docs


# ============================================================
# POWERPOINT EXTRACTION
# ============================================================
def extract_pptx(path: str) -> list[Document]:
    source_name = os.path.basename(path)
    docs = []
    prs = Presentation(path)
    table_counter = 0  # GLOBAL across slides

    for i, slide in enumerate(prs.slides, start=1):
        text_buffer = []

        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                cleaned = clean_text(shape.text)
                if cleaned:
                    text_buffer.append(cleaned)

            if getattr(shape, "has_table", False):
                table_counter += 1
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                t_docs = chunk_table_rows(
                    rows, str(table_counter), source_name, path, i,
                    extra_meta={"slide": i},
                )
                for d in t_docs:
                    d.page_content = d.page_content.replace(
                        f"[TABLE {table_counter}]\n",
                        f"[TABLE {table_counter}] [SLIDE {i}]\n", 1,
                    )
                docs.extend(t_docs)

        if slide.has_notes_slide:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                text_buffer.append(f"[NOTES] {notes_text}")

        if text_buffer:
            docs.append(Document(
                page_content="\n".join(text_buffer),
                metadata={"page": i, "source": path, "source_name": source_name, "content_type": "text"},
            ))

    return docs


# ============================================================
# UNIFIED LOADER
# ============================================================
def load_document(path: str) -> list[Document]:
    lower = path.lower()
    if lower.endswith(".pdf"):
        return extract_pdf(path)
    elif lower.endswith(".docx"):
        return extract_docx(path)
    elif lower.endswith(".xlsx"):
        return extract_excel(path)
    elif lower.endswith(".pptx"):
        return extract_pptx(path)
    elif lower.endswith(".md") or lower.endswith(".markdown"):
        return extract_markdown(path) 
    else:
        raise ValueError(f"Unsupported file type: {path}. Use .pdf, .docx, .xlsx, or .pptx")


# ============================================================
# CHUNKING
# ============================================================
def get_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "۔", ".", "؟", "!", "،", " ", ""],
    )


def chunk_docs(docs: list[Document]) -> list[Document]:
    text_docs = [d for d in docs if d.metadata.get("content_type") != "table"]
    table_docs = [d for d in docs if d.metadata.get("content_type") == "table"]
    splitter = get_splitter(CHUNK_SIZE, CHUNK_OVERLAP)
    text_chunks = splitter.split_documents(text_docs) if text_docs else []
    return text_chunks + table_docs


# ============================================================
# REJOIN + ENRICH
# ============================================================
def rejoin_sentences(text: str) -> str:
    if "[TABLE" in text:
        return text.strip()
    pattern = r"([.!?؟])\s*\n\n\s*(?=[A-ZÀ-ÖØ-Þa-zà-öø-ÿ\u0600-\u06FF])"
    text = re.sub(pattern, r"\1 ", text)
    return text.strip()


def enrich(chunks: list[Document]) -> list[Document]:
    for i, c in enumerate(chunks):
        c.page_content = rejoin_sentences(c.page_content)
        text = c.page_content
        c.metadata.update({
            "chunk_id": f"chk_{i:04d}",
            "chunk_index": i,
            "char_count": len(text),
            "word_count": len(text.split()),
            "content_hash": hashlib.md5(text.encode()).hexdigest(),
        })
    return chunks


# ============================================================
# MERGE SMALL CHUNKS
# ============================================================
def merge_small_chunks(chunks: list[Document], min_words: int = 120, max_words: int = 400) -> list[Document]:
    merged = []
    buffer = None

    for c in chunks:
        is_table = "[TABLE" in c.page_content or "[SHEET]" in c.page_content
        same_source = (
            buffer is not None
            and buffer.metadata.get("source") == c.metadata.get("source")
        )
        # NEW: never merge across pages — citations must stay exact
        same_page = (
            buffer is not None
            and buffer.metadata.get("page") == c.metadata.get("page")
        )

        next_word_count = len(c.page_content.split()) if not is_table else 0

        if buffer is None:
            buffer = copy.deepcopy(c)
        elif (
            buffer.metadata["word_count"] < min_words
            and not is_table
            and "[TABLE" not in buffer.page_content
            and "[SHEET]" not in buffer.page_content
            and same_source
            and same_page                      # <-- the fix
            and (buffer.metadata["word_count"] + next_word_count) <= max_words
        ):
            buffer.page_content += " " + c.page_content
            buffer.metadata["word_count"] = len(buffer.page_content.split())
            buffer.metadata["char_count"] = len(buffer.page_content)
            buffer.metadata["content_hash"] = hashlib.md5(buffer.page_content.encode()).hexdigest()
        else:
            merged.append(buffer)
            buffer = copy.deepcopy(c)

    if buffer:
        merged.append(buffer)

    for i, c in enumerate(merged):
        c.metadata["chunk_id"] = f"chk_{i:04d}"
        c.metadata["chunk_index"] = i
    return merged


# ============================================================
# EMBEDDING & INGESTION
# ============================================================
_emb_cache = {}


def _get_embedding_model(model_key: str):
    """Load a HuggingFace embedding model by key — CACHED at module level.

    Without this, every ingest call reloads the model into RAM, and you can
    end up holding two copies of the same embedding model (one here, one in
    rag_pipeline) during a session.
    """
    if model_key not in _emb_cache:
        model_name = EMBEDDING_MODELS.get(model_key, EMBEDDING_MODELS[DEFAULT_EMBEDDING])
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


def _ingest_core(
    doc_paths: list[str],
    collection_name: str,
    chunk_size: int,
    chunk_overlap: int,
    min_words: int,
    embedding_model_key: str,
) -> dict:
    
    # --- 1. EXTRACTION & CHUNKING ---
    all_docs = []
    for path in doc_paths:
        docs = load_document(path)
        if not docs:
            raise ValueError(
                f"No content extracted from '{os.path.basename(path)}'. "
                f"If it's a scanned PDF, it needs OCR first."
            )
        all_docs.extend(docs)

    splitter = get_splitter(chunk_size, chunk_overlap)
    text_docs = [d for d in all_docs if d.metadata.get("content_type") != "table"]
    table_docs = [d for d in all_docs if d.metadata.get("content_type") == "table"]
    text_chunks = splitter.split_documents(text_docs) if text_docs else []
    
    chunks = enrich(text_chunks + table_docs)
    chunks = merge_small_chunks(chunks, min_words=min_words)

    if not chunks:
        raise ValueError("Chunking produced zero chunks — check the document content.")

    per_doc_counts = {}
    for c in chunks:
        sn = c.metadata.get("source_name", "unknown")
        per_doc_counts[sn] = per_doc_counts.get(sn, 0) + 1

    # --- 2. EMBEDDING WITH PROGRESS BAR ---
    emb = _get_embedding_model(embedding_model_key)
    emb_name = EMBEDDING_MODELS[embedding_model_key]

    print(f"\nEmbedding {len(chunks)} chunks using {emb_name}...")
    
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [f"id_{i}" for i in range(len(chunks))]

    # Embed manually in batches so we can update the progress bar
    batch_size = 16 # Matches your encode_kwargs batch_size
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Progress", unit="batch"):
        batch_texts = texts[i : i + batch_size]
        batch_embeddings = emb.embed_documents(batch_texts)
        embeddings.extend(batch_embeddings)

    # --- 3. STORE IN CHROMA ---
    print("\nSaving to Chroma database...")
    
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=emb,
        persist_directory=CHROMA_DIR,
        collection_metadata={
            "hnsw:space": "cosine",
            "embedding_model": emb_name,
            "embedding_model_key": embedding_model_key,
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
            "chunk_count": len(chunks),
            "sources": ", ".join(per_doc_counts.keys()),
        },
    )

    # Add directly using the pre-calculated embeddings
    vectorstore._collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=texts
    )
    
    print("✅ Done saving!")
    return per_doc_counts


def ingest_pdf(
    doc_path: str,
    collection_name: str,
    chunk_size: int = 1400,
    chunk_overlap: int = 200,
    min_words: int = 120,
    embedding_model_key: str = DEFAULT_EMBEDDING,
) -> int:
    """Ingest a single document (any supported format). Returns chunk count."""
    counts = _ingest_core(
        [doc_path], collection_name,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        min_words=min_words, embedding_model_key=embedding_model_key,
    )
    return sum(counts.values())


def ingest_multiple(
    doc_paths: list[str],
    collection_name: str,
    chunk_size: int = 1400,
    chunk_overlap: int = 200,
    min_words: int = 120,
    embedding_model_key: str = DEFAULT_EMBEDDING,
) -> dict:
    return _ingest_core(
        doc_paths, collection_name,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        min_words=min_words, embedding_model_key=embedding_model_key,
    )


# ============================================================
# CLI
# ============================================================
def main():
    if isinstance(DOC_PATH, list):
        print(f"Extracting MULTIPLE docs ({len(DOC_PATH)} files)...")
        counts = ingest_multiple(
            DOC_PATH, COLLECTION_NAME,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            min_words=MIN_WORDS,
        )
        print(f"✅ Done. Chunks per source: {counts}")
    else:
        print(f"Extracting SINGLE doc: {DOC_PATH}...")
        n = ingest_pdf(
            DOC_PATH, COLLECTION_NAME,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            min_words=MIN_WORDS,
        )
        print(f"✅ Done. {n} chunks stored.")


if __name__ == "__main__":
    main()