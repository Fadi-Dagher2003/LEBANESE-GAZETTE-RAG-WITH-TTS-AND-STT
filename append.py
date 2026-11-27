from ingest import ingest_multiple

new_files = [
    "data/computer.md",
]

counts = ingest_multiple(
    new_files,
    collection_name="html_only_v1",       # ← same collection
    chunk_size=1400,
    chunk_overlap=200,
    min_words=120,
    embedding_model_key="bge-large",      # ← must match
)
print(counts)