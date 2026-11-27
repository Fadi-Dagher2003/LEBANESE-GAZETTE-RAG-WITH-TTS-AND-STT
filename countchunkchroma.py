import chromadb

# Connect to the local Chroma database
client = chromadb.PersistentClient(path="./chroma_db_bge_m3_final")

# Get the collection
collection = client.get_collection(name="lebanese_gazette_bge_m3_final")

# Count the chunks
total_chunks = collection.count()

print(f"Total chunks in database: {total_chunks}")