import chromadb
import os
from tqdm import tqdm

# ---------------- CONFIG ----------------
# Source 1 (First Database)
DB_1_DIR = "./chroma_db_bge_m3_2025"
COLLECTION_1 = "lebanese_gazette_bge_m3_2025full"

# Source 2 (Second Database)
DB_2_DIR = "./chroma_db_bge_m3"
COLLECTION_2 = "lebanese_gazette_bge_m3_2026full"

# Target (The New Merged Database)
TARGET_DB_DIR = "./chroma_db"
NEW_COLLECTION_NAME = "lebanese_gazette1"

def copy_collection(source_client, source_col_name, target_col):
    """Fetches all data from a source collection and adds it to the target."""
    print(f"\nFetching data from collection: '{source_col_name}'...")
    
    try:
        source_col = source_client.get_collection(name=source_col_name)
    except Exception as e:
        print(f"⚠️ Could not find collection '{source_col_name}': {e}")
        return

    # 1. Get all data (embeddings, documents, metadata)
    data = source_col.get(include=["embeddings", "documents", "metadatas"])
    
    total = len(data["ids"])
    if total == 0:
        print("Collection is empty. Skipping.")
        return

    print(f"Found {total} chunks. Adding to new database...")

    # 2. Prepare data (we add a prefix to the IDs to prevent collisions between databases)
    prefix = source_col_name + "_"
    new_ids = [prefix + old_id for old_id in data["ids"]]
    
    # 3. Insert in batches of 5000 to avoid memory limits
    batch_size = 5000
    for i in tqdm(range(0, total, batch_size), desc="Merging"):
        target_col.add(
            ids=new_ids[i:i+batch_size],
            embeddings=data["embeddings"][i:i+batch_size],
            documents=data["documents"][i:i+batch_size],
            metadatas=data["metadatas"][i:i+batch_size]
        )
    print(f"✅ Finished merging {total} chunks from '{source_col_name}'")


def main():
    print("Connecting to databases...")
    # Connect to the two source databases
    client1 = chromadb.PersistentClient(path=DB_1_DIR)
    client2 = chromadb.PersistentClient(path=DB_2_DIR)
    
    # Create/connect to the new target database
    os.makedirs(TARGET_DB_DIR, exist_ok=True)
    target_client = chromadb.PersistentClient(path=TARGET_DB_DIR)

    # Create the new target collection
    print(f"Creating new target collection: '{NEW_COLLECTION_NAME}'...")
    # We use the exact same settings as your BGE-M3 setup
    target_col = target_client.create_collection(
        name=NEW_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"} 
    )

    # Copy from DB 1
    copy_collection(client1, COLLECTION_1, target_col)
    
    # Copy from DB 2
    copy_collection(client2, COLLECTION_2, target_col)

    print("\n" + "="*40)
    print(f"🎉 ALL DONE! New database created at: {TARGET_DB_DIR}")
    print(f"New collection name: {NEW_COLLECTION_NAME}")
    print(f"Total chunks in new collection: {target_col.count()}")
    print("="*40)

if __name__ == "__main__":
    main()