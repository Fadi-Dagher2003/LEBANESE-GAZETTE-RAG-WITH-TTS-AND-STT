import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

def count_chunks_for_file(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at '{file_path}'")
        return
        
    # Read the local markdown file
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    # Set your exact parameters: 1400 chunk size, 200 overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=200,
        length_function=len,
    )
    
    chunks = splitter.split_text(text)
    
    print(f"📄 File: {os.path.basename(file_path)}")
    print(f"⚙️ Settings: Chunk Size = 1400 | Overlap = 200")
    print(f"📦 Total Chunks Generated: {len(chunks)}")
    return len(chunks)

# Update with your local markdown file name/path
target_file = "data/usek_clean_v2_new.md" 

count_chunks_for_file(target_file)