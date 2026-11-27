import os

def analyze_markdown_file(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at '{file_path}'")
        return
        
    # Read the markdown file with UTF-8 encoding
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    total_chars = len(text)
    total_lines = text.count("\n") + 1
    total_words = len(text.split())
    
    print(f"📄 File: {os.path.basename(file_path)}")
    print(f"----------------------------------------")
    print(f"🔤 Total Characters: {total_chars:,}")
    print(f"📝 Total Words:      {total_words:,}")
    print(f"줄 Total Lines:      {total_lines:,}")
    
    # Optional file size on disk
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"💾 File Size on Disk: {file_size_mb:.2f} MB")

# 👉 Change this to your local markdown file name (e.g., "2026Gazette.md")
target_file = "data/2026Gazette.md" 

analyze_markdown_file(target_file)