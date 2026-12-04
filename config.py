import os
from dotenv import load_dotenv

load_dotenv()

# API
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_PROVIDERS = {
    # Existing Groq models
    "gpt-oss-120b": {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "label": "GPT-OSS 120B (best reasoning)",
    },
    "gpt-oss-20b": {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "label": "GPT-OSS 20B (fastest)",
    },
    "qwen-3.8-27b": {
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
        "label": "qwen-3.8-27b",
    },
    
    # Local Ollama models
    "granite3.1-dense": {
        "provider": "ollama",
        "model": "granite3.1-dense:8b",
        "label": "Granite 3.1 Dense 8B (Local Ollama)",
    },
    "falcon3": {
        "provider": "ollama",
        "model": "falcon3:7b",
        "label": "Falcon 3 7B (Local Ollama)",
    },
    "aya-expanse": {
        "provider": "ollama",
        "model": "aya-expanse:8b",
        "label": "Aya Expanse 8B (Local Ollama)",
    },
    "aya": {
        "provider": "ollama",
        "model": "aya:8b",
        "label": "Aya 8B (Local Ollama)",
    },
    "deepseek-r1": {
        "provider": "ollama",
        "model": "deepseek-r1:7b",
        "label": "DeepSeek R1 7B (Local Ollama)",
    },
    "command-r7b-arabic": {
        "provider": "ollama",
        "model": "command-r7b-arabic:latest",
        "label": "Command R7B Arabic (Local Ollama)",
    },
    "qwen2.5": {
        "provider": "ollama",
        "model": "qwen2.5:7b",
        "label": "Qwen 2.5 7B (Local Ollama)",
    },
    "gemma2": {
        "provider": "ollama",
        "model": "gemma2:9b",
        "label": "Gemma 2 9B (Local Ollama)",
    },
    "mistral": {
        "provider": "ollama",
        "model": "mistral:7b",
        "label": "Mistral 7B (Local Ollama)",
    },
    "llama3.1": {
        "provider": "ollama",
        "model": "llama3.1:8b",
        "label": "Llama 3.1 8B (Local Ollama)",
    },
    "phi4-mini": {
        "provider": "ollama",
        "model": "phi4-mini:3.8b-q4_K_M",
        "label": "Phi-4 Mini 3.8B (Local Ollama)",
    },
    "qwen3-8b": {
        "provider": "ollama",
        "model": "qwen3:8b-q4_K_M",
        "label": "Qwen 3 8B (Local Ollama)",
    },
    "qwen3.5-4b": {
        "provider": "ollama",
        "model": "qwen3.5:4b",
        "label": "Qwen 3.5 4B (Local Ollama)",
    },
    "qwen3-0.6b": {
        "provider": "ollama",
        "model": "qwen3:0.6b",
        "label": "Qwen 3 0.6B (Local Ollama)",
    }
}

DEFAULT_LLM = "gpt-oss-120b"

# Models
# Available embedding models for comparison
# Same architecture (BGE), different dimensions
EMBEDDING_MODELS = {
    "bge-small":  "BAAI/bge-small-en-v1.5",    # 384 dims  — fast, low storage
    "bge-base":   "BAAI/bge-base-en-v1.5",     # 768 dims  — balanced, default
    "bge-large":  "BAAI/bge-large-en-v1.5",    # 1024 dims — best quality, slower
    "bge-m3":     "BAAI/bge-m3",               # Multilingual (Arabic + 100 langs)
}

# Default embedding model
DEFAULT_EMBEDDING = "bge-m3"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Paths
#DOC_PATH = "data/usek_clean_v2_new.md"
#CHROMA_DIR = "./chroma_db"
#COLLECTION_NAME = "html_only_v1"

#DOC_PATH = "data/2026Gzette.md"
#CHROMA_DIR = "./chroma_db"
#COLLECTION_NAME = "lebanese_gazette1"

DOC_PATH = "data/2026Gzette.md"
CHROMA_DIR = "./chroma_db_bge_m3_final_new_local"
COLLECTION_NAME = "lebanese_gazette_bge_m3_final_new_local"

# Search filters: gazette doc_type -> label shown in the UI
DOC_TYPE_LABELS = {45: "Part 1", 46: "Part 2"}

# Retrieval
TOP_K = 3
TOTAL_CANDIDATES = 15

# Chunking
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 200
MIN_WORDS = 0

# Voice services (see voice/stt_server.py and voice/tts_server.py)
STT_URL = os.getenv("STT_URL", "http://127.0.0.1:8001")
TTS_URL = os.getenv("TTS_URL", "http://127.0.0.1:8002")