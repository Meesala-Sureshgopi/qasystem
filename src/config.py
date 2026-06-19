import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Paths
DATA_DIR = "data"
INDEX_PATH = "index.pkl"

# Chunking Config
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# BM25 Config
BM25_K1 = 1.5
BM25_B = 0.75
TOP_K_RETRIEVAL = 20  # Number of docs to retrieve via BM25
TOP_K_RERANK = 5  # Number of docs to keep after re-ranking and pass to LLM

# Gemini Config
GEMINI_MODEL = "gemma-4-31b-it"

# Cost Math Baseline (Assuming avg token is ~4 chars)
# standard RAG uses embeddings ($0.00002/1k tokens for indexing and query)
# + LLM query cost.
def calculate_cost(tokens_used: int) -> float:
    # Gemini 2.5 flash approximate cost per million tokens: $0.075 for input, $0.30 for output
    # Just a basic estimation for reporting
    return (tokens_used / 1_000_000) * 0.15 
