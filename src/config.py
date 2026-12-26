"""Central configuration for the Fleet SOP Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SOP_FILE = DATA_DIR / "sop_guide.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"

# ChromaDB settings
COLLECTION_NAME = "fleet_sop"

# Text chunking settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval & LLM settings
TOP_K = 3
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [LLM_MODEL, "gemini-3.8-flash"]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
