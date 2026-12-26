"""Ingest SOP documents into the local ChromaDB vector store."""

from pathlib import Path
import chromadb

from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, SOP_FILE


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_sop(file_path: Path = SOP_FILE) -> int:
    """Read an SOP text file, chunk it, and upsert into ChromaDB."""
    if not file_path.exists():
        raise FileNotFoundError(f"SOP file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError(f"SOP file is empty: {file_path}. Add content before indexing.")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids = [f"{file_path.stem}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file_path.name, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)
    return len(chunks)


if __name__ == "__main__":
    count = ingest_sop()
    print(f"Successfully ingested {count} chunks into '{COLLECTION_NAME}' at {CHROMA_DIR}")
