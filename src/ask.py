"""Query ChromaDB for relevant SOP chunks and generate an answer with Gemini."""

import sys
import time
import chromadb
from google import genai
from google.genai.errors import APIError

from src.config import CHROMA_DIR, COLLECTION_NAME, FALLBACK_MODELS, GEMINI_API_KEY, TOP_K


_COLLECTION = None


def _get_collection():
    """Cache the ChromaDB collection so the embedding model loads only once."""
    global _COLLECTION
    if _COLLECTION is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _COLLECTION = client.get_or_create_collection(name=COLLECTION_NAME)
    return _COLLECTION


def retrieve_context(question: str, top_k: int = TOP_K) -> list[str]:
    """Return the top-k most relevant SOP chunks from ChromaDB."""
    collection = _get_collection()
    results = collection.query(query_texts=[question], n_results=top_k)
    documents = results.get("documents", [[]])
    return documents[0] if documents else []


def ask_sop(question: str) -> tuple[str, list[str]]:
    """Retrieve relevant SOP context and ask Gemini to answer the question."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set. Set it in your environment or .env file.")

    chunks = retrieve_context(question)
    if not chunks:
        return "No SOP documents found in the database. Run `python -m src.ingest` first.", []

    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "You are a helpful Fleet SOP Assistant. Answer the user's question using ONLY "
        "the SOP context below. If the answer is not in the context, reply with:\n"
        "\"Your question may not have been added to the SOP document. "
        "If you want to add it, please update `data/sop_guide.txt` and click 'Re-index SOP Documents', "
        "or contact the Fleet Operations team for assistance.\"\n\n"
        f"SOP Context:\n{context}\n\n"
        f"Question: {question}"
    )

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error: Exception | None = None
    for model in dict.fromkeys(FALLBACK_MODELS):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text or "", chunks
        except APIError as exc:
            last_error = exc
            time.sleep(2)
    raise last_error or RuntimeError("All Gemini models failed.")


if __name__ == "__main__":
    user_question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Ask a question: ")
    answer, used_chunks = ask_sop(user_question)
    print("\nAnswer:\n", answer)
