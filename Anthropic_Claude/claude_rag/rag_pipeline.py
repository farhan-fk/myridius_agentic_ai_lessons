"""
RAG Pipeline — Anthropic Claude  (Multi-Document)
===================================================
Indexes multiple documents into one ChromaDB collection.
Each chunk carries source metadata so you can see exactly
which document and chunk Claude is drawing from.

Stack:
  sentence-transformers  →  embeddings  (all-MiniLM-L6-v2, 384 dims, local/free)
  ChromaDB               →  persistent vector store  (on disk)
  Claude Haiku           →  generation  (Anthropic API)

Pipeline:
  Step 1 → Load documents  (.txt and/or .pdf)
  Step 2 → Chunk each document  (fixed-size with overlap)
  Step 3 → Embed all chunks  (sentence-transformers)
  Step 4 → Index in ChromaDB  (persistent — skips re-index if already done)
  Step 5 → Interactive Q&A loop  (retrieve → Claude generates with source attribution)

Install:
  pip install anthropic chromadb sentence-transformers pypdf python-dotenv
"""

from pathlib import Path
from anthropic import Anthropic
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────
DOCUMENT_PATHS = [
    Path(__file__).parent / "Profile (30).pdf",    # personal profile / resume
]

EMBED_MODEL   = "all-MiniLM-L6-v2"   # 384 dimensions, ~80 MB, downloads once
CHUNK_SIZE    = 500                    # characters per chunk
CHUNK_OVERLAP = 100                    # overlap between consecutive chunks
TOP_K         = 3                      # chunks to retrieve per query
DB_PATH       = str(Path(__file__).parent / "chroma_db")
COLLECTION    = "rag_multi_docs"
CLAUDE_MODEL  = "claude-haiku-4-5-20251001"
FORCE_REINDEX = True                   # rebuilding — document list changed
# ───────────────────────────────────────────────────────────────────────────

client = Anthropic()


# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DOCUMENTS
# ══════════════════════════════════════════════════════════════════════════

def load_document(path: Path) -> str:
    """Load raw text from a .txt or .pdf file."""
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8")

    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Install pypdf:  pip install pypdf")
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    else:
        raise ValueError(f"Unsupported file type: {suffix}  (use .txt or .pdf)")


def load_all_documents(paths: list[Path]) -> list[dict]:
    """
    Load all documents and return a list of dicts:
      { "filename": str, "text": str }

    Keeping the source name per document lets us tag every chunk
    so that retrieval results show WHICH document each chunk came from.
    """
    docs = []
    for path in paths:
        if not path.exists():
            print(f"  WARNING: {path.name} not found — skipping")
            continue
        text = load_document(path)
        docs.append({"filename": path.name, "text": text})
        print(f"  Loaded: {path.name}  ({len(text):,} characters)")
    return docs


# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — CHUNK TEXT
# ══════════════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into fixed-size overlapping chunks.

    Overlap prevents context from being cut at a boundary — if a sentence
    spans two chunks, both chunks contain it, so retrieval can find it
    regardless of which chunk the query matches.
    """
    chunks, step, start = [], chunk_size - overlap, 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if len(chunk) > 50:
            chunks.append(chunk)
        start += step
    return chunks


def chunk_all_documents(docs: list[dict]) -> list[dict]:
    """
    Chunk every document and return a flat list of chunk dicts:
      { "text": str, "source": str, "chunk_index": int, "global_id": str }

    The global_id is unique across the entire collection so ChromaDB
    can store chunks from multiple documents without ID collisions.
    """
    all_chunks, global_counter = [], 0

    for doc in docs:
        chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"  {doc['filename']}: {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text":        chunk,
                "source":      doc["filename"],
                "chunk_index": i,
                "global_id":   f"{doc['filename']}_chunk_{i}",
            })
            global_counter += 1

    print(f"  Total chunks across all documents: {global_counter}")
    return all_chunks


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — EMBED CHUNKS
# ══════════════════════════════════════════════════════════════════════════

def embed_chunks(all_chunks: list[dict], model_name: str):
    """
    Embed all chunk texts into 384-dimensional vectors.

    We return the embedder object so it can be reused at query time —
    the query must be embedded with the SAME model as the documents,
    otherwise the vector space comparison is meaningless.
    """
    print(f"  Loading embedding model: {model_name}")
    embedder = SentenceTransformer(model_name)

    texts = [c["text"] for c in all_chunks]
    print(f"  Embedding {len(texts)} chunks (batch size 32)...")
    embeddings = embedder.encode(texts, show_progress_bar=True, batch_size=32)

    print(f"  Embedding shape: {embeddings.shape}  ({embeddings.shape[0]} chunks × {embeddings.shape[1]} dims)")
    return embeddings.tolist(), embedder


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — INDEX IN CHROMADB
# ══════════════════════════════════════════════════════════════════════════

def build_index(all_chunks: list[dict], embeddings: list, db_path: str,
                collection_name: str, force: bool):
    """
    Store chunks + embeddings in ChromaDB (persistent on disk).

    On second run, if the collection is already populated and
    FORCE_REINDEX=False, this step is skipped entirely — the data
    is already on disk and just needs to be loaded.
    """
    db = chromadb.PersistentClient(path=db_path)

    if force:
        try:
            db.delete_collection(collection_name)
            print("  Deleted existing collection (FORCE_REINDEX=True)")
        except Exception:
            pass

    collection = db.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    if collection.count() > 0 and not force:
        print(f"  Index already exists ({collection.count()} chunks). Skipping re-index.")
        print("  Tip: set FORCE_REINDEX=True to rebuild after adding new documents.")
        return collection

    collection.upsert(
        ids        = [c["global_id"] for c in all_chunks],
        documents  = [c["text"] for c in all_chunks],
        embeddings = embeddings,
        metadatas  = [{"source": c["source"], "chunk_index": c["chunk_index"]}
                      for c in all_chunks],
    )

    print(f"  Indexed {len(all_chunks)} chunks → ChromaDB at: {db_path}")
    return collection


# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — RETRIEVE + GENERATE
# ══════════════════════════════════════════════════════════════════════════

def retrieve(query: str, collection, embedder, top_k: int) -> list[dict]:
    """
    Embed the query, then find the top-K most similar chunks in ChromaDB.

    The distance is a cosine distance (0 = identical, 2 = opposite).
    We convert to similarity = 1 - distance for readability.
    """
    query_vec = embedder.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append({
            "text":       results["documents"][0][i],
            "source":     results["metadatas"][0][i]["source"],
            "chunk_index":results["metadatas"][0][i]["chunk_index"],
            "similarity": round(1 - results["distances"][0][i], 3),
        })
    return retrieved


def generate_answer(query: str, retrieved: list[dict]) -> str:
    """
    Build a context block from retrieved chunks and ask Claude to answer.

    Each chunk is labelled with its source document so Claude can attribute
    information correctly when the answer draws from multiple documents.
    """
    context_block = "\n\n---\n\n".join(
        f"[Source: {c['source']} | Chunk {c['chunk_index']}]\n{c['text']}"
        for c in retrieved
    )

    system_prompt = (
        "You are a helpful assistant. Answer questions using ONLY the document "
        "context provided. If the context does not contain enough information, "
        "say so clearly. Mention the source document when relevant."
    )

    user_message = f"Context:\n{context_block}\n\nQuestion: {query}"

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=600,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}]
    )
    return response.content[0].text


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  RAG PIPELINE — Anthropic Claude  (Multi-Document)")
    print("="*60)

    # Step 1 — Load
    print(f"\n[STEP 1] Loading {len(DOCUMENT_PATHS)} document(s)...")
    docs = load_all_documents(DOCUMENT_PATHS)
    if not docs:
        print("No documents loaded. Check DOCUMENT_PATHS.")
        return

    # Step 2 — Chunk
    print("\n[STEP 2] Chunking documents...")
    all_chunks = chunk_all_documents(docs)

    # Step 3 — Embed
    print("\n[STEP 3] Embedding chunks...")
    embeddings, embedder = embed_chunks(all_chunks, EMBED_MODEL)

    # Step 4 — Index
    print("\n[STEP 4] Indexing in ChromaDB...")
    collection = build_index(all_chunks, embeddings, DB_PATH, COLLECTION, FORCE_REINDEX)

    # Step 5 — Q&A Loop
    sources_indexed = list({c["source"] for c in all_chunks})
    print("\n[STEP 5] Ready — type 'exit' to quit\n")
    print(f"  Documents : {', '.join(sources_indexed)}")
    print(f"  Embedding : {EMBED_MODEL}  (384 dims)")
    print(f"  Retrieve  : top {TOP_K} chunks per query")
    print(f"  Generate  : {CLAUDE_MODEL}")
    print("="*60 + "\n")

    while True:
        query = input("You: ").strip()

        if not query:
            continue
        if query.lower() in ("exit", "quit", "bye"):
            print("Goodbye!")
            break

        retrieved = retrieve(query, collection, embedder, TOP_K)

        # Show retrieval transparency
        print("\n  Retrieved:")
        for c in retrieved:
            print(f"    [{c['source']} | chunk {c['chunk_index']}]  similarity={c['similarity']}")
        print()

        answer = generate_answer(query, retrieved)
        print(f"Claude: {answer}\n")
        print("-"*60 + "\n")


if __name__ == "__main__":
    main()
