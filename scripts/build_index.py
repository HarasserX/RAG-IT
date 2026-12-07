
from pathlib import Path

from src.ingestion.loader import load_document
from src.ingestion.cleaner import clean_text
from src.ingestion.chunker import chunk_pages

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore


def main():

    document_dir = Path("data/documents")

    all_chunks = []

    # 1. Load documents
    for file_path in document_dir.iterdir():

        if file_path.suffix.lower() not in {".pdf", ".txt"}:
            continue

        records = load_document(file_path)

        # 2. Clean text
        for record in records:
            record["text"] = clean_text(record["text"])

        # 3. Chunk documents
        chunks = chunk_pages(
            records,
            chunk_size=300,
            overlap=50
        )

        all_chunks.extend(chunks)

    if not all_chunks:
        print("No chunks found. Existing index was not modified.")
        return

    # 4. Generate embeddings
    embedding_engine = EmbeddingEngine()

    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    embeddings = embedding_engine.embed_documents(texts)

    # 5. Reset and rebuild Vector Database
    vector_store = ChromaVectorStore()

    vector_store.reset()

    vector_store.add_chunks(
        all_chunks,
        embeddings
    )

    print(f"Total chunks: {len(all_chunks)}")
    print(f"Total vectors: {vector_store.count()}")

    print("Indexing completed.")


if __name__ == "__main__":
    main()
