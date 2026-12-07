
import json
from pathlib import Path

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever


def build_context(retrieved_chunks):

    context_parts = []

    for chunk in retrieved_chunks:

        metadata = chunk.get("metadata", {})

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page")
        chunk_id = chunk.get("chunk_id")

        source_info = f"Source: {source}"

        if page is not None:
            source_info += f" | Page: {page}"

        if chunk_id:
            source_info += f" | Chunk ID: {chunk_id}"

        context_parts.append(
            f"[{source_info}]\n{chunk['text']}"
        )

    return "\n\n".join(context_parts)


def main():

    # 1. Load existing generation results
    input_path = Path(
        "data/evaluation/generation_results.json"
    )

    with input_path.open("r", encoding="utf-8") as file:
        results = json.load(file)

    # 2. Initialize retrieval components
    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 3. Retrieve context for each question
    top_k = results["top_k"]
    min_similarity = results["min_similarity"]

    for item in results["details"]:

        retrieved_chunks = retriever.retrieve(
            query=item["question"],
            top_k=top_k,
            min_similarity=min_similarity
        )

        context = build_context(retrieved_chunks)

        # Add context without changing the original answer
        item["context"] = context

        # Record chunk IDs used for this context
        item["context_chunk_ids"] = [
            chunk["chunk_id"]
            for chunk in retrieved_chunks
        ]

        print(
            f"{item['id']}: "
            f"{len(retrieved_chunks)} chunks retrieved, "
            f"context length = {len(context)} characters"
        )

        if not retrieved_chunks:
            print("  No relevant context retrieved.")

    # 4. Save to a NEW file
    output_path = Path(
        "data/evaluation/generation_results_with_context.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("CONTEXT ENRICHMENT COMPLETED")
    print("=" * 60)

    print(f"Total Questions: {results['total_questions']}")
    print(f"Top K: {top_k}")
    print(f"Threshold: {min_similarity}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
