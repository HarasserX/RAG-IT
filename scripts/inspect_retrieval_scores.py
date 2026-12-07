
import json
from pathlib import Path

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever


def main():
    dataset_path = Path("data/evaluation/retrieval_dataset.json")

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    for item in dataset:
        question = item["question"]

        results = retriever.retrieve(
            query=question,
            top_k=5
        )

        print("\n" + "=" * 60)
        print(f"Question: {question}")
        print("=" * 60)

        for rank, chunk in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Similarity: {chunk['similarity']:.4f}")
            print(f"Source: {chunk['metadata'].get('source')}")


if __name__ == "__main__":
    main()
