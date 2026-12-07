
from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever


def main():

    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    query = "How do I configure a firewall?"

    results = retriever.retrieve(
        query=query,
        top_k=3
    )

    print(f"\nQuery: {query}")
    print(f"Retrieved: {len(results)} chunks")

    for index, result in enumerate(results, start=1):

        print(f"\n--- Result {index} ---")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['metadata'].get('source')}")
        print(f"Category: {result['metadata'].get('category')}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()
