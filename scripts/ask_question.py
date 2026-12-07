
from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever

from src.generation.llm import OpenAIClient
from src.generation.rag_pipeline import RAGPipeline


def main():

    print("=" * 50)
    print("IT Knowledge Intelligence RAG System")
    print("=" * 50)

    # 1. Initialize Embedding Engine
    embedding_engine = EmbeddingEngine()

    # 2. Connect to existing Vector Database
    vector_store = ChromaVectorStore()

    # 3. Initialize Retriever
    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 4. Initialize LLM Client
    llm_client = OpenAIClient()

    # 5. Initialize RAG Pipeline
    rag_pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client
    )

    print(f"Knowledge Base: {vector_store.count()} vectors")

    # 6. Get user question
    question = input("\nEnter your question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    print("\nSearching knowledge base...")
    
    # 7. Execute RAG Pipeline
    result = rag_pipeline.ask(
        question=question,
        top_k=3,
        min_similarity=0.825
    )

    # 8. Display answer
    print("\n" + "=" * 50)
    print("ANSWER")
    print("=" * 50)

    print(result["answer"])

    # 9. Display sources
    print("\n" + "=" * 50)
    print("SOURCES")
    print("=" * 50)

    if not result["sources"]:
        print("No sources found.")

    else:
        for index, source in enumerate(result["sources"], start=1):

            print(f"\n[{index}] {source['source']}")

            if source["page"] is not None:
                print(f"    Page: {source['page']}")

            print(f"    Chunk ID: {source['chunk_id']}")

            if source["similarity"] is not None:
                print(
                    f"    Similarity: "
                    f"{source['similarity']:.4f}"
                )

    print("\n" + "=" * 50)
    print(
        f"Retrieved chunks: {result['retrieved_chunks']}"
    )


if __name__ == "__main__":
    main()
