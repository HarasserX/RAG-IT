
import json
from pathlib import Path

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.generation.llm import OpenAIClient
from src.generation.rag_pipeline import RAGPipeline
from src.evaluation.generation_evaluator import GenerationEvaluator


def main():

    # 1. Load generation dataset
    dataset_path = Path(
        "data/evaluation/generation_dataset.json"
    )

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    # 2. Initialize RAG components
    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    llm_client = OpenAIClient()

    rag_pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client
    )

    # 3. Initialize evaluator
    evaluator = GenerationEvaluator(rag_pipeline)

    # 4. Run evaluation
    results = evaluator.evaluate(
        dataset=dataset,
        top_k=3,
        min_similarity=0.825
    )

    # 5. Save results
    output_path = Path(
        "data/evaluation/generation_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 60)
    print("GENERATION EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Total Questions: {results['total_questions']}")
    print(f"Top K: {results['top_k']}")
    print(f"Threshold: {results['min_similarity']}")
    print(f"Output: {output_path}")

    # 6. Display concise results
    for item in results["details"]:

        print("\n" + "-" * 60)
        print(f"Question ID: {item['id']}")
        print(f"Question: {item['question']}")
        print(f"Answerable: {item['answerable']}")
        print(f"Retrieved Chunks: {len(item['retrieved_chunks'])}")
        print(f"Answer: {item['answer']}")

        print("Sources:")

        for source in item["sources"]:
            print(f"  - {source['source']}")


if __name__ == "__main__":
    main()
