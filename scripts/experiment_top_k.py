
from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.evaluation.evaluator import RetrievalEvaluator


def main():
    # 1. Initialize components
    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    evaluator = RetrievalEvaluator(retriever)

    # 2. Define top_k values
    top_k_values = [1, 2, 3, 5]

    # 3. Load evaluation dataset
    import json
    from pathlib import Path

    dataset_path = Path("data/evaluation/retrieval_dataset.json")

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    # 4. Run experiments
    experiment_results = []

    for k in top_k_values:
        print(f"\nRunning experiment: top_k = {k}")

        results = evaluator.evaluate(
            dataset=dataset,
            top_k=k
        )

        experiment_results.append(results)

    # 5. Display comparison
    print("\n" + "=" * 65)
    print("TOP-K EXPERIMENT RESULTS")
    print("=" * 65)

    print(
        f"{'Top-K':<10}"
        f"{'Precision':<18}"
        f"{'Recall':<18}"
        f"{'MRR':<10}"
    )

    print("-" * 65)

    for result in experiment_results:
        print(
            f"{result['top_k']:<10}"
            f"{result['precision_at_k']:<18.4f}"
            f"{result['recall_at_k']:<18.4f}"
            f"{result['mrr']:<10.4f}"
        )

    # 6. Display detailed results
    print("\nDETAILED RESULTS")

    for result in experiment_results:
        print(f"\nTop-K = {result['top_k']}")

        for item in result["details"]:
            print(
                f"{item['id']} | "
                f"Precision: {item['precision_at_k']:.4f} | "
                f"Recall: {item['recall_at_k']:.4f} | "
                f"RR: {item['reciprocal_rank']:.4f}"
            )


if __name__ == "__main__":
    main()
