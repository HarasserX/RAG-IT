
import json
from pathlib import Path

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.evaluation.evaluator import RetrievalEvaluator


def format_metric(value):
    """Format a metric safely, including None values."""
    if value is None:
        return "N/A"

    return f"{value:.4f}"


def format_threshold(value):
    if value is None:
        return "No Filter"

    return f"{value:.3f}"


def print_summary(all_results):

    print("\n" + "=" * 100)
    print("SIMILARITY THRESHOLD EXPERIMENT")
    print("=" * 100)

    header = (
        f"{'Threshold':<12}"
        f"{'Avg Chunks':<14}"
        f"{'Precision@3':<15}"
        f"{'Recall@3':<13}"
        f"{'MRR':<12}"
        f"{'Unanswerable Rate':<20}"
    )

    print(header)
    print("-" * 100)

    for results in all_results:

        total_retrieved = sum(
            len(item["retrieved_ids"])
            for item in results["details"]
        )

        avg_retrieved = (
            total_retrieved / results["total_questions"]
        )

        print(
            f"{format_threshold(results['min_similarity']):<12}"
            f"{avg_retrieved:<14.2f}"
            f"{format_metric(results['precision_at_k']):<15}"
            f"{format_metric(results['recall_at_k']):<13}"
            f"{format_metric(results['mrr']):<12}"
            f"{format_metric(results['unanswerable_retrieval_rate']):<20}"
        )


def print_detailed_results(results):

    threshold = format_threshold(results["min_similarity"])

    print("\n" + "=" * 80)
    print(f"DETAILED RESULTS - Threshold: {threshold}")
    print("=" * 80)

    for item in results["details"]:

        question_type = (
            "Answerable"
            if item["answerable"]
            else "Unanswerable"
        )

        print(f"\nQuestion ID: {item['id']}")
        print(f"Type:        {question_type}")
        print(f"Question:    {item['question']}")
        print(f"Retrieved:   {len(item['retrieved_ids'])} chunks")

        if item["answerable"]:

            print(
                "Precision@K: "
                f"{format_metric(item['precision_at_k'])}"
            )

            print(
                "Recall@K:    "
                f"{format_metric(item['recall_at_k'])}"
            )

            print(
                "Reciprocal Rank: "
                f"{format_metric(item['reciprocal_rank'])}"
            )

        else:

            retrieved = bool(item["retrieved_ids"])

            print(
                "Retrieved chunks found: "
                f"{'Yes' if retrieved else 'No'}"
            )

        print("Retrieved Chunks:")

        for chunk in item["retrieved_chunks"]:

            print(
                f"  ID: {chunk['chunk_id']} | "
                f"Similarity: {chunk['similarity']:.4f}"
            )


def main():

    # 1. Load evaluation dataset
    dataset_path = Path(
        "data/evaluation/retrieval_dataset.json"
    )

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    # 2. Initialize retrieval components
    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 3. Initialize evaluator
    evaluator = RetrievalEvaluator(retriever)

    # 4. Define threshold experiments
    thresholds = [
        None,
        0.80,
        0.81,
        0.82,
        0.825,
        0.83,
        0.835,
        0.84,
        0.85
    ]

    all_results = []

    # 5. Run experiments
    for threshold in thresholds:

        print(
            f"\nRunning experiment: "
            f"Threshold = {format_threshold(threshold)}"
        )

        results = evaluator.evaluate(
            dataset=dataset,
            top_k=3,
            min_similarity=threshold
        )

        all_results.append(results)

    # 6. Display comparison summary
    print_summary(all_results)

    # Save all threshold experiment results
    output_path = Path(
        "data/evaluation/retrieval_threshold_results.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "total_questions": len(dataset),
                "top_k": 3,
                "experiments": all_results
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nThreshold results saved: {output_path}")

    # 7. Display only unanswerable questions
    for results in all_results:

        threshold = format_threshold(
            results["min_similarity"]
        )

        print(
            f"\n--- Unanswerable Questions: {threshold} ---"
        )

        for item in results["details"]:

            if item["answerable"]:
                continue

            print(f"\nQuestion ID: {item['id']}")
            print(f"Question: {item['question']}")

            if not item["retrieved_chunks"]:
                print("No relevant chunks retrieved.")
                continue

            for chunk in item["retrieved_chunks"]:
                print(
                    f"  Similarity: {chunk['similarity']:.4f} "
                    f"| ID: {chunk['chunk_id']}"
                )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
