
import json
from pathlib import Path

from src.embeddings.embedder import EmbeddingEngine
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.retriever import Retriever
from src.evaluation.metrics import (
    recall_at_k,
    reciprocal_rank
)


def calculate_threshold_metrics(
    retrieved_chunks,
    relevant_ids,
    threshold
):
    # 1. Filter chunks by similarity threshold
    filtered_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk["similarity"] >= threshold
    ]

    retrieved_ids = [
        chunk["chunk_id"] for chunk in filtered_chunks
    ]

    relevant_set = set(relevant_ids)

    # 2. Calculate precision among accepted chunks
    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_set
    )

    precision = (
        relevant_count / len(retrieved_ids)
        if retrieved_ids else 0.0
    )

    # 3. Calculate recall
    recall = recall_at_k(
        retrieved_ids,
        relevant_ids,
        max(len(retrieved_ids), 1)
    )

    # 4. Calculate reciprocal rank
    rr = reciprocal_rank(
        retrieved_ids,
        relevant_ids
    )

    return {
        "precision": precision,
        "recall": recall,
        "rr": rr,
        "retrieved_count": len(retrieved_ids),
        "retrieved_ids": retrieved_ids
    }


def main():
    # 1. Load evaluation dataset
    dataset_path = Path(
        "data/evaluation/retrieval_dataset.json"
    )

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    # 2. Initialize Retriever
    embedding_engine = EmbeddingEngine()
    vector_store = ChromaVectorStore()

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 3. Define thresholds
    thresholds = [
    0.75,
    0.78,
    0.80,
    0.82,
    0.85
    ]

    top_k = 5

    # 4. Retrieve once per question
    cached_results = []

    for item in dataset:
        chunks = retriever.retrieve(
            query=item["question"],
            top_k=top_k
        )

        cached_results.append({
            "id": item["id"],
            "question": item["question"],
            "relevant_ids": item["relevant_chunk_ids"],
            "chunks": chunks
        })

    # 5. Run threshold experiments
    print("\n" + "=" * 75)
    print("SIMILARITY THRESHOLD EXPERIMENT")
    print("=" * 75)

    print(
        f"{'Threshold':<13}"
        f"{'Precision':<15}"
        f"{'Recall':<15}"
        f"{'MRR':<12}"
        f"{'Avg Chunks':<12}"
    )

    print("-" * 75)

    for threshold in thresholds:
        precision_scores = []
        recall_scores = []
        rr_scores = []
        chunk_counts = []

        for item in cached_results:
            result = calculate_threshold_metrics(
                retrieved_chunks=item["chunks"],
                relevant_ids=item["relevant_ids"],
                threshold=threshold
            )

            precision_scores.append(result["precision"])
            recall_scores.append(result["recall"])
            rr_scores.append(result["rr"])
            chunk_counts.append(result["retrieved_count"])

        # Macro-average across questions
        avg_precision = sum(precision_scores) / len(precision_scores)
        avg_recall = sum(recall_scores) / len(recall_scores)
        avg_mrr = sum(rr_scores) / len(rr_scores)
        avg_chunks = sum(chunk_counts) / len(chunk_counts)

        print(
            f"{threshold:<13.3f}"
            f"{avg_precision:<15.4f}"
            f"{avg_recall:<15.4f}"
            f"{avg_mrr:<12.4f}"
            f"{avg_chunks:<12.2f}"
        )

        # Detailed results
        print(f"\nThreshold = {threshold}")

        for item in cached_results:
            result = calculate_threshold_metrics(
                retrieved_chunks=item["chunks"],
                relevant_ids=item["relevant_ids"],
                threshold=threshold
            )

            print(
                f"{item['id']} | "
                f"P: {result['precision']:.4f} | "
                f"R: {result['recall']:.4f} | "
                f"RR: {result['rr']:.4f} | "
                f"Chunks: {result['retrieved_count']}"
            )

        print("-" * 75)


if __name__ == "__main__":
    main()
