
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    unanswerable_retrieval_rate,
)


class RetrievalEvaluator:

    def __init__(self, retriever):
        self.retriever = retriever

    def evaluate(
        self,
        dataset: list[dict],
        top_k: int = 3,
        min_similarity: float | None = None
    ) -> dict:

        # 1. Validate input
        if not isinstance(dataset, list) or not dataset:
            raise ValueError("dataset must not be empty")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if min_similarity is not None:
            if (
                not isinstance(min_similarity, (int, float))
                or isinstance(min_similarity, bool)
                or not 0 <= min_similarity <= 1
            ):
                raise ValueError(
                    "min_similarity must be between 0 and 1"
                )
        answerable_results = []
        unanswerable_results = []
        details = []

        # 2. Evaluate each question
        for item in dataset:

            question_id = item["id"]
            question = item["question"]
            relevant_ids = item.get("relevant_chunk_ids", [])
            answerable = item.get("answerable", True)

            retrieved_chunks = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                min_similarity=min_similarity
            )

            retrieved_ids = [
                chunk["chunk_id"]
                for chunk in retrieved_chunks
            ]

            retrieved_similarities = [
                chunk["similarity"]
                for chunk in retrieved_chunks
            ]

            # 3. Handle Answerable Questions
            if answerable:

                if not relevant_ids:
                    raise ValueError(
                        f"{question_id} is answerable "
                        "but has no relevant_chunk_ids"
                    )

                precision = precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    top_k
                )

                recall = recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    top_k
                )

                rr = reciprocal_rank(
                    retrieved_ids,
                    relevant_ids
                )

                answerable_results.append({
                    "precision_at_k": precision,
                    "recall_at_k": recall,
                    "reciprocal_rank": rr
                })

                details.append({
                    "id": question_id,
                    "question": question,
                    "answerable": True,
                    "precision_at_k": precision,
                    "recall_at_k": recall,
                    "reciprocal_rank": rr,
                    "retrieved_ids": retrieved_ids,
                    "retrieved_similarities": retrieved_similarities,
                    "retrieved_chunks": retrieved_chunks
                })

            # 4. Handle Unanswerable Questions
            else:

                if relevant_ids:
                    raise ValueError(
                        f"{question_id} is unanswerable "
                        "but contains relevant_chunk_ids"
                    )

                unanswerable_results.append(retrieved_ids)

                details.append({
                    "id": question_id,
                    "question": question,
                    "answerable": False,
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "reciprocal_rank": None,
                    "retrieved_ids": retrieved_ids,
                    "retrieved_similarities": retrieved_similarities,
                    "retrieved_chunks": retrieved_chunks
                })

        # 5. Calculate aggregate metrics
        if answerable_results:
            avg_precision = sum(
                result["precision_at_k"]
                for result in answerable_results
            ) / len(answerable_results)

            avg_recall = sum(
                result["recall_at_k"]
                for result in answerable_results
            ) / len(answerable_results)

            mrr = mean_reciprocal_rank([
                result["reciprocal_rank"]
                for result in answerable_results
            ])
        else:
            avg_precision = None
            avg_recall = None
            mrr = None

        if unanswerable_results:
            unanswerable_rate = unanswerable_retrieval_rate(
                unanswerable_results
            )
        else:
            unanswerable_rate = None

        # 6. Return evaluation report
        return {
            "top_k": top_k,
            "total_questions": len(dataset),

            "answerable_questions": len(answerable_results),
            "unanswerable_questions": len(unanswerable_results),

            "precision_at_k": avg_precision,
            "recall_at_k": avg_recall,
            "mrr": mrr,

            "unanswerable_retrieval_rate": unanswerable_rate,
            "min_similarity": min_similarity,
            "details": details

            
        }
