
class GenerationEvaluator:

    def __init__(self, rag_pipeline):
        self.rag_pipeline = rag_pipeline

    def evaluate(
        self,
        dataset: list[dict],
        top_k: int = 3,
        min_similarity: float | None = 0.825
    ) -> dict:

        if not isinstance(dataset, list) or not dataset:
            raise ValueError("dataset must be a non-empty list")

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

        details = []

        for item in dataset:

            result = self.rag_pipeline.ask(
                question=item["question"],
                top_k=top_k,
                min_similarity=min_similarity
            )

            details.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_facts": item["expected_facts"],
                "expected_sources": item["expected_sources"],
                "answer": result["answer"],
                "sources": result["sources"],
                "retrieved_chunks": result["retrieved_chunks"],
                "context": result["context"]
            })

        return {
            "total_questions": len(details),
            "top_k": top_k,
            "min_similarity": min_similarity,
            "details": details
        }
