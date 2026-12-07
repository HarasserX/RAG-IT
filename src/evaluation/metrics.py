
def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")

    retrieved = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    relevant_retrieved = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_set
    )

    return relevant_retrieved / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")

    retrieved = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    relevant_retrieved = len(
        set(retrieved) & relevant_set
    )

    return relevant_retrieved / len(relevant_set)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str]
) -> float:

    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")

    relevant_set = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_set:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(
    results: list[float]
) -> float:

    if not results:
        raise ValueError("results must not be empty")

    return sum(results) / len(results)

def unanswerable_retrieval_rate(retrieved_results):
    """
    Calculate the proportion of unanswerable questions
    that still return retrieved chunks.

    Args:
        retrieved_results: List of retrieved chunk ID lists.
            Example: [
                ["chunk_1", "chunk_2"],
                []
            ]

    Returns:
        float: Rate of unanswerable questions
               that returned at least one chunk.
    """

    if not retrieved_results:
        raise ValueError("retrieved_results must not be empty")

    retrieved_count = sum(
        1 for retrieved_ids in retrieved_results
        if retrieved_ids
    )

    return retrieved_count / len(retrieved_results)