
class Retriever:

    def __init__(self, embedding_engine, vector_store):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
        min_similarity: float | None = None
    ) -> list[dict]:

        # 1. Validate inputs
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if min_similarity is not None:
            if (
                not isinstance(min_similarity, (int, float))
                or isinstance(min_similarity, bool)
                or not 0 <= min_similarity <= 1
            ):
                raise ValueError("min_similarity must be between 0 and 1")

        collection = self.vector_store.collection

        total_count = collection.count()

        if total_count == 0:
            return []

        # 2. Convert query into vector
        query_vector = self.embedding_engine.embed_query(query)

        # 3. Limit top_k to available documents
        n_results = min(top_k, total_count)

        # 4. Optional metadata filter
        where = {"category": category} if category else None

        # 5. Search similar vectors
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        # 6. Convert database response into readable results
        retrieved_documents = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances
        ):
            similarity = 1 - distance

            # 7. Apply similarity threshold
            if (
                min_similarity is not None
                and similarity < min_similarity
            ):
                continue

            retrieved_documents.append({
                "chunk_id": chunk_id,
                "text": document,
                "metadata": metadata,
                "distance": distance,
                "similarity": similarity
            })

        return retrieved_documents
