
from src.generation.prompt import SYSTEM_PROMPT, build_prompt


class RAGPipeline:

    def __init__(self, retriever, llm_client):
        self.retriever = retriever
        self.llm_client = llm_client

    def ask(
        self,
        question: str,
        top_k: int = 3,
        category: str | None = None,
        min_similarity: float | None = None
    ) -> dict:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")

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

        # 1. Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            category=category,
            min_similarity=min_similarity
        )

        # 2. Handle empty retrieval
        if not retrieved_chunks:
            return {
                "answer": (
                    "I don't have enough relevant information "
                    "to answer this question."
                ),
                "sources": [],
                "retrieved_chunks": 0,
                "context": ""
            }

        # 3. Build context and collect source information
        context_parts = []
        sources = []

        for chunk in retrieved_chunks:

            metadata = chunk.get("metadata", {})

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")
            chunk_id = chunk.get("chunk_id")
            similarity = chunk.get("similarity")

            source_info = f"Source: {source}"

            if page is not None:
                source_info += f" | Page: {page}"

            if chunk_id:
                source_info += f" | Chunk ID: {chunk_id}"

            context_parts.append(
                f"[{source_info}]\n{chunk['text']}"
            )

            sources.append({
                "source": source,
                "page": page,
                "chunk_id": chunk_id,
                "similarity": similarity
            })

        context = "\n\n".join(context_parts)

        # 4. Build user prompt
        user_prompt = build_prompt(
            question=question,
            context=context
        )

        # 5. Generate answer using LLM
        answer = self.llm_client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt
        )

        # 6. Return answer and source metadata
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": len(retrieved_chunks),
            "context": context
        }
