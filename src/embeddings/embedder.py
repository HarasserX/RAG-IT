from sentence_transformers import SentenceTransformer


class EmbeddingEngine:

    def __init__(
        self,
        model_name="intfloat/multilingual-e5-small"
    ):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        passages = [
            f"passage: {text}"
            for text in texts
        ]

        embeddings = self.model.encode(
            passages,
            normalize_embeddings=True
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        query_text = f"query: {query}"

        embedding = self.model.encode(
            [query_text],
            normalize_embeddings=True
        )

        return embedding[0].tolist()