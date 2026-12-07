
import chromadb


class ChromaVectorStore:

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="it_knowledge"
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection_name = collection_name

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def reset(self):
        """
        Delete the existing collection and create a fresh one.
        Useful when rebuilding the entire vector index.
        """
        self.client.delete_collection(
            name=self.collection_name
        )

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks, embeddings):

        ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        documents = [
            chunk["text"]
            for chunk in chunks
        ]

        metadatas = []

        for chunk in chunks:
            metadata = {
                key: value
                for key, value in chunk["metadata"].items()
                if value is not None
            }
            metadatas.append(metadata)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def count(self):
        return self.collection.count()
