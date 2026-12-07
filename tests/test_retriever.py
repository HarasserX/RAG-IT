
import pytest

from src.retrieval.retriever import Retriever


class FakeEmbeddingEngine:

    def embed_query(self, query):
        return [0.1, 0.2, 0.3]


class FakeCollection:

    def count(self):
        return 2

    def query(self, **kwargs):

        assert kwargs["n_results"] == 2

        return {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [["Firewall guide", "Network guide"]],
            "metadatas": [
                [
                    {"category": "network"},
                    {"category": "network"}
                ]
            ],
            "distances": [[0.1, 0.3]]
        }


class FakeVectorStore:

    def __init__(self):
        self.collection = FakeCollection()

@pytest.fixture
def retriever():
    return Retriever(
        FakeEmbeddingEngine(),
        FakeVectorStore()
    )

def test_retrieve_returns_documents():

    retriever = Retriever(
        FakeEmbeddingEngine(),
        FakeVectorStore()
    )

    results = retriever.retrieve(
        "Configure firewall",
        top_k=3
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk_1"


def test_results_are_sorted_by_distance():

    retriever = Retriever(
        FakeEmbeddingEngine(),
        FakeVectorStore()
    )

    results = retriever.retrieve("Firewall")

    assert results[0]["distance"] <= results[1]["distance"]


def test_empty_query():

    retriever = Retriever(
        FakeEmbeddingEngine(),
        FakeVectorStore()
    )

    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_invalid_top_k():

    retriever = Retriever(
        FakeEmbeddingEngine(),
        FakeVectorStore()
    )

    with pytest.raises(ValueError):
        retriever.retrieve("Firewall", top_k=0)


def test_retrieve_with_similarity_threshold(retriever):
    results = retriever.retrieve(
        query="firewall",
        top_k=2,
        min_similarity=0.80
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_1"
    assert results[0]["similarity"] == pytest.approx(0.9)


def test_retrieve_returns_empty_when_below_threshold(retriever):
    results = retriever.retrieve(
        query="firewall",
        top_k=2,
        min_similarity=0.95
    )

    assert results == []


def test_retrieve_invalid_similarity_threshold(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            query="firewall",
            min_similarity=1.5
        )


def test_retrieve_rejects_boolean_threshold(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            query="firewall",
            min_similarity=True
        )
