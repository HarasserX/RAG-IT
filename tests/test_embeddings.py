import numpy as np

from src.embeddings.embedder import EmbeddingEngine


def test_embedding_dimension():

    engine = EmbeddingEngine()

    vector = engine.embed_query(
        "How to configure a firewall?"
    )

    assert len(vector) == 384


def test_embedding_normalization():

    engine = EmbeddingEngine()

    vector = engine.embed_query(
        "How to configure a firewall?"
    )

    norm = np.linalg.norm(vector)

    assert np.isclose(norm, 1.0, atol=1e-5)


def test_embedding_is_valid():

    engine = EmbeddingEngine()

    vector = engine.embed_query(
        "How to configure a firewall?"
    )

    assert all(np.isfinite(value) for value in vector)