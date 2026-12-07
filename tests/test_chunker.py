
import pytest
import tiktoken

from src.ingestion.chunker import chunk_pages


def test_chunker_respects_size():
    encoding = tiktoken.get_encoding(
        "cl100k_base"
    )

    text = " ".join(
        f"token{i}" for i in range(800)
    )

    records = [{
        "text": text,
        "metadata": {
            "source": "sample.txt",
            "page": None
        }
    }]

    chunks = chunk_pages(
        records,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 1

    assert all(
        c["token_count"] <= 100
        for c in chunks
    )


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages(
            [{"text": "hello", "metadata": {}}],
            chunk_size=100,
            overlap=100
        )


def test_empty_text():
    result = chunk_pages([
        {"text": "   ", "metadata": {}}
    ])

    assert result == []


def test_chunker_overlap():
    encoding = tiktoken.get_encoding("cl100k_base")

    # สร้างข้อความที่เป็น Text จริง
    # แล้ว Encode เพื่อให้ได้ Token ที่ถูกต้อง
    text = " ".join(
        f"word{i}" for i in range(100)
    )

    tokens = encoding.encode(text)

    records = [{
        "text": text,
        "metadata": {
            "source": "test.txt",
            "page": None
        }
    }]

    chunks = chunk_pages(
        records,
        chunk_size=10,
        overlap=3
    )

    # ตรวจสอบจำนวน Token ก่อน
    assert len(tokens) > 10

    # ตรวจสอบว่ามีหลาย Chunk
    assert len(chunks) > 1

    # ตรวจสอบ Overlap ระหว่าง Chunk แรกและ Chunk ที่สอง
    first_tokens = encoding.encode(chunks[0]["text"])
    second_tokens = encoding.encode(chunks[1]["text"])

    assert first_tokens[-3:] == second_tokens[:3]

    # ตรวจสอบขนาด Chunk
    assert all(
        chunk["token_count"] <= 10
        for chunk in chunks
    )
