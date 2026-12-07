
import hashlib
import tiktoken


def chunk_pages(
    page_records,
    chunk_size=300,
    overlap=50
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    encoding = tiktoken.get_encoding("cl100k_base")

    chunks = []

    for record in page_records:
        text = record["text"]
        metadata = record["metadata"]

        tokens = encoding.encode(text)

        step = chunk_size - overlap
        start = 0
        index = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))

            chunk_tokens = tokens[start:end]
            chunk_text = encoding.decode(
                chunk_tokens
            ).strip()

            if chunk_text:
                identity = (
                    f"{metadata.get('source')}|"
                    f"{metadata.get('page')}|"
                    f"{index}|{chunk_text}"
                )

                chunk_id = hashlib.sha1(
                    identity.encode("utf-8")
                ).hexdigest()[:16]

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "token_count": len(chunk_tokens),
                    "metadata": {
                        **metadata,
                        "chunk_index": index,
                        "chunk_id": chunk_id
                    }
                })

            if end == len(tokens):
                break

            start += step
            index += 1

    return chunks
